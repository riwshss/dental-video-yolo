"""Train the three-output EfficientNet-B0 surface classifier from IOP tooth crops."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

if __package__:
    from .inventory_videos import sha256
    from .surface import SPLITS, SURFACES, check_patients, evaluation_transform
else:
    from inventory_videos import sha256
    from surface import SPLITS, SURFACES, check_patients, evaluation_transform


class Crops(Dataset):
    def __init__(self, root, rows, transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["rel_path"]) as image:
            return self.transform(image.convert("RGB")), int(row["label_id"]), row["patient"]


def load_splits(root, limit, seed):
    with (root / "crops_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check_patients(rows)
    splits = {s: [] for s in SPLITS}
    for row in rows:
        label = int(row["label_id"])
        rel = Path(row["rel_path"])
        if rel.is_absolute() or rel.drive or ".." in rel.parts:
            raise ValueError("Unsafe crop path")
        if not 0 <= label < len(SURFACES) or row["label_name"] != SURFACES[label]:
            raise ValueError("Surface class mismatch")
        splits[row["split"]].append(row)
    rng = random.Random(seed)
    for split, group in splits.items():
        if not group:
            raise ValueError(f"Empty {split} split")
        if limit is not None and limit < len(group):
            splits[split] = rng.sample(group, limit)
    return splits


def class_weights(rows):
    counts = Counter(int(r["label_id"]) for r in rows)
    return [len(rows) / (len(counts) * counts[i]) if counts[i] else 0.0 for i in range(len(SURFACES))]


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    matrix = [[0] * len(SURFACES) for _ in SURFACES]
    patients = defaultdict(list)
    for images, labels, ids in loader:
        preds = model(images.to(device)).argmax(1).tolist()
        for actual, pred, patient in zip(labels.tolist(), preds, ids, strict=True):
            matrix[actual][pred] += 1
            patients[patient].append(actual == pred)
    per_class, f1 = {}, []
    for i, name in enumerate(SURFACES):
        tp, support, predicted = matrix[i][i], sum(matrix[i]), sum(r[i] for r in matrix)
        per_class[name] = dict(support=support, precision=tp / max(1, predicted), recall=tp / max(1, support))
        if support:
            f1.append(2 * tp / (support + predicted))
    return dict(accuracy=sum(r[i] for i, r in enumerate(matrix)) / len(loader.dataset),
                macro_f1=sum(f1) / len(f1), per_class=per_class, confusion_matrix=matrix,
                patient_mean_accuracy=sum(sum(v) / len(v) for v in patients.values()) / len(patients),
                patients=len(patients))


def train(args):
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.workers < 0 or (
            args.max_per_split is not None and args.max_per_split < 1):
        raise ValueError("Invalid training limits")
    torch.manual_seed(args.seed)
    splits = load_splits(args.data_dir, args.max_per_split, args.seed)
    evaluation = evaluation_transform()
    augmentation = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15), evaluation,
    ])
    loaders = {s: DataLoader(Crops(args.data_dir, rows, augmentation if s == "train" else evaluation),
                             batch_size=args.batch_size, shuffle=s == "train", num_workers=args.workers,
                             pin_memory=torch.device(args.device).type == "cuda")
               for s, rows in splits.items()}
    pretrained = None if args.no_pretrained else EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=pretrained)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(SURFACES))
    model.to(args.device)
    weights = class_weights(splits["train"])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / "best_surface_cls.pt"
    history, best_epoch, best_f1 = [], 0, -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(args.device)), labels.to(args.device))
            loss.backward()
            optimizer.step()
        val = evaluate(model, loaders["val"], args.device)
        history.append(dict(epoch=epoch, lr=scheduler.get_last_lr()[0], **val))
        print(f"epoch {epoch} val accuracy {val['accuracy']:.4f} macro-F1 {val['macro_f1']:.4f}", flush=True)
        scheduler.step()
        if val["macro_f1"] > best_f1:
            best_epoch, best_f1 = epoch, val["macro_f1"]
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    hyperparameters = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    hyperparameters.update(model="efficientnet_b0", weights=str(pretrained), class_weights=weights,
                           optimizer="AdamW", optimizer_defaults=optimizer.defaults,
                           scheduler="CosineAnnealingLR", T_max=args.epochs, eta_min=0,
                           loss="CrossEntropyLoss", augmentation=str(augmentation), selection="val_macro_f1")
    metrics = dict(classes=SURFACES, hyperparameters=hyperparameters, best_epoch=best_epoch,
                   validation=history, test=evaluate(model, loaders["test"], args.device),
                   weights_sha256=sha256(checkpoint), split_counts={s: len(rows) for s, rows in splits.items()})
    report = args.out_dir / "metrics.json"
    report.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    (args.out_dir / "SHA256SUMS.txt").write_text(
        f"{metrics['weights_sha256']}  {checkpoint.name}\n{sha256(report)}  {report.name}\n", encoding="utf-8")
    print("Best epoch", best_epoch, "test", metrics["test"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/surface_iop"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/surface_cls_v1"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-per-split", type=int)
    p.add_argument("--no-pretrained", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
