"""Train the optional 9-class EfficientNet-B0 whole-image oral abnormality classifier."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

if __package__:
    from .inventory_videos import sha256
    from .oral_cls import CLASSES, SPLITS, check_no_leakage, evaluation_transform
else:
    from inventory_videos import sha256
    from oral_cls import CLASSES, SPLITS, check_no_leakage, evaluation_transform


class OralImages(Dataset):
    def __init__(self, root, rows, transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["rel_path"]) as image:
            return self.transform(image.convert("RGB")), int(row["label_id"])


def load_splits(root, limit=None, seed=42):
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check_no_leakage(rows)
    splits = {s: [] for s in SPLITS}
    for row in rows:
        label = int(row["label_id"])
        rel = Path(row["rel_path"])
        if rel.is_absolute() or rel.drive or ".." in rel.parts:
            raise ValueError(f"Unsafe image path: {row['rel_path']}")
        if not 0 <= label < len(CLASSES) or row["label_name"] != CLASSES[label]:
            raise ValueError(f"Class mismatch: {label} vs {row['label_name']!r}")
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
    active = sum(1 for c in counts.values() if c > 0)
    if not active:
        raise ValueError("No training labels found")
    return [len(rows) / (active * counts[i]) if counts[i] else 0.0 for i in range(len(CLASSES))]


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    num_classes = len(CLASSES)
    top_k = min(3, num_classes)
    matrix = [[0] * num_classes for _ in range(num_classes)]
    top3_correct = 0
    total = 0

    for images, labels in loader:
        logits = model(images.to(device))
        preds = logits.argmax(1).tolist()
        topk = logits.topk(top_k, dim=1).indices.tolist()
        targets = labels.tolist()
        for actual, pred, candidates in zip(targets, preds, topk, strict=True):
            matrix[actual][pred] += 1
            if actual in candidates:
                top3_correct += 1
            total += 1

    per_class = {}
    f1_values = []
    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        precision = tp / max(1, predicted)
        recall = tp / max(1, support)
        f1 = (2 * tp / (support + predicted)) if (support + predicted) else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        if support:
            f1_values.append(f1)

    accuracy = sum(matrix[i][i] for i in range(num_classes)) / max(1, total)
    return {
        "accuracy": accuracy,
        "top3_accuracy": top3_correct / max(1, total),
        "macro_f1": sum(f1_values) / max(1, len(f1_values)),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def train(args):
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.workers < 0 or (
        args.max_per_split is not None and args.max_per_split < 1
    ):
        raise ValueError("Invalid training limits")

    torch.manual_seed(args.seed)
    splits = load_splits(args.data_dir, args.max_per_split, args.seed)
    evaluation = evaluation_transform()
    augmentation = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        evaluation,
    ])
    loaders = {
        s: DataLoader(
            OralImages(args.data_dir, rows, augmentation if s == "train" else evaluation),
            batch_size=args.batch_size,
            shuffle=(s == "train"),
            num_workers=args.workers,
            pin_memory=torch.device(args.device).type == "cuda",
        )
        for s, rows in splits.items()
    }

    pretrained = None if args.no_pretrained else EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=pretrained)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.to(args.device)

    weights = class_weights(splits["train"])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / "best_oral_cls.pt"
    history = []
    best_epoch, best_f1 = 0, -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(args.device))
            targets = labels.to(args.device)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(targets)
            seen += len(targets)

        val = evaluate(model, loaders["val"], args.device)
        train_loss = running_loss / max(1, seen)
        history.append({"epoch": epoch, "lr": scheduler.get_last_lr()[0], "train_loss": train_loss, **val})
        print(
            f"epoch {epoch} train_loss {train_loss:.4f} val_acc {val['accuracy']:.4f} "
            f"val_top3 {val['top3_accuracy']:.4f} val_macro_f1 {val['macro_f1']:.4f}",
            flush=True,
        )
        scheduler.step()

        if val["macro_f1"] > best_f1:
            best_epoch, best_f1 = epoch, val["macro_f1"]
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    hyperparameters = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    hyperparameters.update(
        model="efficientnet_b0",
        weights=str(pretrained),
        class_weights=weights,
        optimizer="AdamW",
        optimizer_defaults=optimizer.defaults,
        scheduler="CosineAnnealingLR",
        T_max=args.epochs,
        eta_min=0,
        loss="CrossEntropyLoss",
        augmentation=str(augmentation),
        selection="val_macro_f1",
    )
    test_metrics = evaluate(model, loaders["test"], args.device)
    weights_digest = sha256(checkpoint)
    metrics = {
        "classes": list(CLASSES),
        "best_epoch": best_epoch,
        "split_counts": {s: len(rows) for s, rows in splits.items()},
        "hyperparameters": hyperparameters,
        "validation": history,
        "test": test_metrics,
        "weights_sha256": weights_digest,
    }
    report = args.out_dir / "metrics.json"
    report.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    (args.out_dir / "SHA256SUMS.txt").write_text(
        f"{weights_digest}  {checkpoint.name}\n{sha256(report)}  {report.name}\n",
        encoding="utf-8",
    )
    print(
        f"Best epoch {best_epoch} test_acc {test_metrics['accuracy']:.4f} "
        f"test_top3 {test_metrics['top3_accuracy']:.4f} test_macro_f1 {test_metrics['macro_f1']:.4f}",
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/oral_cls"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/oral_cls_v1"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-per-split", type=int)
    p.add_argument("--no-pretrained", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
