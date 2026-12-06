"""AlphaDent (Zenodo 16582489) -> 本项目病灶类别 (configs/lesions.yaml) 的 YOLO-seg 数据集。

- 官方 test 没有标签，所以从官方 train 里按患者留出一部分作为本项目 test。
- 图片用硬链接，不重复占用磁盘。
用法: python src/prepare_alphadent.py [--test-frac 0.1] [--seed 0]
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/alphadent"
OUT = ROOT / "data/processed/lesions_alphadent"


def remap_line(line: str, id_map: dict[int, int | None]) -> str | None:
    parts = line.split()
    if not parts:
        return None
    new_id = id_map[int(parts[0])]  # 未知类别直接 KeyError，不静默吞掉
    return None if new_id is None else " ".join([str(new_id), *parts[1:]])


def patient_of(path: Path) -> str:
    return path.name.split("_")[0]  # p002_F_52_001.jpg -> p002


def link_or_copy(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/lesions.yaml").read_text(encoding="utf-8"))
    name_to_id = {n: i for i, n in cfg["names"].items()}
    id_map = {int(k): (None if v is None else name_to_id[v]) for k, v in cfg["sources"]["alphadent"].items()}

    train_imgs = sorted((RAW / "images/train").glob("*.jpg"))
    val_imgs = sorted((RAW / "images/valid").glob("*.jpg"))
    patients = sorted({patient_of(p) for p in train_imgs})
    random.Random(args.seed).shuffle(patients)
    test_patients = set(patients[: round(len(patients) * args.test_frac)])

    splits = {
        "train": [p for p in train_imgs if patient_of(p) not in test_patients],
        "val": val_imgs,
        "test": [p for p in train_imgs if patient_of(p) in test_patients],
    }
    split_patients = {s: {patient_of(p) for p in imgs} for s, imgs in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not split_patients[a] & split_patients[b], f"patient leak {a}/{b}"

    if OUT.exists():
        shutil.rmtree(OUT)
    for split, imgs in splits.items():
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        for img in imgs:
            src_label = RAW / "labels" / img.parent.name / f"{img.stem}.txt"
            lines = src_label.read_text().splitlines() if src_label.exists() else []
            kept = [l for l in (remap_line(x, id_map) for x in lines) if l]
            (OUT / "labels" / split / f"{img.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""))
            link_or_copy(img, OUT / "images" / split / img.name)
        print(f"{split}: {len(imgs)} images, {len(split_patients[split])} patients")

    data = {"path": str(OUT), "train": "images/train", "val": "images/val", "test": "images/test",
            "names": cfg["names"]}
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"wrote {OUT / 'data.yaml'}")


def _self_check() -> None:
    m = {0: None, 1: 1, 3: 0}
    assert remap_line("3 0.1 0.2 0.3 0.4", m) == "0 0.1 0.2 0.3 0.4"
    assert remap_line("0 0.1 0.2", m) is None
    assert remap_line("", m) is None
    assert patient_of(Path("p002_F_52_001.jpg")) == "p002"


if __name__ == "__main__":
    _self_check()
    main()
