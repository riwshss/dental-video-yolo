"""Export original-frame CVAT Ultralytics detection and segmentation datasets."""
import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

if __package__:
    from .inventory_videos import sha256, write_csv
    from .video_infer import names, uniform
    from .video_preprocess import frames
else:
    from inventory_videos import sha256, write_csv
    from video_infer import names, uniform
    from video_preprocess import frames


def sample(rows, target):
    if not 30 <= target <= 50:
        raise ValueError("target-frames must be in [30, 50]")
    groups = defaultdict(list)
    for row in rows:
        if row["valid"] and row["inferred"]:
            groups[row["shot_id"]].append(row)
    if len(groups) > target:
        groups = {k: groups[k] for k in uniform(list(groups), target)}
    # Guarantee one per shot if possible, then fill proportionally to available frames.
    quotas = dict.fromkeys(groups, 1)
    for _ in range(min(target, sum(map(len, groups.values()))) - len(groups)):
        key = max(groups, key=lambda k: len(groups[k]) / quotas[k])
        quotas[key] += 1
    return [row for k, group in groups.items() for row in uniform(group, quotas[k])]


def yolo_line(cls, coords):
    if not all(0 <= x <= 1 for x in coords):
        raise ValueError("Invalid normalized coordinate")
    return str(cls) + " " + " ".join(f"{x:.8f}" for x in coords) + "\n"


def labels(row, masks, width, height, fdi_ids):
    boxes, polygons = [], []
    for tooth in row["teeth"]:
        x, y, u, v = tooth["bbox"]
        boxes.append(yolo_line(fdi_ids[tooth["fdi"]], [(x + u) / (2 * width), (y + v) / (2 * height),
                                                      (u - x) / width, (v - y) / height]))
    for lesion in row["lesions"]:
        mask = masks[lesion["mask_key"]]
        if mask.shape != (height, width):
            raise ValueError("Mask dimensions do not match video")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 0:
                points = contour.reshape(-1, 2) / [width, height]
                polygons.append(yolo_line(lesion["class_id"], points.ravel()))
    return boxes, polygons


def package(root, classes, images):
    (root / "classes.txt").write_text("".join(f"{classes[i]}\n" for i in range(len(classes))), encoding="utf-8")
    listing = "".join(f"./images/train/{p.name}\n" for p in images)
    (root / "train.txt").write_text(listing, encoding="utf-8")
    data = dict(train="train.txt", names=classes)
    # Ultralytics requires the val key. A single source video has no independent validation split.
    (root / "data.yaml").write_text(yaml.safe_dump(dict(**data, val=None), sort_keys=False), encoding="utf-8")
    with zipfile.ZipFile(root.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("data.yaml", yaml.safe_dump(dict(path="./", **data), sort_keys=False))
        archive.write(root / "train.txt", "train.txt")
        for image in images:
            dest = root / "images/train" / image.name
            try:
                dest.hardlink_to(image)
            except OSError:
                shutil.copyfile(image, dest)
            label = root / "labels/train" / (image.stem + ".txt")
            for path in (dest, label):
                archive.write(path, path.relative_to(root))


def export(video, run_dir, out, target=40):
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    if sha256(video) != report["video"]["sha256"]:
        raise ValueError("Wrong source video")
    with (run_dir / "frames.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != report["video"]["frame_count"] or any(r["frame_idx"] != i for i, r in enumerate(rows)):
        raise ValueError("Missing or duplicate frame")
    selected = {r["frame_idx"]: r for r in sample(rows, target)}
    teeth, lesions = out / "teeth_yolo", out / "lesions_yolo_seg"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty export directory")
    (out / "images").mkdir(parents=True)
    for root in (teeth, lesions):
        for folder in ("images/train", "labels/train"):
            (root / folder).mkdir(parents=True)
    fdi_ids = {fdi: i for i, fdi in names("teeth").items()}
    images, manifest = [], []
    polygon_count = 0
    with np.load(run_dir / "masks.npz") as masks:
        expected = []
        for row in rows:
            keys = [f"s{row['shot_id']}_f{row['frame_idx']}_i{i}" for i in range(len(row["lesions"]))]
            if row["mask_keys"] != keys or [l["mask_key"] for l in row["lesions"]] != keys:
                raise ValueError("Mask key mismatch")
            expected.extend(keys)
        if sorted(masks.files) != sorted(expected):
            raise ValueError("Mask archive mismatch")
        for idx, frame in frames(video, selected):
            row = selected[idx]
            stem = f"shot{row['shot_id']:04d}_frame{idx:08d}"
            image = out / "images" / (stem + ".png")
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError("Failed to encode original frame")
            encoded.tofile(image)
            images.append(image)
            boxes, polygons = labels(row, masks, frame.shape[1], frame.shape[0], fdi_ids)
            polygon_count += len(polygons)
            for root, lines in [(teeth, boxes), (lesions, polygons)]:
                (root / "labels/train" / (stem + ".txt")).write_text("".join(lines), encoding="utf-8")
            manifest.append(dict(shot_id=row["shot_id"], frame_idx=idx, flipped=row["flipped"],
                                 orientation=row.get("orientation", "hflip" if row["flipped"] else "none"),
                                 quality_score=row["quality_score"], teeth_count=len(boxes),
                                 lesion_count=len(row["lesions"])))
    if len(images) != len(selected):
        raise ValueError("Failed to decode selected frames")
    package(teeth, names("teeth"), images)
    package(lesions, names("lesions"), images)
    write_csv(out / "manifest.csv", ["shot_id", "frame_idx", "flipped", "orientation", "quality_score",
                                    "teeth_count", "lesion_count"], manifest)
    result = dict(target_frames=target, exported_frames=len(images), shortfall=target - len(images),
                  valid_frames=sum(r["valid"] for r in rows), inferred_frames=sum(r["inferred"] for r in rows),
                  teeth_count=sum(m["teeth_count"] for m in manifest),
                  lesion_count=sum(m["lesion_count"] for m in manifest), polygon_count=polygon_count,
                  coordinates="Original decoded frames and labels. Do not flip. One polygon per external component.")
    (out / "export_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-frames", type=int, default=40)
    args = parser.parse_args()
    print(export(args.video, args.run_dir, args.out_dir, args.target_frames))
