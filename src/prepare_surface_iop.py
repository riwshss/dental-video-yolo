"""Prepare weakly supervised IOP tooth crops on CPU, optionally streaming directly to tar."""
import argparse
import csv
import io
import tarfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import yaml
from PIL import Image

if __package__:
    from .inventory_videos import sha256
    from .surface import SPLITS, SURFACES, check_patients, context_box
else:
    from inventory_videos import sha256
    from surface import SPLITS, SURFACES, check_patients, context_box

VIEW_LABEL = {"Upper": 0, "Down": 0, "Center": 1, "Left": 1, "Right": 1}
FIELDS = ("rel_path", "split", "patient", "view", "label_id", "label_name", "fdi")


def crops(root, row, fdi):
    rel = Path(row["image"])
    if rel.parts != (row["split"], rel.name):
        raise ValueError("Image path does not match split")
    labels = (root / "labels" / rel.with_suffix(".txt")).read_text().splitlines()
    with Image.open(root / "images" / rel) as image:
        image = image.convert("RGB")
        w, h = image.size
        for line in labels:
            cls, *coords = line.split()
            x, y, bw, bh = map(float, coords)
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                raise ValueError("Invalid YOLO box")
            box = ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
            crop = image.crop(context_box(box, w, h))
            size = tuple(max(1, round(n * 256 / max(crop.size))) for n in crop.size)
            buf = io.BytesIO()
            crop.resize(size, Image.Resampling.LANCZOS).save(buf, "JPEG", quality=88)
            yield fdi[int(cls)], buf.getvalue()


def prepare(data_dir, out_dir, output_tar=None):
    with (data_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    check_patients(rows)
    if not rows:
        raise ValueError("No usable images")
    config = Path(__file__).resolve().parents[1] / "configs/teeth.yaml"
    fdi = yaml.safe_load(config.read_text(encoding="utf-8"))["names"]
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest)
    writer.writerow(FIELDS)
    counts = {s: Counter() for s in SPLITS}
    patients = {s: set() for s in SPLITS}
    if output_tar:
        output_tar.parent.mkdir(parents=True, exist_ok=True)
        partial = output_tar.with_suffix(".tar.part")
        destination = tarfile.open(partial, "w")
    else:
        for split in SPLITS:
            (out_dir / split).mkdir(parents=True, exist_ok=True)
        destination = nullcontext()

    with destination as archive:
        def save(name, data):
            if archive is None:
                (out_dir / name).write_bytes(data)
            else:
                member = tarfile.TarInfo("surface_iop/" + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

        for i, row in enumerate(rows):
            split, view, patient = row["split"], row["view"], row["patient"]
            label = VIEW_LABEL[view]
            for j, (tooth, data) in enumerate(crops(data_dir, row, fdi)):
                name = f"{split}/{i:06d}_{j:02d}.jpg"
                save(name, data)
                writer.writerow((name, split, patient, view, label, SURFACES[label], tooth))
                counts[split][SURFACES[label]] += 1
                patients[split].add(patient)
        save("crops_manifest.csv", manifest.getvalue().encode("utf-8"))

    for split in SPLITS:
        print(split, "patients", len(patients[split]), "crops", counts[split].total(), dict(counts[split]))
    if output_tar:
        digest = sha256(partial)
        partial.replace(output_tar)
        output_tar.with_name("SHA256SUMS.txt").write_text(f"{digest}  {output_tar.name}\n", encoding="utf-8")
        print(output_tar.stat().st_size, "bytes SHA256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/teeth_iop"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/surface_iop"))
    parser.add_argument("--output-tar", type=Path, help="Stream to archive instead of writing loose crops")
    prepare(**vars(parser.parse_args()))
