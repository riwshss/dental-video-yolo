"""Clean, deduplicate, group, split, and pack the 9-class OralGPT dataset on CPU."""
import argparse
import csv
import hashlib
import io
import json
import random
import tarfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

if __package__:
    from .inventory_videos import sha256
    from .oral_cls import CLASSES, SPLITS, check_no_leakage, dhash64
else:
    from inventory_videos import sha256
    from oral_cls import CLASSES, SPLITS, check_no_leakage, dhash64

DEFAULT_SOURCE = Path(
    r"D:\训练视频\2.2_intraoral_image_imageLevelDiagnosis"
    r"\2.2_intraoral_image_imageLevelDiagnosis\OralGPT-RGB-Classification-Dataset"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
FIELDS = (
    "rel_path",
    "split",
    "group_id",
    "label_id",
    "label_name",
    "sha256",
    "pixel_sha256",
    "dhash64",
    "width",
    "height",
)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    rel_src: str
    label_id: int
    label_name: str
    sha256: str
    pixel_sha256: str
    dhash: int
    width: int
    height: int


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def is_macos_junk(rel_parts, name):
    return name.startswith("._") or name == ".DS_Store" or "__MACOSX" in rel_parts


def decode_to_rgb(source):
    """Open an image (or first frame of a GIF), apply EXIF orientation, and convert to RGB."""
    with Image.open(source) as img:
        if getattr(img, "is_animated", False):
            img.seek(0)
        img.load()
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def pixel_digest(image):
    h = hashlib.sha256()
    h.update(f"{image.width}x{image.height}:".encode("ascii"))
    h.update(image.tobytes())
    return h.hexdigest()


def band_specs(max_hamming):
    if not 0 <= max_hamming < 64:
        raise ValueError(f"max_hamming must be in [0, 63], got {max_hamming}")
    num_bands = max_hamming + 1
    base, rem = divmod(64, num_bands)
    specs = []
    shift = 0
    for i in range(num_bands):
        width = base + (1 if i < rem else 0)
        specs.append((i, shift, (1 << width) - 1))
        shift += width
    return specs


def group_near_duplicates(records, max_hamming):
    """Return UnionFind grouping records whose 64-bit dHash Hamming distance <= max_hamming."""
    uf = UnionFind(len(records))
    by_hash = defaultdict(list)
    for idx, rec in enumerate(records):
        by_hash[rec.dhash].append(idx)

    unique_hashes = list(by_hash.keys())
    for indices in by_hash.values():
        first = indices[0]
        for other in indices[1:]:
            uf.union(first, other)

    if max_hamming > 0 and len(unique_hashes) > 1:
        specs = band_specs(max_hamming)
        buckets = defaultdict(list)
        for node_id, hval in enumerate(unique_hashes):
            for band_idx, shift, mask in specs:
                buckets[(band_idx, (hval >> shift) & mask)].append(node_id)

        checked = set()
        for members in buckets.values():
            if len(members) < 2:
                continue
            for i in range(len(members)):
                a = members[i]
                ha = unique_hashes[a]
                rep_a = by_hash[ha][0]
                for j in range(i + 1, len(members)):
                    b = members[j]
                    pair = (a, b) if a < b else (b, a)
                    if pair in checked:
                        continue
                    checked.add(pair)
                    if (ha ^ unique_hashes[b]).bit_count() <= max_hamming:
                        uf.union(rep_a, by_hash[unique_hashes[b]][0])
    return uf


def split_groups_stratified(records_by_group, seed):
    """Deterministically assign single-label groups into train/val/test (70/15/15) per class."""
    groups_by_class = defaultdict(list)
    for gid, recs in sorted(records_by_group.items()):
        labels = {r.label_name for r in recs}
        if len(labels) != 1:
            raise ValueError(f"Cross-class group escaped conflict removal: {gid}")
        groups_by_class[recs[0].label_name].append((gid, recs))

    rng = random.Random(seed)
    group_to_split = {}
    for label in CLASSES:
        class_groups = list(groups_by_class.get(label, []))
        if len(class_groups) < len(SPLITS):
            raise ValueError(
                f"Class {label!r} has only {len(class_groups)} group(s); need at least {len(SPLITS)}"
            )
        rng.shuffle(class_groups)
        total = sum(len(recs) for _, recs in class_groups)
        targets = {s: max(1.0, total * SPLIT_RATIOS[s]) for s in SPLITS}
        counts = {s: 0 for s in SPLITS}
        empty = set(SPLITS)

        for idx, (gid, recs) in enumerate(class_groups):
            remaining = len(class_groups) - idx
            if empty and remaining <= len(empty):
                candidates = [s for s in SPLITS if s in empty]
            else:
                candidates = list(SPLITS)
            chosen = max(
                candidates,
                key=lambda s: ((targets[s] - counts[s]) / targets[s], s == "train", s == "val"),
            )
            group_to_split[gid] = chosen
            counts[chosen] += len(recs)
            empty.discard(chosen)

    return group_to_split


def scan_and_deduplicate(source_dir, max_hamming=4, seed=42):
    """Scan source_dir read-only, filter junk/corrupt files, deduplicate, and split by group."""
    source_dir = Path(source_dir).resolve(strict=True)
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source is not a directory: {source_dir}")

    missing_classes = [c for c in CLASSES if not (source_dir / c).is_dir()]
    if missing_classes:
        raise ValueError(f"Missing class directories: {missing_classes}")

    stats = {
        "total_files_scanned": 0,
        "skipped_junk": 0,
        "skipped_non_image": 0,
        "skipped_non_image_by_ext": Counter(),
        "skipped_outside_class": 0,
        "corrupted": 0,
        "corrupted_examples": [],
        "raw_valid_images": 0,
        "raw_valid_by_class": Counter(),
        "exact_file_duplicates_removed": 0,
        "exact_pixel_duplicates_removed": 0,
        "exact_duplicates_removed": 0,
        "exact_conflict_groups": 0,
        "exact_conflict_images": 0,
        "exact_conflict_class_pairs": Counter(),
        "after_exact_dedup": 0,
        "near_dup_groups": 0,
        "near_dup_images_in_groups": 0,
        "near_conflict_groups": 0,
        "near_conflict_images": 0,
        "near_conflict_class_pairs": Counter(),
    }

    records = []
    for path in sorted(p for p in source_dir.rglob("*") if p.is_file()):
        stats["total_files_scanned"] += 1
        rel = path.relative_to(source_dir)
        if is_macos_junk(rel.parts, path.name):
            stats["skipped_junk"] += 1
            continue
        ext = path.suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            stats["skipped_non_image"] += 1
            stats["skipped_non_image_by_ext"][ext or "<no_ext>"] += 1
            continue
        if len(rel.parts) < 2 or rel.parts[0] not in CLASS_TO_ID:
            stats["skipped_outside_class"] += 1
            continue

        label_name = rel.parts[0]
        try:
            raw = path.read_bytes()
            file_hash = hashlib.sha256(raw).hexdigest()
            img = decode_to_rgb(io.BytesIO(raw))
            pix_hash = pixel_digest(img)
            phash = dhash64(img)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            stats["corrupted"] += 1
            if len(stats["corrupted_examples"]) < 20:
                stats["corrupted_examples"].append(f"{rel.as_posix()}: {type(exc).__name__}")
            continue

        stats["raw_valid_images"] += 1
        stats["raw_valid_by_class"][label_name] += 1
        records.append(
            ImageRecord(
                path=path,
                rel_src=rel.as_posix(),
                label_id=CLASS_TO_ID[label_name],
                label_name=label_name,
                sha256=file_hash,
                pixel_sha256=pix_hash,
                dhash=phash,
                width=img.width,
                height=img.height,
            )
        )

    # Phase 1: exact deduplication by file sha256 and normalized RGB pixel_sha256.
    exact_uf = UnionFind(len(records))
    first_by_sha = {}
    first_by_pix = {}
    for idx, rec in enumerate(records):
        if rec.sha256 in first_by_sha:
            exact_uf.union(first_by_sha[rec.sha256], idx)
        else:
            first_by_sha[rec.sha256] = idx
        if rec.pixel_sha256 in first_by_pix:
            exact_uf.union(first_by_pix[rec.pixel_sha256], idx)
        else:
            first_by_pix[rec.pixel_sha256] = idx

    exact_comps = defaultdict(list)
    for idx, rec in enumerate(records):
        exact_comps[exact_uf.find(idx)].append(rec)

    deduped = []
    for comp in exact_comps.values():
        comp.sort(key=lambda r: r.rel_src)
        labels = sorted({r.label_name for r in comp})
        if len(labels) > 1:
            stats["exact_conflict_groups"] += 1
            stats["exact_conflict_images"] += len(comp)
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    stats["exact_conflict_class_pairs"][f"{labels[i]}|{labels[j]}"] += 1
            continue
        seen_sha = set()
        for r in comp:
            if r.sha256 in seen_sha:
                stats["exact_file_duplicates_removed"] += 1
            else:
                seen_sha.add(r.sha256)
        deduped.append(comp[0])
        removed = len(comp) - 1
        stats["exact_duplicates_removed"] += removed
        stats["exact_pixel_duplicates_removed"] += max(0, removed - (len(comp) - len(seen_sha)))

    deduped.sort(key=lambda r: r.rel_src)
    stats["after_exact_dedup"] = len(deduped)

    # Phase 2: near-duplicate grouping by 64-bit dHash (Hamming distance <= max_hamming).
    near_uf = group_near_duplicates(deduped, max_hamming)
    near_comps = defaultdict(list)
    for idx, rec in enumerate(deduped):
        near_comps[near_uf.find(idx)].append(rec)

    records_by_group = {}
    max_group_size = 0
    gid_counter = 0
    for comp in sorted(near_comps.values(), key=lambda c: c[0].rel_src):
        labels = sorted({r.label_name for r in comp})
        if len(labels) > 1:
            stats["near_conflict_groups"] += 1
            stats["near_conflict_images"] += len(comp)
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    stats["near_conflict_class_pairs"][f"{labels[i]}|{labels[j]}"] += 1
            continue
        gid = f"g{gid_counter:06d}"
        gid_counter += 1
        records_by_group[gid] = comp
        if len(comp) > 1:
            stats["near_dup_groups"] += 1
            stats["near_dup_images_in_groups"] += len(comp)
        max_group_size = max(max_group_size, len(comp))

    group_to_split = split_groups_stratified(records_by_group, seed)
    assigned = []
    for gid, recs in sorted(records_by_group.items()):
        split = group_to_split[gid]
        for rec in recs:
            assigned.append((split, gid, rec))

    # Build final summary metadata (convert Counters to plain sorted dicts).
    final_by_split = {s: 0 for s in SPLITS}
    final_by_split_class = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    groups_by_split = {s: set() for s in SPLITS}
    for split, gid, rec in assigned:
        final_by_split[split] += 1
        final_by_split_class[split][rec.label_name] += 1
        groups_by_split[split].add(gid)

    for split in SPLITS:
        for cls in CLASSES:
            if final_by_split_class[split][cls] < 1:
                raise ValueError(f"Class {cls!r} missing from split {split!r}")

    summary = {
        "classes": list(CLASSES),
        "seed": seed,
        "max_hamming": max_hamming,
        "split_ratios": SPLIT_RATIOS,
        "total_files_scanned": stats["total_files_scanned"],
        "skipped_junk": stats["skipped_junk"],
        "skipped_non_image": stats["skipped_non_image"],
        "skipped_non_image_by_ext": dict(sorted(stats["skipped_non_image_by_ext"].items())),
        "skipped_outside_class": stats["skipped_outside_class"],
        "corrupted": stats["corrupted"],
        "corrupted_examples": stats["corrupted_examples"],
        "raw_valid_images": stats["raw_valid_images"],
        "raw_valid_by_class": {c: stats["raw_valid_by_class"][c] for c in CLASSES},
        "exact_file_duplicates_removed": stats["exact_file_duplicates_removed"],
        "exact_pixel_duplicates_removed": stats["exact_pixel_duplicates_removed"],
        "exact_duplicates_removed": stats["exact_duplicates_removed"],
        "exact_conflict_groups": stats["exact_conflict_groups"],
        "exact_conflict_images": stats["exact_conflict_images"],
        "exact_conflict_class_pairs": dict(stats["exact_conflict_class_pairs"].most_common(20)),
        "after_exact_dedup": stats["after_exact_dedup"],
        "near_dup_groups": stats["near_dup_groups"],
        "near_dup_images_in_groups": stats["near_dup_images_in_groups"],
        "near_conflict_groups": stats["near_conflict_groups"],
        "near_conflict_images": stats["near_conflict_images"],
        "near_conflict_class_pairs": dict(stats["near_conflict_class_pairs"].most_common(20)),
        "final_images": len(assigned),
        "final_groups": len(records_by_group),
        "max_group_size": max_group_size,
        "split_counts": final_by_split,
        "split_group_counts": {s: len(groups_by_split[s]) for s in SPLITS},
        "split_class_counts": final_by_split_class,
        "final_by_class": {
            c: sum(final_by_split_class[s][c] for s in SPLITS) for c in CLASSES
        },
    }
    return assigned, summary


def resize_and_encode(path, max_size, jpeg_quality):
    img = decode_to_rgb(path)
    long_edge = max(img.size)
    size = tuple(max(1, round(n * max_size / long_edge)) for n in img.size)
    resized = img.resize(size, Image.Resampling.LANCZOS) if size != img.size else img
    buf = io.BytesIO()
    resized.save(buf, "JPEG", quality=jpeg_quality)
    return buf.getvalue(), resized.width, resized.height


def prepare(
    source_dir,
    out_dir=None,
    output_tar=None,
    max_hamming=4,
    max_size=320,
    jpeg_quality=90,
    seed=42,
):
    if output_tar is None and out_dir is None:
        raise ValueError("Provide either out_dir or output_tar")
    if max_size < 1 or not 1 <= jpeg_quality <= 100:
        raise ValueError("Invalid resize or JPEG quality parameters")

    assigned, summary = scan_and_deduplicate(source_dir, max_hamming=max_hamming, seed=seed)
    summary["max_size"] = max_size
    summary["jpeg_quality"] = jpeg_quality

    if output_tar:
        output_tar = Path(output_tar)
        output_tar.parent.mkdir(parents=True, exist_ok=True)
        partial = output_tar.with_suffix(".tar.part")
        destination = tarfile.open(partial, "w")
    else:
        out_dir = Path(out_dir)
        for split in SPLITS:
            (out_dir / split).mkdir(parents=True, exist_ok=True)
        destination = nullcontext()

    manifest_rows = []
    manifest_buf = io.StringIO(newline="")
    writer = csv.writer(manifest_buf)
    writer.writerow(FIELDS)

    with destination as archive:
        def save(name, data):
            if archive is None:
                (out_dir / name).write_bytes(data)
            else:
                member = tarfile.TarInfo("oral_cls/" + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

        for idx, (split, gid, rec) in enumerate(assigned):
            rel_path = f"{split}/{idx:06d}.jpg"
            jpeg_bytes, width, height = resize_and_encode(rec.path, max_size, jpeg_quality)
            save(rel_path, jpeg_bytes)
            row = {
                "rel_path": rel_path,
                "split": split,
                "group_id": gid,
                "label_id": rec.label_id,
                "label_name": rec.label_name,
                "sha256": rec.sha256,
                "pixel_sha256": rec.pixel_sha256,
                "dhash64": f"{rec.dhash:016x}",
                "width": width,
                "height": height,
            }
            manifest_rows.append(row)
            writer.writerow([row[k] for k in FIELDS])

        check_no_leakage(manifest_rows)
        summary_bytes = (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        save("manifest.csv", manifest_buf.getvalue().encode("utf-8"))
        save("prep_summary.json", summary_bytes)

    if output_tar:
        digest = sha256(partial)
        partial.replace(output_tar)
        sums_path = output_tar.with_name("SHA256SUMS_oral_cls.txt")
        sums_path.write_text(f"{digest}  {output_tar.name}\n", encoding="utf-8")
        output_tar.with_name("prep_summary.json").write_bytes(summary_bytes)
        print(f"{output_tar} ({output_tar.stat().st_size} bytes) SHA256 {digest}")
    else:
        print(f"Prepared {len(manifest_rows)} images in {out_dir}")

    print(
        f"scanned={summary['total_files_scanned']} junk={summary['skipped_junk']} "
        f"non_image={summary['skipped_non_image']} corrupt={summary['corrupted']} "
        f"exact_dup={summary['exact_duplicates_removed']} exact_conflict={summary['exact_conflict_images']} "
        f"near_conflict={summary['near_conflict_images']} final={summary['final_images']} "
        f"splits={summary['split_counts']}"
    )
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--out-dir", type=Path, default=Path("data/processed/oral_cls"))
    p.add_argument("--output-tar", type=Path, help="Stream archive to tar instead of writing loose files")
    p.add_argument("--max-hamming", type=int, default=4)
    p.add_argument("--max-size", type=int, default=320)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    prepare(**vars(parser().parse_args()))
