"""Read-only video inventory. Only the optional private mapping contains paths."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".m4v", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv",
                    ".webm", ".mts", ".m2ts", ".3gp", ".flv", ".ts"}


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, check=True)
    info = json.loads(result.stdout)
    streams = info["streams"]
    video = next(s for s in streams if s["codec_type"] == "video" and not s["disposition"]["attached_pic"])
    rate = video["avg_frame_rate"]
    if rate == "0/0":
        rate = video["r_frame_rate"]
    count = video.get("nb_frames")
    if not count:
        count = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", str(video["index"]), "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)]).strip()
    return dict(width=video["width"], height=video["height"], fps=float(Fraction(rate)),
                duration_s=float(video.get("duration") or info["format"]["duration"]),
                frame_count=int(count), has_audio=any(s["codec_type"] == "audio" for s in streams))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory(roots, output, mapping=None):
    roots = [Path(p).resolve(strict=True) for p in roots]
    if not all(p.is_dir() for p in roots):
        raise NotADirectoryError("Each source must be a directory")
    destinations = [p.resolve() for p in (output, mapping) if p]
    if len(set(destinations)) != len(destinations) or any(
            p.is_relative_to(root) or p.suffix.lower() != ".csv" for root in roots for p in destinations):
        raise ValueError("Use separate CSV files outside the source directories")
    paths = {p.resolve() for root in roots for p in root.rglob("*")
             if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS}
    groups = defaultdict(list)
    for path in sorted(paths):
        groups[sha256(path)].append(path)
    rows, links = [], []
    for digest, copies in sorted(groups.items()):
        video_id = "V_" + digest[:20]
        rows.append(dict(video_id=video_id, sha256=digest, copies=len(copies), **probe(copies[0])))
        links.extend(dict(video_id=video_id, source_path=p) for p in copies)
    write_csv(output, ["video_id", "sha256", "copies", "width", "height", "fps", "duration_s",
                       "frame_count", "has_audio"], rows)
    if mapping:
        write_csv(mapping, ["video_id", "source_path"], links)
    return dict(files=len(paths), unique=len(rows), duplicate_groups=sum(r["copies"] > 1 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--private-mapping", type=Path)
    args = parser.parse_args()
    print(inventory(args.roots, args.output, args.private_mapping))
