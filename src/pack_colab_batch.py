"""Prepare a video-only Colab batch. Review visible identifiers separately."""
import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

if __package__:
    from .inventory_videos import VIDEO_EXTENSIONS, probe, sha256, write_csv
else:
    from inventory_videos import VIDEO_EXTENSIONS, probe, sha256, write_csv

FIELDS = "video_id sha256 width height fps duration_s frame_count has_audio".split()
WEIGHTS = "lesion_seg_stageA_s1280.pt"


def sanitize(source, dest):
    base = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-hwaccel", "none", "-i", source,
            "-map", "0:V:0", "-an", "-map_metadata", "-1", "-map_metadata:s", "-1",
            "-map_chapters", "-1", "-fflags", "+bitexact", "-movflags", "+faststart"]
    if subprocess.run(base + ["-c:v", "copy", dest]).returncode:
        subprocess.run(base + ["-c:v", "libx264", "-flags:v", "+bitexact", "-crf", "18", dest],
                       check=True)


def verify(archive, names, tmp):
    with tarfile.open(archive, "r:") as tar:
        if tar.getnames() != ["batch_manifest.csv", *names] or not all(m.isfile() for m in tar):
            raise ValueError("Unexpected archive member")
        for name in names:
            with tar.extractfile(name) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            info = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-show_format",
                "-of", "json", tmp]))
            stream, = info["streams"]
            tags = info["format"].get("tags", {})
            if (stream["codec_type"] != "video" or info["chapters"]
                    or tags.keys() - {"major_brand", "minor_version", "compatible_brands"}
                    or stream.get("tags", {}).items() - {
                        ("language", "und"), ("handler_name", "VideoHandler"), ("vendor_id", "[0][0][0][0]")}):
                raise ValueError(f"Unexpected stream or metadata in {name}")


def pack(inputs, output_tar, private_map, lesion_weights=None):
    roots = [p.resolve(strict=True) for p in inputs]
    files = sorted({p.resolve() for root in roots
                    for p in (root.rglob("*") if root.is_dir() else [root])
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS})
    if not files or any(p.is_file() and p not in files for p in roots):
        raise ValueError("Expected video files or directories containing videos")
    out = output_tar.parent
    targets = [output_tar, private_map, out / "SHA256SUMS.txt"]
    if lesion_weights:
        targets.append(out / WEIGHTS)
        roots.append(lesion_weights.resolve(strict=True))
    if (output_tar.suffix != ".tar" or private_map.suffix != ".csv"
            or private_map.resolve().is_relative_to(out.resolve())
            or any(t.is_symlink() or t.resolve() in files or t.resolve().is_relative_to(root)
                   for t in targets for root in roots)):
        raise ValueError("Keep outputs outside inputs and private CSV outside upload directory")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        work = Path(stage)
        (work / "videos").mkdir()
        rows, links, names = {}, [], []
        for source in files:
            digest = sha256(source)
            vid = "V_" + digest[:20]
            links.append(dict(video_id=vid, sha256=digest, source_name=source.name))
            if digest in rows:
                continue
            name = f"videos/{vid}.mp4"
            if name in names:
                raise ValueError("Video ID collision")
            names.append(name)
            sanitize(source, work / name)
            rows[digest] = dict(video_id=vid, sha256=digest, **probe(work / name))
        write_csv(work / "batch_manifest.csv", FIELDS, rows.values())
        archive = work / output_tar.name
        with tarfile.open(archive, "w", format=tarfile.USTAR_FORMAT) as tar:
            for name in ["batch_manifest.csv", *names]:
                with (work / name).open("rb") as f:
                    member = tarfile.TarInfo(name)
                    member.size = (work / name).stat().st_size
                    tar.addfile(member, f)
        verify(archive, names, work / "check.mp4")
        artifacts = [archive]
        if lesion_weights:
            shutil.copyfile(lesion_weights, work / WEIGHTS)
            artifacts.append(work / WEIGHTS)
        sums = work / "SHA256SUMS.txt"
        sums.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in artifacts), encoding="utf-8")
        private_map.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=private_map.parent) as folder:
            mapping = Path(folder) / "map.csv"
            write_csv(mapping, ["video_id", "sha256", "source_name"], links)
            mapping.replace(private_map)
        for path in [*artifacts, sums]:
            path.replace(out / path.name)
    return list(rows.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-tar", type=Path, required=True)
    parser.add_argument("--private-map", type=Path, required=True)
    parser.add_argument("--lesion-weights", type=Path)
    for row in pack(**vars(parser.parse_args())):
        print(row["video_id"], row["frame_count"], "frames, audio:", row["has_audio"])
