import csv
import json
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.pack_colab_batch import FIELDS, WEIGHTS, pack, sha256

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/colab_video_pipeline.ipynb"


def cells():
    return ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text("utf-8"))["cells"]]


class ColabTests(unittest.TestCase):
    def test_pack(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "raw"
            source.mkdir()
            video = source / "private_name.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64",
                            "-f", "lavfi", "-i", "sine", "-t", "1", "-c:v", "libx264",
                            "-c:a", "aac", "-metadata", "title=private_title",
                            "-metadata:s:v", "handler_name=private_handler", video], check=True)
            shutil.copyfile(video, source / "copy.mp4")
            digest = sha256(video)
            vid = "V_" + digest[:20]
            archive = root / "upload/batch.tar"
            mapping = root / "private/private_id_map.csv"
            weights = root / "model.pt"
            weights.write_bytes(b"weights")
            pack([source, video], archive, mapping, weights)
            self.assertEqual(sha256(video), digest)
            self.assertEqual(sha256(weights), sha256(archive.parent / WEIGHTS))
            with mapping.open(encoding="utf-8-sig") as f:
                self.assertEqual({r["source_name"] for r in csv.DictReader(f)}, {video.name, "copy.mp4"})
            self.assertNotIn(b"private", archive.read_bytes())
            with tarfile.open(archive) as tar:
                name = f"videos/{vid}.mp4"
                self.assertEqual(tar.getnames(), ["batch_manifest.csv", name])
                manifest = tar.extractfile("batch_manifest.csv").read().decode("utf-8-sig")
                row, = csv.DictReader(manifest.splitlines())
                self.assertEqual(list(row), FIELDS)
                self.assertEqual((row["video_id"], row["sha256"], row["has_audio"]), (vid, digest, "False"))
                clean = root / "clean.mp4"
                clean.write_bytes(tar.extractfile(name).read())
            info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_format",
                                                       "-show_streams", "-of", "json", clean]))
            self.assertEqual([s["codec_type"] for s in info["streams"]], ["video"])
            self.assertNotIn("title", info["format"]["tags"])
            with self.assertRaises(ValueError):
                pack([source], archive, archive.parent / "private.csv")

    def test_notebook(self):
        nb = json.loads(NOTEBOOK.read_text("utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 7)
        self.assertEqual(len({c["id"] for c in nb["cells"]}), 7)
        for cell in nb["cells"]:
            self.assertEqual(cell["cell_type"], "code")
            self.assertEqual(cell["outputs"], [])
            compile("".join(cell["source"]), str(NOTEBOOK), "exec")
        for token in ("src/video_infer.py", "src/export_prelabel.py", "cuda:0",
                      "batch_summary.csv", "runtime.unassign()"):
            self.assertIn(token, "\n".join(cells()))

    def test_resume_with_mock_inference(self):
        def simulate(cmd, **kwargs):
            out = Path(cmd[cmd.index("--out-dir") + 1])
            out.mkdir()
            if cmd[1] == "src/video_infer.py":
                (out / "report.json").write_text('{"video":{"frame_count":9},"shots":[],"stats":{}}')
            else:
                (out / "export_report.json").write_text('{"exported_frames":3}')

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runner = Mock()
            runner.run.side_effect = simulate
            env = dict(work=root, inputs=root, results=root, repo=root, ids=["V_test"],
                       sys=Mock(), teeth="t", lesion="l", subprocess=runner,
                       tempfile=tempfile, tarfile=tarfile, shutil=shutil, Path=Path)
            exec(cells()[0], env)
            exec(cells()[4], env)
            exec(cells()[4], env)
            self.assertEqual(runner.run.call_count, 2)
            row = json.loads((root / "V_test.done").read_text())
            self.assertEqual((row["frames"], row["exported_frames"]), (9, 3))
            with tarfile.open(root / "V_test.tar.gz") as tar:
                self.assertIn("V_test/prelabel/export_report.json", tar.getnames())
