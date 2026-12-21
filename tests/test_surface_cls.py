"""CPU integration tests with synthetic IOP data, without downloads."""
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from src import prepare_surface_iop as prepare
from src import train_surface_cls as train
from src import video_infer as pipeline

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/colab_train_surface_cls.ipynb"


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "surface_iop"
        self.out = self.root / "run"
        with (self.root / "manifest.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "patient", "view", "split", "status"])
            writer.writerow(["missing", 1, "unknown", "test", "excluded"])
            for patient, split in enumerate(("train", "val", "test"), 1):
                for sub in ("images", "labels"):
                    (self.root / sub / split).mkdir(parents=True)
                for view in ("Center", "Upper", "Right", "Down", "Left"):
                    stem = f"{split}/{view}"
                    writer.writerow([stem + ".jpg", patient, view, split, "ok"])
                    Image.new("RGB", (128, 80), (170, 90, 80)).save(self.root / "images" / (stem + ".jpg"))
                    (self.root / "labels" / (stem + ".txt")).write_text("0 0.5 0.5 0.5 0.5\n" * 4)

    def test_mapping_and_patient_isolation(self):
        prepare.prepare(self.root, self.data)
        groups = train.load_splits(self.data, None, 42)
        self.assertEqual(pipeline.SURFACES, ["occlusal", "buccal", "lingual"])
        for split, rows in groups.items():
            self.assertEqual(len(rows), 20)
            for row in rows:
                self.assertEqual(row["split"], split)
                self.assertEqual(row["label_id"], "0" if row["view"] in ("Upper", "Down") else "1")
                self.assertEqual(row["fdi"], pipeline.names("teeth")[0])
                with Image.open(self.data / row["rel_path"]) as image:
                    self.assertEqual(max(image.size), 256)
                    self.assertEqual(image.format, "JPEG")
            np.testing.assert_allclose(train.class_weights(rows), [20 / 16, 20 / 24, 0])
        with (self.root / "manifest.csv").open("a") as f:
            f.write("test/Upper.jpg,1,Upper,test,ok\n")
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare.prepare(self.root, self.data)

    def test_cpu_train_and_inference(self):
        prepare.prepare(self.root, self.data)
        args = train.parser().parse_args(["--data-dir", str(self.data), "--out-dir", str(self.out),
                                          "--no-pretrained", "--device", "cpu", "--epochs", "1",
                                          "--workers", "0", "--max-per-split", "16"])
        train.train(args)
        checkpoint = self.out / "best_surface_cls.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(state["classifier.1.weight"].shape[0], 3)
        metrics = json.loads((self.out / "metrics.json").read_text())
        self.assertEqual(metrics["weights_sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertEqual(metrics["hyperparameters"]["class_weights"][2], 0)
        self.assertEqual(sum(map(sum, metrics["test"]["confusion_matrix"])), 16)
        self.assertEqual(metrics["test"]["patients"], 1)
        self.assertEqual(metrics["test"]["accuracy"], metrics["test"]["patient_mean_accuracy"])
        # Only detector/tracker dependencies are stubs. Use the real classifier constructor and transform.
        args.teeth_weights, args.lesion_weights, args.surface_weights = None, None, checkpoint
        modules = {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=SimpleNamespace(names={}))),
                   "ultralytics.trackers.bot_sort": SimpleNamespace(BOTSORT=Mock())}
        with patch.dict(sys.modules, modules):
            models = pipeline.Models(args, {"track_low_thresh": 0.1})
        teeth = [dict(bbox=[2, 1, 61, 57])]
        models.classify(np.full((64, 64, 3), (80, 90, 170), np.uint8), teeth)
        self.assertIn(teeth[0]["surface"], pipeline.SURFACES)
        self.assertTrue(0 < teeth[0]["surface_conf"] <= 1)

    def test_notebook_and_verified_transfer(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 7)
        self.assertEqual(len({c["id"] for c in nb["cells"]}), 7)
        cells = ["".join(c["source"]) for c in nb["cells"]]
        for cell, text in zip(nb["cells"], cells):
            self.assertEqual(cell["cell_type"], "code")
            self.assertEqual(cell["outputs"], [])
            compile(text, "cell", "exec")
        for token in ("nvidia-smi", "git", "src/train_surface_cls.py", "cuda:0", "drive.flush_and_unmount()",
                      "runtime.unassign()", "SHA256SUMS_surface.txt"):
            self.assertIn(token, "\n".join(cells))
        env = dict(remote=self.root, Path=Path)
        exec(cells[0], env)
        archive = self.root / "inputs" / env["DATA_TAR"]
        prepare.prepare(self.root, None, archive)
        work = self.root / "work"
        unpack = cells[3].replace("/content/work", work.as_posix())
        exec(unpack, env)
        self.assertEqual(len(train.load_splits(env["data"], None, 42)["train"]), 20)
        shutil.copyfile(archive.with_name("SHA256SUMS.txt"), archive.with_name("SHA256SUMS_surface.txt"))
        archive.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            exec(unpack, env)
        env["out"] = self.out
        self.out.mkdir()
        (self.out / "best_surface_cls.pt").write_bytes(b"model")
        (self.out / "metrics.json").write_text('{"test": {}, "best_epoch": 1, "weights_sha256": "mock"}')
        (self.out / "SHA256SUMS.txt").write_text("mock")
        exec(cells[5], env)
        self.assertEqual((self.root / "weights/surface_cls_v1.pt").read_bytes(), b"model")
        self.assertEqual(len(list(env["results"].iterdir())), 3)
        self.assertFalse(list(self.root.rglob("*.part")))
