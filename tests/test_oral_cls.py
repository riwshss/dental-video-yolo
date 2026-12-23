"""Pure CPU unit tests for the optional 9-class OralGPT whole-image classifier pipeline."""
import csv
import hashlib
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src import oral_cls
from src import prepare_oral_cls as prepare
from src import train_oral_cls as train

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/colab_train_oral_cls.ipynb"


def make_pattern_image(seed, size=(120, 90)):
    """Create a distinct deterministic RGB image with strong gradients for unique dHashes."""
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 256, size=(8, 9, 3), dtype=np.uint8)
    img = Image.fromarray(grid, mode="RGB").resize(size, Image.Resampling.NEAREST)
    return img


class OralClsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "OralGPT"
        self.out_data = self.root / "oral_cls"
        self.out_run = self.root / "run"
        for cls in oral_cls.CLASSES:
            (self.source / cls).mkdir(parents=True)

    def _populate_valid_classes(self, per_class=4, seed_base=100):
        """Populate every class with distinct images using varied formats including nested dirs."""
        formats = [(".jpg", "JPEG"), (".png", "PNG"), (".webp", "WEBP"), (".gif", "GIF")]
        seed = seed_base
        created = {}
        for cls in oral_cls.CLASSES:
            created[cls] = []
            folder = self.source / cls / "nested" if cls in ("braces", "gingivitis") else self.source / cls
            folder.mkdir(parents=True, exist_ok=True)
            for idx in range(per_class):
                ext, fmt = formats[idx % len(formats)]
                img = make_pattern_image(seed)
                seed += 1
                dest = folder / f"img_{idx:02d}{ext}"
                if fmt == "GIF":
                    frame2 = make_pattern_image(seed + 10000)
                    img.save(dest, format="GIF", save_all=True, append_images=[frame2])
                elif fmt == "JPEG":
                    img.save(dest, format="JPEG", quality=95)
                else:
                    img.save(dest, format=fmt)
                created[cls].append(dest)
        return created

    def test_filtering_and_corrupted_images(self):
        self._populate_valid_classes(per_class=4)
        # macOS junk, docx, and non-image files
        (self.source / ".DS_Store").write_bytes(b"junk")
        (self.source / "caries" / "._hidden.jpg").write_bytes(b"\x00\x05\x16\x07junk")
        (self.source / "ulcer" / "notes.docx").write_bytes(b"PK\x03\x04fake")
        (self.source / "healthy" / "readme.txt").write_text("not an image", encoding="utf-8")
        # Corrupted / undecodable image files
        (self.source / "cancer" / "broken.jpg").write_bytes(b"not a real jpeg")
        valid_buf = self.source / "braces" / "nested" / "img_00.jpg"
        (self.source / "cancer" / "truncated.jpg").write_bytes(valid_buf.read_bytes()[:40])

        summary = prepare.prepare(self.source, out_dir=self.out_data, seed=42)
        self.assertEqual(summary["skipped_junk"], 2)
        self.assertEqual(summary["skipped_non_image"], 2)
        self.assertEqual(summary["corrupted"], 2)
        self.assertEqual(summary["raw_valid_images"], 9 * 4)
        self.assertEqual(summary["final_images"], 9 * 4)
        for split in oral_cls.SPLITS:
            for cls in oral_cls.CLASSES:
                self.assertGreaterEqual(summary["split_class_counts"][split][cls], 1)

        with (self.out_data / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 36)
        oral_cls.check_no_leakage(rows)
        for row in rows:
            with Image.open(self.out_data / row["rel_path"]) as img:
                self.assertEqual(img.format, "JPEG")
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(max(img.size), 320)

    def test_exact_dedup_and_cross_class_conflicts(self):
        self._populate_valid_classes(per_class=4, seed_base=200)
        # Same-class exact file duplicate -> deduplicated to 1 copy
        src_a = self.source / "caries" / "img_01.png"
        shutil.copyfile(src_a, self.source / "caries" / "img_01_dup.png")

        # Cross-class exact file duplicate -> both dropped
        conflict_file = make_pattern_image(9001)
        p1 = self.source / "caries" / "conflict_file.png"
        p2 = self.source / "healthy" / "conflict_file.png"
        conflict_file.save(p1, format="PNG")
        shutil.copyfile(p1, p2)

        # Cross-class identical pixel_sha256 saved in different containers (PNG vs BMP/WEBP lossless)
        conflict_pix = make_pattern_image(9002)
        conflict_pix.save(self.source / "calculus" / "conflict_pix.png", format="PNG")
        conflict_pix.save(self.source / "ulcer" / "conflict_pix.webp", format="WEBP", lossless=True)

        summary = prepare.prepare(self.source, out_dir=self.out_data, seed=42)
        self.assertEqual(summary["exact_duplicates_removed"], 1)
        self.assertEqual(summary["exact_conflict_groups"], 2)
        self.assertEqual(summary["exact_conflict_images"], 4)
        self.assertEqual(summary["final_images"], 9 * 4)

    def test_near_duplicate_grouping_and_leakage_checks(self):
        self._populate_valid_classes(per_class=4, seed_base=300)
        # Same-class near-duplicate pair (tiny brightness change -> identical/close dHash <= 4)
        base_img = make_pattern_image(7001, size=(160, 120))
        arr = np.array(base_img, dtype=np.int16)
        near_img = Image.fromarray(np.clip(arr + 3, 0, 255).astype(np.uint8), mode="RGB")
        # Save as different JPEG qualities so file sha256 and pixel_sha256 differ
        base_img.save(self.source / "braces" / "pair_a.jpg", format="JPEG", quality=92)
        near_img.save(self.source / "braces" / "pair_b.jpg", format="JPEG", quality=75)
        dist = (oral_cls.dhash64(base_img) ^ oral_cls.dhash64(near_img)).bit_count()
        self.assertLessEqual(dist, 4)

        # Cross-class near-duplicate pair -> entire conflict group dropped
        cross_base = make_pattern_image(7002, size=(160, 120))
        cross_arr = np.array(cross_base, dtype=np.int16)
        cross_near = Image.fromarray(np.clip(cross_arr + 2, 0, 255).astype(np.uint8), mode="RGB")
        cross_base.save(self.source / "caries" / "cross_a.png", format="PNG")
        cross_near.save(self.source / "gingivitis" / "cross_b.jpg", format="JPEG", quality=85)
        self.assertLessEqual((oral_cls.dhash64(cross_base) ^ oral_cls.dhash64(cross_near)).bit_count(), 4)

        summary = prepare.prepare(self.source, out_dir=self.out_data, seed=42)
        self.assertEqual(summary["near_conflict_groups"], 1)
        self.assertEqual(summary["near_conflict_images"], 2)
        self.assertGreaterEqual(summary["near_dup_groups"], 1)
        self.assertEqual(summary["final_images"], 9 * 4 + 2)

        with (self.out_data / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        oral_cls.check_no_leakage(rows)
        # Verify the near-dup pair stayed in the same group and same split
        by_group = {}
        for r in rows:
            by_group.setdefault(r["group_id"], []).append(r)
        pair_groups = [g for g in by_group.values() if len(g) >= 2]
        self.assertTrue(pair_groups)
        for group in pair_groups:
            self.assertEqual(len({r["split"] for r in group}), 1)
            self.assertEqual(len({r["label_name"] for r in group}), 1)

        # check_no_leakage catches overlap on each of the three keys independently
        for key in ("sha256", "pixel_sha256", "group_id"):
            bad = [
                {"split": "train", "sha256": "a", "pixel_sha256": "pa", "group_id": "g1"},
                {"split": "val", "sha256": "b", "pixel_sha256": "pb", "group_id": "g2"},
            ]
            bad[1][key] = bad[0][key]
            with self.assertRaisesRegex(ValueError, key):
                oral_cls.check_no_leakage(bad)

    def test_tar_packing_and_notebook_contract(self):
        self._populate_valid_classes(per_class=3, seed_base=400)
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 7)
        self.assertEqual(len({c["id"] for c in nb["cells"]}), 7)
        cells = ["".join(c["source"]) for c in nb["cells"]]
        for cell, text in zip(nb["cells"], cells):
            self.assertEqual(cell["cell_type"], "code")
            self.assertEqual(cell["outputs"], [])
            compile(text, "cell", "exec")
        joined = "\n".join(cells)
        for token in (
            "authuser=2",
            "oral_cls_dataset.tar",
            "SHA256SUMS_oral_cls.txt",
            "src/train_oral_cls.py",
            "cuda:0",
            "drive.flush_and_unmount()",
            "runtime.unassign()",
        ):
            self.assertIn(token, joined)

        env = {"remote": self.root, "Path": Path}
        exec(cells[0], env)
        self.assertEqual(env["RUN_NAME"], "oral_cls_v1")
        self.assertEqual(env["EPOCHS"], 25)
        self.assertEqual(env["BATCH_SIZE"], 64)
        self.assertTrue(env["AUTO_DISCONNECT"])

        archive = self.root / "inputs" / env["DATA_TAR"]
        prepare.prepare(self.source, output_tar=archive, seed=42)
        self.assertTrue(archive.is_file())
        self.assertTrue(archive.with_name("SHA256SUMS_oral_cls.txt").is_file())
        self.assertTrue(archive.with_name("prep_summary.json").is_file())
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        sums_line = archive.with_name("SHA256SUMS_oral_cls.txt").read_text(encoding="utf-8").strip()
        self.assertEqual(sums_line, f"{digest}  {archive.name}")

        with tarfile.open(archive, "r:") as tar:
            names = tar.getnames()
            self.assertIn("oral_cls/manifest.csv", names)
            self.assertIn("oral_cls/prep_summary.json", names)
            self.assertTrue(all(n.startswith("oral_cls/") for n in names))

        work = self.root / "work"
        unpack = cells[3].replace("/content/work", work.as_posix())
        exec(unpack, env)
        splits = train.load_splits(env["data"], None, 42)
        self.assertEqual(sum(len(v) for v in splits.values()), 27)

        archive.write_bytes(b"corrupted-tar")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            exec(unpack, env)

        env["out"] = self.out_run
        self.out_run.mkdir()
        (self.out_run / "best_oral_cls.pt").write_bytes(b"weights")
        (self.out_run / "metrics.json").write_text('{"test": {}, "best_epoch": 1, "weights_sha256": "mock"}')
        (self.out_run / "SHA256SUMS.txt").write_text("mock")
        exec(cells[5], env)
        self.assertEqual((self.root / "weights/oral_cls_v1.pt").read_bytes(), b"weights")
        self.assertEqual(len(list(env["results"].iterdir())), 3)
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_cpu_smoke_training_and_metrics(self):
        self._populate_valid_classes(per_class=6, seed_base=500)
        prepare.prepare(self.source, out_dir=self.out_data, seed=42)
        args = train.parser().parse_args([
            "--data-dir", str(self.out_data),
            "--out-dir", str(self.out_run),
            "--device", "cpu",
            "--no-pretrained",
            "--epochs", "1",
            "--max-per-split", "18",
            "--batch-size", "6",
            "--workers", "0",
        ])
        train.train(args)

        checkpoint = self.out_run / "best_oral_cls.pt"
        report = self.out_run / "metrics.json"
        sums = self.out_run / "SHA256SUMS.txt"
        self.assertTrue(checkpoint.is_file())
        self.assertTrue(report.is_file())
        self.assertTrue(sums.is_file())

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(state["classifier.1.weight"].shape[0], 9)

        metrics = json.loads(report.read_text(encoding="utf-8"))
        for key in (
            "classes",
            "best_epoch",
            "split_counts",
            "hyperparameters",
            "validation",
            "test",
            "weights_sha256",
        ):
            self.assertIn(key, metrics)
        self.assertEqual(metrics["classes"], oral_cls.CLASSES)
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertEqual(metrics["weights_sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        self.assertEqual(len(metrics["validation"]), 1)
        test_res = metrics["test"]
        for key in ("accuracy", "top3_accuracy", "macro_f1", "per_class", "confusion_matrix"):
            self.assertIn(key, test_res)
        self.assertEqual(set(test_res["per_class"].keys()), set(oral_cls.CLASSES))
        for cls_metrics in test_res["per_class"].values():
            self.assertEqual(set(cls_metrics.keys()), {"precision", "recall", "f1", "support"})
        self.assertEqual(len(test_res["confusion_matrix"]), 9)
        self.assertTrue(all(len(row) == 9 for row in test_res["confusion_matrix"]))
        self.assertEqual(sum(map(sum, test_res["confusion_matrix"])), metrics["split_counts"]["test"])


if __name__ == "__main__":
    unittest.main()
