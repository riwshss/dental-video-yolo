"""CPU-only contract checks. No weights, CUDA, ffprobe or patient data required."""
import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from src import export_prelabel as prelabel
from src import inventory_videos as inventory
from src import video_infer as pipeline
from src import video_preprocess as prep

WARM = (60, 90, 180)
OTHER = (100, 180, 235)
BLUE = (200, 50, 10)
BLACK = (0, 0, 0)


def solid(color):
    return np.full((64, 96, 3), color, dtype=np.uint8)


def write_video(path, colors):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    if not writer.isOpened():
        raise RuntimeError("Missing MJPG encoder")
    try:
        for color in colors:
            frame = solid(color)
            if color == WARM:
                frame[5:20, 72:86] = (80, 120, 250)
            writer.write(frame)
    finally:
        writer.release()


def tooth(fdi, x, y=5):
    return dict(fdi=fdi, bbox=[x, y, x + 14, y + 15], track_id=1, conf=0.9, surface="unknown")


class SyntheticModels:
    def __init__(self):
        self.teeth = SimpleNamespace(names=pipeline.names("teeth"))
        self.lesions = SimpleNamespace(names=pipeline.names("lesions"))
        self.tracker = Mock()

    def detect(self, frame, initial=False):
        if initial:
            if frame[30, 30, 1] < 130 and frame[10, 15, 2] < 210:
                return [tooth("21", 50), tooth("26", 10)]
            return [tooth("21", 10), tooth("26", 50)]
        return [tooth("21" if frame[30, 30, 1] < 130 else "26", 10)]

    def segment(self, frame):
        if frame[30, 30, 1] > 130:
            return []
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[5:20, 10:24] = 1
        return [(dict(class_id=0, class_name="caries", conf=0.75), mask)]


class TestGeometry(unittest.TestCase):
    def test_quality_components_and_range(self):
        warm = solid(WARM)
        glare = warm.copy()
        glare[:, :48] = 255
        scores = [prep.analyze(frame)[0] for frame in (warm, glare, solid(BLACK), solid(BLUE), solid((2, 3, 25)))]
        self.assertGreater(scores[0]["quality_score"], scores[1]["quality_score"])
        self.assertAlmostEqual(scores[1]["glare_ratio"], 0.5)
        self.assertTrue(scores[0]["valid"])  # Constant image with zero Laplacian variance.
        self.assertFalse(any(row["valid"] for row in scores[2:]))
        self.assertTrue(all(0 <= row["quality_score"] <= 1 for row in scores))

    def test_view_votes(self):
        self.assertIsNone(pipeline.frame_vote([]))
        self.assertIsNone(pipeline.frame_vote([tooth("21", 5)]))
        self.assertIsNone(pipeline.frame_vote([tooth("11", 5), tooth("21", 50)]))
        self.assertTrue(pipeline.frame_vote([tooth("21", 50), tooth("26", 10)]))
        self.assertFalse(pipeline.frame_vote([tooth("11", 50), tooth("16", 10)]))
        self.assertTrue(pipeline.frame_vote([tooth("41", 60), tooth("21", 10)]))
        self.assertFalse(pipeline.frame_vote([tooth("61", 10), tooth("65", 50)]))
        upper = [tooth("11", 30, 40), tooth("21", 40, 40), tooth("16", 10), tooth("26", 60)]
        self.assertTrue(pipeline.frame_vote(upper))
        lower = [tooth("41", 30, 40), tooth("31", 40, 40), tooth("46", 10), tooth("36", 60)]
        self.assertFalse(pipeline.frame_vote(lower))

    def test_abstain_tie_and_modes(self):
        def sample(**scores):
            candidates = {k: dict(mirrored=None, confidence=0) for k in pipeline.FLIP_CODES}
            for key, score in scores.items():
                candidates[key] = dict(mirrored=score < 0, confidence=abs(score))
            return dict(mirrored=candidates["none"]["mirrored"], candidates=candidates)

        for votes in [[], [sample(hflip=2)], [sample(none=2), sample(none=-3)],
                      [sample(hflip=3, vflip=3)] * 2, [sample(none=-2)] * 2]:
            result = pipeline.decision(votes, "auto")
            self.assertTrue(result["mirror_review_needed"])
            self.assertFalse(result["flipped"])
        close = [sample(none=2, hflip=2.04)] * 2
        self.assertEqual(pipeline.decision(close, "auto")["orientation"], "none")
        self.assertEqual(pipeline.decision([], "off")["orientation"], "none")
        self.assertEqual(pipeline.decision([], "force_flip")["orientation"], "hflip")

    def test_orientation_selection_and_inverse(self):
        image = np.zeros((47, 81, 3), np.uint8)
        image[0, 0, 0], image[0, -1, 0], image[-1, 0, 0], image[-1, -1, 0] = range(4)
        expected = np.zeros(image.shape[:2], np.uint8)
        expected[3:12, 9:25] = 1
        expected[3, 9] = 0
        for index, (name, box, axes) in enumerate([
                ("none", [9, 3, 25, 12], ()), ("hflip", [56, 3, 72, 12], (1,)),
                ("vflip", [9, 35, 25, 44], (0,)), ("rot180", [56, 35, 72, 44], (0, 1))]):
            with self.subTest(name=name):
                def detect(frame):
                    corner = frame[0, 0, 0]
                    if corner == (index + 1) % 4:
                        return [tooth("21", 50), tooth("26", 10)] * 3  # illegal despite high confidence
                    score = 0.9 if corner == index else 0.5
                    return [dict(t, conf=score) for t in (tooth("21", 10), tooth("26", 50))]

                rows = [dict(shot_id=0, frame_idx=i, valid=True) for i in range(2)]
                with patch.object(prep, "frames", return_value=list(enumerate([image, image]))):
                    shot, = pipeline.plan_shots(None, rows, 20, None, "auto", detect)
                self.assertEqual(shot["orientation"], name)
                self.assertFalse(shot["mirror_review_needed"])
                row = rows[0]
                self.assertEqual(row["flipped"], name != "none")
                data = io.BytesIO()
                with zipfile.ZipFile(data, "w") as archive:
                    pipeline.store_frame(row, image.shape, [dict(tooth("21", 0), bbox=box)],
                                         [({"class_id": 0}, np.flip(expected, axes))], archive)
                self.assertEqual(row["teeth"][0]["bbox"], [9, 3, 25, 12])
                self.assertEqual(row["lesions"][0]["tooth_track_id"], 1)
                data.seek(0)
                with np.load(data) as masks:
                    np.testing.assert_array_equal(masks[row["mask_keys"][0]], expected)
                    boxes, polygons = prelabel.labels(row, masks, 81, 47, {"21": 1})
                    self.assertAlmostEqual(float(boxes[0].split()[1]), 17 / 81)
                    self.assertAlmostEqual(min(map(float, polygons[0].split()[1::2])), 9 / 81)

    def test_blur_and_fluorescence(self):
        low = np.full((256, 256, 3), (110, 100, 135), np.uint8)
        low[:, ::2] += 20
        blurred = cv2.GaussianBlur(low, (15, 15), 4)
        self.assertTrue(prep.analyze(low)[0]["valid"])
        self.assertFalse(prep.analyze(blurred)[0]["valid"])
        self.assertFalse(prep.analyze(solid((5, 8, 14)))[0]["valid"])
        self.assertTrue(prep.analyze(solid((14, 37, 55)))[0]["valid"])
        self.assertTrue(prep.analyze(solid((18, 76, 72)))[0]["valid"])
        self.assertTrue(prep.analyze(solid(WARM))[0]["valid"])

    def test_mask_ownership_and_clipping(self):
        teeth = [tooth("11", 10), dict(tooth("21", 30), track_id=2)]
        mask = np.zeros((64, 96), np.uint8)
        self.assertIsNone(pipeline.associate(mask, teeth))
        mask[5:15, 22:42] = 1
        self.assertEqual(pipeline.associate(mask, teeth), 2)
        self.assertIsNone(pipeline.associate(mask, teeth, threshold=0.9))
        self.assertEqual(pipeline.original_box([-2, 3, 5, 80], 96, 64, True), [91, 3, 96, 64])

    def test_track_vote_and_weighted_evidence(self):
        rows = []
        for i, (fdi, score, quality) in enumerate([("11", 0.3, 1), ("11", 0.4, 1), ("12", 0.9, 0.4)]):
            rows.append(dict(shot_id=0, frame_idx=i, quality_score=quality,
                             teeth=[dict(tooth(fdi, 10), conf=score)],
                             lesions=[dict(tooth_track_id=1, class_name="caries", conf=score)]))
        report = pipeline.summarize(rows)
        self.assertEqual([r["teeth"][0]["fdi"] for r in rows], ["12"] * 3)
        surface = report["surfaces"][0]
        self.assertEqual(surface["surface"], "unknown")
        self.assertEqual(surface["assessment"], "unknown")
        self.assertIsNone(surface["findings"]["plaque"])
        self.assertAlmostEqual(surface["findings"]["caries"]["weighted_conf"], 1.06 / 2.4)
        self.assertEqual(surface["evidence"]["frame_idx"], 1)


class TestVideo(unittest.TestCase):
    def setUp(self):
        cache = Path(__file__).resolve().parents[1] / ".cache"
        cache.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "source.avi"
        self.out = self.root / "run"
        self.dest = self.root / "prelabel"

    def simulate(self, colors, *extra):
        write_video(self.video, colors)
        weights = self.root / "dummy"
        weights.write_bytes(b"placeholder")
        args = pipeline.parser().parse_args(["--video", str(self.video), "--teeth-weights", str(weights),
                                             "--lesion-weights", str(weights), "--out-dir", str(self.out), *extra])
        self.assertEqual(args.device, "cpu")
        torch = SimpleNamespace(device=lambda name: SimpleNamespace(type=name), __version__="mock")
        models = SyntheticModels()
        with patch.dict(sys.modules, torch=torch, ultralytics=SimpleNamespace(__version__="mock")), \
                patch.object(pipeline, "Models", return_value=models), redirect_stdout(io.StringIO()):
            pipeline.run(args)
        self.report = json.loads((self.out / "report.json").read_text())
        self.rows = [json.loads(line) for line in (self.out / "frames.jsonl").read_text().splitlines()]
        return models

    def test_shots_and_original_indices(self):
        write_video(self.video, [BLUE, BLACK, WARM, WARM, OTHER, OTHER, BLACK])
        meta, rows = prep.preprocess(self.video)
        self.assertEqual(meta["frame_count"], 7)
        self.assertEqual([(r["frame_idx"], r["shot_id"]) for r in rows if r["valid"]],
                         [(2, 0), (3, 0), (4, 1), (5, 1)])

    def test_reset_inverse_and_joint_keys(self):
        models = self.simulate([BLACK] + [WARM] * 4 + [OTHER] * 4)
        self.assertEqual(models.tracker.reset.call_count, 2)
        self.assertEqual([s["flipped"] for s in self.report["shots"]], [True, False])
        self.assertEqual([(t["shot_id"], t["track_id"], t["fdi"]) for t in self.report["tracks"]],
                         [(0, 1, "21"), (1, 1, "26")])
        self.assertEqual(self.rows[0]["mask_keys"], [])
        self.assertFalse(self.rows[0]["inferred"])
        self.assertEqual(self.rows[5]["teeth"][0]["bbox"], [10, 5, 24, 20])
        with np.load(self.out / "masks.npz") as masks:
            self.assertEqual(masks.files, [f"s0_f{i}_i0" for i in range(1, 5)])
            for r in self.rows:
                self.assertEqual(r["mask_keys"], [l["mask_key"] for l in r["lesions"]])
                for i, lesion in enumerate(r["lesions"]):
                    key = f"s{r['shot_id']}_f{r['frame_idx']}_i{i}"
                    self.assertEqual(lesion["mask_key"], key)
                    self.assertEqual(lesion["tooth_track_id"], 1)
                    self.assertEqual(r["teeth"][0]["bbox"], [72, 5, 86, 20])
                    expected = np.zeros((64, 96), np.uint8)
                    expected[5:20, 72:86] = 1
                    np.testing.assert_array_equal(masks[key], expected)
        for item in self.report["surfaces"]:
            ref = item["evidence"]
            self.assertEqual(self.rows[ref["frame_idx"]]["shot_id"], ref["shot_id"])

    def test_short_flash_does_not_create_shot(self):
        write_video(self.video, [BLACK, WARM, BLACK, OTHER, OTHER, BLACK, WARM])
        _, rows = prep.preprocess(self.video)
        self.assertEqual([r["frame_idx"] for r in rows if r["valid"]], [3, 4])
        self.assertEqual({r["shot_id"] for r in rows}, {0})

    def test_all_invalid(self):
        models = self.simulate([BLUE, BLACK])
        self.assertEqual(models.tracker.reset.call_count, 0)
        self.assertEqual(self.report["surfaces"], [])
        self.assertEqual(prelabel.export(self.video, self.out, self.dest)["shortfall"], 40)

    def test_overlay_and_config(self):
        self.simulate([BLUE, WARM, WARM, OTHER, BLACK], "--overlay", "--mirror-mode", "force_flip")
        self.assertEqual(len(list(prep.frames(self.out / "overlay.mp4"))), 5)
        config = self.report["config"]
        self.assertEqual(config["tracker"]["gmc_method"], "sparseOptFlow")
        self.assertFalse(config["tracker"]["with_reid"])
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(self.report["weights_sha256"]["teeth_weights"], inventory.sha256(self.root / "dummy"))
        self.assertEqual([r["flipped"] for r in self.rows], [False, True, True, True, False])

    def test_cover_short_shots_and_target_limits(self):
        rows = [dict(shot_id=i, frame_idx=i, valid=True, inferred=True) for i in range(60)]
        selected = prelabel.sample(rows, 30)
        self.assertEqual(len(selected), 30)
        self.assertEqual([selected[0], selected[-1]], [rows[0], rows[-1]])
        with self.assertRaises(ValueError):
            prelabel.sample(rows, 51)

    def test_sample_fps_and_shortfall(self):
        self.simulate([WARM] * 10, "--sample-fps", "5", "--mirror-mode", "off")
        self.assertEqual([r["frame_idx"] for r in self.rows if r["inferred"]], [0, 2, 4, 6, 8])
        result = prelabel.export(self.video, self.out, self.dest, 30)
        self.assertEqual(result["shortfall"], 25)
        self.assertEqual(len(list((self.dest / "images").glob("*.png"))), 5)

    def test_uniform_export_and_coordinates(self):
        self.simulate([WARM] * 60 + [OTHER] * 60)
        for target in (30, 40, 50):
            sampled = prelabel.sample(self.rows, target)
            self.assertEqual(len({r["frame_idx"] for r in sampled}), target)
            for sid in (0, 1):
                indices = [r["frame_idx"] for r in sampled if r["shot_id"] == sid]
                self.assertEqual(len(indices), target // 2)
                self.assertLessEqual(np.ptp(np.diff(indices)), 1)
        result = prelabel.export(self.video, self.out, self.dest)
        self.assertEqual((result["exported_frames"], result["shortfall"]), (40, 0))
        with (self.dest / "manifest.csv").open(encoding="utf-8-sig") as f:
            manifest = list(csv.DictReader(f))
        self.assertEqual(len(manifest), 40)
        self.assertEqual(manifest[0]["flipped"], "True")
        first = sorted((self.dest / "images").glob("*.png"))[0]
        decoded = cv2.imdecode(np.fromfile(first, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded, next(prep.frames(self.video))[1])
        for task, count, lines in [("teeth_yolo", 52, 40), ("lesions_yolo_seg", 4, 20)]:
            root = self.dest / task
            data = yaml.safe_load((root / "data.yaml").read_text())
            self.assertEqual(len(data["names"]), count)
            self.assertEqual(len((root / "classes.txt").read_text().splitlines()), count)
            with zipfile.ZipFile(root.with_suffix(".zip")) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.read("train.txt").splitlines()), 40)
                self.assertIn("images/train/" + first.name, z.namelist())
            labels = sorted((root / "labels/train").glob("*.txt"))
            self.assertEqual(len(labels), 40)
            values = [line.split() for p in labels for line in p.read_text().splitlines()]
            self.assertEqual(len(values), lines)
            for cls, *coords in values:
                self.assertIn(int(cls), data["names"])
                self.assertTrue(all(0 <= float(c) <= 1 for c in coords))
                if count == 52:
                    self.assertEqual(len(coords), 4)
                else:
                    self.assertGreaterEqual(len(coords), 6)
                    self.assertEqual(len(coords) % 2, 0)
            if count == 52:
                self.assertAlmostEqual(float(values[0][1]), 79 / 96)
            else:
                self.assertAlmostEqual(min(map(float, values[0][1::2])), 72 / 96)

    def test_refuse_wrong_video_or_missing_mask(self):
        self.simulate([WARM] * 3)
        other = self.root / "other.avi"
        write_video(other, [OTHER] * 3)
        with self.assertRaisesRegex(ValueError, "Wrong source"):
            prelabel.export(other, self.out, self.dest)
        np.savez(self.out / "masks.npz")
        with self.assertRaisesRegex(ValueError, "archive mismatch"):
            prelabel.export(self.video, self.out, self.dest)

    def test_inventory_dedup_and_private_mapping(self):
        source = self.root / "source"
        source.mkdir()
        for name in ("copy.MOV", "original.mp4"):
            (source / name).write_bytes(b"identical")
        output = self.root / "inventory.csv"
        mapping = self.root / "mapping.csv"
        with patch.object(inventory, "probe", return_value=dict(has_audio=False)) as probe:
            stats = inventory.inventory([source, source], output, mapping)
            probe.assert_called_once()
            self.assertEqual(stats, dict(files=2, unique=1, duplicate_groups=1))
            self.assertNotIn("copy.MOV", output.read_text(encoding="utf-8-sig"))
            self.assertIn("copy.MOV", mapping.read_text(encoding="utf-8-sig"))
            with self.assertRaises(ValueError):
                inventory.inventory([source], source / "inventory.csv")
        self.assertEqual(len(list(source.iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
