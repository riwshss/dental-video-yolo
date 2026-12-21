"""Shot-local V1 inference. All saved geometry refers to decoded, unflipped source frames."""
import argparse
import json
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

if __package__:
    from . import video_preprocess as prep
    from .inventory_videos import sha256
    from .surface import CROP_SIZE, SURFACES, context_box, evaluation_transform
    from .prepare_iop_compass import centroid, is_mirrored
else:
    import video_preprocess as prep
    from inventory_videos import sha256
    from surface import CROP_SIZE, SURFACES, context_box, evaluation_transform
    from prepare_iop_compass import centroid, is_mirrored

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FLIP_CODES = {"none": None, "hflip": 1, "vflip": 0, "rot180": -1}
PARAMS = dict(teeth_size=960, lesion_size=1280, lesion_conf=0.25, mirror_conf=0.25,
              mirror_samples=9, min_votes=2, min_overlap=0.25, surface_size=CROP_SIZE, original_bonus=0.03)


def names(task):
    return yaml.safe_load((CONFIGS / f"{task}.yaml").read_text(encoding="utf-8"))["names"]


def uniform(items, count):
    if count >= len(items):
        return items
    if count == 1:
        return [items[len(items) // 2]]
    return [items[i] for i in np.linspace(0, len(items) - 1, count).round().astype(int)]


def frame_vote(teeth):
    """Infer the view only where the corresponding IOP geometry is observable."""
    points = []
    for tooth in teeth:
        x, y, u, v = tooth["bbox"]
        q, n = divmod(int(tooth["fdi"]), 10)
        # Map primary quadrants and molars to their geometric counterparts only.
        if q > 4:
            q -= 4
            if n >= 4:
                n += 2
        points.append(dict(FDI_NUM=q * 10 + n, centroid_x=(x + u) / 2, centroid_y=(y + v) / 2))
    quadrants = {p["FDI_NUM"] // 10 for p in points}
    ant = centroid(points, lambda f: f % 10 <= 2)
    post = centroid(points, lambda f: f % 10 >= 6)
    right = centroid(points, lambda f: f // 10 in (1, 4))
    left = centroid(points, lambda f: f // 10 in (2, 3))
    if left and right:
        if quadrants <= {1, 2} or quadrants <= {3, 4}:
            if not (ant and post):
                return None
            ax, ay = np.subtract(ant, post)
            rx, ry = np.subtract(right, left)
            if abs(ax * ry - ay * rx) <= 0.05 * np.hypot(ax, ay) * np.hypot(rx, ry):
                return None
            view = "Upper" if quadrants <= {1, 2} else "Down"
        elif left[0] != right[0]:
            view = "Center"
        else:
            return None
    elif ant and post and ant[0] != post[0]:
        view = "Left" if left else "Right"
    else:
        return None
    return bool(is_mirrored(view, points))


def orient(frame, orientation):
    code = FLIP_CODES[orientation]
    return frame if code is None else cv2.flip(frame, code)


def orientation_sample(idx, frame, detect):
    candidates = {}
    for name in FLIP_CODES:
        teeth = detect(orient(frame, name))
        candidates[name] = dict(mirrored=frame_vote(teeth), confidence=sum(float(t["conf"]) for t in teeth))
    return dict(frame_idx=idx, mirrored=candidates["none"]["mirrored"], candidates=candidates)


def decision(samples, mode):
    # Legacy vote fields describe the source pixels, even when another orientation wins.
    votes = [sample["mirrored"] for sample in samples]
    orientation = "hflip" if mode == "force_flip" else "none"
    review = False
    scores = {}
    if mode == "auto":
        for name in FLIP_CODES:
            observations = [s["candidates"][name] for s in samples]
            direct = [o for o in observations if o["mirrored"] is False]
            mirrored = sum(o["mirrored"] is True for o in observations)
            if len(direct) < PARAMS["min_votes"] or len(direct) <= mirrored:
                continue
            score = sum(o["confidence"] for o in direct)
            if score > 0:
                scores[name] = score * (1 + PARAMS["original_bonus"] if name == "none" else 1)
        best = max(scores.values(), default=0)
        winners = [name for name, score in scores.items() if score == best]
        if len(winners) == 1:
            orientation = winners[0]
        else:
            review = True
    return dict(orientation=orientation, flipped=orientation != "none", mirror_review_needed=review,
                mirror_votes=votes.count(True), direct_votes=votes.count(False), abstentions=votes.count(None),
                orientation_scores=scores)


def plan_shots(video, rows, fps, sample_fps, mode, detect):
    groups = defaultdict(list)
    for row in rows:
        groups[row["shot_id"]].append(row)
    samples, votes, shots = {}, defaultdict(list), []
    for sid, group in groups.items():
        valid = [r["frame_idx"] for r in group if r["valid"]]
        if mode == "auto":
            samples.update(dict.fromkeys(uniform(valid, PARAMS["mirror_samples"]), sid))
        # Resample on original time bins, retaining the first valid observation per bin.
        previous = None
        for r in group:
            bucket = int(r["frame_idx"] * sample_fps / fps) if sample_fps else r["frame_idx"]
            r.update(inferred=r["valid"] and bucket != previous, teeth=[], lesions=[], mask_keys=[])
            if r["inferred"]:
                previous = bucket
        shots.append(dict(shot_id=sid, start=group[0]["frame_idx"], end=group[-1]["frame_idx"],
                          valid_frames=len(valid), inferred_frames=sum(r["inferred"] for r in group)))
    if samples:
        for idx, frame in prep.frames(video, samples):
            votes[samples[idx]].append(orientation_sample(idx, frame, detect))
        if sum(map(len, votes.values())) != len(samples):
            raise ValueError("Incomplete mirror sampling pass")
    for shot in shots:
        sid = shot["shot_id"]
        shot.update(samples=votes[sid], **decision(votes[sid], mode))
        for r in groups[sid]:
            r["orientation"] = shot["orientation"] if r["inferred"] else "none"
            r["flipped"] = r["orientation"] != "none"
    return shots


def original_box(box, width, height, orientation):
    x, y, u, v = map(float, box)
    if isinstance(orientation, bool):
        orientation = "hflip" if orientation else "none"
    if orientation in ("hflip", "rot180"):
        x, u = width - u, width - x
    if orientation in ("vflip", "rot180"):
        y, v = height - v, height - y
    return np.clip([x, y, u, v], 0, [width, height, width, height]).tolist()


def associate(mask, teeth, threshold=PARAMS["min_overlap"]):
    area = cv2.countNonZero(mask)
    best, owner = 0, None
    if area:
        for tooth in teeth:
            x, y, u, v = np.rint(tooth["bbox"]).astype(int)
            overlap = cv2.countNonZero(mask[y:v, x:u]) / area
            if overlap >= threshold and overlap > best:
                best, owner = overlap, tooth["track_id"]
    return owner


def store_frame(row, shape, teeth, lesions, archive):
    height, width = shape[:2]
    for tooth in teeth:
        box = original_box(tooth["bbox"], width, height, row["orientation"])
        if box[2] > box[0] and box[3] > box[1]:
            row["teeth"].append({**tooth, "bbox": box})
    for i, (label, mask) in enumerate(lesions):
        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape != (height, width):
            raise ValueError("Expected retina_masks at source resolution")
        mask = orient(mask, row["orientation"])
        key = f"s{row['shot_id']}_f{row['frame_idx']}_i{i}"
        with archive.open(key + ".npy", "w") as f:
            np.save(f, mask, allow_pickle=False)
        row["mask_keys"].append(key)
        row["lesions"].append(dict(**label, tooth_track_id=associate(mask, row["teeth"]), mask_key=key))


def order_conflicts(tracks):
    """Flag reversals for review. Simultaneous first observations have no temporal order."""
    last = {}
    for track in tracks:
        q, n = divmod(int(track["fdi"]), 10)
        arch = (track["shot_id"], q in (1, 2, 5, 6))
        rank = -n if q in (1, 4, 5, 8) else n
        earlier = last.get(arch)
        track["order_review_needed"] = bool(earlier and earlier[0] < track["start"] and earlier[1] > rank)
        last[arch] = (track["start"], rank)


def summarize(rows):
    votes, starts = defaultdict(Counter), {}
    for row in rows:
        for t in row["teeth"]:
            key = row["shot_id"], t["track_id"]
            starts.setdefault(key, row["frame_idx"])
            votes[key][t["fdi"]] += t["conf"]
    winners = {key: scores.most_common(1)[0][0] for key, scores in votes.items()}
    tracks = [dict(shot_id=k[0], track_id=k[1], fdi=fdi, start=starts[k], votes=dict(votes[k]))
              for k, fdi in winners.items()]
    order_conflicts(tracks)
    observations = defaultdict(list)
    for row in rows:
        by_track = defaultdict(dict)
        for lesion in row["lesions"]:
            found = by_track[lesion["tooth_track_id"]]
            name = lesion["class_name"]
            found[name] = max(found.get(name, 0), lesion["conf"])
        for t in row["teeth"]:
            t["raw_fdi"] = t["fdi"]
            t["fdi"] = winners[row["shot_id"], t["track_id"]]
            evidence = dict(shot_id=row["shot_id"], frame_idx=row["frame_idx"], track_id=t["track_id"])
            for surface in (None, t["surface"]):
                observations[t["fdi"], surface].append(
                    (row["quality_score"], t["conf"], by_track[t["track_id"]], evidence))
    lesion_names = names("lesions")
    summaries = {"teeth": [], "surfaces": []}
    for (fdi, surface), obs in observations.items():
        total = sum(w for w, *_ in obs)
        # Only positive detector observations contribute. Missing assessments stay null.
        findings = {}
        for name in lesion_names.values():
            hits = [(w, found[name], ev) for w, _, found, ev in obs if name in found]
            findings[name] = None if not hits else dict(
                weighted_conf=sum(w * p for w, p, _ in hits) / sum(w for w, _, _ in hits),
                observations=len(hits), evidence=max(hits, key=lambda h: h[0] * h[1])[2])
        item = dict(fdi=fdi, observations=len(obs), weighted_conf=sum(w * p for w, p, *_ in obs) / total,
                    evidence=max(obs, key=lambda h: h[0] * h[1])[3], findings=findings, assessment="unknown")
        if surface is not None:
            item["surface"] = surface
        summaries["teeth" if surface is None else "surfaces"].append(item)
    return dict(tracks=tracks, **summaries)


class Models:
    def __init__(self, args, tracker):
        import torch
        from ultralytics import YOLO
        from ultralytics.trackers.bot_sort import BOTSORT

        self.teeth = YOLO(args.teeth_weights)
        self.lesions = YOLO(args.lesion_weights)
        self.tracker = BOTSORT(SimpleNamespace(**tracker))
        self.device = args.device
        self.low = tracker["track_low_thresh"]
        for model, task in [(self.teeth, "teeth"), (self.lesions, "lesions")]:
            expected = names(task)
            if any(expected.get(i) != str(label) for i, label in model.names.items()):
                raise ValueError(f"{task} class contract mismatch")
        self.surface = None
        if args.surface_weights:
            from torchvision.models import efficientnet_b0
            self.transform = evaluation_transform()
            self.surface = efficientnet_b0(weights=None, num_classes=len(SURFACES))
            self.surface.load_state_dict(torch.load(args.surface_weights, map_location="cpu", weights_only=True))
            self.surface.to(self.device).eval()

    def detect(self, frame, initial=False):
        conf = PARAMS["mirror_conf"] if initial else self.low
        pred = self.teeth.predict(frame, imgsz=PARAMS["teeth_size"], conf=conf,
                                  device=self.device, verbose=False)[0]
        boxes = pred.boxes.cpu().numpy()
        if initial:
            return [dict(bbox=b, fdi=pred.names[int(c)], conf=float(score))
                    for b, c, score in zip(boxes.xyxy, boxes.cls, boxes.conf, strict=True)]
        teeth = []
        for *box, tid, score, cls, _ in self.tracker.update(boxes, frame):
            teeth.append(dict(bbox=box, track_id=int(tid), conf=float(score),
                              fdi=str(pred.names[int(cls)]), surface="unknown"))
        if self.surface is not None and teeth:
            self.classify(frame, teeth)
        return teeth

    def classify(self, frame, teeth):
        import torch
        from PIL import Image

        crops, targets = [], []
        for tooth in teeth:
            x, y, u, v = context_box(tooth["bbox"], frame.shape[1], frame.shape[0])
            if x < u and y < v:
                crops.append(self.transform(Image.fromarray(frame[y:v, x:u, ::-1])))
                targets.append(tooth)
        if crops:
            with torch.inference_mode():
                probs = self.surface(torch.stack(crops).to(self.device)).softmax(1)
            for tooth, p in zip(targets, probs.cpu()):
                tooth.update(surface=SURFACES[int(p.argmax())], surface_conf=float(p.max()))

    def segment(self, frame):
        result = self.lesions.predict(frame, imgsz=PARAMS["lesion_size"], conf=PARAMS["lesion_conf"],
                                      device=self.device, retina_masks=True, verbose=False)[0]
        if result.masks is None:
            return []
        return [(dict(class_id=int(c), class_name=result.names[int(c)], conf=float(p)), mask)
                for (*_, p, c), mask in zip(result.boxes.data.tolist(), result.masks.data.byte().cpu().numpy(),
                                             strict=True)]


def infer(video, rows, models, path):
    selected = {r["frame_idx"] for r in rows if r["inferred"]}
    current = None
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive, \
            ThreadPoolExecutor(max_workers=1) as pool:
        for idx, frame in prep.frames(video, selected):
            row = rows[idx]
            if current != row["shot_id"]:
                models.tracker.reset()
                current = row["shot_id"]
            frame = orient(frame, row["orientation"])
            pending = pool.submit(models.segment, frame)
            teeth = models.detect(frame)
            store_frame(row, frame.shape, teeth, pending.result(), archive)
            selected.remove(idx)
    if selected:
        raise ValueError("Incomplete inference pass")


def overlay(video, out, meta, rows):
    writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             meta["fps"], (meta["width"], meta["height"]))
    try:
        if not writer.isOpened():
            raise ValueError("Cannot create overlay")
        written = 0
        with np.load(out / "masks.npz") as masks:
            for idx, frame in prep.frames(video):
                r = rows[idx]
                for tooth in r["teeth"]:
                    x, y, u, v = map(round, tooth["bbox"])
                    cv2.rectangle(frame, (x, y), (u, v), (20, 220, 60), 2)
                    cv2.putText(frame, f"{tooth['fdi']} #{tooth['track_id']}", (x, max(20, y)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 220, 60), 2)
                for lesion in r["lesions"]:
                    contours, _ = cv2.findContours(masks[lesion["mask_key"]], cv2.RETR_EXTERNAL,
                                                   cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(frame, contours, -1, (0, 100, 255), 2)
                label = (f"shot {r['shot_id']} frame {idx} {r['orientation']} "
                         f"q {r['quality_score']:.2f}" + ("" if r["inferred"] else " skipped"))
                cv2.putText(frame, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
                writer.write(frame)
                written += 1
        if written != len(rows):
            raise ValueError("Incomplete overlay pass")
    finally:
        writer.release()


def prediction_config(model):
    """Record effective inference settings without persisting source paths."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return None
    keys = ("imgsz", "conf", "iou", "device", "half", "augment", "agnostic_nms", "classes",
            "max_det", "rect", "retina_masks", "batch", "end2end", "task")
    result = {key: getattr(predictor.args, key, None) for key in keys}
    result["device"] = str(predictor.device)
    return result


def run(args):
    import torch
    import ultralytics

    start = time.perf_counter()
    if args.sample_fps is not None and not (0 < args.sample_fps < float("inf")):
        raise ValueError("sample-fps must be positive")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("report.json", "frames.jsonl", "masks.npz", "overlay.mp4")):
        raise FileExistsError("Use a fresh output directory")
    tracker = yaml.safe_load(args.tracker.read_text(encoding="utf-8"))
    if tracker["tracker_type"] != "botsort":
        raise ValueError("Expected BoT-SORT configuration")
    weights = {key: sha256(path) if path else None for key, path in vars(args).items() if key.endswith("_weights")}
    gpu = torch.device(args.device).type == "cuda"
    if gpu:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(args.device)
    models = Models(args, tracker)
    meta, rows = prep.preprocess(args.video)
    meta.update(sha256=sha256(args.video), valid_frames=sum(r["valid"] for r in rows))
    shots = plan_shots(args.video, rows, meta["fps"], args.sample_fps, args.mirror_mode,
                       lambda frame: models.detect(frame, initial=True))
    meta["inferred_frames"] = sum(r["inferred"] for r in rows)
    print("Preprocessed", meta["frame_count"], "valid", meta["valid_frames"], "shots", len(shots), flush=True)
    infer(args.video, rows, models, out / "masks.npz")
    summary = summarize(rows)
    with (out / "frames.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    if args.overlay:
        overlay(args.video, out, meta, rows)
    config = dict(tracker=tracker, preprocess=prep.DEFAULTS, params=PARAMS, surface_classes=SURFACES,
                  mirror_mode=args.mirror_mode, sample_fps=args.sample_fps, overlay=args.overlay,
                  device=args.device, torch=torch.__version__, ultralytics=ultralytics.__version__,
                  opencv=cv2.__version__, numpy=np.__version__, teeth_classes=models.teeth.names,
                  lesion_classes=models.lesions.names, retina_masks=True,
                  teeth_predict=prediction_config(models.teeth), lesion_predict=prediction_config(models.lesions))
    stats = dict(elapsed_s=round(time.perf_counter() - start, 3),
                 gpu=torch.cuda.get_device_name(args.device) if gpu else None,
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated(args.device) / 2**20, 1) if gpu else None,
                 lesion_instances=sum(len(r["lesions"]) for r in rows), tracks=len(summary["tracks"]))
    report = dict(video=meta, shots=shots, config=config, weights_sha256=weights, stats=stats,
                  coordinates="original_decoded_pixels_xyxy", **summary)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(stats)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("video", "teeth-weights", "lesion-weights", "out-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--tracker", type=Path, default=CONFIGS / "botsort_oral.yaml")
    p.add_argument("--mirror-mode", choices=["auto", "force_flip", "off"], default="auto")
    p.add_argument("--sample-fps", type=float)
    p.add_argument("--surface-weights", type=Path)
    p.add_argument("--overlay", action="store_true")
    p.add_argument("--device", default="cpu", help="cpu (default), cuda or cuda:0 on Colab")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
