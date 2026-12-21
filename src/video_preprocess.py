"""Score and segment video without changing its frame numbering."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# Engineering defaults only. No clinical calibration.
DEFAULTS = dict(warmth_min=10, glare_value=245, glare_sat=35, sat_scale=90,
                light_scale=60, quality_min=0.35, hist_cut=0.52, corr_cut=0.40,
                hist_hard_cut=0.84, gap_seconds=0.5)


def frames(video, selected=None):
    """Decode sequentially even for sparse requests. Avoid inaccurate keyframe seeks."""
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        idx = 0
        while cap.grab():
            if selected is None or idx in selected:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {idx}")
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def analyze(frame, cfg=DEFAULTS):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light, a, b = cv2.split(lab)
    warmth = a.astype(np.int16) + b - 256
    _, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    warm = float((warmth > cfg["warmth_min"]).mean())
    glare = float(((v >= cfg["glare_value"]) & (s <= cfg["glare_sat"])).mean())
    sat, brightness = float(s.mean()), float(light.mean())
    sharpness = float(cv2.Laplacian(light, cv2.CV_32F).var())
    score = (warm * min(1, sat / cfg["sat_scale"])) ** 0.5
    score *= (1 - glare) * min(1, brightness / cfg["light_scale"])
    metrics = dict(warmth_ratio=warm, saturation_mean=sat, glare_ratio=glare,
                   brightness_mean=brightness, laplacian_variance=sharpness,
                   quality_score=score, valid=score >= cfg["quality_min"])
    small = cv2.resize(lab, (128, 96), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small], [0, 1, 2], None, [16, 16, 16], [0, 256] * 3)
    hist /= hist.sum()
    thumb = cv2.resize(small[:, :, 0], (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    thumb -= thumb.mean()
    thumb /= max(float(np.linalg.norm(thumb)), 1e-6)
    return metrics, (hist, thumb)


def is_cut(prev, curr, cfg=DEFAULTS):
    distance = cv2.compareHist(prev[0], curr[0], cv2.HISTCMP_BHATTACHARYYA)
    correlation = float((prev[1] * curr[1]).sum())
    return distance >= cfg["hist_hard_cut"] or (distance >= cfg["hist_cut"] and correlation < cfg["corr_cut"])


def preprocess(video, cfg=DEFAULTS):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Cannot read video FPS")
    rows, previous, last, shot = [], None, None, 0
    for idx, frame in frames(video):
        if not rows:
            height, width = frame.shape[:2]
        metrics, desc = analyze(frame, cfg)
        if metrics["valid"]:
            if previous is not None and (idx - last - 1 >= cfg["gap_seconds"] * fps or is_cut(previous, desc, cfg)):
                shot += 1
            previous, last = desc, idx
        rows.append(dict(frame_idx=idx, shot_id=shot, **metrics))
    if not rows:
        raise ValueError("No decodable frames")
    return dict(width=width, height=height, fps=fps, frame_count=len(rows),
                declared_frame_count=declared, duration_s=len(rows) / fps), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSONL quality and shot records")
    args = parser.parse_args()
    meta, rows = preprocess(args.video)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    print(meta, "valid:", sum(r["valid"] for r in rows))


if __name__ == "__main__":
    main()
