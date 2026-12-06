"""IOP-Compass (ditto.ing.unimore.it/iop-compass) -> YOLO 牙位检测数据集 (configs/teeth.yaml)。

直接从 zip 读取（不解压 47GB），按本地文件头顺序扫描，所以**下载到一半的 zip 也能用**
（只取已完整下载的患者，5 个视角齐全才算）。处理要点：
- 左右颊侧视角是经口镜拍的镜像图：按牙齿位置判断手性，镜像的水平翻转回“直视”方向，FDI 编号不变。
  （口内镜视频是直视，模型若学镜像图会把左右牙位学反。）
- 沿用作者审计规则：轮廓超出图像 >8px 的图丢弃；颊侧视角象限一致率 <0.4 的图丢弃（视角标错）。
- 图片缩到长边 1600px 存 JPEG；按患者 ID 哈希 70/20/10 划分（与作者 700/200/100 比例一致；增量数据不换组）。
用法: python src/prepare_iop_compass.py data/raw/iop_compass/IOP-Compass-v4.zip [--workers 8]
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import struct
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/teeth_iop"
LONG_SIDE = 1600
OVERSHOOT_PX = 8
QUADRANT_MIN = 0.4
# 视角 -> 该视角下应出现的象限（颊侧视角用来查视角标错）
VIEW_QUADRANTS = {"Left": {2, 3}, "Right": {1, 4}}
NAME_RE = re.compile(r"Patient_(\d+)/IOP_(Center|Upper|Down|Left|Right)_(?:RawImage_)?\d+\.(png|json)$")


def scan_members(zip_path: str) -> dict[str, tuple[int, int, int]]:
    """顺序扫描本地文件头 -> {name: (data_offset, compressed_size, method)}；遇到截断处停止。"""
    size, pos, out = os.path.getsize(zip_path), 0, {}
    with open(zip_path, "rb") as fh:
        while pos + 30 <= size:
            fh.seek(pos)
            h = fh.read(30)
            if h[:4] != b"PK\x03\x04":
                break  # 到中央目录或数据损坏
            _, _, flags, method, _, _, _, csize, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", h)
            if flags & 0x08:
                raise ValueError("zip uses data descriptors; sizes not in local header")
            name = fh.read(nlen).decode("utf-8")
            data_off = pos + 30 + nlen + xlen
            if data_off + csize > size:
                break  # 最后一个文件没下载完
            out[name] = (data_off, csize, method)
            pos = data_off + csize
    return out


def read_member(zip_path: str, member: tuple[int, int, int]) -> bytes:
    off, csize, method = member
    with open(zip_path, "rb") as fh:
        fh.seek(off)
        raw = fh.read(csize)
    if method == 0:
        return raw
    if method == 8:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported zip method {method}")


def centroid(teeth: list[dict], pred) -> tuple[float, float] | None:
    pts = [(t["centroid_x"], t["centroid_y"]) for t in teeth if pred(int(t["FDI_NUM"]))]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def is_mirrored(view: str, teeth: list[dict]) -> bool:
    """按牙齿相对位置判断这张图是不是镜像（相对口内镜直视）。证据不足时按视角默认值。"""
    ant = centroid(teeth, lambda f: f % 10 <= 2)
    post = centroid(teeth, lambda f: f % 10 >= 6)
    right = centroid(teeth, lambda f: f // 10 in (1, 4))
    left = centroid(teeth, lambda f: f // 10 in (2, 3))
    if view in ("Left", "Right"):
        if not (ant and post):
            return True  # 样本中颊侧视角全部是镜像
        anterior_on_image_left = ant[0] < post[0]
        return anterior_on_image_left != (view == "Left")  # 直视：Left 视角前牙在左，Right 视角前牙在右
    if view == "Center":
        return bool(right and left and right[0] > left[0])  # 直视正面：患者右侧在图像左侧
    if not (ant and post and right and left):
        return False
    ax, ay = ant[0] - post[0], ant[1] - post[1]
    rx, ry = right[0] - left[0], right[1] - left[1]
    det = ax * ry - ay * rx
    return det > 0 if view == "Upper" else det < 0  # 由相机几何推导，已在 5 例样本上核对


def quadrant_agreement(view: str, teeth: list[dict]) -> float:
    expected = VIEW_QUADRANTS.get(view)
    if not expected or not teeth:
        return 1.0
    return sum(int(t["FDI_NUM"]) // 10 in expected for t in teeth) / len(teeth)


def yolo_lines(teeth: list[dict], w: int, h: int, mirrored: bool, fdi_to_id: dict[str, int]) -> list[str] | None:
    lines = []
    for t in teeth:
        pts = [p for c in t.get("contours") or [t["contour"]] for p in c]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if min(xs) < -OVERSHOOT_PX or min(ys) < -OVERSHOOT_PX or max(xs) > w + OVERSHOOT_PX or max(ys) > h + OVERSHOOT_PX:
            return None  # 标注与图像尺寸不符，整张图不可用
        x0, x1 = max(min(xs), 0), min(max(xs), w)
        y0, y1 = max(min(ys), 0), min(max(ys), h)
        if x1 <= x0 or y1 <= y0:
            continue
        if mirrored:
            x0, x1 = w - x1, w - x0
        cls = fdi_to_id[str(int(t["FDI_NUM"]))]  # 未知牙位直接 KeyError
        lines.append(f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return lines


def process(job: tuple) -> dict:
    zip_path, png_member, json_member, pid, view, split, fdi_to_id = job
    teeth = json.loads(read_member(zip_path, json_member))["teeth"]
    im = Image.open(io.BytesIO(read_member(zip_path, png_member))).convert("RGB")
    w, h = im.size
    row = {"patient": pid, "view": view, "split": split, "n_teeth": len(teeth),
           "quadrant_agreement": round(quadrant_agreement(view, teeth), 3)}
    if row["quadrant_agreement"] < QUADRANT_MIN:
        return {**row, "status": "excluded_view_mismatch"}
    mirrored = is_mirrored(view, teeth)
    lines = yolo_lines(teeth, w, h, mirrored, fdi_to_id)
    if lines is None:
        return {**row, "status": "excluded_contour_overshoot"}
    if mirrored:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    im.thumbnail((LONG_SIDE, LONG_SIDE))
    stem = f"P{pid}_{view}"
    im.save(OUT / "images" / split / f"{stem}.jpg", quality=92)
    (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return {**row, "status": "ok", "image": f"{split}/{stem}.jpg", "flipped": mirrored}


def split_of(pid: str) -> str:
    """按患者 ID 的哈希固定分组（70/20/10）：数据增量到达时，已有患者不会换组，测试集不会泄漏进训练集。"""
    bucket = int(hashlib.sha256(f"iop-compass:{pid}".encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket <= 2 else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    names = yaml.safe_load((ROOT / "configs/teeth.yaml").read_text(encoding="utf-8"))["names"]
    fdi_to_id = {str(v): k for k, v in names.items()}

    members = scan_members(str(args.zip))
    pairs: dict[tuple[str, str], dict[str, tuple]] = {}
    for n, mem in members.items():
        m = NAME_RE.search(n)
        if m:
            pairs.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = mem
    views_per_patient: dict[str, int] = {}
    for (pid, _), v in pairs.items():
        if {"png", "json"} <= v.keys():
            views_per_patient[pid] = views_per_patient.get(pid, 0) + 1
    full_patients = {p for p, n in views_per_patient.items() if n == 5}  # 截断处的患者不完整，整个丢掉
    complete = {k: v for k, v in pairs.items() if k[0] in full_patients and {"png", "json"} <= v.keys()}
    print(f"{len(full_patients)} complete patients, {len(complete)} image/annotation pairs "
          f"({len(views_per_patient) - len(full_patients)} partial patients skipped)")

    splits = {pid: split_of(pid) for pid, _ in complete}
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)

    jobs = [(str(args.zip), v["png"], v["json"], pid, view, splits[pid], fdi_to_id)
            for (pid, view), v in sorted(complete.items())]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(process, jobs, chunksize=4))

    fields = ["image", "patient", "view", "split", "status", "flipped", "n_teeth", "quadrant_agreement"]
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    data = {"path": str(OUT), "train": "images/train", "val": "images/val", "test": "images/test", "names": names}
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    from collections import Counter
    print(Counter(r["status"] for r in rows))
    print(Counter((r["view"], r.get("flipped")) for r in rows if r["status"] == "ok"))
    print({s: sum(1 for r in rows if r["split"] == s and r["status"] == "ok") for s in ("train", "val", "test")})


def _self_check() -> None:
    # 直视的 Left 颊侧视角：前牙(21)在图像左，磨牙(26)在右
    direct_left = [{"FDI_NUM": "21", "centroid_x": 100, "centroid_y": 50},
                   {"FDI_NUM": "26", "centroid_x": 900, "centroid_y": 50}]
    assert not is_mirrored("Left", direct_left)
    mirrored_left = [{**t, "centroid_x": 1000 - t["centroid_x"]} for t in direct_left]
    assert is_mirrored("Left", mirrored_left)
    assert quadrant_agreement("Left", direct_left) == 1.0
    assert quadrant_agreement("Right", direct_left) == 0.0
    t = {"FDI_NUM": "11", "contour": [[10, 20], [30, 60]], "centroid_x": 0, "centroid_y": 0}
    assert yolo_lines([t], 100, 100, False, {"11": 0}) == ["0 0.200000 0.400000 0.200000 0.400000"]
    assert yolo_lines([t], 100, 100, True, {"11": 0}) == ["0 0.800000 0.400000 0.200000 0.400000"]
    assert yolo_lines([{**t, "contour": [[0, 0], [200, 50]]}], 100, 100, False, {"11": 0}) is None


if __name__ == "__main__":
    _self_check()
    main()
