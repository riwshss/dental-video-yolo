"""Shared contract for the optional 9-class whole-image oral abnormality classifier."""
from PIL import Image

CLASSES = [
    "braces",
    "calculus",
    "cancer",
    "caries",
    "defect_of_dentition",
    "gingivitis",
    "healthy",
    "tooth_discoloration",
    "ulcer",
]
SPLITS = ("train", "val", "test")
IMAGE_SIZE = 224


def evaluation_transform():
    """Return the standard 224x224 ImageNet-normalized EfficientNet-B0 eval transform."""
    from torchvision.models import EfficientNet_B0_Weights
    return EfficientNet_B0_Weights.DEFAULT.transforms(crop_size=IMAGE_SIZE)


def dhash64(image):
    """Compute a 64-bit horizontal-difference perceptual hash on a 9x8 grayscale resize."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.get_flattened_data() if hasattr(gray, "get_flattened_data") else gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col + 1] > pixels[offset + col] else 0)
    return bits


def check_no_leakage(rows):
    """Assert zero overlap of sha256, pixel_sha256, and group_id across train/val/test."""
    owners = {"sha256": {}, "pixel_sha256": {}, "group_id": {}}
    for row in rows:
        split = row["split"]
        if split not in SPLITS:
            raise ValueError(f"Invalid split: {split!r}")
        for key, table in owners.items():
            value = str(row[key]).strip()
            if not value:
                raise ValueError(f"Missing {key} in manifest row")
            prev = table.setdefault(value, split)
            if prev != split:
                raise ValueError(f"{key} overlap between splits ({prev} vs {split}): {value}")
