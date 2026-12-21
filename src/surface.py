"""Shared contract for tooth crops and surface classification."""
from math import ceil, floor

SURFACES = ["occlusal", "buccal", "lingual"]
SPLITS = ("train", "val", "test")
CROP_SIZE = 224


def check_patients(rows):
    owners = {}
    for row in rows:
        patient, split = row["patient"].strip(), row["split"]
        if not patient or split not in SPLITS:
            raise ValueError("Missing patient or invalid split")
        if owners.setdefault(patient, split) != split:
            raise ValueError("Patient overlap between splits")


def context_box(box, width, height):
    x, y, u, v = map(float, box)
    if u <= x or v <= y:
        return 0, 0, 0, 0
    dx, dy = (u - x) * 0.1, (v - y) * 0.1
    return max(0, floor(x - dx)), max(0, floor(y - dy)), min(width, ceil(u + dx)), min(height, ceil(v + dy))


def evaluation_transform():
    from torchvision.models import EfficientNet_B0_Weights
    return EfficientNet_B0_Weights.DEFAULT.transforms(crop_size=CROP_SIZE)
