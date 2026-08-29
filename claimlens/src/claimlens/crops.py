from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


SOURCE_LABELS = ("FULL", "TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT")


@dataclass(frozen=True)
class VisualSource:
    source_id: str
    path: Path


def _cache_key(path: Path) -> str:
    stat = path.stat()
    material = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
    return hashlib.sha256(material).hexdigest()[:20]


def create_multiscale_sources(image_path: Path, cache_root: Path, overlap: float = 0.08) -> tuple[VisualSource, ...]:
    if not 0.0 <= overlap < 0.3:
        raise ValueError("overlap must be in [0, 0.3)")
    target = cache_root / _cache_key(image_path)
    target.mkdir(parents=True, exist_ok=True)
    full_copy = target / "full.jpg"
    crop_paths = {
        "TOP_LEFT": target / "top_left.jpg",
        "TOP_RIGHT": target / "top_right.jpg",
        "BOTTOM_LEFT": target / "bottom_left.jpg",
        "BOTTOM_RIGHT": target / "bottom_right.jpg",
    }
    if not full_copy.exists() or any(not path.exists() for path in crop_paths.values()):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            width, height = image.size
            image.save(full_copy, quality=94)
            pad_x = int(width * overlap)
            pad_y = int(height * overlap)
            mid_x, mid_y = width // 2, height // 2
            boxes = {
                "TOP_LEFT": (0, 0, min(width, mid_x + pad_x), min(height, mid_y + pad_y)),
                "TOP_RIGHT": (max(0, mid_x - pad_x), 0, width, min(height, mid_y + pad_y)),
                "BOTTOM_LEFT": (0, max(0, mid_y - pad_y), min(width, mid_x + pad_x), height),
                "BOTTOM_RIGHT": (max(0, mid_x - pad_x), max(0, mid_y - pad_y), width, height),
            }
            for label, box in boxes.items():
                image.crop(box).save(crop_paths[label], quality=94)
    return (
        VisualSource("FULL", full_copy),
        *(VisualSource(label, crop_paths[label]) for label in SOURCE_LABELS[1:]),
    )
