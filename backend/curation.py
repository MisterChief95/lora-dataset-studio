"""Dataset quality scan: near-duplicate, blurry and small images.

Read-only and CPU-only. It reports measurements and duplicate groups; excluding anything is
left to the user. Resolution and sharpness are measured on the cropped region, so a crop that
throws away most of an image shows up.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Query
from PIL import Image

from image_ops import ImageEditState, apply_orientation, load_oriented_image, output_size

SHARPNESS_SIDE = 1024
TILE = 64
HASH_SIDE = 32
# Largest mean colour difference (0-255) for two images with close hashes to count as duplicates
MAX_COLOUR_DIFFERENCE = 12.0
# Below this spread a picture is flat: its hash is noise, so only the colours are compared
FLAT_STD = 4.0


@dataclass(frozen=True)
class Features:
    width: int
    height: int
    sharpness: float
    hash: np.ndarray  # 64 booleans from the low frequencies
    thumb: np.ndarray  # HASH_SIDE x HASH_SIDE RGB, int16
    flat: bool


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian in the sharpest parts of the picture.

    A whole-image variance would call a sharp subject on a soft background, or flat-shaded art
    with clean lines, blurry. So it is taken per tile and the 95th percentile is reported.
    """
    edges = cv2.Laplacian(gray, cv2.CV_64F)
    rows, cols = max(1, gray.shape[0] // TILE), max(1, gray.shape[1] // TILE)
    tiles = [
        tile.var() for row in np.array_split(edges, rows) for tile in np.array_split(row, cols, axis=1)
    ]
    return float(np.percentile(tiles, 95))


def _perceptual_hash(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (HASH_SIDE, HASH_SIDE), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8].flatten()
    return low > np.median(low[1:])


def cropped_region(image: Image.Image, state: ImageEditState) -> Image.Image:
    """The part of an upright source image that its crop keeps."""
    if state.crop is None:
        return image
    turned = apply_orientation(image, state)
    width, height = turned.size
    box = state.crop
    return turned.crop((
        round(box.x * width),
        round(box.y * height),
        max(round(box.x * width) + 1, round((box.x + box.width) * width)),
        max(round(box.y * height) + 1, round((box.y + box.height) * height)),
    ))


def file_key(path: Path, state: ImageEditState) -> tuple[Any, ...]:
    """Changes when the file, or what is kept of it, changes."""
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size, state.rotate90, state.flip_h, state.flip_v,
            state.straighten, state.crop.model_dump_json() if state.crop else None)


def analyze(path: Path, state: ImageEditState) -> Features:
    image = load_oriented_image(path).convert("RGB")
    cropped = cropped_region(image, state)
    width, height, _ = output_size(*image.size, state.model_copy(update={"target_mp": None}))

    measured = cropped.convert("L")
    measured.thumbnail((SHARPNESS_SIDE, SHARPNESS_SIDE), Image.Resampling.LANCZOS)
    gray = np.asarray(image.convert("L"))
    thumb = np.asarray(image.resize((HASH_SIDE, HASH_SIDE), Image.Resampling.BOX), dtype=np.int16)
    return Features(
        width=width,
        height=height,
        sharpness=round(sharpness(np.asarray(measured)), 1),
        hash=_perceptual_hash(gray),
        thumb=thumb,
        flat=float(thumb.std(axis=(0, 1)).max()) < FLAT_STD,
    )


def duplicate_groups(features: dict[str, Features], distance: int) -> list[list[str]]:
    """Names that look alike, grouped: hashes within `distance` bits and similar colours."""
    names = list(features)
    if len(names) < 2:
        return []
    hashes = np.array([features[n].hash for n in names])
    thumbs = np.array([features[n].thumb for n in names])
    flat = np.array([features[n].flat for n in names])
    parent = list(range(len(names)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(names) - 1):
        rest = np.arange(i + 1, len(names))
        close = (hashes[rest] != hashes[i]).sum(axis=1) <= distance
        close = np.where(flat[rest] | flat[i], flat[rest] & flat[i], close)
        for j in rest[close]:
            limit = 2.0 if flat[i] else MAX_COLOUR_DIFFERENCE
            if np.abs(thumbs[i] - thumbs[j]).mean() <= limit:
                parent[root(j)] = root(i)

    groups: dict[int, list[str]] = {}
    for i, name in enumerate(names):
        groups.setdefault(root(i), []).append(name)
    return [group for group in groups.values() if len(group) > 1]


def _best_first(names: list[str], features: dict[str, Features]) -> list[str]:
    """The one worth keeping first: most pixels, then sharpest, then name."""
    return sorted(names, key=lambda n: (-features[n].width * features[n].height, -features[n].sharpness, n))


class Scanner:
    """Measures images, remembering results until the file or its crop changes."""

    def __init__(self) -> None:
        self._cache: dict[Path, tuple[tuple[Any, ...], Features]] = {}
        self._lock = threading.Lock()

    def _one(self, item: tuple[str, Path, ImageEditState]) -> tuple[str, Features | None]:
        name, path, state = item
        try:
            key = file_key(path, state)
            with self._lock:
                cached = self._cache.get(path)
            if cached is not None and cached[0] == key:
                return name, cached[1]
            found = analyze(path, state)
        except (OSError, ValueError, Image.DecompressionBombError):
            return name, None
        with self._lock:
            self._cache[path] = (key, found)
        return name, found

    def scan(self, images: list[tuple[str, Path, ImageEditState]], distance: int) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            measured = dict(pool.map(self._one, images))
        features = {name: f for name, f in measured.items() if f is not None}
        excluded = {name for name, _, state in images if state.excluded}
        # Excluded images are already dealt with, so they do not make a group
        groups = duplicate_groups({n: f for n, f in features.items() if n not in excluded}, distance)
        return {
            "images": [
                {"name": name, "width": f.width, "height": f.height, "sharpness": f.sharpness,
                 "excluded": name in excluded}
                for name, f in features.items()
            ],
            "duplicates": [_best_first(group, features) for group in groups],
            "unreadable": [name for name, f in measured.items() if f is None],
        }


def build_curation_router(images: Callable[[], list[tuple[str, Path, ImageEditState]]]) -> APIRouter:
    router = APIRouter()
    scanner = Scanner()

    @router.get("/api/curation/scan")
    def scan(distance: int = Query(8, ge=0, le=20)) -> dict[str, Any]:
        return scanner.scan(images(), distance)

    return router
