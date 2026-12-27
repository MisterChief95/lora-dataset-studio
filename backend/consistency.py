"""Character consistency: how much each image looks like the rest of the set, using DINOv2.

The model runs in a background job, which frees the GPU first and holds it until done. It is
loaded for the job and dropped afterwards. Embeddings are kept in memory, so choosing other
reference images rescores without running the model again.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from PIL import Image, ImageOps

from curation import cropped_region, file_key
from gpu import free_vram
from image_ops import ImageEditState, load_oriented_image
from jobs import JobContext, JobManager

MODEL_REPO = "facebook/dinov2-base"  # Apache-2.0
INPUT_SIDE = 224
BATCH = 16
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

Images = list[tuple[str, Path, ImageEditState]]
Embed = Callable[[np.ndarray], np.ndarray]


def prepare(path: Path, state: ImageEditState) -> np.ndarray:
    """One model input, 3 x side x side. Padded to a square, so nothing at the edges is cut off."""
    image = cropped_region(load_oriented_image(path).convert("RGB"), state)
    image = ImageOps.pad(image, (INPUT_SIDE, INPUT_SIDE), Image.Resampling.BICUBIC, color=(124, 116, 104))
    pixels = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return pixels.transpose(2, 0, 1)


def load_dinov2() -> Embed:
    import torch
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(MODEL_REPO).to(device).eval()

    def embed(batch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            output = model(pixel_values=torch.from_numpy(batch).to(device))
        return output.pooler_output.float().cpu().numpy()

    return embed


def similarity_scores(vectors: dict[str, np.ndarray], references: list[str]) -> dict[str, float]:
    """Cosine similarity per image: to the closest reference, or else the mean over all the others."""
    if not vectors:
        return {}
    names = list(vectors)
    unit = np.stack([vectors[n] / max(float(np.linalg.norm(vectors[n])), 1e-12) for n in names])
    chosen = [names.index(n) for n in references if n in vectors]
    if chosen:
        alike = unit @ unit[chosen].T
        for column, row in enumerate(chosen):
            alike[row, column] = -np.inf if len(chosen) > 1 else 1.0  # not its own reference
        scores = alike.max(axis=1)
    elif len(names) > 1:
        alike = unit @ unit.T
        scores = (alike.sum(axis=1) - alike.diagonal()) / (len(names) - 1)
    else:
        scores = np.ones(1)
    return {name: round(float(score), 4) for name, score in zip(names, scores, strict=True)}


class Consistency:
    def __init__(self, load: Callable[[], Embed] = load_dinov2) -> None:
        self._load = load
        self._cache: dict[Path, tuple[tuple[Any, ...], np.ndarray]] = {}
        self._lock = threading.Lock()

    def _cached(self, path: Path, state: ImageEditState) -> np.ndarray | None:
        try:
            key = file_key(path, state)
        except OSError:
            return None
        with self._lock:
            found = self._cache.get(path)
        return found[1] if found is not None and found[0] == key else None

    def run(self, ctx: JobContext, images: Images) -> None:
        todo = [item for item in images if self._cached(item[1], item[2]) is None]
        ctx.set_progress(done=0, total=len(todo))
        if not todo:
            return
        ctx.log(f"Loading {MODEL_REPO} (downloaded on first use)")
        embed = self._load()
        try:
            for start in range(0, len(todo), BATCH):
                ctx.check_cancelled()
                inputs, kept = [], []
                for name, path, state in todo[start : start + BATCH]:
                    try:
                        key = file_key(path, state)
                        inputs.append(prepare(path, state))
                        kept.append((path, key))
                    except (OSError, ValueError, Image.DecompressionBombError) as error:
                        ctx.log(f"Skipped {name}: {error}")
                if inputs:
                    vectors = embed(np.stack(inputs))
                    with self._lock:
                        for (path, key), vector in zip(kept, vectors, strict=True):
                            self._cache[path] = (key, vector)
                ctx.set_progress(done=min(start + BATCH, len(todo)))
                ctx.log(f"{min(start + BATCH, len(todo))}/{len(todo)} images")
        finally:
            del embed
            free_vram()

    def report(self, images: Images, references: list[str]) -> dict[str, Any]:
        """Scores for the images already embedded; `missing` counts those that still need the model."""
        included = [item for item in images if not item[2].excluded]
        vectors = {name: v for name, path, state in included if (v := self._cached(path, state)) is not None}
        return {
            "scores": similarity_scores(vectors, references),
            "missing": len(included) - len(vectors),
        }


def build_consistency_router(
    jobs: JobManager, images: Callable[[], Images], service: Consistency | None = None
) -> APIRouter:
    router = APIRouter()
    service = service or Consistency()

    @router.post("/api/curation/consistency")
    def start() -> dict[str, Any]:
        included = [item for item in images() if not item[2].excluded]
        if len(included) < 2:
            raise HTTPException(400, "At least two images are needed to compare.")
        job = jobs.submit("consistency", "Character consistency", lambda ctx: service.run(ctx, included))
        return {"job_id": job.id}

    @router.get("/api/curation/consistency")
    def scores(reference: Annotated[list[str] | None, Query()] = None) -> dict[str, Any]:
        return service.report(images(), reference or [])

    return router
