"""Model background removal (rembg). Mattes are computed on the base image and cached in .matte_cache/."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path

from PIL import Image

from gpu import model_lock


def matte_rel(output_dir: Path, rel: str, model: str, base_path: Path) -> str:
    """Cache entry for `rel` under `model`. Changes whenever the base image (source or inpaint) does."""
    stat = base_path.stat()
    base = base_path.relative_to(output_dir).as_posix() if base_path.is_relative_to(output_dir) else ""
    sig = hashlib.sha1(f"{base}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()[:10]
    return f".matte_cache/{rel}.{model}.{sig}.png"


class MattingService:
    def __init__(self) -> None:
        self._session: tuple[str, object] | None = None

    @property
    def loaded_models(self) -> list[str]:
        return [self._session[0]] if self._session else []

    def unload(self) -> list[str]:
        with model_lock:
            unloaded = self.loaded_models
            self._session = None
        gc.collect()
        return unloaded

    def run(self, image: Image.Image, model: str) -> Image.Image:
        """Grayscale foreground matte, same size as `image`."""
        with model_lock:
            import rembg  # slow import (numba), so only when first used

            if self._session is None or self._session[0] != model:
                self._session = None
                # SDXL plus BiRefNet can exceed VRAM. Captioners stay: a caption batch would reload them per image
                from inpaint import inpaint_service

                inpaint_service.unload()
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._session = (model, rembg.new_session(model, providers=providers))
            # Always pass the session: without one, rembg silently picks and downloads its own default model
            return rembg.remove(image.convert("RGB"), session=self._session[1], only_mask=True).convert("L")


matting_service = MattingService()
