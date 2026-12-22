from __future__ import annotations

import gc
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from gpu import model_lock

UpscalePreset = Literal["4x-ultrasharp", "4x-nmkd-siax", "realesrgan-x4plus", "custom"]

PRESET_REPOS: dict[str, tuple[str, str]] = {
    "4x-ultrasharp": ("lokCX/4x-Ultrasharp", "4x-UltraSharp.pth"),
    "4x-nmkd-siax": ("gemasai/4x_NMKD-Siax_200k", "4x_NMKD-Siax_200k.pth"),
    "realesrgan-x4plus": ("lllyasviel/Annotators", "RealESRGAN_x4plus.pth"),
}


class UpscaleService:
    def __init__(self) -> None:
        self._model_key: str | None = None
        self._model: object | None = None
        self._device: object | None = None

    @property
    def loaded_models(self) -> list[str]:
        return [f"spandrel:{Path(self._model_key).name}"] if self._model is not None and self._model_key else []

    def unload(self) -> list[str]:
        with model_lock:
            return self._unload()

    def _unload(self) -> list[str]:
        unloaded = self.loaded_models
        self._model = None
        self._model_key = None
        self._device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return unloaded

    def _resolve_model_path(self, preset: UpscalePreset, custom_path: str | None) -> tuple[str, Path]:
        if preset == "custom":
            if not custom_path or not custom_path.strip():
                raise ValueError("Custom upscaler selected, but no model file path was provided.")
            p = Path(custom_path.strip()).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Upscaler model file not found: {p}")
            return str(p), p

        repo_id, filename = PRESET_REPOS[preset]
        from huggingface_hub import hf_hub_download

        local = Path(hf_hub_download(repo_id=repo_id, filename=filename))
        return preset, local

    def _get_model(self, preset: UpscalePreset, custom_path: str | None):
        import spandrel
        import torch

        key, path = self._resolve_model_path(preset, custom_path)
        if self._model is not None and self._model_key == key:
            return self._model, self._device

        # Unload any previously loaded upscaler before loading a different one
        self.unload()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        descriptor = spandrel.ModelLoader(device=device).load_from_file(str(path))
        if not isinstance(descriptor, spandrel.ImageModelDescriptor):
            raise ValueError(f"Loaded spandrel model is not an image-to-image upscaler: {path.name}")
        descriptor.eval()
        if device.type == "cuda" and descriptor.supports_half:
            descriptor.model.half()

        self._model = descriptor
        self._model_key = key
        self._device = device
        return self._model, self._device

    def upscale(
        self,
        image: Image.Image,
        preset: UpscalePreset = "4x-ultrasharp",
        custom_path: str | None = None,
        tile_size: int = 512,
        overlap: int = 32,
    ) -> Image.Image:
        with model_lock:
            return self._upscale(image, preset, custom_path, tile_size, overlap)

    def _upscale(
        self,
        image: Image.Image,
        preset: UpscalePreset,
        custom_path: str | None,
        tile_size: int,
        overlap: int,
    ) -> Image.Image:
        import torch

        descriptor, device = self._get_model(preset, custom_path)
        scale = descriptor.scale
        use_half = device.type == "cuda" and descriptor.supports_half

        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        if use_half:
            img_t = img_t.half()

        _, _, h, w = img_t.shape
        if h <= tile_size and w <= tile_size:
            with torch.inference_mode():
                out_t = descriptor(img_t)
        else:
            out_t = self._run_tiled(descriptor, img_t, scale, tile_size, overlap)

        out_np = (
            out_t[0]
            .float()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .permute(1, 2, 0)
            .byte()
            .cpu()
            .numpy()
        )
        result = Image.fromarray(out_np)
        if image.mode == "RGBA":
            result.putalpha(image.getchannel("A").resize(result.size, Image.Resampling.LANCZOS))
        return result

    def _run_tiled(self, descriptor, img_t, scale: int, tile_size: int, overlap: int):
        import torch

        b, c, h, w = img_t.shape
        # Accumulate in system RAM: the 4x output of a large image does not fit in VRAM
        out = torch.zeros((b, c, h * scale, w * scale), dtype=torch.float32)
        weight = torch.zeros((b, 1, h * scale, w * scale), dtype=torch.float32)

        stride = max(64, tile_size - overlap)
        ys = list(range(0, max(1, h - tile_size + 1), stride))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))
        xs = list(range(0, max(1, w - tile_size + 1), stride))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))

        with torch.inference_mode():
            for y in ys:
                y_end = min(h, y + tile_size)
                for x in xs:
                    x_end = min(w, x + tile_size)
                    tile = img_t[:, :, y:y_end, x:x_end]
                    pred = descriptor(tile).float().cpu()
                    out[:, :, y * scale : y_end * scale, x * scale : x_end * scale] += pred
                    weight[:, :, y * scale : y_end * scale, x * scale : x_end * scale] += 1.0

        return out / weight.clamp(min=1.0)


upscale_service = UpscaleService()
