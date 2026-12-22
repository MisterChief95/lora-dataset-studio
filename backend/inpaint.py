from __future__ import annotations

import base64
import gc
import io
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from gpu import model_lock
from image_ops import ImageEditState

InpaintMethod = Literal["opencv_telea", "opencv_ns", "lama", "sdxl"]

LAMA_ONNX_REPO = "Carve/LaMa-ONNX"
LAMA_ONNX_FILE = "lama_fp32.onnx"
SDXL_INPAINT_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"


class InpaintService:
    def __init__(self) -> None:
        self._lama: object | None = None
        self._sdxl: object | None = None

    @property
    def loaded_models(self) -> list[str]:
        names: list[str] = []
        if self._lama is not None:
            names.append("big-lama")
        if self._sdxl is not None:
            names.append(SDXL_INPAINT_ID)
        return names

    def unload(self) -> list[str]:
        with model_lock:
            unloaded = self.loaded_models
            self._lama = None
            self._sdxl = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return unloaded

    def decode_mask(
        self,
        mask_png_base64: str,
        target_size: tuple[int, int],
        state: ImageEditState,
        max_bytes: int = 50 * 1024 * 1024,
    ) -> Image.Image:
        b64 = (mask_png_base64.split(",", 1)[1] if "," in mask_png_base64 else mask_png_base64).strip()
        if len(b64) > (max_bytes * 4) // 3 + 4:
            raise ValueError("Mask payload exceeds maximum allowed size.")
        raw = base64.b64decode(b64)
        if len(raw) > max_bytes:
            raise ValueError("Mask payload exceeds maximum allowed size.")
        mask = Image.open(io.BytesIO(raw)).convert("L")

        # Undo frontend display orientation so mask aligns with native base image pixels
        if abs(state.straighten) > 1e-3:
            mask = mask.rotate(state.straighten, resample=Image.Resampling.NEAREST, expand=False)
        if state.flip_v:
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if state.flip_h:
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if state.rotate90 == 90:
            mask = mask.transpose(Image.Transpose.ROTATE_90)
        elif state.rotate90 == 180:
            mask = mask.transpose(Image.Transpose.ROTATE_180)
        elif state.rotate90 == 270:
            mask = mask.transpose(Image.Transpose.ROTATE_270)

        if mask.size != target_size:
            mask = mask.resize(target_size, Image.Resampling.NEAREST)

        arr = (np.array(mask) > 127).astype(np.uint8) * 255
        return Image.fromarray(arr, mode="L")

    def run(
        self,
        image: Image.Image,
        mask: Image.Image,
        method: InpaintMethod = "opencv_telea",
        radius: int = 5,
        prompt: str = "",
    ) -> Image.Image:
        rgb = image.convert("RGB")
        if method in ("opencv_telea", "opencv_ns"):
            result = self._run_opencv(rgb, mask, method, radius)
        elif method == "lama":
            with model_lock:
                result = self._run_lama(rgb, mask)
        elif method == "sdxl":
            with model_lock:
                result = self._run_sdxl(rgb, mask, prompt)
        else:
            raise ValueError(f"Unsupported inpaint method: {method}")
        if image.mode == "RGBA":
            result.putalpha(image.getchannel("A"))
        return result

    def _run_opencv(
        self,
        rgb: Image.Image,
        mask: Image.Image,
        method: Literal["opencv_telea", "opencv_ns"],
        radius: int,
    ) -> Image.Image:
        img_bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        mask_arr = (np.array(mask) > 127).astype(np.uint8) * 255
        flag = cv2.INPAINT_TELEA if method == "opencv_telea" else cv2.INPAINT_NS
        inpainted = cv2.inpaint(img_bgr, mask_arr, inpaintRadius=max(1, int(radius)), flags=flag)
        return Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))

    def _get_lama(self):
        if self._lama is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=LAMA_ONNX_REPO, filename=LAMA_ONNX_FILE)
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            session = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])
            self._lama = session
        return self._lama

    def _run_lama(self, rgb: Image.Image, mask: Image.Image) -> Image.Image:
        session = self._get_lama()
        img_np = np.array(rgb)
        mask_np = (np.array(mask) > 127).astype(np.uint8) * 255
        ys, xs = np.where(mask_np > 0)
        if len(xs) == 0:
            return rgb

        orig_h, orig_w = img_np.shape[:2]
        # Crop a generous context window around the mask so 512x512 inference stays sharp on high-res images
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        pad = max(128, int(max(bw, bh) * 0.75))
        cx0 = max(0, x0 - pad)
        cy0 = max(0, y0 - pad)
        cx1 = min(orig_w, x1 + pad)
        cy1 = min(orig_h, y1 + pad)

        crop_rgb = rgb.crop((cx0, cy0, cx1, cy1))
        crop_mask = Image.fromarray(mask_np[cy0:cy1, cx0:cx1], mode="L")
        cw, ch = crop_rgb.size

        img_512 = np.array(crop_rgb.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        mask_512 = (
            np.array(crop_mask.resize((512, 512), Image.Resampling.NEAREST), dtype=np.float32) > 127
        ).astype(np.float32)

        img_t = np.transpose(img_512, (2, 0, 1))[None, ...]  # (1, 3, 512, 512)
        mask_t = mask_512[None, None, ...]                   # (1, 1, 512, 512)

        inputs = session.get_inputs()
        feed = {inputs[0].name: img_t, inputs[1].name: mask_t}
        out = session.run(None, feed)[0][0]  # (3, 512, 512)
        out = np.transpose(out, (1, 2, 0))
        if float(out.max()) <= 1.5:
            out = out * 255.0
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        patch = Image.fromarray(out_u8).resize((cw, ch), Image.Resampling.LANCZOS)

        # Composite strictly inside the mask so unmasked pixels remain untouched
        result = rgb.copy()
        result.paste(patch, (cx0, cy0), mask=crop_mask)
        return result

    def _get_sdxl(self):
        import torch
        from diffusers import AutoPipelineForInpainting

        if self._sdxl is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            pipe = AutoPipelineForInpainting.from_pretrained(
                SDXL_INPAINT_ID,
                torch_dtype=dtype,
                variant="fp16" if device == "cuda" else None,
            )
            pipe = pipe.to(device)
            self._sdxl = pipe
        return self._sdxl

    def _run_sdxl(self, rgb: Image.Image, mask: Image.Image, prompt: str) -> Image.Image:
        pipe = self._get_sdxl()
        orig_w, orig_h = rgb.size

        # Scale working resolution near 1024px (multiple of 8) for SDXL stability
        scale = min(1.0, 1024.0 / max(orig_w, orig_h))
        work_w = max(64, int(round((orig_w * scale) / 8)) * 8)
        work_h = max(64, int(round((orig_h * scale) / 8)) * 8)

        img_in = rgb.resize((work_w, work_h), Image.Resampling.LANCZOS)
        mask_in = mask.resize((work_w, work_h), Image.Resampling.NEAREST)

        result = pipe(
            prompt=prompt.strip() or "seamless natural background, high quality, detailed",
            image=img_in,
            mask_image=mask_in,
            width=work_w,
            height=work_h,
            num_inference_steps=25,
            strength=0.95,
        ).images[0]

        result = result.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        # Composite strictly inside the mask so unmasked regions remain untouched
        return Image.composite(result, rgb, mask)


inpaint_service = InpaintService()
