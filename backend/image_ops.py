from __future__ import annotations

import json
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps
import numpy as np
from pydantic import BaseModel, Field

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".bmp", ".tif", ".tiff"}


class CropBox(BaseModel):
    x: float = Field(0.0, ge=0.0, le=1.0)
    y: float = Field(0.0, ge=0.0, le=1.0)
    width: float = Field(1.0, gt=0.0, le=1.0)
    height: float = Field(1.0, gt=0.0, le=1.0)


class ImageEditState(BaseModel):
    crop: CropBox | None = None
    rotate90: Literal[0, 90, 180, 270] = 0
    straighten: float = Field(0.0, ge=-45.0, le=45.0)
    flip_h: bool = False
    flip_v: bool = False
    target_mp: float | None = Field(1.0, gt=0.0, le=25.0)
    round_to: Literal[8, 16, 32, 64] = 64
    upscaler: Literal["lanczos", "spandrel"] = "lanczos"
    upscale_preset: Literal["4x-ultrasharp", "4x-nmkd-siax", "realesrgan-x4plus", "custom"] = (
        "4x-ultrasharp"
    )
    upscale_model_path: str = ""
    output_format: Literal["png", "jpg", "webp"] = "png"
    export_stem: str | None = None
    caption: str = ""
    inpainted_file: str | None = None
    exported: bool = False
    excluded: bool = False


def list_images(workspace_dir: Path, exclude_dir: Path | None = None) -> list[Path]:
    if not workspace_dir.is_dir():
        return []
    ws_resolved = workspace_dir.resolve()
    excl_resolved = exclude_dir.resolve() if exclude_dir is not None else None
    found: list[Path] = []

    def _walk(directory: Path) -> None:
        for entry in directory.iterdir():
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if excl_resolved is not None and entry.resolve() == excl_resolved:
                    continue
                _walk(entry)
            elif entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                found.append(entry)

    _walk(ws_resolved)
    return sorted(found, key=lambda p: p.relative_to(ws_resolved).as_posix().lower())


def load_oriented_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB") if oriented.mode not in ("RGB", "RGBA") else oriented.copy()


def get_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        w, h = img.size
        exif = img.getexif()
        orientation = exif.get(274, 1) if exif else 1
        if orientation in (5, 6, 7, 8):
            return h, w
        return w, h


def compute_target_dimensions(
    width: int,
    height: int,
    target_mp: float | None,
    round_to: int = 64,
) -> tuple[int, int]:
    if target_mp is None or target_mp <= 0:
        return width, height
    aspect = width / max(height, 1)
    target_pixels = target_mp * 1_000_000.0
    raw_w = math.sqrt(target_pixels * aspect)
    raw_h = raw_w / max(aspect, 1e-6)
    new_w = max(round_to, int(round(raw_w / round_to)) * round_to)
    new_h = max(round_to, int(round(raw_h / round_to)) * round_to)
    return new_w, new_h


def apply_orientation(img: Image.Image, state: ImageEditState) -> Image.Image:
    out = img
    if state.rotate90 == 90:
        out = out.transpose(Image.Transpose.ROTATE_270)
    elif state.rotate90 == 180:
        out = out.transpose(Image.Transpose.ROTATE_180)
    elif state.rotate90 == 270:
        out = out.transpose(Image.Transpose.ROTATE_90)

    if state.flip_h:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if state.flip_v:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    if abs(state.straighten) > 1e-3:
        # Pillow rotates counter-clockwise for positive angles; UI/Konva is clockwise.
        out = out.rotate(-state.straighten, resample=Image.Resampling.BICUBIC, expand=False)
    return out


def apply_edits(
    img: Image.Image,
    state: ImageEditState,
    allow_ai_upscale: bool = True,
) -> Image.Image:
    out = apply_orientation(img, state)
    eff_w, eff_h = out.size

    if state.crop is not None:
        left = max(0, min(eff_w - 1, round(state.crop.x * eff_w)))
        top = max(0, min(eff_h - 1, round(state.crop.y * eff_h)))
        right = max(left + 1, min(eff_w, round((state.crop.x + state.crop.width) * eff_w)))
        bottom = max(top + 1, min(eff_h, round((state.crop.y + state.crop.height) * eff_h)))
        out = out.crop((left, top, right, bottom))

    if state.target_mp is not None:
        new_w, new_h = compute_target_dimensions(out.width, out.height, state.target_mp, state.round_to)
        needs_upscale = new_w > out.width or new_h > out.height
        if allow_ai_upscale and needs_upscale and state.upscaler == "spandrel":
            from upscaler import upscale_service

            out = upscale_service.upscale(
                out,
                preset=state.upscale_preset,
                custom_path=state.upscale_model_path or None,
            )
        if (new_w, new_h) != out.size:
            out = out.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return out


def render_thumbnail_bytes(
    path: Path,
    max_size: int = 320,
    state: ImageEditState | None = None,
    quality: int = 82,
) -> bytes:
    img = load_oriented_image(path)
    if state is not None:
        img = apply_orientation(img, state)
        if state.crop is not None:
            eff_w, eff_h = img.size
            left = max(0, min(eff_w - 1, round(state.crop.x * eff_w)))
            top = max(0, min(eff_h - 1, round(state.crop.y * eff_h)))
            right = max(left + 1, min(eff_w, round((state.crop.x + state.crop.width) * eff_w)))
            bottom = max(top + 1, min(eff_h, round((state.crop.y + state.crop.height) * eff_h)))
            img = img.crop((left, top, right, bottom))
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (24, 24, 27))
        bg.paste(img, mask=img.split()[3])
        img = bg
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def sanitize_export_stem(stem: str | None) -> str | None:
    if not stem:
        return None
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip(". \t\r\n")
    return cleaned or None


def format_auto_export_stem(index: int, total: int, prefix: str = "") -> str:
    width = max(2, len(str(max(1, total))))
    num = str(index).zfill(width)
    clean_prefix = sanitize_export_stem(prefix) or ""
    if not clean_prefix:
        return num
    sep = "" if clean_prefix.endswith(("_", "-")) else "_"
    return f"{clean_prefix}{sep}{num}"


def export_image(
    source_path: Path,
    output_dir: Path,
    state: ImageEditState,
    rel_dir: Path | None = None,
    override_stem: str | None = None,
) -> tuple[Path, Path | None, tuple[int, int]]:
    target_dir = (output_dir / rel_dir) if rel_dir and str(rel_dir) != "." else output_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    base_path = source_path
    if state.inpainted_file:
        candidate = output_dir / state.inpainted_file
        if candidate.is_file():
            base_path = candidate

    img = load_oriented_image(base_path)
    processed = apply_edits(img, state)

    stem = (
        sanitize_export_stem(override_stem)
        or sanitize_export_stem(state.export_stem)
        or source_path.stem
    )
    ext = state.output_format
    out_img_path = target_dir / f"{stem}.{ext}"
    if ext == "jpg":
        if processed.mode == "RGBA":
            processed = processed.convert("RGB")
        processed.save(out_img_path, format="JPEG", quality=95, subsampling=0)
    elif ext == "webp":
        processed.save(out_img_path, format="WEBP", quality=95)
    else:
        processed.save(out_img_path, format="PNG")

    caption_path: Path | None = None
    if state.caption.strip():
        caption_path = target_dir / f"{stem}.txt"
        caption_path.write_text(state.caption.strip(), encoding="utf-8")

    return out_img_path, caption_path, processed.size


def manifest_path(output_dir: Path) -> Path:
    return output_dir / ".studio_manifest.json"


def load_manifest(output_dir: Path) -> dict[str, ImageEditState]:
    path = manifest_path(output_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {k: ImageEditState.model_validate(v) for k, v in raw.items()}
    except Exception:
        return {}


def save_manifest(output_dir: Path, states: dict[str, ImageEditState]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: v.model_dump() for k, v in states.items()}
    manifest_path(output_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def inset_crop_box(
    eff_w: int,
    eff_h: int,
    top: float = 0.0,
    right: float = 0.0,
    bottom: float = 0.0,
    left: float = 0.0,
    unit: Literal["px", "pct"] = "px",
) -> CropBox:
    if unit == "px":
        nx = left / max(eff_w, 1)
        ny = top / max(eff_h, 1)
        nr = right / max(eff_w, 1)
        nb = bottom / max(eff_h, 1)
    else:
        nx = left / 100.0
        ny = top / 100.0
        nr = right / 100.0
        nb = bottom / 100.0

    nx = max(0.0, min(0.49, nx))
    ny = max(0.0, min(0.49, ny))
    nw = max(0.02, min(1.0 - nx, 1.0 - nx - max(0.0, nr)))
    nh = max(0.02, min(1.0 - ny, 1.0 - ny - max(0.0, nb)))
    return CropBox(x=nx, y=ny, width=nw, height=nh)


def detect_solid_border_crop(img: Image.Image, tolerance: int = 12) -> CropBox | None:
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.int16)
    h, w = arr.shape[:2]
    if h < 4 or w < 4:
        return None

    corners = np.array([arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]])
    border_color = np.median(corners, axis=0)
    non_border = np.max(np.abs(arr - border_color), axis=2) > tolerance

    ys, xs = np.where(non_border)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
        return None
    if (x1 - x0) < max(4, int(w * 0.05)) or (y1 - y0) < max(4, int(h * 0.05)):
        return None

    return CropBox(
        x=x0 / w,
        y=y0 / h,
        width=(x1 - x0) / w,
        height=(y1 - y0) / h,
    )

