from __future__ import annotations

import json
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from pydantic import BaseModel, Field, model_validator

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".bmp", ".tif", ".tiff"}


class CropBox(BaseModel):
    x: float = Field(0.0, ge=0.0, le=1.0)
    y: float = Field(0.0, ge=0.0, le=1.0)
    width: float = Field(1.0, gt=0.0, le=1.0)
    height: float = Field(1.0, gt=0.0, le=1.0)


class ColorAdjustments(BaseModel):
    exposure: float = Field(0.0, ge=-2.0, le=2.0)
    contrast: float = Field(0.0, ge=-1.0, le=1.0)
    gamma: float = Field(1.0, ge=0.2, le=3.0)
    saturation: float = Field(0.0, ge=-1.0, le=1.0)
    temperature: float = Field(0.0, ge=-1.0, le=1.0)
    tint: float = Field(0.0, ge=-1.0, le=1.0)
    highlights: float = Field(0.0, ge=-1.0, le=1.0)
    midtones: float = Field(0.0, ge=-1.0, le=1.0)
    shadows: float = Field(0.0, ge=-1.0, le=1.0)
    apply_to: Literal["all", "foreground"] = "all"

    def is_identity(self) -> bool:
        return (
            abs(self.exposure) < 1e-4
            and abs(self.contrast) < 1e-4
            and abs(self.gamma - 1.0) < 1e-4
            and abs(self.saturation) < 1e-4
            and abs(self.temperature) < 1e-4
            and abs(self.tint) < 1e-4
            and abs(self.highlights) < 1e-4
            and abs(self.midtones) < 1e-4
            and abs(self.shadows) < 1e-4
        )


class ChromaKeySettings(BaseModel):
    enabled: bool = False
    key_color: str = "#00ff00"
    similarity: float = Field(0.28, ge=0.0, le=1.0)
    smoothness: float = Field(0.10, ge=0.0, le=1.0)
    despill: float = Field(0.5, ge=0.0, le=1.0)
    bg_enabled: bool = False
    bg_mode: Literal["transparent", "color", "image"] = "color"
    bg_color: str = "#71717a"
    bg_image: str | None = None
    bg_blur: float = Field(0.0, ge=0.0, le=50.0)
    bg_fit: Literal["cover", "contain", "stretch"] = "cover"
    bg_scale: float = Field(1.0, ge=0.1, le=5.0)
    bg_offset_x: float = Field(0.0, ge=-1.0, le=1.0)
    bg_offset_y: float = Field(0.0, ge=-1.0, le=1.0)
    bg_rotate: float = Field(0.0, ge=-180.0, le=180.0)
    bg_color_adjust: ColorAdjustments = Field(default_factory=ColorAdjustments)

    @model_validator(mode="before")
    @classmethod
    def _backfill_bg_enabled(cls, data: Any) -> Any:
        # Preserve legacy manifests that stored enabled=True without bg_enabled
        if isinstance(data, dict) and "bg_enabled" not in data and data.get("enabled"):
            return {**data, "bg_enabled": True}
        return data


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
    chroma_key: ChromaKeySettings = Field(default_factory=ChromaKeySettings)
    color_adjust: ColorAdjustments = Field(default_factory=ColorAdjustments)
    exported: bool = False
    exported_file: str | None = None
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


def _parse_hex_rgb(hex_color: str, fallback: tuple[int, int, int] = (0, 255, 0)) -> tuple[int, int, int]:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return fallback
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return fallback


def _fit_background_image(
    bg_img: Image.Image,
    target_w: int,
    target_h: int,
    fit: Literal["cover", "contain", "stretch"] = "cover",
    fallback_color: tuple[int, int, int] = (24, 24, 27),
    scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    rotate: float = 0.0,
) -> Image.Image:
    bg = bg_img.convert("RGB")
    bw, bh = bg.size
    if bw <= 0 or bh <= 0:
        return Image.new("RGB", (target_w, target_h), fallback_color)

    has_rotate = abs(rotate) > 1e-3
    has_scale = abs(scale - 1.0) > 1e-3
    has_offset = abs(offset_x) > 1e-4 or abs(offset_y) > 1e-4

    if not (has_rotate or has_scale or has_offset):
        if fit == "stretch":
            return bg.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if fit == "cover":
            s = max(target_w / bw, target_h / bh)
            nw = max(target_w, int(round(bw * s)))
            nh = max(target_h, int(round(bh * s)))
            resized = bg.resize((nw, nh), Image.Resampling.LANCZOS)
            left = (nw - target_w) // 2
            top = (nh - target_h) // 2
            return resized.crop((left, top, left + target_w, top + target_h))
        # contain
        s = min(target_w / bw, target_h / bh)
        nw = max(1, int(round(bw * s)))
        nh = max(1, int(round(bh * s)))
        resized = bg.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), fallback_color)
        canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
        return canvas

    # Apply base fit * user scale in one LANCZOS pass and avoid pre-cropping so
    # pan/zoom/rotate can reveal the full background image.
    if fit == "stretch":
        nw = max(1, int(round(target_w * scale)))
        nh = max(1, int(round(target_h * scale)))
    elif fit == "cover":
        s = max(target_w / bw, target_h / bh) * scale
        nw = max(1, int(round(bw * s)))
        nh = max(1, int(round(bh * s)))
    else:
        s = min(target_w / bw, target_h / bh) * scale
        nw = max(1, int(round(bw * s)))
        nh = max(1, int(round(bh * s)))

    layer = bg.resize((nw, nh), Image.Resampling.LANCZOS)
    if has_rotate:
        # Rotate in RGB directly with fallback_color to avoid dark alpha-fringe halos.
        # Negate angle so positive degrees rotate clockwise (matching UI/CSS).
        layer = layer.rotate(
            -rotate,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=fallback_color,
        )

    canvas = Image.new("RGB", (target_w, target_h), fallback_color)
    paste_x = (target_w - layer.width) // 2 + int(round(offset_x * target_w))
    paste_y = (target_h - layer.height) // 2 + int(round(offset_y * target_h))
    canvas.paste(layer, (paste_x, paste_y))
    return canvas


def _apply_color_adjust_rgb_array(rgb: np.ndarray, adj: ColorAdjustments) -> np.ndarray:
    """Apply relighting/recoloring adjustments to a float32 [0..1] RGB array."""
    if adj.is_identity():
        return rgb
    out = rgb.astype(np.float32, copy=True)

    # 1. Exposure (EV stops)
    if abs(adj.exposure) > 1e-4:
        out *= float(2.0 ** adj.exposure)

    # 2. Shadows, Midtones & Highlights (luma-weighted smooth lift/pull)
    if abs(adj.shadows) > 1e-4 or abs(adj.midtones) > 1e-4 or abs(adj.highlights) > 1e-4:
        luma = np.clip(0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2], 0.0, 1.0)
        if abs(adj.shadows) > 1e-4:
            shadow_w = (1.0 - luma) ** 2
            out += (adj.shadows * 0.35) * shadow_w[..., None]
        if abs(adj.midtones) > 1e-4:
            mid_w = 4.0 * luma * (1.0 - luma)
            out += (adj.midtones * 0.35) * mid_w[..., None]
        if abs(adj.highlights) > 1e-4:
            high_w = luma ** 2
            out += (adj.highlights * 0.35) * high_w[..., None]

    # 3. Contrast around midpoint 0.5
    if abs(adj.contrast) > 1e-4:
        out = (out - 0.5) * (1.0 + adj.contrast) + 0.5

    # 4. Gamma
    if abs(adj.gamma - 1.0) > 1e-4:
        out = np.power(np.clip(out, 0.0, 1.0), 1.0 / max(adj.gamma, 0.05))

    # 5. Temperature (warm/cool) & Tint (magenta/green)
    if abs(adj.temperature) > 1e-4 or abs(adj.tint) > 1e-4:
        r_gain = 1.0 + adj.temperature * 0.25 + adj.tint * 0.12
        g_gain = 1.0 - adj.tint * 0.20
        b_gain = 1.0 - adj.temperature * 0.25 + adj.tint * 0.12
        out[..., 0] *= r_gain
        out[..., 1] *= g_gain
        out[..., 2] *= b_gain

    # 6. Saturation
    if abs(adj.saturation) > 1e-4:
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * (1.0 + adj.saturation)

    return np.clip(out, 0.0, 1.0)


def apply_color_adjustments(img: Image.Image, adj: ColorAdjustments) -> Image.Image:
    if adj.is_identity():
        return img
    has_alpha = img.mode == "RGBA"
    arr = np.asarray(img.convert("RGBA" if has_alpha else "RGB"), dtype=np.float32) / 255.0
    rgb = _apply_color_adjust_rgb_array(arr[..., :3], adj)
    if has_alpha:
        out = np.concatenate([rgb, arr[..., 3:4]], axis=2)
        return Image.fromarray(np.round(out * 255.0).astype(np.uint8), mode="RGBA")
    return Image.fromarray(np.round(rgb * 255.0).astype(np.uint8), mode="RGB")


def apply_chroma_key(
    img: Image.Image,
    ck: ChromaKeySettings,
    output_dir: Path | None = None,
    fg_color_adj: ColorAdjustments | None = None,
) -> Image.Image:
    if not ck.enabled and not ck.bg_enabled:
        return img

    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    r, g, b, src_a = rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3]
    fg_rgb = rgba[..., :3].copy()
    alpha = src_a

    if ck.enabled:
        kr, kg, kb = [c / 255.0 for c in _parse_hex_rgb(ck.key_color, (0, 255, 0))]

        key_sat = max(kr, kg, kb) - min(kr, kg, kb)
        if key_sat >= 0.15:
            # Chroma-space (CbCr) distance handles uneven screen lighting cleanly
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            ky = 0.299 * kr + 0.587 * kg + 0.114 * kb
            kcb = -0.168736 * kr - 0.331264 * kg + 0.5 * kb
            kcr = 0.5 * kr - 0.418688 * kg - 0.081312 * kb
            chroma_dist = np.sqrt((cb - kcb) ** 2 + (cr - kcr) ** 2) / 0.70710678
            dist = chroma_dist + 0.08 * np.abs(y - ky)
        else:
            # Achromatic (white / grey / black) solid backdrop keying
            dist = np.sqrt((r - kr) ** 2 + (g - kg) ** 2 + (b - kb) ** 2) / 1.7320508

        smooth = max(ck.smoothness, 1e-4)
        key_alpha = np.clip((dist - ck.similarity) / smooth, 0.0, 1.0)
        alpha = src_a * key_alpha

        # Despill edges/foreground against key color cast
        if ck.despill > 1e-4 and key_sat >= 0.15:
            d = float(ck.despill)
            if kg >= kr and kg >= kb:
                # Green screen despill
                limit = np.maximum(fg_rgb[..., 0], fg_rgb[..., 2])
                spill = np.maximum(0.0, fg_rgb[..., 1] - limit)
                fg_rgb[..., 1] -= spill * d
            elif kb >= kr and kb >= kg:
                # Blue screen despill
                limit = np.maximum(fg_rgb[..., 0], fg_rgb[..., 1])
                spill = np.maximum(0.0, fg_rgb[..., 2] - limit)
                fg_rgb[..., 2] -= spill * d
            else:
                # Red / magenta screen despill
                if kb > kg * 1.15 and kr > kg * 1.15:
                    # Magenta
                    fg_rgb[..., 0] -= np.maximum(0.0, fg_rgb[..., 0] - fg_rgb[..., 1]) * (d * 0.5)
                    fg_rgb[..., 2] -= np.maximum(0.0, fg_rgb[..., 2] - fg_rgb[..., 1]) * (d * 0.5)
                else:
                    limit = np.maximum(fg_rgb[..., 1], fg_rgb[..., 2])
                    spill = np.maximum(0.0, fg_rgb[..., 0] - limit)
                    fg_rgb[..., 0] -= spill * d
            fg_rgb = np.clip(fg_rgb, 0.0, 1.0)

    # Relight foreground before compositing if requested
    if fg_color_adj is not None and not fg_color_adj.is_identity():
        fg_rgb = _apply_color_adjust_rgb_array(fg_rgb, fg_color_adj)

    if not ck.bg_enabled or ck.bg_mode == "transparent":
        out_rgba = np.concatenate([fg_rgb, alpha[..., None]], axis=2)
        return Image.fromarray(np.round(out_rgba * 255.0).astype(np.uint8), mode="RGBA")

    h, w = fg_rgb.shape[:2]
    bg_rgb_tuple = _parse_hex_rgb(ck.bg_color, (113, 113, 122))
    bg_arr: np.ndarray | None = None

    if ck.bg_mode == "image" and ck.bg_image and output_dir is not None:
        bg_root = (output_dir / ".bg_cache").resolve()
        bg_path = (output_dir / ck.bg_image).resolve()
        if bg_path.is_relative_to(bg_root) and bg_path.is_file():
            try:
                bg_pil = load_oriented_image(bg_path)
                bg_pil = _fit_background_image(
                    bg_pil,
                    w,
                    h,
                    fit=ck.bg_fit,
                    fallback_color=bg_rgb_tuple,
                    scale=ck.bg_scale,
                    offset_x=ck.bg_offset_x,
                    offset_y=ck.bg_offset_y,
                    rotate=ck.bg_rotate,
                )
                if ck.bg_blur > 0.1:
                    bg_pil = bg_pil.filter(ImageFilter.GaussianBlur(radius=float(ck.bg_blur)))
                bg_arr = np.asarray(bg_pil, dtype=np.float32) / 255.0
                if not ck.bg_color_adjust.is_identity():
                    bg_arr = _apply_color_adjust_rgb_array(bg_arr, ck.bg_color_adjust)
            except Exception:
                bg_arr = None

    if bg_arr is None:
        bg_arr = np.empty((h, w, 3), dtype=np.float32)
        bg_arr[..., 0] = bg_rgb_tuple[0] / 255.0
        bg_arr[..., 1] = bg_rgb_tuple[1] / 255.0
        bg_arr[..., 2] = bg_rgb_tuple[2] / 255.0

    comp = fg_rgb * alpha[..., None] + bg_arr * (1.0 - alpha[..., None])
    return Image.fromarray(np.round(np.clip(comp, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def apply_visual_effects(
    img: Image.Image,
    state: ImageEditState,
    output_dir: Path | None = None,
) -> Image.Image:
    out = img
    if state.chroma_key.enabled or state.chroma_key.bg_enabled:
        fg_adj = state.color_adjust if state.color_adjust.apply_to == "foreground" else None
        out = apply_chroma_key(out, state.chroma_key, output_dir=output_dir, fg_color_adj=fg_adj)
        if state.color_adjust.apply_to == "all" and not state.color_adjust.is_identity():
            out = apply_color_adjustments(out, state.color_adjust)
    elif not state.color_adjust.is_identity():
        out = apply_color_adjustments(out, state.color_adjust)
    return out


def apply_edits(
    img: Image.Image,
    state: ImageEditState,
    allow_ai_upscale: bool = True,
    output_dir: Path | None = None,
) -> Image.Image:
    out = apply_visual_effects(img, state, output_dir=output_dir)
    out = apply_orientation(out, state)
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
    output_dir: Path | None = None,
    apply_effects: bool = True,
) -> bytes:
    img = load_oriented_image(path)
    if state is not None:
        if apply_effects:
            img = apply_visual_effects(img, state, output_dir=output_dir)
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


EXPORT_SUBDIR = "export"


def export_dir(output_dir: Path) -> Path:
    return output_dir / EXPORT_SUBDIR


def expected_export_path(
    source_path: Path,
    output_dir: Path,
    state: ImageEditState,
    rel_dir: Path | None = None,
    override_stem: str | None = None,
) -> Path:
    exp_root = export_dir(output_dir)
    target_dir = (exp_root / rel_dir) if rel_dir and str(rel_dir) != "." else exp_root
    stem = (
        sanitize_export_stem(override_stem)
        or sanitize_export_stem(state.export_stem)
        or source_path.stem
    )
    return target_dir / f"{stem}.{state.output_format}"


def is_actually_exported(
    source_path: Path,
    output_dir: Path,
    state: ImageEditState,
    rel_dir: Path | None = None,
) -> bool:
    exp_root = export_dir(output_dir).resolve()
    if state.exported_file:
        cand = (output_dir / state.exported_file).resolve()
        return cand.is_relative_to(exp_root) and cand.is_file()
    return expected_export_path(source_path, output_dir, state, rel_dir=rel_dir).resolve().is_file()


def resolve_inpaint_path(output_dir: Path, inpainted_file: str | None) -> Path | None:
    if not inpainted_file:
        return None
    inpaint_root = (output_dir / ".inpaint_cache").resolve()
    candidate = (output_dir / inpainted_file).resolve()
    if candidate.is_relative_to(inpaint_root) and candidate.is_file():
        return candidate
    return None


ExportMode = Literal["all", "images", "tags"]


def export_image(
    source_path: Path,
    output_dir: Path,
    state: ImageEditState,
    rel_dir: Path | None = None,
    override_stem: str | None = None,
    mode: ExportMode = "all",
) -> tuple[Path | None, Path | None, tuple[int, int] | None]:
    out_img_path = expected_export_path(
        source_path,
        output_dir,
        state,
        rel_dir=rel_dir,
        override_stem=override_stem,
    )
    target_dir = out_img_path.parent
    caption_text = state.caption.strip()

    if mode == "tags":
        if not caption_text:
            return None, None, None
        target_dir.mkdir(parents=True, exist_ok=True)
        caption_path = target_dir / f"{out_img_path.stem}.txt"
        caption_path.write_text(caption_text, encoding="utf-8")
        return None, caption_path, None

    target_dir.mkdir(parents=True, exist_ok=True)
    base_path = resolve_inpaint_path(output_dir, state.inpainted_file) or source_path

    img = load_oriented_image(base_path)
    processed = apply_edits(img, state, output_dir=output_dir)

    ext = state.output_format
    if ext == "jpg":
        if processed.mode == "RGBA":
            processed = processed.convert("RGB")
        processed.save(out_img_path, format="JPEG", quality=95, subsampling=0)
    elif ext == "webp":
        processed.save(out_img_path, format="WEBP", quality=95)
    else:
        processed.save(out_img_path, format="PNG")

    caption_path: Path | None = None
    if mode == "all" and caption_text:
        caption_path = target_dir / f"{out_img_path.stem}.txt"
        caption_path.write_text(caption_text, encoding="utf-8")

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

