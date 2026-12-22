from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypedDict
from urllib.parse import quote

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent
from pydantic import Field


class CropInput(TypedDict):
    x: float
    y: float
    width: float
    height: float


class StudioBackend(Protocol):
    def list_projects(self) -> dict[str, Any]: ...
    def open_workspace(self, workspace_dir: str, output_dir: str | None = None) -> dict[str, Any]: ...
    def get_workspace(
        self,
        *,
        include_excluded: bool = False,
        subfolder: str | None = None,
        has_tag: str | None = None,
        missing_caption: bool = False,
        has_mask: bool | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]: ...
    def get_tag_summary(
        self,
        *,
        include_excluded: bool = False,
        min_count: int = 1,
        limit: int = 200,
        include_images: bool = True,
    ) -> dict[str, Any]: ...
    def get_image_info_and_preview(
        self,
        name: str,
        max_size: int = 1024,
        apply_effects: bool = True,
        show_mask: bool = False,
    ) -> tuple[dict[str, Any], bytes]: ...
    def list_backgrounds(self) -> dict[str, Any]: ...
    def add_background_from_file(self, file_path: str) -> dict[str, Any]: ...
    def patch_visual_effects(
        self,
        name: str,
        *,
        color_adjust: dict[str, Any] | None = None,
        chroma_key: dict[str, Any] | None = None,
        bg_color_adjust: dict[str, Any] | None = None,
        reset_color: bool = False,
        reset_chroma_key: bool = False,
        reset_bg_color: bool = False,
    ) -> dict[str, Any]: ...
    def bulk_update_visual_effects(
        self,
        *,
        names: list[str] | None = None,
        color_adjust: dict[str, Any] | None = None,
        chroma_key: dict[str, Any] | None = None,
        bg_color_adjust: dict[str, Any] | None = None,
        reset_color: bool = False,
        reset_chroma_key: bool = False,
        reset_bg_color: bool = False,
    ) -> dict[str, Any]: ...
    def patch_transform(
        self,
        name: str,
        *,
        crop: dict[str, float] | None = None,
        clear_crop: bool = False,
        rotate90: Literal[0, 90, 180, 270] | None = None,
        straighten: float | None = None,
        flip_h: bool | None = None,
        flip_v: bool | None = None,
        reset_transform: bool = False,
    ) -> dict[str, Any]: ...
    def export_images(
        self,
        *,
        names: list[str] | None = None,
        auto_rename: bool = False,
        rename_prefix: str = "",
        mode: Literal["all", "images", "tags", "masks"] = "all",
        mask_suffix: str | None = None,
    ) -> dict[str, Any]: ...
    def update_training_mask(
        self,
        name: str,
        *,
        shapes: list[dict[str, Any]] | None = None,
        base: Literal["white", "black", "existing"] = "white",
        file_path: str | None = None,
        mask_png_base64: str | None = None,
        space: Literal["source", "post_orientation", "post_crop"] | None = None,
        mask_feather: float | None = None,
        from_chroma_key: bool = False,
        clear: bool = False,
    ) -> dict[str, Any]: ...
    def patch_caption(
        self,
        name: str,
        *,
        caption: str | None = None,
        add_prefix: list[str] | None = None,
        add_suffix: list[str] | None = None,
        remove_tags: list[str] | None = None,
        replace_tags: dict[str, str] | None = None,
        excluded: bool | None = None,
    ) -> dict[str, Any]: ...
    def merge_tags(self, mapping: dict[str, str], names: list[str] | None = None) -> dict[str, Any]: ...
    def bulk_edit_tags(
        self,
        action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"],
        tags: list[str] | None = None,
        names: list[str] | None = None,
    ) -> dict[str, Any]: ...


def _encode_rel_path(name: str) -> str:
    return quote(name.lstrip("/"), safe="/")


class HttpStudioBackend:
    """Thin HTTP adapter used when running as a standalone stdio MCP server."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0) -> None:
        self.base_url = (base_url or os.environ.get("LORA_STUDIO_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                res = client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Could not reach LoRA Dataset Studio at {self.base_url}. "
                "Start the app first with run.bat (or start.bat), or set LORA_STUDIO_URL."
            ) from exc
        if res.is_error:
            detail = res.text
            try:
                body = res.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except Exception:
                pass
            raise RuntimeError(f"HTTP {res.status_code}: {detail}")
        return res

    def list_projects(self) -> dict[str, Any]:
        return self._request("GET", "/api/projects").json()

    def open_workspace(self, workspace_dir: str, output_dir: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"workspace_dir": workspace_dir}
        if output_dir:
            payload["output_dir"] = output_dir
        data = self._request("POST", "/api/workspace/open", json=payload).json()
        return {
            "project_name": data["project_name"],
            "workspace_dir": data["workspace_dir"],
            "output_dir": data["output_dir"],
            "image_count": len(data.get("images", [])),
        }

    def get_workspace(
        self,
        *,
        include_excluded: bool = False,
        subfolder: str | None = None,
        has_tag: str | None = None,
        missing_caption: bool = False,
        has_mask: bool | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "include_excluded": include_excluded,
            "missing_caption": missing_caption,
            "offset": offset,
            "limit": limit,
        }
        if subfolder is not None:
            params["subfolder"] = subfolder
        if has_tag is not None:
            params["has_tag"] = has_tag
        if has_mask is not None:
            params["has_mask"] = has_mask
        return self._request("GET", "/api/workspace", params=params).json()

    def get_tag_summary(
        self,
        *,
        include_excluded: bool = False,
        min_count: int = 1,
        limit: int = 200,
        include_images: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/tags/summary",
            params={
                "include_excluded": include_excluded,
                "min_count": min_count,
                "limit": limit,
                "include_images": include_images,
            },
        ).json()

    def get_image_info_and_preview(
        self,
        name: str,
        max_size: int = 1024,
        apply_effects: bool = True,
        show_mask: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        encoded = _encode_rel_path(name)
        meta = self._request("GET", f"/api/image-info/{encoded}").json()
        img_bytes = self._request(
            "GET",
            f"/api/preview/{encoded}",
            params={
                "max_size": max_size,
                "apply_effects": apply_effects,
                "show_mask": show_mask,
            },
        ).content
        return meta, img_bytes

    def list_backgrounds(self) -> dict[str, Any]:
        return self._request("GET", "/api/backgrounds").json()

    def add_background_from_file(self, file_path: str) -> dict[str, Any]:
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise RuntimeError(f"Background file not found: {p}")
        if p.stat().st_size > 50 * 1024 * 1024:
            raise RuntimeError("Background image exceeds the 50 MB upload limit.")
        data_b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return self._request(
            "POST",
            "/api/backgrounds/upload",
            json={"filename": p.name, "data_base64": data_b64},
        ).json()

    def patch_visual_effects(
        self,
        name: str,
        *,
        color_adjust: dict[str, Any] | None = None,
        chroma_key: dict[str, Any] | None = None,
        bg_color_adjust: dict[str, Any] | None = None,
        reset_color: bool = False,
        reset_chroma_key: bool = False,
        reset_bg_color: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "color_adjust": color_adjust,
            "chroma_key": chroma_key,
            "bg_color_adjust": bg_color_adjust,
            "reset_color": reset_color,
            "reset_chroma_key": reset_chroma_key,
            "reset_bg_color": reset_bg_color,
        }
        return self._request("PATCH", f"/api/effects/{_encode_rel_path(name)}", json=payload).json()

    def bulk_update_visual_effects(
        self,
        *,
        names: list[str] | None = None,
        color_adjust: dict[str, Any] | None = None,
        chroma_key: dict[str, Any] | None = None,
        bg_color_adjust: dict[str, Any] | None = None,
        reset_color: bool = False,
        reset_chroma_key: bool = False,
        reset_bg_color: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "names": names,
            "color_adjust": color_adjust,
            "chroma_key": chroma_key,
            "bg_color_adjust": bg_color_adjust,
            "reset_color": reset_color,
            "reset_chroma_key": reset_chroma_key,
            "reset_bg_color": reset_bg_color,
        }
        return self._request("POST", "/api/effects/bulk", json=payload).json()

    def patch_transform(
        self,
        name: str,
        *,
        crop: dict[str, float] | None = None,
        clear_crop: bool = False,
        rotate90: Literal[0, 90, 180, 270] | None = None,
        straighten: float | None = None,
        flip_h: bool | None = None,
        flip_v: bool | None = None,
        reset_transform: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "crop": crop,
            "clear_crop": clear_crop,
            "rotate90": rotate90,
            "straighten": straighten,
            "flip_h": flip_h,
            "flip_v": flip_v,
            "reset_transform": reset_transform,
        }
        return self._request("PATCH", f"/api/transform/{_encode_rel_path(name)}", json=payload).json()

    def export_images(
        self,
        *,
        names: list[str] | None = None,
        auto_rename: bool = False,
        rename_prefix: str = "",
        mode: Literal["all", "images", "tags", "masks"] = "all",
        mask_suffix: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "names": names,
            "auto_rename": auto_rename,
            "rename_prefix": rename_prefix,
            "mode": mode,
        }
        if mask_suffix is not None:
            payload["mask_suffix"] = mask_suffix
        return self._request("POST", "/api/export-all", json=payload).json()

    def update_training_mask(
        self,
        name: str,
        *,
        shapes: list[dict[str, Any]] | None = None,
        base: Literal["white", "black", "existing"] = "white",
        file_path: str | None = None,
        mask_png_base64: str | None = None,
        space: Literal["source", "post_orientation", "post_crop"] | None = None,
        mask_feather: float | None = None,
        from_chroma_key: bool = False,
        clear: bool = False,
    ) -> dict[str, Any]:
        encoded = _encode_rel_path(name)
        if clear:
            return self._request("DELETE", f"/api/mask/{encoded}").json()
        if from_chroma_key:
            res = self._request("POST", f"/api/mask/{encoded}/from-chroma-key").json()
            if mask_feather is not None:
                res = self._request(
                    "PUT",
                    f"/api/mask/{encoded}",
                    json={"mask_feather": mask_feather},
                ).json()
            return res
        if shapes is not None:
            payload: dict[str, Any] = {
                "shapes": shapes,
                "base": base,
                "space": space or "post_crop",
            }
            if mask_feather is not None:
                payload["mask_feather"] = mask_feather
            return self._request("POST", f"/api/mask/{encoded}/shapes", json=payload).json()
        if file_path is not None or mask_png_base64 is not None or mask_feather is not None:
            payload = {
                "space": space or ("source" if file_path else "post_orientation"),
            }
            if file_path is not None:
                payload["file_path"] = file_path
            if mask_png_base64 is not None:
                payload["mask_png_base64"] = mask_png_base64
            if mask_feather is not None:
                payload["mask_feather"] = mask_feather
            return self._request("PUT", f"/api/mask/{encoded}", json=payload).json()
        raise ValueError(
            "Provide shapes, file_path, mask_png_base64, from_chroma_key=True, mask_feather, or clear=True."
        )

    def patch_caption(
        self,
        name: str,
        *,
        caption: str | None = None,
        add_prefix: list[str] | None = None,
        add_suffix: list[str] | None = None,
        remove_tags: list[str] | None = None,
        replace_tags: dict[str, str] | None = None,
        excluded: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "caption": caption,
            "add_prefix": add_prefix or [],
            "add_suffix": add_suffix or [],
            "remove_tags": remove_tags or [],
            "replace_tags": replace_tags or {},
            "excluded": excluded,
        }
        return self._request("PATCH", f"/api/caption/{_encode_rel_path(name)}", json=payload).json()

    def merge_tags(self, mapping: dict[str, str], names: list[str] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"mapping": mapping}
        if names is not None:
            payload["names"] = names
        return self._request("POST", "/api/captions/merge-tags", json=payload).json()

    def bulk_edit_tags(
        self,
        action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"],
        tags: list[str] | None = None,
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": action, "tags": tags or []}
        if names is not None:
            payload["names"] = names
        return self._request("POST", "/api/captions/bulk-edit", json=payload).json()


def build_mcp_server(backend: StudioBackend) -> MCPServer:
    mcp = MCPServer(
        name="lora-dataset-studio",
        title="LoRA Dataset Studio",
        instructions=(
            "Inspect LoRA training dataset images visually alongside their captions/tags and visual effect settings, "
            "audit tag consistency across the dataset, safely edit/merge/remove tags, crop/rotate/flip/straighten "
            "images non-destructively, author grayscale masked-training loss masks (via shapes, files, or chroma-key), "
            "adjust relighting/color grading, chroma-keying, and background replacement "
            "(solid color, transparent, or reusable background images), and export processed images/masks to output/export/ "
            "without modifying source files."
        ),
    )

    @mcp.tool()
    def list_projects() -> dict[str, Any]:
        """List recent LoRA Dataset Studio projects and their workspace paths."""
        return backend.list_projects()

    @mcp.tool()
    def open_workspace(workspace_dir: str, output_dir: str | None = None) -> dict[str, Any]:
        """Open a dataset folder in LoRA Dataset Studio so its images and tags can be inspected and edited."""
        return backend.open_workspace(workspace_dir, output_dir=output_dir)

    @mcp.tool()
    def list_images(
        include_excluded: bool = False,
        subfolder: str | None = None,
        has_tag: str | None = None,
        missing_caption: bool = False,
        has_mask: bool | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """List images in the currently open workspace with their captions, dimensions, subfolder, mask status, and edit flags."""
        return backend.get_workspace(
            include_excluded=include_excluded,
            subfolder=subfolder,
            has_tag=has_tag,
            missing_caption=missing_caption,
            has_mask=has_mask,
            offset=offset,
            limit=limit,
        )

    @mcp.tool()
    def get_tag_summary(
        min_count: int = 1,
        limit: int = 200,
        include_images: bool = True,
        include_excluded: bool = False,
    ) -> dict[str, Any]:
        """Summarize tag frequencies across the workspace to spot duplicates, typos, rare tags, or tags to merge."""
        return backend.get_tag_summary(
            include_excluded=include_excluded,
            min_count=min_count,
            limit=limit,
            include_images=include_images,
        )

    @mcp.tool()
    def inspect_image(
        name: str,
        max_size: int = 1024,
        apply_effects: bool = True,
        compare_original: bool = False,
        show_mask: bool = False,
    ) -> list[TextContent | ImageContent]:
        """View an image alongside its caption, metadata, mask stats, and current color/chroma-key settings.

        - Set apply_effects=False to view only the raw un-keyed/un-graded image.
        - Set show_mask=True to composite a red Rubylith overlay over masked-out/low-weight training mask regions.
        - Set compare_original=True to return BOTH the raw original and the edited image in one call
          for before/after comparison while tuning relighting, chroma-key, or background replacement.
        """
        clamped = max(128, min(2048, max_size))
        if compare_original:
            meta, raw_bytes = backend.get_image_info_and_preview(
                name,
                max_size=clamped,
                apply_effects=False,
                show_mask=False,
            )
            _, edited_bytes = backend.get_image_info_and_preview(
                name,
                max_size=clamped,
                apply_effects=True,
                show_mask=show_mask,
            )
            return [
                TextContent(type="text", text=json.dumps(meta, indent=2)),
                TextContent(type="text", text="Original (before visual effects):"),
                ImageContent(
                    type="image",
                    data=base64.b64encode(raw_bytes).decode("ascii"),
                    mimeType="image/jpeg",
                ),
                TextContent(type="text", text="Edited (with visual effects):"),
                ImageContent(
                    type="image",
                    data=base64.b64encode(edited_bytes).decode("ascii"),
                    mimeType="image/jpeg",
                ),
            ]

        meta, jpeg_bytes = backend.get_image_info_and_preview(
            name,
            max_size=clamped,
            apply_effects=apply_effects,
            show_mask=show_mask,
        )
        return [
            TextContent(type="text", text=json.dumps(meta, indent=2)),
            ImageContent(
                type="image",
                data=base64.b64encode(jpeg_bytes).decode("ascii"),
                mimeType="image/jpeg",
            ),
        ]

    @mcp.tool()
    def inspect_images(
        names: list[str],
        max_size: int = 512,
        apply_effects: bool = True,
        show_mask: bool = False,
    ) -> list[TextContent | ImageContent]:
        """Inspect a small batch of images (up to 8) alongside their captions, mask status, and metadata in one call.

        Returns interleaved metadata JSON and JPEG preview blocks for each requested image.
        """
        if not names:
            raise ValueError("Provide at least 1 image name to inspect.")
        if len(names) > 8:
            raise ValueError("inspect_images supports at most 8 images per call.")
        clamped = max(128, min(1024, max_size))
        blocks: list[TextContent | ImageContent] = []
        for img_name in names:
            meta, jpeg_bytes = backend.get_image_info_and_preview(
                img_name,
                max_size=clamped,
                apply_effects=apply_effects,
                show_mask=show_mask,
            )
            blocks.append(TextContent(type="text", text=json.dumps(meta, indent=2)))
            blocks.append(
                ImageContent(
                    type="image",
                    data=base64.b64encode(jpeg_bytes).decode("ascii"),
                    mimeType="image/jpeg",
                )
            )
        return blocks

    @mcp.tool()
    def list_backgrounds() -> dict[str, Any]:
        """List reusable replacement background images stored in the project's .bg_cache/ folder."""
        return backend.list_backgrounds()

    @mcp.tool()
    def add_background_from_file(file_path: str) -> dict[str, Any]:
        """Import a local image file into the project's .bg_cache/ library and return its bg_image path."""
        return backend.add_background_from_file(file_path)

    @mcp.tool()
    def update_visual_effects(
        name: str,
        color_adjust: dict[str, Any] | None = None,
        chroma_key: dict[str, Any] | None = None,
        bg_color_adjust: dict[str, Any] | None = None,
        reset_color: bool = False,
        reset_chroma_key: bool = False,
        reset_bg_color: bool = False,
    ) -> dict[str, Any]:
        """Non-destructively update relighting/color grading, chroma-keying, and background replacement for one image.

        Preserves caption, crop, orientation, and inpaint edits. Pass partial dicts for fields to change:
        - color_adjust: exposure (-2..2), contrast/saturation/temperature/tint/highlights/midtones/shadows (-1..1),
          gamma (0.2..3.0), apply_to ('all' | 'foreground').
        - chroma_key: enabled (bool), key_color ('#rrggbb'), similarity/smoothness/despill (0..1),
          bg_enabled (bool), bg_mode ('color' | 'image' | 'transparent'), bg_color ('#rrggbb'),
          bg_image ('.bg_cache/...' from list_backgrounds/add_background_from_file, or null),
          bg_blur (0..50), bg_fit ('cover' | 'contain' | 'stretch'), bg_scale (0.1..5.0),
          bg_offset_x/bg_offset_y (-1..1), bg_rotate (-180..180).
        - bg_color_adjust: independent color grading dict applied only to the replacement background image.
        """
        return backend.patch_visual_effects(
            name,
            color_adjust=color_adjust,
            chroma_key=chroma_key,
            bg_color_adjust=bg_color_adjust,
            reset_color=reset_color,
            reset_chroma_key=reset_chroma_key,
            reset_bg_color=reset_bg_color,
        )

    @mcp.tool()
    def bulk_update_visual_effects(
        names: list[str] | None = None,
        color_adjust: dict[str, Any] | None = None,
        chroma_key: dict[str, Any] | None = None,
        bg_color_adjust: dict[str, Any] | None = None,
        reset_color: bool = False,
        reset_chroma_key: bool = False,
        reset_bg_color: bool = False,
    ) -> dict[str, Any]:
        """Apply relighting/color grading, chroma-key, or background replacement settings across active images (or specific names).

        Uses the same partial-dict schema as update_visual_effects without touching captions, crops, or inpaints.
        """
        return backend.bulk_update_visual_effects(
            names=names,
            color_adjust=color_adjust,
            chroma_key=chroma_key,
            bg_color_adjust=bg_color_adjust,
            reset_color=reset_color,
            reset_chroma_key=reset_chroma_key,
            reset_bg_color=reset_bg_color,
        )

    @mcp.tool()
    def update_image_transform(
        name: str,
        crop: CropInput | None = None,
        clear_crop: bool = False,
        rotate90: Literal[0, 90, 180, 270] | None = None,
        straighten: Annotated[float | None, Field(ge=-45.0, le=45.0)] = None,
        flip_h: bool | None = None,
        flip_v: bool | None = None,
        reset_transform: bool = False,
    ) -> dict[str, Any]:
        """Non-destructively crop, rotate, straighten, or flip one image.

        Preserves caption, visual effects (color_adjust/chroma_key), and inpaint state.
        Processing order is rotate90 -> flip_h/flip_v -> straighten -> crop.
        - crop: normalized post-orientation box {'x': 0..1, 'y': 0..1, 'width': (0..1], 'height': (0..1]}
          with x + width <= 1.0 and y + height <= 1.0 (do not combine with clear_crop=True).
        - clear_crop: remove the current crop box.
        - rotate90: absolute clockwise rotation (0, 90, 180, or 270).
        - straighten: fine clockwise rotation in degrees (-45..45).
        - flip_h / flip_v: horizontal / vertical mirror toggles.
        - reset_transform: reset crop, rotate90, straighten, flip_h, and flip_v before applying any other args.
        """
        return backend.patch_transform(
            name,
            crop=dict(crop) if crop is not None else None,
            clear_crop=clear_crop,
            rotate90=rotate90,
            straighten=straighten,
            flip_h=flip_h,
            flip_v=flip_v,
            reset_transform=reset_transform,
        )

    @mcp.tool()
    def update_training_mask(
        name: str,
        shapes: list[dict[str, Any]] | None = None,
        base: Literal["white", "black", "existing"] = "white",
        file_path: str | None = None,
        mask_png_base64: str | None = None,
        space: Literal["source", "post_orientation", "post_crop"] | None = None,
        mask_feather: Annotated[float | None, Field(ge=0.0, le=100.0)] = None,
        from_chroma_key: bool = False,
        clear: bool = False,
    ) -> dict[str, Any]:
        """Create, update, or clear a grayscale (0..255) masked-training loss mask for one image.

        Polarity: white (weight=1.0 / 255) = 100% training weight, black (weight=0.0 / 0) = ignored, gray = partial weight.
        Masks are stored aligned to source orientation and automatically follow orientation, crop, and resize on export.

        - shapes: list of normalized [0..1] primitives drawn in order onto `base` ('white', 'black', or 'existing'):
          - {'type': 'rect', 'x': 0..1, 'y': 0..1, 'width': 0..1, 'height': 0..1, 'weight': 0..1, 'feather': px}
          - {'type': 'ellipse', 'cx': 0..1, 'cy': 0..1, 'rx': 0..1, 'ry': 0..1, 'weight': 0..1, 'feather': px}
            (or 'x', 'y', 'width', 'height')
          - {'type': 'polygon', 'points': [[x0, y0], ...], 'weight': 0..1, 'feather': px}
          - {'type': 'stroke', 'points': [[x0, y0], ...], 'width': 0.05, 'weight': 0..1, 'feather': px}
        - file_path / mask_png_base64: import an existing grayscale mask PNG from disk or base64.
        - space: 'post_crop' (default for shapes — matches inspect_image), 'post_orientation', or 'source' (default for file_path).
        - mask_feather: non-destructive Gaussian blur radius in px (0..100), applied on preview and export.
        - from_chroma_key: generate the training mask from the image's current chroma-key alpha matte.
        - clear: delete the training mask for this image.
        """
        return backend.update_training_mask(
            name,
            shapes=shapes,
            base=base,
            file_path=file_path,
            mask_png_base64=mask_png_base64,
            space=space,
            mask_feather=mask_feather,
            from_chroma_key=from_chroma_key,
            clear=clear,
        )

    @mcp.tool()
    def export_images(
        names: list[str] | None = None,
        auto_rename: bool = False,
        rename_prefix: str = "",
        mode: Literal["all", "images", "tags", "masks"] = "all",
        mask_suffix: str | None = None,
    ) -> dict[str, Any]:
        """Export active images, sidecar .txt captions, and/or training masks into output/export/ (mode: 'all', 'images', 'tags', or 'masks')."""
        return backend.export_images(
            names=names,
            auto_rename=auto_rename,
            rename_prefix=rename_prefix,
            mode=mode,
            mask_suffix=mask_suffix,
        )

    @mcp.tool()
    def update_image_caption(
        name: str,
        caption: str | None = None,
        add_prefix: list[str] | None = None,
        add_suffix: list[str] | None = None,
        remove_tags: list[str] | None = None,
        replace_tags: dict[str, str] | None = None,
        excluded: bool | None = None,
    ) -> dict[str, Any]:
        """Safely update one image's caption/tags (or excluded flag) without touching crop, rotation, or inpaint state."""
        return backend.patch_caption(
            name,
            caption=caption,
            add_prefix=add_prefix,
            add_suffix=add_suffix,
            remove_tags=remove_tags,
            replace_tags=replace_tags,
            excluded=excluded,
        )

    @mcp.tool()
    def merge_tags(mapping: dict[str, str], names: list[str] | None = None) -> dict[str, Any]:
        """Tag-aware rename/merge/remove across active images (or specific names). Map to '' to remove a tag; prevents duplicates."""
        return backend.merge_tags(mapping, names=names)

    @mcp.tool()
    def bulk_edit_tags(
        action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"],
        tags: list[str] | None = None,
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Bulk-edit captions across active images (or specific names): add_prefix, add_suffix, remove_tags, or strip_banned."""
        return backend.bulk_edit_tags(action, tags=tags, names=names)

    return mcp


def main() -> None:
    server = build_mcp_server(HttpStudioBackend())
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
