from __future__ import annotations

import base64
import json
import os
from typing import Any, Literal, Protocol
from urllib.parse import quote

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent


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
    def get_image_info_and_preview(self, name: str, max_size: int = 1024) -> tuple[dict[str, Any], bytes]: ...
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

    def get_image_info_and_preview(self, name: str, max_size: int = 1024) -> tuple[dict[str, Any], bytes]:
        encoded = _encode_rel_path(name)
        meta = self._request("GET", f"/api/image-info/{encoded}").json()
        img_bytes = self._request("GET", f"/api/preview/{encoded}", params={"max_size": max_size}).content
        return meta, img_bytes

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
            "Inspect LoRA training dataset images visually alongside their captions/tags, "
            "audit tag consistency across the dataset, and safely edit, merge, or remove tags "
            "without modifying source images or image crop/inpaint edits."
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
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """List images in the currently open workspace with their captions, dimensions, subfolder, and edit flags."""
        return backend.get_workspace(
            include_excluded=include_excluded,
            subfolder=subfolder,
            has_tag=has_tag,
            missing_caption=missing_caption,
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
    def inspect_image(name: str, max_size: int = 1024) -> list[TextContent | ImageContent]:
        """View the edited image (crop, rotation, and inpaints applied) alongside its current caption and metadata."""
        clamped = max(128, min(2048, max_size))
        meta, jpeg_bytes = backend.get_image_info_and_preview(name, max_size=clamped)
        return [
            TextContent(type="text", text=json.dumps(meta, indent=2)),
            ImageContent(
                type="image",
                data=base64.b64encode(jpeg_bytes).decode("ascii"),
                mimeType="image/jpeg",
            ),
        ]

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
