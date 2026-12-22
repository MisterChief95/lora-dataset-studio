from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import re
import shutil
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import anyio
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.routing import Route

from captioner import CaptionConfig, caption_service, merge_caption
from image_ops import (
    ChromaKeySettings,
    ColorAdjustments,
    CropBox,
    ExportMode,
    ImageEditState,
    MaskSpace,
    apply_edits,
    apply_mask_edits,
    apply_orientation,
    apply_visual_effects,
    compute_chroma_key_mask,
    compute_mask_stats,
    detect_solid_border_crop,
    expected_export_path,
    expected_mask_export_path,
    export_dir,
    export_image,
    format_auto_export_stem,
    get_image_size,
    inset_crop_box,
    is_actually_exported,
    list_images,
    load_manifest,
    load_oriented_image,
    map_mask_to_source_space,
    render_mask_shapes,
    render_thumbnail_bytes,
    resolve_inpaint_path,
    resolve_mask_path,
    sanitize_mask_suffix,
    save_manifest,
)
from inpaint import InpaintMethod, inpaint_service
from mcp_server import build_mcp_server
from settings_store import (
    AppSettings,
    ProjectRecord,
    add_tags_to_caption,
    filter_tags_from_caption,
    get_banned_tag_keys,
    load_settings,
    normalize_tag_key,
    remove_recent_project,
    replace_tags_in_caption,
    save_settings,
    write_and_record_project,
)
from upscaler import upscale_service

_active_mcp_app: Any = None


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _active_mcp_app
    mcp_srv = build_mcp_server(_InProcessStudioBackend())
    _active_mcp_app = mcp_srv.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
    )
    async with mcp_srv.session_manager.run():
        yield
    _active_mcp_app = None


app = FastAPI(title="LoRA Dataset Studio API", lifespan=_lifespan)

_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WorkspaceSession:
    def __init__(self) -> None:
        self.workspace_dir: Path | None = None
        self.output_dir: Path | None = None
        self.states: dict[str, ImageEditState] = {}

    def require(self) -> tuple[Path, Path]:
        if self.workspace_dir is None or self.output_dir is None:
            raise HTTPException(status_code=400, detail="No workspace is currently open.")
        return self.workspace_dir, self.output_dir

    def resolve_source(self, name: str) -> Path:
        workspace_dir, out_dir = self.require()
        ws_root = workspace_dir.resolve()
        out_root = out_dir.resolve()
        candidate = (ws_root / name).resolve()
        if (
            not candidate.is_relative_to(ws_root)
            or candidate.is_relative_to(out_root)
            or not candidate.is_file()
        ):
            raise HTTPException(status_code=404, detail=f"Image not found: {name}")
        return candidate

    def rel_key(self, path: Path) -> str:
        ws, _ = self.require()
        return path.resolve().relative_to(ws.resolve()).as_posix()

    def active_image_path(self, name: str, use_inpaint: bool = True) -> Path:
        source = self.resolve_source(name)
        _, out_dir = self.require()
        state = self.states.get(name)
        if use_inpaint and state and state.inpainted_file:
            candidate = resolve_inpaint_path(out_dir, state.inpainted_file)
            if candidate is not None:
                return candidate
        return source

    def persist(self) -> None:
        if self.output_dir is not None:
            save_manifest(self.output_dir, self.states)


session = WorkspaceSession()


class OpenWorkspaceRequest(BaseModel):
    workspace_dir: str
    output_dir: str | None = None
    project_name: str | None = None


class OpenProjectFileRequest(BaseModel):
    project_file: str


class RemoveProjectRequest(BaseModel):
    project_file: str
    delete_files: bool = False


class PruneOrphansRequest(BaseModel):
    delete_exports: bool = True


class DialogPickRequest(BaseModel):
    title: str | None = None
    initial_dir: str | None = None


class ProjectPreferencesRequest(BaseModel):
    caption_config: dict[str, Any] | None = None
    thumb_size: int | None = Field(None, ge=100, le=400)
    export_auto_rename: bool | None = None
    export_prefix: str | None = None
    export_mask_suffix: str | None = None


class BatchExportRequest(BaseModel):
    names: list[str] | None = None
    auto_rename: bool = False
    rename_prefix: str = ""
    mode: ExportMode = "all"
    mask_suffix: str | None = None


class PutMaskRequest(BaseModel):
    mask_png_base64: str | None = None
    file_path: str | None = None
    space: MaskSpace = "post_orientation"
    mask_feather: float | None = Field(None, ge=0.0, le=100.0)


class MaskShapesRequest(BaseModel):
    shapes: list[dict[str, Any]] = Field(default_factory=list)
    base: Literal["white", "black", "existing"] = "white"
    space: MaskSpace = "post_crop"
    mask_feather: float | None = Field(None, ge=0.0, le=100.0)


class InpaintRequest(BaseModel):
    mask_png_base64: str
    method: InpaintMethod = "opencv_telea"
    radius: int = Field(5, ge=1, le=50)
    prompt: str = ""


class BackgroundUploadRequest(BaseModel):
    filename: str = "background.png"
    data_base64: str


class BatchCaptionRequest(CaptionConfig):
    names: list[str] | None = None
    overwrite: bool = False


class FindReplaceRequest(BaseModel):
    find: str
    replace: str
    case_sensitive: bool = False
    names: list[str] | None = None


class BulkTagRequest(BaseModel):
    action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"]
    tags: list[str] = Field(default_factory=list)
    names: list[str] | None = None


class PatchCaptionRequest(BaseModel):
    caption: str | None = None
    add_prefix: list[str] = Field(default_factory=list)
    add_suffix: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)
    replace_tags: dict[str, str] = Field(default_factory=dict)
    excluded: bool | None = None


class MergeTagsRequest(BaseModel):
    mapping: dict[str, str] = Field(default_factory=dict)
    source_tags: list[str] = Field(default_factory=list)
    target_tag: str = ""
    names: list[str] | None = None


class PatchVisualEffectsRequest(BaseModel):
    color_adjust: dict[str, Any] | None = None
    chroma_key: dict[str, Any] | None = None
    bg_color_adjust: dict[str, Any] | None = None
    reset_color: bool = False
    reset_chroma_key: bool = False
    reset_bg_color: bool = False


class BulkVisualEffectsRequest(PatchVisualEffectsRequest):
    names: list[str] | None = None


class CropBoxInput(BaseModel):
    model_config = {"extra": "forbid"}

    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_bounds(self) -> CropBoxInput:
        if self.x + self.width > 1.0 + 1e-6:
            raise ValueError(f"Crop exceeds image width: x ({self.x}) + width ({self.width}) > 1.0")
        if self.y + self.height > 1.0 + 1e-6:
            raise ValueError(f"Crop exceeds image height: y ({self.y}) + height ({self.height}) > 1.0")
        return self


class PatchTransformRequest(BaseModel):
    crop: CropBoxInput | None = None
    clear_crop: bool = False
    rotate90: Literal[0, 90, 180, 270] | None = None
    straighten: float | None = Field(None, ge=-45.0, le=45.0)
    flip_h: bool | None = None
    flip_v: bool | None = None
    reset_transform: bool = False

    @model_validator(mode="after")
    def _check_crop_conflict(self) -> PatchTransformRequest:
        if self.clear_crop and self.crop is not None:
            raise ValueError("Cannot specify both clear_crop=True and crop.")
        return self


class BorderTrimSpec(BaseModel):
    top: float = Field(0.0, ge=0.0)
    right: float = Field(0.0, ge=0.0)
    bottom: float = Field(0.0, ge=0.0)
    left: float = Field(0.0, ge=0.0)
    unit: Literal["px", "pct"] = "px"


class BulkTransformRequest(BaseModel):
    names: list[str] | None = None
    rotate_delta: Literal[0, 90, 180, 270] | None = None
    set_rotate90: Literal[0, 90, 180, 270] | None = None
    flip_h: bool | None = None
    flip_v: bool | None = None
    straighten: float | None = Field(None, ge=-45.0, le=45.0)
    border_trim: BorderTrimSpec | None = None
    auto_trim_border: bool = False
    auto_trim_tolerance: int = Field(12, ge=0, le=100)
    clear_crop: bool = False
    copy_crop: CropBox | None = None
    apply_target_mp: bool = False
    target_mp: float | None = Field(None, gt=0.0, le=25.0)
    round_to: Literal[8, 16, 32, 64] | None = None
    upscaler: Literal["lanczos", "spandrel"] | None = None
    upscale_preset: Literal["4x-ultrasharp", "4x-nmkd-siax", "realesrgan-x4plus", "custom"] | None = None
    upscale_model_path: str | None = None
    output_format: Literal["png", "jpg", "webp"] | None = None
    reset_transforms: bool = False


def _gpu_status() -> tuple[bool, str | None, float]:
    try:
        import torch

        if torch.cuda.is_available():
            return (
                True,
                torch.cuda.get_device_name(0),
                round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
            )
    except Exception:
        pass
    return False, None, 0.0


@app.get("/api/health")
def health() -> dict[str, Any]:
    cuda, gpu_name, vram_mb = _gpu_status()
    return {
        "status": "ok",
        "cuda_available": cuda,
        "gpu_name": gpu_name,
        "vram_allocated_mb": vram_mb,
        "loaded_models": [
            *inpaint_service.loaded_models,
            *caption_service.loaded_models,
            *upscale_service.loaded_models,
        ],
    }


@app.post("/api/workspace/open")
def open_workspace(req: OpenWorkspaceRequest) -> dict[str, Any]:
    ws = Path(req.workspace_dir).expanduser().resolve()
    if not ws.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory does not exist: {ws}")

    out = Path(req.output_dir).expanduser().resolve() if req.output_dir and req.output_dir.strip() else (ws / "output")
    if out == ws or ws.is_relative_to(out):
        raise HTTPException(
            status_code=400,
            detail="Output directory cannot be the same as or an ancestor of the source workspace directory.",
        )

    session.workspace_dir = ws
    session.output_dir = out
    session.states = load_manifest(out)
    app_settings = load_settings()

    live_keys: set[str] = set()
    images = []
    for path in list_images(ws, exclude_dir=out):
        try:
            w, h = get_image_size(path)
        except Exception:
            continue
        rel = path.relative_to(ws).as_posix()
        live_keys.add(rel)
        rel_dir = path.relative_to(ws).parent
        state = session.states.get(rel)
        if state is None:
            state = ImageEditState(
                target_mp=app_settings.default_target_mp,
                round_to=app_settings.default_round_to,
                output_format=app_settings.default_output_format,
                upscaler=app_settings.default_upscaler,
            )
            exp_root = export_dir(out)
            exp_sidecar = (
                (exp_root / rel_dir / f"{path.stem}.txt")
                if str(rel_dir) != "."
                else (exp_root / f"{path.stem}.txt")
            )
            out_sidecar = (out / rel_dir / f"{path.stem}.txt") if str(rel_dir) != "." else (out / f"{path.stem}.txt")
            for sidecar in (exp_sidecar, out_sidecar, path.with_suffix(".txt")):
                if sidecar.is_file():
                    state.caption = sidecar.read_text(encoding="utf-8", errors="replace").strip()
                    break
            session.states[rel] = state
        actual_exported = is_actually_exported(path, out, state, rel_dir=rel_dir)
        if state.exported != actual_exported:
            state.exported = actual_exported
            if not actual_exported:
                state.exported_file = None
            session.states[rel] = state
        images.append(
            {
                "name": rel,
                "width": w,
                "height": h,
                "size_bytes": path.stat().st_size,
                "state": state.model_dump(),
            }
        )

    orphan_count = sum(1 for k in session.states if k not in live_keys)

    project_record = write_and_record_project(
        name=req.project_name or ws.name,
        workspace_dir=ws,
        output_dir=out,
        image_count=len(images),
    )

    return {
        "project_name": project_record.name,
        "project_file": project_record.project_file,
        "workspace_dir": str(ws),
        "output_dir": str(out),
        "export_dir": str(export_dir(out)),
        "orphan_count": orphan_count,
        "caption_config": project_record.caption_config,
        "thumb_size": project_record.thumb_size,
        "export_auto_rename": project_record.export_auto_rename,
        "export_prefix": project_record.export_prefix,
        "export_mask_suffix": project_record.export_mask_suffix,
        "images": images,
    }


def _project_mask_suffix(out_dir: Path) -> str:
    proj_file = out_dir / "project.loraproj.json"
    if proj_file.is_file():
        try:
            rec = ProjectRecord.model_validate(json.loads(proj_file.read_text(encoding="utf-8")))
            return sanitize_mask_suffix(rec.export_mask_suffix)
        except Exception:
            pass
    return sanitize_mask_suffix(load_settings().default_mask_suffix)


@app.put("/api/project/preferences")
def update_project_preferences(req: ProjectPreferencesRequest) -> dict[str, Any]:
    ws, out = session.require()
    proj_file = out / "project.loraproj.json"
    proj_name = ws.name
    image_count = len(session.states)
    if proj_file.is_file():
        try:
            prev = ProjectRecord.model_validate(json.loads(proj_file.read_text(encoding="utf-8")))
            proj_name = prev.name
            image_count = prev.image_count or image_count
        except Exception:
            pass
    clean_mask_suffix = (
        re.sub(r'[\\/:*?"<>|]+', "_", req.export_mask_suffix).strip(" \t\r\n")
        if req.export_mask_suffix is not None
        else None
    )
    record = write_and_record_project(
        name=proj_name,
        workspace_dir=ws,
        output_dir=out,
        image_count=image_count,
        caption_config=req.caption_config,
        thumb_size=req.thumb_size,
        export_auto_rename=req.export_auto_rename,
        export_prefix=req.export_prefix,
        export_mask_suffix=clean_mask_suffix,
    )
    return {
        "caption_config": record.caption_config,
        "thumb_size": record.thumb_size,
        "export_auto_rename": record.export_auto_rename,
        "export_prefix": record.export_prefix,
        "export_mask_suffix": record.export_mask_suffix,
    }


@app.post("/api/workspace/rescan")
def rescan_workspace() -> dict[str, Any]:
    ws, out = session.require()
    # Preserve existing project name if recorded
    proj_file = out / "project.loraproj.json"
    proj_name: str | None = None
    if proj_file.is_file():
        try:
            proj_name = ProjectRecord.model_validate(
                json.loads(proj_file.read_text(encoding="utf-8"))
            ).name
        except Exception:
            pass
    return open_workspace(
        OpenWorkspaceRequest(
            workspace_dir=str(ws),
            output_dir=str(out),
            project_name=proj_name,
        )
    )


@app.get("/api/projects")
def list_projects() -> dict[str, Any]:
    settings = load_settings()
    items = []
    for p in settings.recent_projects:
        d = p.model_dump()
        ws = Path(p.workspace_dir)
        exists = ws.is_dir()
        d["exists"] = exists
        if exists:
            d["image_count"] = len(list_images(ws, exclude_dir=Path(p.output_dir)))
        items.append(d)
    return {"projects": items}


@app.post("/api/projects/open-file")
def open_project_file(req: OpenProjectFileRequest) -> dict[str, Any]:
    proj_path = Path(req.project_file).expanduser().resolve()
    if not proj_path.is_file():
        raise HTTPException(status_code=404, detail=f"Project file not found: {proj_path}")
    try:
        record = ProjectRecord.model_validate(json.loads(proj_path.read_text(encoding="utf-8")))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid project file: {exc}") from exc

    return open_workspace(
        OpenWorkspaceRequest(
            workspace_dir=record.workspace_dir,
            output_dir=record.output_dir,
            project_name=record.name,
        )
    )


@app.post("/api/projects/remove")
def delete_recent_project(req: RemoveProjectRequest) -> dict[str, Any]:
    remaining, deleted_files = remove_recent_project(
        req.project_file,
        delete_files=req.delete_files,
    )
    return {
        "projects": [p.model_dump() for p in remaining],
        "deleted_files": deleted_files,
    }


def _open_native_dialog(kind: Literal["folder", "file"], title: str, initial_dir: str | None) -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    try:
        kwargs: dict[str, Any] = {"parent": root, "title": title}
        if initial_dir:
            cand = Path(initial_dir).expanduser()
            if cand.is_dir():
                kwargs["initialdir"] = str(cand)
            elif cand.parent.is_dir():
                kwargs["initialdir"] = str(cand.parent)
        if kind == "folder":
            chosen = filedialog.askdirectory(**kwargs)
        else:
            kwargs["filetypes"] = [("LoRA Studio Project", "*.loraproj.json"), ("JSON files", "*.json"), ("All files", "*.*")]
            chosen = filedialog.askopenfilename(**kwargs)
    finally:
        root.destroy()

    if not chosen:
        return None
    return str(Path(chosen).resolve())


@app.post("/api/dialog/pick-folder")
async def pick_folder(req: DialogPickRequest | None = None) -> dict[str, Any]:
    title = (req.title if req and req.title else "Select Folder")
    initial_dir = req.initial_dir if req else None
    try:
        chosen = await anyio.to_thread.run_sync(_open_native_dialog, "folder", title, initial_dir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to open folder picker: {exc}") from exc
    return {"path": chosen}


@app.post("/api/dialog/pick-file")
async def pick_file(req: DialogPickRequest | None = None) -> dict[str, Any]:
    title = (req.title if req and req.title else "Select Project File")
    initial_dir = req.initial_dir if req else None
    try:
        chosen = await anyio.to_thread.run_sync(_open_native_dialog, "file", title, initial_dir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to open file picker: {exc}") from exc
    return {"path": chosen}


@app.get("/api/image/{name:path}")
def get_image(
    name: str,
    use_inpaint: bool = Query(True),
    apply_effects: bool = Query(True),
) -> Response:
    target = session.active_image_path(name, use_inpaint=use_inpaint)
    _, out_dir = session.require()
    img = load_oriented_image(target)
    if apply_effects:
        state = session.states.get(name)
        if state is not None:
            img = apply_visual_effects(img, state, output_dir=out_dir)
    buf = io.BytesIO()
    if img.mode == "RGBA":
        img.save(buf, format="PNG")
        media = "image/png"
    else:
        img.save(buf, format="JPEG", quality=92)
        media = "image/jpeg"
    return Response(content=buf.getvalue(), media_type=media, headers={"Cache-Control": "no-store"})


def _thumb_cache_key(rel: str, target: Path, state: ImageEditState | None) -> str:
    mtime = target.stat().st_mtime_ns
    if state is None:
        sig = f"{rel}|{mtime}"
    else:
        crop_s = state.crop.model_dump_json() if state.crop else ""
        ck_s = (
            state.chroma_key.model_dump_json()
            if (state.chroma_key.enabled or state.chroma_key.bg_enabled)
            else ""
        )
        ca_s = "" if state.color_adjust.is_identity() else state.color_adjust.model_dump_json()
        sig = (
            f"{rel}|{mtime}|{state.rotate90}|{state.straighten:.3f}|"
            f"{int(state.flip_h)}|{int(state.flip_v)}|{crop_s}|{state.inpainted_file or ''}|{ck_s}|{ca_s}"
        )
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:20]


@app.get("/api/thumbnail/{name:path}")
def get_thumbnail(name: str) -> Response:
    target = session.active_image_path(name, use_inpaint=True)
    _, out_dir = session.require()
    state = session.states.get(name)

    cache_dir = out_dir / ".thumb_cache"
    cache_file = cache_dir / f"{_thumb_cache_key(name, target, state)}.jpg"
    if cache_file.is_file():
        return Response(
            content=cache_file.read_bytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    data = render_thumbnail_bytes(target, state=state, output_dir=out_dir)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(data)
    except Exception:
        pass
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# --- Chroma-Key Replacement Backgrounds ---
@app.get("/api/backgrounds")
def list_backgrounds() -> dict[str, Any]:
    _, out_dir = session.require()
    bg_dir = out_dir / ".bg_cache"
    if not bg_dir.is_dir():
        return {"backgrounds": []}
    items = []
    for p in sorted(bg_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file():
            items.append(
                {
                    "path": p.relative_to(out_dir).as_posix(),
                    "name": p.name,
                }
            )
    return {"backgrounds": items}


def _save_background_bytes(out_dir: Path, raw_bytes: bytes, filename: str) -> dict[str, str]:
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Background image exceeds the 50 MB upload limit.")

    from PIL import Image as PILImage

    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = im.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported background image: {exc}") from exc

    bg_dir = out_dir / ".bg_cache"
    bg_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(raw_bytes).hexdigest()[:10]
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).stem).strip("._") or "bg"
    saved_name = f"{safe_stem}_{digest}.jpg"
    dest = bg_dir / saved_name
    rgb.save(dest, format="JPEG", quality=93)
    rel = dest.relative_to(out_dir).as_posix()
    return {"path": rel, "name": saved_name}


@app.post("/api/backgrounds/upload")
def upload_background(req: BackgroundUploadRequest) -> dict[str, Any]:
    _, out_dir = session.require()
    raw_b64 = req.data_base64.split(",", 1)[-1].strip()
    if len(raw_b64) > (_MAX_UPLOAD_BYTES * 4) // 3 + 4:
        raise HTTPException(status_code=413, detail="Background image exceeds the 50 MB upload limit.")
    try:
        raw_bytes = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {exc}") from exc
    return _save_background_bytes(out_dir, raw_bytes, req.filename)


@app.get("/api/backgrounds/file/{rel:path}")
def get_background_file(rel: str) -> Response:
    _, out_dir = session.require()
    bg_root = (out_dir / ".bg_cache").resolve()
    target = (out_dir / rel).resolve()
    if not target.is_relative_to(bg_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Background not found")
    return Response(content=target.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.delete("/api/backgrounds/file/{rel:path}")
def delete_background_file(rel: str) -> dict[str, Any]:
    _, out_dir = session.require()
    bg_root = (out_dir / ".bg_cache").resolve()
    target = (out_dir / rel).resolve()
    if not target.is_relative_to(bg_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Background not found")
    target.unlink()
    return {"deleted": rel}


def _move_to_trash(path: Path) -> None:
    from send2trash import send2trash

    send2trash(str(path))


def _cleanup_image_artifacts(
    out_dir: Path,
    state: ImageEditState | None,
    *,
    delete_exports: bool = True,
) -> list[str]:
    deleted: list[str] = []
    if state is None:
        return deleted

    out_root = out_dir.resolve()
    cached_inpaint = resolve_inpaint_path(out_dir, state.inpainted_file)
    if cached_inpaint is not None:
        cached_inpaint.unlink()
        deleted.append(cached_inpaint.relative_to(out_root).as_posix())

    cached_mask = resolve_mask_path(out_dir, state.mask_file)
    if cached_mask is not None:
        cached_mask.unlink()
        deleted.append(cached_mask.relative_to(out_root).as_posix())

    if delete_exports:
        exp_root = export_dir(out_dir).resolve()
        if state.exported_file:
            exp_path = (out_dir / state.exported_file).resolve()
            if exp_path.is_relative_to(exp_root):
                if exp_path.is_file():
                    exp_path.unlink()
                    deleted.append(exp_path.relative_to(out_root).as_posix())
                sidecar = exp_path.with_suffix(".txt")
                if sidecar.is_relative_to(exp_root) and sidecar.is_file():
                    sidecar.unlink()
                    deleted.append(sidecar.relative_to(out_root).as_posix())
                if not state.exported_mask_file:
                    mask_suffix = _project_mask_suffix(out_dir)
                    exp_mask = (exp_path.parent / f"{exp_path.stem}{mask_suffix}.png").resolve()
                    if exp_mask.is_relative_to(exp_root) and exp_mask.is_file():
                        exp_mask.unlink()
                        deleted.append(exp_mask.relative_to(out_root).as_posix())
        if state.exported_mask_file:
            exp_mask = (out_dir / state.exported_mask_file).resolve()
            if exp_mask.is_relative_to(exp_root) and exp_mask.is_file():
                exp_mask.unlink()
                deleted.append(exp_mask.relative_to(out_root).as_posix())

    return deleted


@app.delete("/api/image/{name:path}")
def delete_image(name: str) -> dict[str, Any]:
    source = session.resolve_source(name)
    _, out_dir = session.require()
    try:
        _move_to_trash(source)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to move file to Recycle Bin: {exc}") from exc

    state = session.states.pop(name, None)
    deleted_artifacts = _cleanup_image_artifacts(out_dir, state, delete_exports=True)
    session.persist()
    return {
        "deleted": name,
        "deleted_artifacts": deleted_artifacts,
    }


@app.post("/api/project/prune-orphans")
def prune_orphans(req: PruneOrphansRequest | None = None) -> dict[str, Any]:
    ws, out_dir = session.require()
    ws_root = ws.resolve()
    out_root = out_dir.resolve()
    delete_exports = True if req is None else req.delete_exports

    live_keys = {p.relative_to(ws_root).as_posix() for p in list_images(ws, exclude_dir=out_dir)}
    orphan_keys = [k for k in list(session.states.keys()) if k not in live_keys]

    deleted_files: list[str] = []
    for key in orphan_keys:
        state = session.states.pop(key, None)
        deleted_files.extend(_cleanup_image_artifacts(out_dir, state, delete_exports=delete_exports))

    # Also remove any unreferenced files in .inpaint_cache and .mask_cache
    inpaint_root = (out_dir / ".inpaint_cache").resolve()
    if inpaint_root.is_dir():
        live_inpaints: set[Path] = set()
        for state in session.states.values():
            resolved = resolve_inpaint_path(out_dir, state.inpainted_file)
            if resolved is not None:
                live_inpaints.add(resolved)
        for p in list(inpaint_root.rglob("*")):
            if p.is_file() and p.resolve() not in live_inpaints:
                p.unlink()
                deleted_files.append(p.resolve().relative_to(out_root).as_posix())

    mask_root = (out_dir / ".mask_cache").resolve()
    if mask_root.is_dir():
        live_masks: set[Path] = set()
        for state in session.states.values():
            resolved = resolve_mask_path(out_dir, state.mask_file)
            if resolved is not None:
                live_masks.add(resolved)
        for p in list(mask_root.rglob("*")):
            if p.is_file() and p.resolve() not in live_masks:
                p.unlink()
                deleted_files.append(p.resolve().relative_to(out_root).as_posix())

    if orphan_keys or deleted_files:
        session.persist()

    return {
        "pruned_entries": orphan_keys,
        "pruned_count": len(orphan_keys),
        "deleted_files": deleted_files,
    }


@app.delete("/api/project/thumb-cache")
def purge_thumb_cache() -> dict[str, Any]:
    _, out_dir = session.require()
    cache_dir = out_dir / ".thumb_cache"
    count = 0
    if cache_dir.is_dir():
        count = sum(1 for p in cache_dir.iterdir() if p.is_file())
        shutil.rmtree(cache_dir, ignore_errors=True)
    return {"purged_count": count}


@app.put("/api/state/{name:path}")
def update_state(name: str, state: ImageEditState) -> dict[str, Any]:
    session.resolve_source(name)
    # Preserve server-managed mask & export pointers so stale/undo state saves never drop them
    existing = session.states.get(name)
    if existing is not None:
        state.mask_file = existing.mask_file
        state.exported_mask_file = existing.exported_mask_file
        state.exported_file = existing.exported_file
    session.states[name] = state
    session.persist()
    return {"name": name, "state": state.model_dump()}


def _norm_path_key(p: Path) -> str:
    return os.path.normcase(str(p.resolve()))


def _planned_image_export_map(
    ws: Path,
    out_dir: Path,
    *,
    overrides: dict[str, str | None] | None = None,
) -> dict[str, str]:
    """Map normalized planned image export paths to their source relative key for collision checks."""
    ws_root = ws.resolve()
    planned: dict[str, str] = {}
    for p in list_images(ws, exclude_dir=out_dir):
        rel = p.relative_to(ws_root).as_posix()
        st = session.states.get(rel, ImageEditState())
        if st.excluded and (overrides is None or rel not in overrides):
            continue
        override = overrides.get(rel) if overrides else None
        exp_p = expected_export_path(
            p,
            out_dir,
            st,
            rel_dir=p.relative_to(ws_root).parent,
            override_stem=override,
        )
        planned[_norm_path_key(exp_p)] = rel
    # Excluded images' exports already on disk must not be overwritten or deleted
    for rel, st in session.states.items():
        if not st.excluded:
            continue
        for exported in (st.exported_file, st.exported_mask_file):
            if exported and (out_dir / exported).is_file():
                planned.setdefault(_norm_path_key(out_dir / exported), rel)
    return planned


def _remove_stale_exported_mask(
    source: Path,
    out_dir: Path,
    state: ImageEditState,
    *,
    rel_dir: Path,
    override_stem: str | None,
    mask_suffix: str,
    keep_path: Path | None,
    protected_image_paths: dict[str, str],
) -> bool:
    """Remove a previously exported mask file when a mask is deleted or its filename changes."""
    exp_root = export_dir(out_dir).resolve()
    keep_key = _norm_path_key(keep_path) if keep_path is not None else None
    candidates: list[Path] = []
    if state.exported_mask_file:
        candidates.append((out_dir / state.exported_mask_file).resolve())
    if keep_path is None:
        candidates.append(
            expected_mask_export_path(
                source,
                out_dir,
                state,
                rel_dir=rel_dir,
                override_stem=override_stem,
                mask_suffix=mask_suffix,
            ).resolve()
        )

    source_rel = (rel_dir / source.name).as_posix()
    removed_any = False
    # state.exported_file is the picture just written; it can sit at the old mask path after a rename
    seen: set[str] = {_norm_path_key(out_dir / state.exported_file)} if state.exported_file else set()
    for cand in candidates:
        key = _norm_path_key(cand)
        if key in seen or key == keep_key:
            continue
        seen.add(key)
        # Never delete a file that belongs to another active image's export
        if protected_image_paths.get(key, source_rel) != source_rel:
            continue
        if cand.is_relative_to(exp_root) and cand.is_file():
            cand.unlink()
            removed_any = True

    if keep_path is None and state.exported_mask_file is not None:
        state.exported_mask_file = None
        removed_any = True
    return removed_any


def _check_mask_collision(
    rel: str,
    planned_mask: Path,
    planned_images: dict[str, str],
    planned_masks: dict[str, str] | None = None,
) -> str | None:
    mask_key = _norm_path_key(planned_mask)
    img_owner = planned_images.get(mask_key)
    if img_owner is not None and img_owner != rel:
        return (
            f"Mask filename collision: mask '{planned_mask.name}' for '{rel}' "
            f"collides with exported image for '{img_owner}'. "
            "Change the project's mask suffix or rename one of the images."
        )
    if planned_masks is not None:
        mask_owner = planned_masks.get(mask_key)
        if mask_owner is not None and mask_owner != rel:
            return (
                f"Mask filename collision: mask '{planned_mask.name}' for '{rel}' "
                f"collides with mask for '{mask_owner}'."
            )
    return None


@app.post("/api/export/{name:path}")
def export_single(
    name: str,
    mode: ExportMode = Query("all"),
    mask_suffix: str | None = Query(None),
) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws, out_dir = session.require()
    rel_dir = source.relative_to(ws.resolve()).parent
    state = session.states.get(name, ImageEditState())
    effective_suffix = sanitize_mask_suffix(mask_suffix) if mask_suffix is not None else _project_mask_suffix(out_dir)
    planned_images = _planned_image_export_map(ws, out_dir)

    has_mask = resolve_mask_path(out_dir, state.mask_file) is not None
    if mode != "tags" and has_mask:
        planned_mask = expected_mask_export_path(
            source,
            out_dir,
            state,
            rel_dir=rel_dir,
            mask_suffix=effective_suffix,
        )
        collision = _check_mask_collision(name, planned_mask, planned_images)
        if collision:
            raise HTTPException(status_code=409, detail=collision)

    out_img, out_cap, out_mask, size = export_image(
        source,
        out_dir,
        state,
        rel_dir=rel_dir,
        mode=mode,
        mask_suffix=effective_suffix,
    )
    dirty_state = False
    if out_img is not None:
        state.exported = True
        state.exported_file = out_img.resolve().relative_to(out_dir.resolve()).as_posix()
        dirty_state = True
    if mode != "tags":
        if _remove_stale_exported_mask(
            source,
            out_dir,
            state,
            rel_dir=rel_dir,
            override_stem=None,
            mask_suffix=effective_suffix,
            keep_path=out_mask,
            protected_image_paths=planned_images,
        ):
            dirty_state = True
        if out_mask is not None:
            new_rel_mask = out_mask.resolve().relative_to(out_dir.resolve()).as_posix()
            if state.exported_mask_file != new_rel_mask:
                state.exported_mask_file = new_rel_mask
                dirty_state = True
    if dirty_state:
        session.states[name] = state
        session.persist()
    return {
        "name": name,
        "mode": mode,
        "output_image": str(out_img) if out_img else None,
        "output_caption": str(out_cap) if out_cap else None,
        "output_mask": str(out_mask) if out_mask else None,
        "width": size[0] if size else None,
        "height": size[1] if size else None,
    }


@app.post("/api/export-all")
def export_all(req: BatchExportRequest | None = None) -> dict[str, Any]:
    ws, out_dir = session.require()
    ws_root = ws.resolve()
    paths = list_images(ws, exclude_dir=out_dir)
    allowed = set(req.names) if req and req.names else None
    auto_rename = bool(req and req.auto_rename)
    rename_prefix = req.rename_prefix if req else ""
    mode: ExportMode = req.mode if req else "all"
    effective_suffix = (
        sanitize_mask_suffix(req.mask_suffix)
        if req and req.mask_suffix is not None
        else _project_mask_suffix(out_dir)
    )

    targets: list[tuple[Path, str]] = []
    skipped_excluded = 0
    for path in paths:
        rel = path.relative_to(ws_root).as_posix()
        if allowed is not None and rel not in allowed:
            continue
        state = session.states.get(rel, ImageEditState())
        if state.excluded and allowed is None:
            skipped_excluded += 1
            continue
        targets.append((path, rel))

    total = len(targets)
    overrides: dict[str, str | None] = {
        rel: (format_auto_export_stem(idx, total, rename_prefix) if auto_rename else None)
        for idx, (_p, rel) in enumerate(targets, start=1)
    }
    planned_images = _planned_image_export_map(ws, out_dir, overrides=overrides)
    planned_masks: dict[str, str] = {}

    exported = 0
    masks_exported = 0
    errors: list[str] = []
    state_dirty = False

    for idx, (path, rel) in enumerate(targets, start=1):
        state = session.states.get(rel, ImageEditState())
        rel_dir = path.relative_to(ws_root).parent
        override = overrides[rel]
        try:
            has_mask = resolve_mask_path(out_dir, state.mask_file) is not None
            if mode != "tags" and has_mask:
                planned_mask = expected_mask_export_path(
                    path,
                    out_dir,
                    state,
                    rel_dir=rel_dir,
                    override_stem=override,
                    mask_suffix=effective_suffix,
                )
                collision = _check_mask_collision(rel, planned_mask, planned_images, planned_masks)
                if collision:
                    errors.append(collision)
                    continue
                planned_masks[_norm_path_key(planned_mask)] = rel

            out_img, out_cap, out_mask, _ = export_image(
                path,
                out_dir,
                state,
                rel_dir=rel_dir,
                override_stem=override,
                mode=mode,
                mask_suffix=effective_suffix,
            )
            item_dirty = False
            if out_mask is not None:
                masks_exported += 1
            if out_img is not None:
                state.exported = True
                state.exported_file = out_img.resolve().relative_to(out_dir.resolve()).as_posix()
                item_dirty = True
                exported += 1
            elif out_cap is not None or out_mask is not None:
                exported += 1
            if mode != "tags":
                if _remove_stale_exported_mask(
                    path,
                    out_dir,
                    state,
                    rel_dir=rel_dir,
                    override_stem=override,
                    mask_suffix=effective_suffix,
                    keep_path=out_mask,
                    protected_image_paths=planned_images,
                ):
                    item_dirty = True
                if out_mask is not None:
                    new_rel_mask = out_mask.resolve().relative_to(out_dir.resolve()).as_posix()
                    if state.exported_mask_file != new_rel_mask:
                        state.exported_mask_file = new_rel_mask
                        item_dirty = True
            if item_dirty:
                session.states[rel] = state
                state_dirty = True
        except Exception as exc:
            errors.append(f"{rel}: {exc}")

    if state_dirty:
        session.persist()
    return {
        "mode": mode,
        "exported_count": exported,
        "masks_exported": masks_exported,
        "mask_suffix": effective_suffix,
        "skipped_excluded": skipped_excluded,
        "errors": errors,
        "output_dir": str(out_dir),
        "export_dir": str(export_dir(out_dir)),
    }


@app.websocket("/api/ws/export-all")
async def export_all_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    cancel_event = asyncio.Event()

    try:
        raw_req = await websocket.receive_json()
        req = BatchExportRequest.model_validate(raw_req or {})
    except Exception as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close()
        return

    if session.workspace_dir is None or session.output_dir is None:
        await websocket.send_json({"type": "error", "detail": "No workspace is currently open."})
        await websocket.close()
        return

    ws_dir, out_dir = session.workspace_dir, session.output_dir
    ws_root = ws_dir.resolve()
    paths = list_images(ws_dir, exclude_dir=out_dir)
    allowed = set(req.names) if req.names else None

    targets: list[tuple[Path, str]] = []
    skipped_excluded = 0
    for path in paths:
        rel = path.relative_to(ws_root).as_posix()
        if allowed is not None and rel not in allowed:
            continue
        state = session.states.get(rel, ImageEditState())
        if state.excluded and allowed is None:
            skipped_excluded += 1
            continue
        targets.append((path, rel))

    async def listen_for_cancel() -> None:
        try:
            while True:
                msg = await websocket.receive_json()
                if isinstance(msg, dict) and msg.get("type") == "cancel":
                    cancel_event.set()
                    return
        except (WebSocketDisconnect, Exception):
            cancel_event.set()

    listener = asyncio.create_task(listen_for_cancel())
    total = len(targets)
    exported = 0
    masks_exported = 0
    errors: list[str] = []
    effective_suffix = (
        sanitize_mask_suffix(req.mask_suffix)
        if req.mask_suffix is not None
        else _project_mask_suffix(out_dir)
    )
    overrides: dict[str, str | None] = {
        rel: (format_auto_export_stem(idx, total, req.rename_prefix) if req.auto_rename else None)
        for idx, (_p, rel) in enumerate(targets, start=1)
    }
    planned_images = _planned_image_export_map(ws_dir, out_dir, overrides=overrides)
    planned_masks: dict[str, str] = {}

    def _export_one(path: Path, rel: str, idx: int) -> tuple[bool, bool]:
        state = session.states.get(rel, ImageEditState())
        rel_dir = path.relative_to(ws_root).parent
        override = overrides[rel]
        has_mask = resolve_mask_path(out_dir, state.mask_file) is not None
        if req.mode != "tags" and has_mask:
            planned_mask = expected_mask_export_path(
                path,
                out_dir,
                state,
                rel_dir=rel_dir,
                override_stem=override,
                mask_suffix=effective_suffix,
            )
            collision = _check_mask_collision(rel, planned_mask, planned_images, planned_masks)
            if collision:
                raise ValueError(collision)
            planned_masks[_norm_path_key(planned_mask)] = rel

        out_img, out_cap, out_mask, _ = export_image(
            path,
            out_dir,
            state,
            rel_dir=rel_dir,
            override_stem=override,
            mode=req.mode,
            mask_suffix=effective_suffix,
        )
        wrote_mask = out_mask is not None
        dirty = False
        if out_img is not None:
            state.exported = True
            state.exported_file = out_img.resolve().relative_to(out_dir.resolve()).as_posix()
            dirty = True
        if req.mode != "tags":
            if _remove_stale_exported_mask(
                path,
                out_dir,
                state,
                rel_dir=rel_dir,
                override_stem=override,
                mask_suffix=effective_suffix,
                keep_path=out_mask,
                protected_image_paths=planned_images,
            ):
                dirty = True
            if out_mask is not None:
                new_rel_mask = out_mask.resolve().relative_to(out_dir.resolve()).as_posix()
                if state.exported_mask_file != new_rel_mask:
                    state.exported_mask_file = new_rel_mask
                    dirty = True
        if dirty:
            session.states[rel] = state
            session.persist()
        return (out_img is not None or out_cap is not None or wrote_mask), wrote_mask

    try:
        await websocket.send_json({"type": "start", "total": total})
        for idx, (path, rel) in enumerate(targets, start=1):
            if cancel_event.is_set():
                break
            try:
                wrote, wrote_mask = await anyio.to_thread.run_sync(_export_one, path, rel, idx)
                if wrote:
                    exported += 1
                if wrote_mask:
                    masks_exported += 1
                await websocket.send_json(
                    {
                        "type": "progress",
                        "done": idx,
                        "total": total,
                        "name": rel,
                    }
                )
            except Exception as exc:
                err_text = f"{rel}: {exc}"
                errors.append(err_text)
                await websocket.send_json(
                    {
                        "type": "progress",
                        "done": idx,
                        "total": total,
                        "name": rel,
                        "error": err_text,
                    }
                )

        try:
            await websocket.send_json(
                {
                    "type": "done",
                    "mode": req.mode,
                    "exported_count": exported,
                    "masks_exported": masks_exported,
                    "skipped_excluded": skipped_excluded,
                    "cancelled": cancel_event.is_set(),
                    "errors": errors,
                    "output_dir": str(out_dir),
                }
            )
        except Exception:
            pass
    finally:
        listener.cancel()
        try:
            await websocket.close()
        except Exception:
            pass


# --- Phase 2: Inpainting ---
@app.post("/api/inpaint/{name:path}")
def run_inpaint(name: str, req: InpaintRequest) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws, out_dir = session.require()
    state = session.states.get(name, ImageEditState())

    base_path = session.active_image_path(name, use_inpaint=True)
    base_img = load_oriented_image(base_path)
    raw_b64 = req.mask_png_base64.split(",", 1)[-1].strip()
    if len(raw_b64) > (_MAX_UPLOAD_BYTES * 4) // 3 + 4:
        raise HTTPException(status_code=413, detail="Mask payload exceeds the 50 MB upload limit.")
    mask = inpaint_service.decode_mask(req.mask_png_base64, base_img.size, state)

    result = inpaint_service.run(
        base_img,
        mask,
        method=req.method,
        radius=req.radius,
        prompt=req.prompt,
    )

    rel_parent = source.relative_to(ws.resolve()).parent
    cache_dir = (out_dir / ".inpaint_cache" / rel_parent) if str(rel_parent) != "." else (out_dir / ".inpaint_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cache_dir / f"{source.stem}.png"
    result.save(out_file, format="PNG")
    rel_path = out_file.relative_to(out_dir).as_posix()

    state.inpainted_file = rel_path
    state.exported = False
    session.states[name] = state
    session.persist()
    return {"name": name, "state": state.model_dump()}


@app.delete("/api/inpaint/{name:path}")
def clear_inpaint(name: str) -> dict[str, Any]:
    session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    if state.inpainted_file:
        cached = resolve_inpaint_path(out_dir, state.inpainted_file)
        if cached is not None:
            cached.unlink()
        state.inpainted_file = None
        state.exported = False
        session.states[name] = state
        session.persist()
    return {"name": name, "state": state.model_dump()}


# --- Training Masks (Masked Loss Training) ---
def _load_existing_source_mask(out_dir: Path, state: ImageEditState):
    from PIL import Image as PILImage

    existing_path = resolve_mask_path(out_dir, state.mask_file)
    if existing_path is None:
        return None
    with PILImage.open(existing_path) as m:
        return m.convert("L")


def _save_training_mask(
    name: str,
    source: Path,
    ws: Path,
    out_dir: Path,
    mask_l: Any,
    *,
    mask_feather: float | None = None,
) -> tuple[ImageEditState, dict[str, float]]:
    state = session.states.get(name, ImageEditState())
    rel_parent = source.relative_to(ws.resolve()).parent
    cache_dir = (
        (out_dir / ".mask_cache" / rel_parent)
        if str(rel_parent) != "."
        else (out_dir / ".mask_cache")
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Include the full filename + extension so a.jpg and a.png never collide in .mask_cache
    out_file = cache_dir / f"{source.name}.png"
    mask_l.convert("L").save(out_file, format="PNG")
    rel_path = out_file.relative_to(out_dir).as_posix()

    state.mask_file = rel_path
    if mask_feather is not None:
        state.mask_feather = float(max(0.0, min(100.0, mask_feather)))
    state.exported = False
    session.states[name] = state
    session.persist()

    effective = apply_mask_edits(mask_l, state, apply_crop_and_resize=True, apply_feather=True)
    return state, compute_mask_stats(effective)


@app.get("/api/mask/{name:path}")
def get_training_mask(
    name: str,
    orient: bool = Query(True),
    apply_feather: bool = Query(False),
    apply_crop: bool = Query(False),
) -> Response:
    from PIL import Image as PILImage

    session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    mask_path = resolve_mask_path(out_dir, state.mask_file)
    if mask_path is None:
        raise HTTPException(status_code=404, detail=f"No training mask for image: {name}")

    with PILImage.open(mask_path) as raw_m:
        mask_l = raw_m.convert("L")

    if orient:
        mask_l = apply_mask_edits(
            mask_l,
            state,
            apply_crop_and_resize=apply_crop,
            apply_feather=apply_feather,
        )
    buf = io.BytesIO()
    mask_l.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.put("/api/mask/{name:path}")
def put_training_mask(name: str, req: PutMaskRequest) -> dict[str, Any]:
    from PIL import Image as PILImage

    source = session.resolve_source(name)
    ws, out_dir = session.require()
    state = session.states.get(name, ImageEditState())

    if req.mask_png_base64:
        raw_b64 = req.mask_png_base64.split(",", 1)[-1].strip()
        if len(raw_b64) > (_MAX_UPLOAD_BYTES * 4) // 3 + 4:
            raise HTTPException(status_code=413, detail="Mask payload exceeds the 50 MB upload limit.")
        try:
            raw_bytes = base64.b64decode(raw_b64)
            with PILImage.open(io.BytesIO(raw_bytes)) as im:
                incoming = im.convert("L")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid mask image data: {exc}") from exc
    elif req.file_path:
        p = Path(req.file_path).expanduser().resolve()
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"Mask file not found: {p}")
        if p.stat().st_size > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Mask file exceeds the 50 MB limit.")
        try:
            with PILImage.open(p) as im:
                incoming = im.convert("L")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Unsupported mask image: {exc}") from exc
    else:
        if req.mask_feather is not None and state.mask_file:
            existing = _load_existing_source_mask(out_dir, state)
            if existing is None:
                raise HTTPException(status_code=404, detail=f"No training mask for image: {name}")
            state.mask_feather = float(req.mask_feather)
            state.exported = False
            session.states[name] = state
            session.persist()
            effective = apply_mask_edits(existing, state, apply_crop_and_resize=True, apply_feather=True)
            return {
                "name": name,
                "state": state.model_dump(),
                "stats": compute_mask_stats(effective),
            }
        raise HTTPException(
            status_code=400,
            detail="Provide mask_png_base64 or file_path (or mask_feather for an existing mask).",
        )

    nat_size = get_image_size(source)
    existing = (
        _load_existing_source_mask(out_dir, state)
        if req.space in ("post_crop", "post_orientation")
        else None
    )
    source_mask = map_mask_to_source_space(
        incoming,
        nat_size,
        state,
        space=req.space,
        existing_source_mask=existing,
        fallback_fill=255,
    )
    saved_state, stats = _save_training_mask(
        name,
        source,
        ws,
        out_dir,
        source_mask,
        mask_feather=req.mask_feather,
    )
    return {"name": name, "state": saved_state.model_dump(), "stats": stats}


@app.post("/api/mask/{name:path}/shapes")
def create_training_mask_shapes(name: str, req: MaskShapesRequest) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    nat_size = get_image_size(source)
    existing = _load_existing_source_mask(out_dir, state)

    try:
        source_mask = render_mask_shapes(
            nat_size,
            state,
            req.shapes,
            space=req.space,
            base=req.base,
            existing_source_mask=existing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    saved_state, stats = _save_training_mask(
        name,
        source,
        ws,
        out_dir,
        source_mask,
        mask_feather=req.mask_feather,
    )
    return {"name": name, "state": saved_state.model_dump(), "stats": stats}


@app.post("/api/mask/{name:path}/from-chroma-key")
def create_training_mask_from_chroma_key(name: str) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    base_path = session.active_image_path(name, use_inpaint=True)
    img = load_oriented_image(base_path)
    source_mask = compute_chroma_key_mask(img, state.chroma_key)
    saved_state, stats = _save_training_mask(name, source, ws, out_dir, source_mask)
    return {"name": name, "state": saved_state.model_dump(), "stats": stats}


@app.delete("/api/mask/{name:path}")
def delete_training_mask(name: str) -> dict[str, Any]:
    session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    if state.mask_file:
        cached = resolve_mask_path(out_dir, state.mask_file)
        if cached is not None:
            cached.unlink()
        state.mask_file = None
        state.mask_feather = 0.0
        state.exported = False
        session.states[name] = state
        session.persist()
    return {"name": name, "state": state.model_dump()}


# --- Phase 3: Auto-Captioning & Batch Caption Utilities ---
@app.post("/api/caption/{name:path}")
def caption_single(name: str, cfg: CaptionConfig) -> dict[str, Any]:
    target = session.active_image_path(name, use_inpaint=True)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    img = load_oriented_image(target)
    if cfg.use_edited:
        img = apply_edits(img, state, allow_ai_upscale=False, output_dir=out_dir)

    result = caption_service.generate(img, cfg)
    app_settings = load_settings()
    if app_settings.auto_filter_banned:
        banned_keys = get_banned_tag_keys()
        if banned_keys:
            result["caption"] = filter_tags_from_caption(
                result["caption"], (), precomputed_keys=banned_keys
            )
    merged = merge_caption(state.caption, result["caption"], cfg.write_mode)
    state.caption = merged
    result["caption"] = merged
    session.states[name] = state
    session.persist()
    return {"name": name, **result}


@app.post("/api/caption-batch")
def caption_batch(req: BatchCaptionRequest) -> dict[str, Any]:
    ws, out_dir = session.require()
    paths = list_images(ws, exclude_dir=out_dir)
    allowed = set(req.names) if req.names else None
    app_settings = load_settings()
    banned_keys = get_banned_tag_keys() if app_settings.auto_filter_banned else frozenset()
    captioned = 0
    errors: list[str] = []
    captions: dict[str, str] = {}

    for path in paths:
        rel = path.relative_to(ws.resolve()).as_posix()
        if allowed is not None and rel not in allowed:
            continue
        state = session.states.get(rel, ImageEditState())
        if state.excluded and allowed is None:
            continue
        if req.write_mode == "replace" and not req.overwrite and state.caption.strip():
            continue
        try:
            target = session.active_image_path(rel, use_inpaint=True)
            img = load_oriented_image(target)
            if req.use_edited:
                img = apply_edits(img, state, allow_ai_upscale=False, output_dir=out_dir)
            result = caption_service.generate(img, req)
            if banned_keys:
                result["caption"] = filter_tags_from_caption(
                    result["caption"], (), precomputed_keys=banned_keys
                )
            state.caption = merge_caption(state.caption, result["caption"], req.write_mode)
            session.states[rel] = state
            captions[rel] = state.caption
            captioned += 1
        except Exception as exc:
            errors.append(f"{rel}: {exc}")

    session.persist()
    return {"captioned_count": captioned, "errors": errors, "captions": captions}


@app.websocket("/api/ws/caption-batch")
async def caption_batch_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    cancel_event = asyncio.Event()

    try:
        raw_req = await websocket.receive_json()
        req = BatchCaptionRequest.model_validate(raw_req)
    except Exception as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close()
        return

    if session.workspace_dir is None or session.output_dir is None:
        await websocket.send_json({"type": "error", "detail": "No workspace is currently open."})
        await websocket.close()
        return

    ws_dir, out_dir = session.workspace_dir, session.output_dir
    ws_root = ws_dir.resolve()
    paths = list_images(ws_dir, exclude_dir=out_dir)
    allowed = set(req.names) if req.names else None
    app_settings = load_settings()
    banned_keys = get_banned_tag_keys() if app_settings.auto_filter_banned else frozenset()

    targets: list[tuple[Path, str]] = []
    for path in paths:
        rel = path.relative_to(ws_root).as_posix()
        if allowed is not None and rel not in allowed:
            continue
        state = session.states.get(rel, ImageEditState())
        if state.excluded and allowed is None:
            continue
        if req.write_mode == "replace" and not req.overwrite and state.caption.strip():
            continue
        targets.append((path, rel))

    async def listen_for_cancel() -> None:
        try:
            while True:
                msg = await websocket.receive_json()
                if isinstance(msg, dict) and msg.get("type") == "cancel":
                    cancel_event.set()
                    return
        except (WebSocketDisconnect, Exception):
            cancel_event.set()

    listener = asyncio.create_task(listen_for_cancel())
    total = len(targets)
    captioned = 0
    errors: list[str] = []

    def _caption_one(rel: str) -> str:
        state = session.states.get(rel, ImageEditState())
        target = session.active_image_path(rel, use_inpaint=True)
        img = load_oriented_image(target)
        if req.use_edited:
            img = apply_edits(img, state, allow_ai_upscale=False, output_dir=out_dir)
        result = caption_service.generate(img, req)
        if banned_keys:
            result["caption"] = filter_tags_from_caption(
                result["caption"], (), precomputed_keys=banned_keys
            )
        merged = merge_caption(state.caption, result["caption"], req.write_mode)
        state.caption = merged
        session.states[rel] = state
        session.persist()
        return merged

    try:
        await websocket.send_json({"type": "start", "total": total})
        for idx, (_path, rel) in enumerate(targets, start=1):
            if cancel_event.is_set():
                break
            try:
                caption = await anyio.to_thread.run_sync(_caption_one, rel)
                captioned += 1
                await websocket.send_json(
                    {
                        "type": "progress",
                        "done": idx,
                        "total": total,
                        "name": rel,
                        "caption": caption,
                    }
                )
            except Exception as exc:
                err_text = f"{rel}: {exc}"
                errors.append(err_text)
                await websocket.send_json(
                    {
                        "type": "progress",
                        "done": idx,
                        "total": total,
                        "name": rel,
                        "error": err_text,
                    }
                )

        try:
            await websocket.send_json(
                {
                    "type": "done",
                    "captioned_count": captioned,
                    "cancelled": cancel_event.is_set(),
                    "errors": errors,
                }
            )
        except Exception:
            pass
    finally:
        listener.cancel()
        try:
            await websocket.close()
        except Exception:
            pass


@app.post("/api/captions/find-replace")
def find_replace_captions(req: FindReplaceRequest) -> dict[str, Any]:
    ws, _ = session.require()
    ws_root = ws.resolve()
    if not req.find:
        raise HTTPException(status_code=400, detail="Search text cannot be empty.")

    allowed = set(req.names) if req.names else None
    flags = 0 if req.case_sensitive else re.IGNORECASE
    pattern = re.compile(re.escape(req.find), flags)
    updated = 0
    captions: dict[str, str] = {}

    for name, state in session.states.items():
        if not (ws_root / name).is_file():
            continue
        if allowed is not None and name not in allowed:
            continue
        if allowed is None and state.excluded:
            continue
        if not state.caption:
            continue
        new_caption, count = pattern.subn(req.replace, state.caption)
        if count > 0:
            state.caption = new_caption
            captions[name] = new_caption
            updated += 1

    if updated > 0:
        session.persist()
    return {"updated_count": updated, "captions": captions}


@app.post("/api/captions/bulk-edit")
def bulk_edit_captions(req: BulkTagRequest) -> dict[str, Any]:
    ws, _ = session.require()
    ws_root = ws.resolve()
    allowed = set(req.names) if req.names else None
    remove_keys = (
        get_banned_tag_keys()
        if req.action == "strip_banned"
        else frozenset(normalize_tag_key(t) for t in req.tags if t.strip())
    )
    updated = 0
    captions: dict[str, str] = {}

    for name, state in session.states.items():
        if not (ws_root / name).is_file():
            continue
        if allowed is not None and name not in allowed:
            continue
        if allowed is None and state.excluded:
            continue
        orig = state.caption
        if req.action == "add_prefix":
            new_cap = add_tags_to_caption(orig, req.tags, "prefix")
        elif req.action == "add_suffix":
            new_cap = add_tags_to_caption(orig, req.tags, "suffix")
        else:
            new_cap = filter_tags_from_caption(orig, (), precomputed_keys=remove_keys)

        if new_cap != orig:
            state.caption = new_cap
            captions[name] = new_cap
            updated += 1

    if updated > 0:
        session.persist()
    return {"updated_count": updated, "captions": captions}


@app.post("/api/transforms/bulk")
def bulk_transform(req: BulkTransformRequest) -> dict[str, Any]:
    ws, out_dir = session.require()
    paths = list_images(ws, exclude_dir=out_dir)
    allowed = set(req.names) if req.names else None
    updated = 0
    updated_states: dict[str, Any] = {}

    for path in paths:
        rel = path.relative_to(ws.resolve()).as_posix()
        if allowed is not None and rel not in allowed:
            continue
        state = session.states.get(rel, ImageEditState())
        if allowed is None and state.excluded:
            continue

        if req.reset_transforms:
            state.rotate90 = 0
            state.straighten = 0.0
            state.flip_h = False
            state.flip_v = False
            state.crop = None
        else:
            if req.set_rotate90 is not None:
                state.rotate90 = req.set_rotate90
            elif req.rotate_delta:
                state.rotate90 = ((state.rotate90 + req.rotate_delta) % 360)  # type: ignore[assignment]
            if req.flip_h is not None:
                state.flip_h = req.flip_h
            if req.flip_v is not None:
                state.flip_v = req.flip_v
            if req.straighten is not None:
                state.straighten = req.straighten

            if req.clear_crop:
                state.crop = None
            elif req.copy_crop is not None:
                state.crop = req.copy_crop
            elif req.border_trim is not None:
                w, h = get_image_size(path)
                eff_w, eff_h = (h, w) if state.rotate90 in (90, 270) else (w, h)
                state.crop = inset_crop_box(
                    eff_w,
                    eff_h,
                    top=req.border_trim.top,
                    right=req.border_trim.right,
                    bottom=req.border_trim.bottom,
                    left=req.border_trim.left,
                    unit=req.border_trim.unit,
                )
            elif req.auto_trim_border:
                target_path = session.active_image_path(rel, use_inpaint=True)
                oriented = apply_orientation(load_oriented_image(target_path), state)
                detected = detect_solid_border_crop(oriented, tolerance=req.auto_trim_tolerance)
                if detected is not None:
                    state.crop = detected

            if req.apply_target_mp:
                state.target_mp = req.target_mp
            if req.round_to is not None:
                state.round_to = req.round_to
            if req.upscaler is not None:
                state.upscaler = req.upscaler
            if req.upscale_preset is not None:
                state.upscale_preset = req.upscale_preset
            if req.upscale_model_path is not None:
                state.upscale_model_path = req.upscale_model_path
            if req.output_format is not None:
                state.output_format = req.output_format

        state.exported = False
        session.states[rel] = state
        updated_states[rel] = state.model_dump()
        updated += 1

    if updated > 0:
        session.persist()
    return {"updated_count": updated, "states": updated_states}


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return load_settings().model_dump()


@app.put("/api/settings")
def update_settings(settings: AppSettings) -> dict[str, Any]:
    # Preserve recent_projects if caller omitted or sent stale list
    existing = load_settings()
    if not settings.recent_projects and existing.recent_projects:
        settings.recent_projects = existing.recent_projects
    saved = save_settings(settings)
    return saved.model_dump()


@app.post("/api/models/unload")
def unload_models() -> dict[str, Any]:
    unloaded = [*inpaint_service.unload(), *caption_service.unload(), *upscale_service.unload()]
    _, _, vram_mb = _gpu_status()
    return {"unloaded": unloaded, "vram_allocated_mb": vram_mb}


# --- AI-Addressable REST & MCP Helpers ---
def _caption_tags(caption: str) -> list[str]:
    return [
        part
        for line in caption.splitlines()
        for raw in line.split(",")
        if (part := raw.strip())
    ]


def _image_summary_dict(
    name: str,
    path: Path,
    state: ImageEditState,
    *,
    include_effects: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    w, h = get_image_size(path)
    subfolder = name.rsplit("/", 1)[0] if "/" in name else ""
    summary: dict[str, Any] = {
        "name": name,
        "subfolder": subfolder,
        "width": w,
        "height": h,
        "caption": state.caption,
        "tags": _caption_tags(state.caption),
        "excluded": state.excluded,
        "exported": state.exported,
        "exported_file": state.exported_file,
        "export_stem": state.export_stem,
        "has_crop": state.crop is not None,
        "has_inpaint": bool(state.inpainted_file),
        "has_mask": bool(state.mask_file),
        "mask_feather": state.mask_feather,
        "has_chroma_key": state.chroma_key.enabled,
        "has_bg_replacement": state.chroma_key.bg_enabled,
        "has_color_adjust": not state.color_adjust.is_identity(),
        "rotate90": state.rotate90,
        "flip_h": state.flip_h,
        "flip_v": state.flip_v,
    }
    if include_effects:
        summary["crop"] = state.crop.model_dump() if state.crop is not None else None
        summary["straighten"] = state.straighten
        summary["chroma_key"] = state.chroma_key.model_dump()
        summary["color_adjust"] = state.color_adjust.model_dump()
        if state.mask_file and out_dir is not None:
            existing = _load_existing_source_mask(out_dir, state)
            if existing is not None:
                eff_mask = apply_mask_edits(
                    existing,
                    state,
                    apply_crop_and_resize=True,
                    apply_feather=True,
                )
                summary["mask_stats"] = compute_mask_stats(eff_mask)
    return summary


@app.get("/api/workspace")
def get_workspace(
    include_excluded: bool = Query(False),
    subfolder: str | None = Query(None),
    has_tag: str | None = Query(None),
    missing_caption: bool = Query(False),
    has_mask: bool | None = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=2000),
) -> dict[str, Any]:
    ws, out = session.require()
    ws_root = ws.resolve()
    paths = list_images(ws, exclude_dir=out)
    want_tag = normalize_tag_key(has_tag) if has_tag and has_tag.strip() else None
    want_sub = subfolder.strip().strip("/") if subfolder is not None else None

    total = len(paths)
    excluded_count = 0
    matched: list[dict[str, Any]] = []

    for path in paths:
        rel = path.relative_to(ws_root).as_posix()
        state = session.states.get(rel, ImageEditState())
        if state.excluded:
            excluded_count += 1
            if not include_excluded:
                continue
        rel_sub = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if want_sub is not None and rel_sub != want_sub:
            continue
        if missing_caption and state.caption.strip():
            continue
        if has_mask is not None and bool(state.mask_file) != has_mask:
            continue
        if want_tag is not None:
            keys = {normalize_tag_key(t) for t in _caption_tags(state.caption)}
            if want_tag not in keys:
                continue
        try:
            matched.append(_image_summary_dict(rel, path, state))
        except Exception:
            continue

    return {
        "workspace_dir": str(ws),
        "output_dir": str(out),
        "total_images": total,
        "active_images": total - excluded_count,
        "excluded_images": excluded_count,
        "matched_count": len(matched),
        "offset": offset,
        "limit": limit,
        "images": matched[offset : offset + limit],
    }


@app.get("/api/image-info/{name:path}")
def get_image_info(name: str) -> dict[str, Any]:
    source = session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    return _image_summary_dict(name, source, state, include_effects=True, out_dir=out_dir)


@app.get("/api/preview/{name:path}")
def get_preview(
    name: str,
    max_size: int = Query(1024, ge=128, le=2048),
    quality: int = Query(85, ge=50, le=95),
    apply_effects: bool = Query(True),
    show_mask: bool = Query(False),
    mask_opacity: float = Query(0.55, ge=0.0, le=1.0),
) -> Response:
    target = session.active_image_path(name, use_inpaint=True)
    _, out_dir = session.require()
    state = session.states.get(name)
    data = render_thumbnail_bytes(
        target,
        max_size=max_size,
        state=state,
        quality=quality,
        output_dir=out_dir,
        apply_effects=apply_effects,
        show_mask=show_mask,
        mask_opacity=mask_opacity,
    )
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/tags/summary")
def get_tag_summary(
    include_excluded: bool = Query(False),
    min_count: int = Query(1, ge=1),
    limit: int = Query(250, ge=1, le=5000),
    include_images: bool = Query(True),
) -> dict[str, Any]:
    ws, out = session.require()
    ws_root = ws.resolve()
    paths = list_images(ws, exclude_dir=out)

    total_images = 0
    captioned_images = 0
    tag_images: dict[str, list[str]] = {}
    tag_spellings: dict[str, Counter[str]] = {}

    for path in paths:
        rel = path.relative_to(ws_root).as_posix()
        state = session.states.get(rel, ImageEditState())
        if state.excluded and not include_excluded:
            continue
        total_images += 1
        tags = _caption_tags(state.caption)
        if tags:
            captioned_images += 1
        seen_in_image: set[str] = set()
        for raw_tag in tags:
            key = normalize_tag_key(raw_tag)
            if not key or key in seen_in_image:
                continue
            seen_in_image.add(key)
            tag_images.setdefault(key, []).append(rel)
            tag_spellings.setdefault(key, Counter())[raw_tag] += 1

    entries: list[dict[str, Any]] = []
    for key, imgs in tag_images.items():
        if len(imgs) < min_count:
            continue
        display = tag_spellings[key].most_common(1)[0][0]
        entry: dict[str, Any] = {"tag": display, "key": key, "count": len(imgs)}
        if include_images:
            entry["images"] = imgs
        entries.append(entry)

    entries.sort(key=lambda e: (-e["count"], e["key"]))
    return {
        "total_images": total_images,
        "captioned_images": captioned_images,
        "unique_tags": len(tag_images),
        "tags": entries[:limit],
    }


@app.patch("/api/caption/{name:path}")
def patch_caption(name: str, req: PatchCaptionRequest) -> dict[str, Any]:
    session.resolve_source(name)
    state = session.states.get(name, ImageEditState())
    cap = req.caption if req.caption is not None else state.caption
    if req.replace_tags:
        cap = replace_tags_in_caption(cap, req.replace_tags)
    if req.remove_tags:
        cap = filter_tags_from_caption(cap, req.remove_tags)
    if req.add_prefix:
        cap = add_tags_to_caption(cap, req.add_prefix, "prefix")
    if req.add_suffix:
        cap = add_tags_to_caption(cap, req.add_suffix, "suffix")

    state.caption = cap
    if req.excluded is not None:
        state.excluded = req.excluded
    session.states[name] = state
    session.persist()
    return {
        "name": name,
        "caption": state.caption,
        "tags": _caption_tags(state.caption),
        "excluded": state.excluded,
    }


@app.post("/api/captions/merge-tags")
def merge_tags(req: MergeTagsRequest) -> dict[str, Any]:
    ws, _ = session.require()
    ws_root = ws.resolve()
    mapping: dict[str, str] = {src: req.target_tag for src in req.source_tags if src.strip()}
    mapping.update(req.mapping)
    if not mapping:
        raise HTTPException(status_code=400, detail="Provide a non-empty mapping or source_tags.")

    allowed = set(req.names) if req.names else None
    updated = 0
    captions: dict[str, str] = {}

    for name, state in session.states.items():
        if not (ws_root / name).is_file():
            continue
        if allowed is not None and name not in allowed:
            continue
        if allowed is None and state.excluded:
            continue
        orig = state.caption
        new_cap = replace_tags_in_caption(orig, mapping)
        if new_cap != orig:
            state.caption = new_cap
            captions[name] = new_cap
            updated += 1

    if updated > 0:
        session.persist()
    return {"updated_count": updated, "captions": captions}


def _apply_visual_effects_patch(
    state: ImageEditState,
    req: PatchVisualEffectsRequest,
    out_dir: Path,
) -> bool:
    orig_color = state.color_adjust.model_dump()
    orig_ck = state.chroma_key.model_dump()

    color_data = ColorAdjustments().model_dump() if req.reset_color else dict(orig_color)
    if req.color_adjust:
        color_data.update({k: v for k, v in req.color_adjust.items() if v is not None})

    ck_data = ChromaKeySettings().model_dump() if req.reset_chroma_key else dict(orig_ck)
    bg_color_data = (
        ColorAdjustments().model_dump()
        if (req.reset_chroma_key or req.reset_bg_color)
        else dict(ck_data.get("bg_color_adjust") or {})
    )
    if req.chroma_key:
        for k, v in req.chroma_key.items():
            if k == "bg_color_adjust" and isinstance(v, dict):
                bg_color_data.update({bk: bv for bk, bv in v.items() if bv is not None})
            elif v is not None or k == "bg_image":
                ck_data[k] = v
    if req.bg_color_adjust:
        bg_color_data.update({k: v for k, v in req.bg_color_adjust.items() if v is not None})
    ck_data["bg_color_adjust"] = bg_color_data

    try:
        new_color = ColorAdjustments.model_validate(color_data)
        new_ck = ChromaKeySettings.model_validate(ck_data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid visual effects parameters: {exc}") from exc

    if new_ck.bg_image:
        bg_root = (out_dir / ".bg_cache").resolve()
        bg_target = (out_dir / new_ck.bg_image).resolve()
        if not bg_target.is_relative_to(bg_root) or not bg_target.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Background image not found in .bg_cache: {new_ck.bg_image}",
            )

    changed = new_color.model_dump() != orig_color or new_ck.model_dump() != orig_ck
    state.color_adjust = new_color
    state.chroma_key = new_ck
    if changed:
        state.exported = False
    return changed


@app.patch("/api/effects/{name:path}")
def patch_visual_effects(name: str, req: PatchVisualEffectsRequest) -> dict[str, Any]:
    session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    _apply_visual_effects_patch(state, req, out_dir)
    session.states[name] = state
    session.persist()
    return {
        "name": name,
        "color_adjust": state.color_adjust.model_dump(),
        "chroma_key": state.chroma_key.model_dump(),
    }


@app.post("/api/effects/bulk")
def bulk_update_visual_effects(req: BulkVisualEffectsRequest) -> dict[str, Any]:
    ws, out_dir = session.require()
    ws_root = ws.resolve()
    paths = list_images(ws, exclude_dir=out_dir)
    allowed = set(req.names) if req.names else None
    updated = 0
    updated_names: list[str] = []

    for path in paths:
        rel = path.relative_to(ws_root).as_posix()
        if allowed is not None and rel not in allowed:
            continue
        state = session.states.get(rel, ImageEditState())
        if allowed is None and state.excluded:
            continue
        changed = _apply_visual_effects_patch(state, req, out_dir)
        session.states[rel] = state
        if changed:
            updated += 1
            updated_names.append(rel)

    if updated > 0:
        session.persist()
    return {"updated_count": updated, "updated_images": updated_names}


@app.patch("/api/transform/{name:path}")
def patch_transform(name: str, req: PatchTransformRequest) -> dict[str, Any]:
    session.resolve_source(name)
    state = session.states.get(name, ImageEditState())
    orig = (state.crop, state.rotate90, state.straighten, state.flip_h, state.flip_v)

    if req.reset_transform:
        state.crop = None
        state.rotate90 = 0
        state.straighten = 0.0
        state.flip_h = False
        state.flip_v = False

    if req.rotate90 is not None:
        state.rotate90 = req.rotate90
    if req.straighten is not None:
        state.straighten = req.straighten
    if req.flip_h is not None:
        state.flip_h = req.flip_h
    if req.flip_v is not None:
        state.flip_v = req.flip_v
    if req.clear_crop:
        state.crop = None
    elif req.crop is not None:
        state.crop = CropBox(**req.crop.model_dump())

    if (state.crop, state.rotate90, state.straighten, state.flip_h, state.flip_v) != orig:
        state.exported = False

    session.states[name] = state
    session.persist()
    return {
        "name": name,
        "crop": state.crop.model_dump() if state.crop is not None else None,
        "rotate90": state.rotate90,
        "straighten": state.straighten,
        "flip_h": state.flip_h,
        "flip_v": state.flip_v,
    }


class _InProcessStudioBackend:
    """In-process adapter so mounted /mcp shares FastAPI's live WorkspaceSession."""

    def list_projects(self) -> dict[str, Any]:
        return list_projects()

    def open_workspace(self, workspace_dir: str, output_dir: str | None = None) -> dict[str, Any]:
        data = open_workspace(OpenWorkspaceRequest(workspace_dir=workspace_dir, output_dir=output_dir))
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
        return get_workspace(
            include_excluded=include_excluded,
            subfolder=subfolder,
            has_tag=has_tag,
            missing_caption=missing_caption,
            has_mask=has_mask,
            offset=offset,
            limit=limit,
        )

    def get_tag_summary(
        self,
        *,
        include_excluded: bool = False,
        min_count: int = 1,
        limit: int = 200,
        include_images: bool = True,
    ) -> dict[str, Any]:
        return get_tag_summary(
            include_excluded=include_excluded,
            min_count=min_count,
            limit=limit,
            include_images=include_images,
        )

    def get_image_info_and_preview(
        self,
        name: str,
        max_size: int = 1024,
        apply_effects: bool = True,
        show_mask: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        meta = get_image_info(name)
        target = session.active_image_path(name, use_inpaint=True)
        _, out_dir = session.require()
        state = session.states.get(name)
        jpeg_bytes = render_thumbnail_bytes(
            target,
            max_size=max_size,
            state=state,
            quality=85,
            output_dir=out_dir,
            apply_effects=apply_effects,
            show_mask=show_mask,
        )
        return meta, jpeg_bytes

    def list_backgrounds(self) -> dict[str, Any]:
        return list_backgrounds()

    def add_background_from_file(self, file_path: str) -> dict[str, Any]:
        _, out_dir = session.require()
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"Background file not found: {p}")
        if p.stat().st_size > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Background image exceeds the 50 MB upload limit.")
        return _save_background_bytes(out_dir, p.read_bytes(), p.name)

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
        return patch_visual_effects(
            name,
            PatchVisualEffectsRequest(
                color_adjust=color_adjust,
                chroma_key=chroma_key,
                bg_color_adjust=bg_color_adjust,
                reset_color=reset_color,
                reset_chroma_key=reset_chroma_key,
                reset_bg_color=reset_bg_color,
            ),
        )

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
        return bulk_update_visual_effects(
            BulkVisualEffectsRequest(
                names=names,
                color_adjust=color_adjust,
                chroma_key=chroma_key,
                bg_color_adjust=bg_color_adjust,
                reset_color=reset_color,
                reset_chroma_key=reset_chroma_key,
                reset_bg_color=reset_bg_color,
            )
        )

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
        try:
            req = PatchTransformRequest(
                crop=crop,
                clear_crop=clear_crop,
                rotate90=rotate90,
                straighten=straighten,
                flip_h=flip_h,
                flip_v=flip_v,
                reset_transform=reset_transform,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid transform parameters: {exc}") from exc
        return patch_transform(name, req)

    def export_images(
        self,
        *,
        names: list[str] | None = None,
        auto_rename: bool = False,
        rename_prefix: str = "",
        mode: ExportMode = "all",
        mask_suffix: str | None = None,
    ) -> dict[str, Any]:
        return export_all(
            BatchExportRequest(
                names=names,
                auto_rename=auto_rename,
                rename_prefix=rename_prefix,
                mode=mode,
                mask_suffix=mask_suffix,
            )
        )

    def update_training_mask(
        self,
        name: str,
        *,
        shapes: list[dict[str, Any]] | None = None,
        base: Literal["white", "black", "existing"] = "white",
        file_path: str | None = None,
        mask_png_base64: str | None = None,
        space: MaskSpace | None = None,
        mask_feather: float | None = None,
        from_chroma_key: bool = False,
        clear: bool = False,
    ) -> dict[str, Any]:
        if clear:
            return delete_training_mask(name)
        if from_chroma_key:
            res = create_training_mask_from_chroma_key(name)
            if mask_feather is not None:
                res = put_training_mask(name, PutMaskRequest(mask_feather=mask_feather))
            return res
        if shapes is not None:
            return create_training_mask_shapes(
                name,
                MaskShapesRequest(
                    shapes=shapes,
                    base=base,
                    space=space or "post_crop",
                    mask_feather=mask_feather,
                ),
            )
        if file_path is not None or mask_png_base64 is not None or mask_feather is not None:
            return put_training_mask(
                name,
                PutMaskRequest(
                    mask_png_base64=mask_png_base64,
                    file_path=file_path,
                    space=space or ("source" if file_path else "post_orientation"),
                    mask_feather=mask_feather,
                ),
            )
        raise HTTPException(
            status_code=400,
            detail="Provide shapes, file_path, mask_png_base64, from_chroma_key=True, mask_feather, or clear=True.",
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
        return patch_caption(
            name,
            PatchCaptionRequest(
                caption=caption,
                add_prefix=add_prefix or [],
                add_suffix=add_suffix or [],
                remove_tags=remove_tags or [],
                replace_tags=replace_tags or {},
                excluded=excluded,
            ),
        )

    def merge_tags(self, mapping: dict[str, str], names: list[str] | None = None) -> dict[str, Any]:
        return merge_tags(MergeTagsRequest(mapping=mapping, names=names))

    def bulk_edit_tags(
        self,
        action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"],
        tags: list[str] | None = None,
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        return bulk_edit_captions(BulkTagRequest(action=action, tags=tags or [], names=names))


class _MCPDispatcher:
    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if _active_mcp_app is None:
            res = Response("MCP server is not running.", status_code=503)
            await res(scope, receive, send)
            return
        await _active_mcp_app(scope, receive, send)


# Register /mcp before mounting frontend/dist so /mcp is never swallowed by StaticFiles
app.router.routes.append(Route("/mcp", endpoint=_MCPDispatcher()))

# Serve production frontend build if present (registered last so /api/* and /mcp always take priority)
_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
