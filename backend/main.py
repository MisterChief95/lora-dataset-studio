from __future__ import annotations

import asyncio
import base64
import copy
import functools
import hashlib
import io
import ipaddress
import json
import math
import os
import posixpath
import re
import shutil
import socket
import threading
import uuid
from collections import Counter
from collections.abc import Container, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
from PIL import ImageOps
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.routing import Route

from captioner import CaptionConfig, caption_service, merge_caption
from consistency import build_consistency_router
from curation import build_curation_router
from genedit import MAX_REFERENCES, GenEditError, free_comfy_memory, genedit_service
from gpu import GpuBusyError
from image_ops import (
    ChromaKeySettings,
    ColorAdjustments,
    CropBox,
    ExportMode,
    ImageEditState,
    MaskSpace,
    apply_edits,
    apply_mask_edits,
    apply_matte,
    apply_orientation,
    apply_visual_effects,
    compute_chroma_key_mask,
    compute_mask_stats,
    detect_solid_border_crop,
    expected_export_path,
    expected_mask_export_path,
    export_dir,
    export_image,
    flatten_alpha,
    format_auto_export_stem,
    get_image_size,
    hide_masked_regions,
    inset_crop_box,
    is_actually_exported,
    is_anchored,
    is_export_file,
    list_images,
    load_manifest,
    load_matte,
    load_oriented_image,
    mask_path_for,
    output_size,
    map_mask_to_source_space,
    needs_matte,
    render_mask_shapes,
    render_thumbnail_bytes,
    require_matte,
    resolve_inpaint_path,
    resolve_mask_path,
    resolve_matte_path,
    sanitize_export_stem,
    sanitize_mask_suffix,
    save_image,
    save_manifest,
    unorient_image,
)
from inpaint import InpaintMethod, inpaint_service
from jobs import JobManager
from jobs_api import build_jobs_router
from matting import matte_rel, matting_service
from mcp_server import build_mcp_server
from settings_store import (
    LOCAL_ONLY_SETTINGS,
    AppSettings,
    ProjectRecord,
    add_tags_to_caption,
    atomic_path,
    filter_tags_from_caption,
    get_banned_tag_keys,
    load_settings,
    normalize_tag_key,
    remove_recent_project,
    replace_tags_in_caption,
    save_settings,
    write_and_record_project,
)
from training import TrainingSource, build_training_router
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
        try:
            yield
        finally:
            job_manager.shutdown()
    _active_mcp_app = None


app = FastAPI(title="LoRA Dataset Studio API", lifespan=_lifespan)

_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
# Checked before the body is read; room for a base64-encoded upload plus its JSON wrapper
_MAX_BODY_BYTES = 75 * 1024 * 1024

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_ACCEPT_LAN = bool(os.environ.get("LORA_STUDIO_ACCEPT_LAN"))  # set by the launchers' --accept-lan flag

# Per-request facts, set by _TrustedAccessMiddleware
_remote_client: ContextVar[bool] = ContextVar("remote_client", default=False)
_from_ui: ContextVar[bool] = ContextVar("from_ui", default=False)
_expected_project: ContextVar[str | None] = ContextVar("expected_project", default=None)


def _is_trusted_host(host: str | None) -> bool:
    """This machine, or with --accept-lan any private IP address or this machine's own name.

    Other domain names are always refused: DNS rebinding needs a name the attacker controls.
    """
    if not host:
        return False
    if host in _LOCAL_HOSTS:
        return True
    if not _ACCEPT_LAN:
        return False
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return host.removesuffix(".local") == socket.gethostname().lower().removesuffix(".local")


def _hostname(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _is_local_client(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address in _LOCAL_HOSTS
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def _is_own_origin(origin: str, host: str) -> bool:
    """The app's own page. A trusted hostname is not enough: other servers on it have other ports."""
    if origin in _ALLOWED_ORIGINS:
        return True
    try:
        return urlsplit(origin).netloc.lower() == host.lower() and _is_trusted_host(_hostname(origin))
    except ValueError:
        return False


def _require_local(what: str) -> None:
    if _remote_client.get():
        raise HTTPException(status_code=403, detail=f"{what} is only available on the computer running the app.")


def _is_remote_client(scope: Any) -> bool:
    if not _ACCEPT_LAN:
        return False
    peer = (scope.get("client") or ("",))[0]
    if not _is_local_client(peer):
        return True
    # Vite proxies /api over loopback with xfwd: true and appends the peer IP to X-Forwarded-For
    forwarded = [
        addr.strip()
        for k, v in scope["headers"]
        if k == b"x-forwarded-for"
        for addr in v.decode("latin-1").split(",")
        if addr.strip()
    ]
    return any(not _is_local_client(addr) for addr in forwarded)


class _TrustedAccessMiddleware:
    """Refuse unknown Host headers, plus WebSockets and writes sent by other websites (CORS covers neither)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k: v.decode("latin-1") for k, v in scope["headers"]}
        writes = scope["type"] == "websocket" or scope["method"] not in ("GET", "HEAD", "OPTIONS")
        host = headers.get(b"host", "")
        # Checked by address: a LAN device can put any name in its Host header
        remote = _is_remote_client(scope)
        length = headers.get(b"content-length", "")
        _remote_client.set(remote)
        _from_ui.set(b"x-project-id" in headers)
        _expected_project.set((headers.get(b"x-project-id") or None) if writes else None)
        if not _is_trusted_host(_hostname("//" + host)):
            error = Response("Host not allowed. To use the app from another device, start it with --accept-lan.", 400)
        elif writes and b"origin" in headers and not _is_own_origin(headers[b"origin"], host):
            error = Response("Cross-origin request rejected.", 403)
        elif remote and scope["path"].startswith(("/mcp", "/api/dialog")):
            error = Response("This is only available on the computer running the app.", 403)
        elif remote and b"transfer-encoding" in headers:
            error = Response("Send a Content-Length header.", 411)  # or the size limit below is bypassed
        elif length.isdigit() and int(length) > _MAX_BODY_BYTES:
            error = Response("Request body is too large.", 413)
        else:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await error(scope, receive, send)


app.add_middleware(_TrustedAccessMiddleware)


@app.exception_handler(GenEditError)
def _genedit_failed(_request: Any, exc: GenEditError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=502)


@app.exception_handler(GpuBusyError)
def _gpu_busy(_request: Any, exc: GpuBusyError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=409)


@dataclass(frozen=True)
class OpenedWorkspace:
    """One opened project. Slow work holds on to this so opening another project can't redirect its writes."""

    root: Path
    out_dir: Path
    states: dict[str, ImageEditState]

    def snapshot(self, name: str) -> ImageEditState:
        """Private copy to read from during slow work (model inference, rendering)."""
        with session.lock:
            return self.states.get(name, ImageEditState()).model_copy(deep=True)

    @contextmanager
    def edit(self, name: str) -> Iterator[ImageEditState]:
        """Change fields on the *current* state and save. Never hold this across slow work."""
        with session.lock:
            if name not in self.states and not (self.root / name).is_file():
                raise HTTPException(status_code=404, detail=f"Image was deleted while it was being processed: {name}")
            yield self.states.setdefault(name, ImageEditState())
            save_manifest(self.out_dir, self.states)
            session.touch()


class WorkspaceSession:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.workspace_dir: Path | None = None
        self.output_dir: Path | None = None
        self.states: dict[str, ImageEditState] = {}
        # One dict per output dir for the process lifetime, so a batch still running on a project
        # keeps sharing state with the UI after that project is rescanned or reopened.
        self._states_by_output: dict[Path, dict[str, ImageEditState]] = {}
        # Counts changes made by anything but the UI, so an open page knows to reload
        self.revision = 0
        # Image names on disk at the last open or rescan
        self.listing: set[str] = set()
        # (project_id, label, {name: {field: (before, after)}}) of the last bulk edit
        self.undo: tuple[str | None, str, dict[str, dict[str, tuple[Any, Any]]]] | None = None

    def open(self, workspace_dir: Path, output_dir: Path, backups: list[Path] | None = None) -> None:
        loaded = load_manifest(output_dir, backups)
        states = self._states_by_output.setdefault(output_dir, {})
        states.clear()
        states.update(loaded)
        self.workspace_dir, self.output_dir, self.states = workspace_dir, output_dir, states
        self.touch()

    def touch(self) -> None:
        if not _from_ui.get():
            self.revision += 1

    @property
    def project_id(self) -> str | None:
        if self.workspace_dir is None or self.output_dir is None:
            return None
        return hashlib.sha1(f"{self.workspace_dir}|{self.output_dir}".encode()).hexdigest()[:16]

    def current(self) -> OpenedWorkspace:
        with self.lock:
            workspace_dir, out_dir = self.require()
            return OpenedWorkspace(workspace_dir.resolve(), out_dir, self.states)

    def require(self) -> tuple[Path, Path]:
        if self.workspace_dir is None or self.output_dir is None:
            raise HTTPException(status_code=400, detail="No workspace is currently open.")
        # A page still showing another project must not write into this one
        expected = _expected_project.get()
        if expected is not None and expected != self.project_id:
            raise HTTPException(status_code=409, detail="Another project was opened. Reload before making changes.")
        return self.workspace_dir, self.output_dir

    def resolve_source(self, name: str) -> Path:
        workspace_dir, out_dir = self.require()
        ws_root = workspace_dir.resolve()
        out_root = out_dir.resolve()
        if is_anchored(name):
            raise HTTPException(status_code=404, detail=f"Image not found: {name}")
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
            self.touch()


session = WorkspaceSession()


def _locked(endpoint):
    """Serialize quick read-modify-write handlers; FastAPI runs them on concurrent worker threads."""

    @functools.wraps(endpoint)
    def wrapper(*args, **kwargs):
        with session.lock:
            return endpoint(*args, **kwargs)

    return wrapper


def _canonical_name(endpoint):
    """Rewrite `name` to the on-disk relative path, so `A.PNG` or `sub/../a.png` share a.png's state."""

    @functools.wraps(endpoint)
    def wrapper(name: str, *args, **kwargs):
        rel = session.rel_key(session.resolve_source(name))
        _seed_states([rel])
        return endpoint(rel, *args, **kwargs)

    return wrapper


def _is_orphan(key: str, ws: Path, live: Container[str]) -> bool:
    """Gone from the source folder. Images behind a link out of the dataset are unlisted but still there."""
    if key in live:
        return False
    path = ws / key
    return not (path.is_file() and not path.resolve().is_relative_to(ws.resolve()))


def _claimed_exports() -> set[str]:
    return {os.path.normcase(st.exported_file) for st in session.states.values() if st.exported_file}


def _new_state(path: Path, ws: Path, out: Path, claimed_exports: set[str], app_settings: AppSettings) -> ImageEditState:
    """State for an image seen for the first time: app defaults plus its sidecar caption."""
    rel_dir = path.relative_to(ws).parent
    state = ImageEditState(
        target_mp=app_settings.default_target_mp,
        round_to=app_settings.default_round_to,
        upscaler=app_settings.default_upscaler,
        output_format=_project_export_format(out),
    )
    exp_root = export_dir(out)
    exp_sidecar = (
        (exp_root / rel_dir / f"{path.stem}.txt") if str(rel_dir) != "." else (exp_root / f"{path.stem}.txt")
    )
    out_sidecar = (out / rel_dir / f"{path.stem}.txt") if str(rel_dir) != "." else (out / f"{path.stem}.txt")
    # An exported caption next to another image's export (a.png's, when a.jpg is new) is not ours
    exported_stem = os.path.normcase(exp_sidecar.relative_to(out).with_suffix("").as_posix())
    taken = any(os.path.splitext(claimed)[0] == exported_stem for claimed in claimed_exports)
    for sidecar in (exp_sidecar, out_sidecar, path.with_suffix(".txt")):
        if sidecar.is_file() and not (taken and sidecar == exp_sidecar):
            state.caption = sidecar.read_text(encoding="utf-8", errors="replace").strip()
            break
    return state


def _seed_states(rels: Iterable[str]) -> None:
    """Images added since the folder was opened get their sidecar caption and app defaults."""
    with session.lock:
        ws, out = session.require()
        missing = [rel for rel in rels if rel not in session.states]
        if not missing:
            return
        app_settings, claimed, root = load_settings(), _claimed_exports(), ws.resolve()
        for rel in missing:
            session.states[rel] = _new_state(root / rel, root, out, claimed, app_settings)


def _workspace_images() -> dict[str, Path]:
    """Every image in the workspace by relative name, each with a state."""
    ws, out = session.require()
    root = ws.resolve()
    images = {p.relative_to(root).as_posix(): p for p in list_images(ws, exclude_dir=out)}
    _seed_states(images)
    return images


def _resolve_names(names: list[str], images: dict[str, Path]) -> list[str]:
    """Map caller-supplied names onto workspace names. Unknown names are an error, never silently skipped.

    Pure string matching: nothing here touches the filesystem with caller input.
    """
    folded = {os.path.normcase(rel): rel for rel in images}
    found: list[str] = []
    unknown: list[str] = []
    for name in names:
        clean = posixpath.normpath(name.replace("\\", "/"))
        rel = clean if clean in images else folded.get(os.path.normcase(clean))
        if rel is None:
            unknown.append(name)
        else:
            found.append(rel)
    if unknown:
        shown = ", ".join(unknown[:10])
        raise HTTPException(status_code=404, detail=f"Unknown image name(s): {shown}")
    return found


def _targets(names: list[str] | None, images: dict[str, Path]) -> list[str]:
    """The named images, or every non-excluded one when `names` is None."""
    if names is not None:
        return list(dict.fromkeys(_resolve_names(names, images)))
    return [rel for rel in images if not session.states[rel].excluded]


def _remember(label: str, changes: dict[str, dict[str, tuple[Any, Any]]], project_id: str | None = None) -> None:
    if changes:
        session.undo = (project_id or session.project_id, label, changes)


@contextmanager
def _undoable(label: str, fields: tuple[str, ...], names: Iterable[str]) -> Iterator[None]:
    """Record what the block changes in `fields` of the named images, as the undoable bulk edit."""

    def values(name: str) -> dict[str, Any]:
        state = session.states.get(name, ImageEditState())
        return {f: copy.deepcopy(getattr(state, f)) for f in fields}

    before = {name: values(name) for name in names}
    try:
        yield
    finally:
        changes = {}
        for name, old in before.items():
            new = values(name)
            diff = {f: (old[f], new[f]) for f in fields if old[f] != new[f]}
            if diff:
                changes[name] = diff
        _remember(label, changes)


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
    export_mask_folder: bool | None = None
    export_format: Literal["png", "jpg", "webp"] | None = None
    export_trigger_folders: str | None = None


class _StrictRequest(BaseModel):
    """For bulk and destructive operations: a misspelled field must not widen them to the whole dataset."""

    model_config = ConfigDict(extra="forbid")


class BatchExportRequest(_StrictRequest):
    project_id: str | None = None  # WebSocket clients, which cannot send headers
    names: list[str] | None = None
    auto_rename: bool | None = None  # None: the project's setting for a full export, else off
    rename_prefix: str | None = None
    mode: ExportMode = "all"
    mask_suffix: str | None = None
    mask_folder: bool | None = None  # None: the project's setting
    trigger_folders: str | None = None  # comma-separated trigger words; None: the project's setting, "": off


class PutMaskRequest(BaseModel):
    mask_png_base64: str | None = None
    file_path: str | None = None
    space: MaskSpace = "post_orientation"
    mask_feather: float | None = Field(None, ge=0.0, le=100.0)


_SHAPE_KEYS = {"type", "x", "y", "width", "height", "cx", "cy", "rx", "ry", "points", "weight", "value", "feather"}


class MaskShapesRequest(_StrictRequest):
    shapes: list[dict[str, Any]] = Field(default_factory=list)
    base: Literal["white", "black", "existing"] = "white"
    space: MaskSpace = "post_crop"
    mask_feather: float | None = Field(None, ge=0.0, le=100.0)

    @field_validator("shapes")
    @classmethod
    def _known_shape_keys(cls, shapes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unknown = sorted({key for shape in shapes for key in shape} - _SHAPE_KEYS)
        if unknown:
            raise ValueError(f"Unknown shape field(s): {', '.join(unknown)}")
        return shapes


class InpaintRequest(BaseModel):
    mask_png_base64: str
    method: InpaintMethod = "opencv_telea"
    radius: int = Field(5, ge=1, le=50)
    prompt: str = ""


class BackgroundUploadRequest(BaseModel):
    filename: str = "background.png"
    data_base64: str


class BatchCaptionRequest(CaptionConfig):
    model_config = {"extra": "forbid"}

    project_id: str | None = None
    names: list[str] | None = None
    overwrite: bool = False
    use_project_config: bool = False  # fill unsent options from the project's captioning settings


class FindReplaceRequest(_StrictRequest):
    find: str
    replace: str
    case_sensitive: bool = False
    names: list[str] | None = None
    dry_run: bool = False


class BulkTagRequest(_StrictRequest):
    action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"]
    tags: list[str] = Field(default_factory=list)
    names: list[str] | None = None
    dry_run: bool = False


class PatchCaptionRequest(_StrictRequest):
    caption: str | None = None
    add_prefix: list[str] = Field(default_factory=list)
    add_suffix: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)
    replace_tags: dict[str, str] = Field(default_factory=dict)
    excluded: bool | None = None


class MergeTagsRequest(_StrictRequest):
    mapping: dict[str, str] = Field(default_factory=dict)
    source_tags: list[str] = Field(default_factory=list)
    target_tag: str = ""
    names: list[str] | None = None
    dry_run: bool = False


class PatchVisualEffectsRequest(_StrictRequest):
    color_adjust: dict[str, Any] | None = None
    chroma_key: dict[str, Any] | None = None
    bg_color_adjust: dict[str, Any] | None = None
    reset_color: bool = False
    reset_chroma_key: bool = False
    reset_bg_color: bool = False


class BulkVisualEffectsRequest(PatchVisualEffectsRequest):
    names: list[str] | None = None
    dry_run: bool = False


class SetCaptionsRequest(_StrictRequest):
    captions: dict[str, str]
    dry_run: bool = False


class ExcludeRequest(_StrictRequest):
    names: list[str] = Field(min_length=1)
    excluded: bool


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


class PatchTransformRequest(_StrictRequest):
    crop: CropBoxInput | None = None
    clear_crop: bool = False
    rotate90: Literal[0, 90, 180, 270] | None = None
    straighten: float | None = Field(None, ge=-45.0, le=45.0)
    flip_h: bool | None = None
    flip_v: bool | None = None
    reset_transform: bool = False
    target_mp: float | None = Field(None, gt=0.0, le=25.0)
    round_to: Literal[8, 16, 32, 64] | None = None
    clear_target_mp: bool = False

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


class BulkTransformRequest(_StrictRequest):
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
    copy_crop: CropBoxInput | None = None
    apply_target_mp: bool = False
    target_mp: float | None = Field(None, gt=0.0, le=25.0)
    round_to: Literal[8, 16, 32, 64] | None = None
    upscaler: Literal["lanczos", "spandrel"] | None = None
    upscale_preset: Literal["4x-ultrasharp", "4x-nmkd-siax", "realesrgan-x4plus", "custom"] | None = None
    upscale_model_path: str | None = None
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
        "project_id": session.project_id,
        "revision": session.revision,
        "undo_label": session.undo[1] if session.undo and session.undo[0] == session.project_id else None,
        "cuda_available": cuda,
        "gpu_name": gpu_name,
        "vram_allocated_mb": vram_mb,
        "loaded_models": [
            *inpaint_service.loaded_models,
            *genedit_service.loaded_models,
            *caption_service.loaded_models,
            *upscale_service.loaded_models,
            *matting_service.loaded_models,
        ],
    }


@app.post("/api/workspace/open")
@_locked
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

    proj_file = out / "project.loraproj.json"
    is_new_project = not proj_file.is_file()
    owner = _project_record(out)
    # Another dataset's captions and crops would be applied to this one, and pruning would delete them
    if owner is not None and not out.is_relative_to(ws):
        other = Path(owner.workspace_dir)
        if os.path.normcase(str(other.resolve())) != os.path.normcase(str(ws)) and other.is_dir():
            raise HTTPException(
                status_code=409,
                detail=f"This output folder belongs to another dataset ({other}). Choose a different output folder.",
            )
    export_folder_in_use = is_new_project and export_dir(out).is_dir() and any(export_dir(out).iterdir())

    backups: list[Path] = []
    try:
        session.open(ws, out, backups)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not read the project's saved edits: {exc}") from exc
    _clear_candidates(out, keep=set(_candidates))  # left over from an earlier run
    app_settings = load_settings()

    claimed_exports = _claimed_exports()
    live_keys: set[str] = set()
    unreadable: list[str] = []
    images = []
    for path in list_images(ws, exclude_dir=out):
        rel = path.relative_to(ws).as_posix()
        live_keys.add(rel)
        try:
            w, h = get_image_size(path)
        except Exception:
            unreadable.append(rel)
            continue
        rel_dir = path.relative_to(ws).parent
        state = session.states.get(rel)
        if state is None:
            state = session.states[rel] = _new_state(path, ws, out, claimed_exports, app_settings)
        actual_exported = is_actually_exported(path, out, state, rel_dir=rel_dir)
        if actual_exported and not state.exported_file:
            # a.png must not count as exported just because a.jpg's export has the same name
            expected = expected_export_path(path, out, state, rel_dir=rel_dir).relative_to(out)
            actual_exported = os.path.normcase(expected.as_posix()) not in claimed_exports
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

    orphan_count = sum(1 for k in session.states if _is_orphan(k, ws, live_keys))
    session.listing = live_keys

    project_record = write_and_record_project(
        name=req.project_name or ws.name,
        workspace_dir=ws,
        output_dir=out,
        image_count=len(images),
    )

    warnings = []
    if backups:
        warnings.append(f"The saved edits file was damaged; some edits are missing. A copy is at {backups[0]}")
    if unreadable:
        warnings.append(f"{len(unreadable)} image(s) could not be read and are not listed, e.g. {unreadable[0]}")
    if export_folder_in_use:
        warnings.append(f"{export_dir(out)} already has files. Exporting may overwrite files with the same names.")

    return {
        "project_id": session.project_id,
        "revision": session.revision,
        "warnings": warnings,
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
        "export_mask_folder": project_record.export_mask_folder,
        "export_format": project_record.export_format,
        "export_trigger_folders": project_record.export_trigger_folders,
        "images": images,
    }


def _project_record(out_dir: Path) -> ProjectRecord | None:
    proj_file = out_dir / "project.loraproj.json"
    if proj_file.is_file():
        try:
            return ProjectRecord.model_validate(json.loads(proj_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    return None


def _project_mask_suffix(out_dir: Path) -> str:
    rec = _project_record(out_dir)
    return sanitize_mask_suffix(rec.export_mask_suffix if rec else load_settings().default_mask_suffix)


def _project_export_format(out_dir: Path) -> str:
    rec = _project_record(out_dir)
    return (rec and rec.export_format) or load_settings().default_output_format


@app.put("/api/project/preferences")
@_locked
def update_project_preferences(req: ProjectPreferencesRequest) -> dict[str, Any]:
    ws, out = session.require()
    prev = _project_record(out)
    proj_name = prev.name if prev else ws.name
    image_count = (prev and prev.image_count) or len(session.states)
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
        export_mask_folder=req.export_mask_folder,
        export_format=req.export_format,
        export_trigger_folders=req.export_trigger_folders,
    )
    return {
        "caption_config": record.caption_config,
        "thumb_size": record.thumb_size,
        "export_auto_rename": record.export_auto_rename,
        "export_prefix": record.export_prefix,
        "export_mask_suffix": record.export_mask_suffix,
        "export_mask_folder": record.export_mask_folder,
        "export_format": record.export_format,
        "export_trigger_folders": record.export_trigger_folders,
    }


@app.post("/api/workspace/rescan")
@_locked
def rescan_workspace() -> dict[str, Any]:
    _expected_project.set(None)  # rescanning is how a page catches up after a project switch
    ws, out = session.require()
    # Preserve existing project name if recorded
    record = _project_record(out)
    before = session.listing
    data = open_workspace(
        OpenWorkspaceRequest(
            workspace_dir=str(ws),
            output_dir=str(out),
            project_name=record.name if record else None,
        )
    )
    after = session.listing
    return {**data, "added": sorted(after - before), "removed": sorted(before - after)}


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
@_canonical_name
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


def _ensure_matte(ws: OpenedWorkspace, rel: str, source: Path) -> None:
    """Compute and record `rel`'s matte unless it is current. Never call while holding session.lock."""
    state = ws.snapshot(rel)
    model = state.chroma_key.model

    def base_of(current: ImageEditState) -> Path:
        return resolve_inpaint_path(ws.out_dir, current.inpainted_file) or source

    try:
        base = base_of(state)
        matte_file = matte_rel(ws.out_dir, rel, model, base)
        out_file = (ws.out_dir / matte_file).resolve()
        if not out_file.is_relative_to((ws.out_dir / ".matte_cache").resolve()):
            raise ValueError("matte path leaves .matte_cache")
        if not out_file.is_file():
            matte = matting_service.run(load_oriented_image(base), model)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            save_image(matte, out_file, format="PNG")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Background removal failed: {exc}") from exc
    if state.matte_file == matte_file:
        return
    with ws.edit(rel) as live:
        if not out_file.is_file():  # pruned before it was recorded
            raise HTTPException(status_code=409, detail="The matte was removed during background removal; try again.")
        if live.chroma_key.model != model or matte_rel(ws.out_dir, rel, model, base_of(live)) != matte_file:
            raise HTTPException(status_code=409, detail="The image changed during background removal; try again.")
        live.matte_file = matte_file


def _preview_matte(name: str, apply_effects: bool) -> None:
    ws = session.current()
    if apply_effects and needs_matte(ws.snapshot(name).chroma_key):
        _ensure_matte(ws, name, session.resolve_source(name))


@app.post("/api/matte/{name:path}")
@_canonical_name
def compute_matte(name: str) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws = session.current()
    if not needs_matte(ws.snapshot(name).chroma_key):
        raise HTTPException(status_code=400, detail="Model background removal is not selected for this image.")
    _ensure_matte(ws, name, source)
    return {"name": name, "state": ws.snapshot(name).model_dump()}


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
        if needs_matte(state.chroma_key):
            ck_s += f"|{state.matte_file or ''}"
        sig = (
            f"{rel}|{mtime}|{state.rotate90}|{state.straighten:.3f}|"
            f"{int(state.flip_h)}|{int(state.flip_v)}|{crop_s}|{state.inpainted_file or ''}|{ck_s}|{ca_s}"
        )
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()[:20]


@app.get("/api/thumbnail/{name:path}")
@_canonical_name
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
        with atomic_path(cache_file) as tmp:
            tmp.write_bytes(data)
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
    from PIL import ImageOps

    try:
        with PILImage.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported background image: {exc}") from exc

    bg_dir = out_dir / ".bg_cache"
    bg_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(raw_bytes).hexdigest()[:10]
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).stem).strip("._") or "bg"
    saved_name = f"{safe_stem}_{digest}.jpg"
    dest = bg_dir / saved_name
    save_image(rgb, dest, format="JPEG", quality=93)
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


def _background_path(out_dir: Path, rel: str) -> Path:
    if not is_anchored(rel):
        target = (out_dir / rel).resolve()
        if target.is_relative_to((out_dir / ".bg_cache").resolve()) and target.is_file():
            return target
    raise HTTPException(status_code=404, detail="Background not found")


@app.get("/api/backgrounds/file/{rel:path}")
def get_background_file(rel: str) -> Response:
    _, out_dir = session.require()
    target = _background_path(out_dir, rel)
    return Response(content=target.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.delete("/api/backgrounds/file/{rel:path}")
@_locked
def delete_background_file(rel: str, force: bool = Query(False)) -> dict[str, Any]:
    _, out_dir = session.require()
    target = _background_path(out_dir, rel)
    users = [
        name
        for name, state in session.states.items()
        if state.chroma_key.bg_image and _norm_path_key(out_dir / state.chroma_key.bg_image) == _norm_path_key(target)
    ]
    if users and not force:
        raise HTTPException(status_code=409, detail=f"Background is used by {len(users)} image(s).")
    target.unlink()
    for name in users:  # fall back to the background colour explicitly
        state = session.states[name]
        state.chroma_key = state.chroma_key.model_copy(update={"bg_image": None})
        state.exported = False
    if users:
        session.persist()
    return {"deleted": rel, "cleared": users}


def _move_to_trash(path: Path) -> None:
    from send2trash import send2trash

    send2trash(str(path))


def _discard(path: Path) -> bool:
    """Recycle a mask or inpaint: hand-made work, and its source image may be restored too."""
    try:
        _move_to_trash(path)
        return True
    except Exception:
        return False  # no recycle bin (network drive): keep the file rather than lose it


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
    for cached in (resolve_inpaint_path(out_dir, state.inpainted_file), resolve_mask_path(out_dir, state.mask_file)):
        if cached is not None and _discard(cached):
            deleted.append(cached.relative_to(out_root).as_posix())

    matte = resolve_matte_path(out_dir, state.matte_file)
    if matte is not None:
        matte.unlink(missing_ok=True)  # derived, so no need to recycle it
        deleted.append(matte.relative_to(out_root).as_posix())

    # Call after removing `state` from the manifest: files another image records are not this one's
    recorded = {
        _norm_path_key(out_dir / f)
        for other in session.states.values()
        for f in (other.exported_file, other.exported_mask_file)
        if f
    }
    recorded |= {f"{os.path.splitext(f)[0]}.txt" for f in recorded}

    if delete_exports:
        exp_root = export_dir(out_dir).resolve()
        if state.exported_file:
            exp_path = (out_dir / state.exported_file).resolve()
            if exp_path.is_relative_to(exp_root):
                if exp_path.is_file() and _norm_path_key(exp_path) not in recorded:
                    exp_path.unlink()
                    deleted.append(exp_path.relative_to(out_root).as_posix())
                sidecar = exp_path.with_suffix(".txt")
                if sidecar.is_relative_to(exp_root) and sidecar.is_file() and _norm_path_key(sidecar) not in recorded:
                    sidecar.unlink()
                    deleted.append(sidecar.relative_to(out_root).as_posix())
                if not state.exported_mask_file:
                    mask_suffix = _project_mask_suffix(out_dir)
                    exp_mask = (exp_path.parent / f"{exp_path.stem}{mask_suffix}.png").resolve()
                    if is_export_file(out_dir, exp_mask) and exp_mask.is_file() and _norm_path_key(exp_mask) not in recorded:
                        exp_mask.unlink()
                        deleted.append(exp_mask.relative_to(out_root).as_posix())
        if state.exported_mask_file:
            exp_mask = (out_dir / state.exported_mask_file).resolve()
            if is_export_file(out_dir, exp_mask) and exp_mask.is_file() and _norm_path_key(exp_mask) not in recorded:
                exp_mask.unlink()
                deleted.append(exp_mask.relative_to(out_root).as_posix())

    return deleted


@app.delete("/api/image/{name:path}")
@_locked
@_canonical_name
def delete_image(name: str) -> dict[str, Any]:
    source = session.resolve_source(name)
    _, out_dir = session.require()
    try:
        _move_to_trash(source)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to move file to Recycle Bin: {exc}") from exc

    state = session.states.pop(name, None)
    session.listing.discard(name)
    deleted_artifacts = _cleanup_image_artifacts(out_dir, state, delete_exports=True)
    session.persist()
    return {
        "deleted": name,
        "deleted_artifacts": deleted_artifacts,
    }


@app.post("/api/project/prune-orphans")
@_locked
def prune_orphans(req: PruneOrphansRequest | None = None) -> dict[str, Any]:
    ws, out_dir = session.require()
    ws_root = ws.resolve()
    out_root = out_dir.resolve()
    delete_exports = True if req is None else req.delete_exports

    # Strict scan: an unreadable folder must abort, not orphan (and delete) its images' edits
    try:
        live_keys = {p.relative_to(ws_root).as_posix() for p in list_images(ws, exclude_dir=out_dir, strict=True)}
    except OSError as exc:
        raise HTTPException(status_code=409, detail=f"The source folder is not available: {exc}") from exc
    if not live_keys and session.states:
        # A drive that mounted empty looks exactly like every image having been deleted
        raise HTTPException(status_code=409, detail="No images found in the source folder; not pruning everything.")
    orphan_keys = [k for k in list(session.states.keys()) if _is_orphan(k, ws, live_keys)]

    _clear_candidates(out_dir)  # unapplied previews are not worth a trip to the recycle bin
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
            if p.is_file() and p.suffix != ".tmp" and p.resolve() not in live_inpaints:
                if _discard(p):
                    deleted_files.append(p.resolve().relative_to(out_root).as_posix())

    mask_root = (out_dir / ".mask_cache").resolve()
    if mask_root.is_dir():
        live_masks: set[Path] = set()
        for state in session.states.values():
            resolved = resolve_mask_path(out_dir, state.mask_file)
            if resolved is not None:
                live_masks.add(resolved)
        for p in list(mask_root.rglob("*")):
            if p.is_file() and p.suffix != ".tmp" and p.resolve() not in live_masks:
                if _discard(p):
                    deleted_files.append(p.resolve().relative_to(out_root).as_posix())

    matte_root = (out_dir / ".matte_cache").resolve()
    if matte_root.is_dir():
        live_mattes = {resolve_matte_path(out_dir, state.matte_file) for state in session.states.values()}
        for p in list(matte_root.rglob("*.png")):
            if p.is_file() and p.resolve() not in live_mattes:
                p.unlink(missing_ok=True)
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
@_locked
@_canonical_name
def update_state(name: str, state: ImageEditState) -> dict[str, Any]:
    """Update the fields present in the body; all others keep their value. Nested objects replace as a whole."""
    session.resolve_source(name)
    existing = session.states.get(name)
    changes = {field: getattr(state, field) for field in state.model_fields_set}
    if existing is not None:
        # Server-managed inpaint, mask & export pointers: stale or undo saves never change them
        for field in ("inpainted_file", "mask_file", "matte_file", "exported_mask_file", "exported_file"):
            changes.pop(field, None)
        state = existing.model_copy(update=changes)
    if existing is None or state.upscale_model_path != existing.upscale_model_path:
        if state.upscale_model_path:
            _require_local("Choosing a custom upscaler model")
    session.states[name] = state
    session.persist()
    return {"name": name, "state": state.model_dump()}


def _norm_path_key(p: Path) -> str:
    return os.path.normcase(str(p.resolve()))


@dataclass
class _ExportJob:
    """Everything one export run needs, resolved up front against a fixed project."""

    ws: OpenedWorkspace
    mode: ExportMode
    mask_suffix: str
    mask_folder: bool
    targets: list[tuple[Path, str]]
    stems: dict[str, str | None]  # filename stem override per source key
    planned_images: dict[str, str]  # normalized output path -> source key
    claims: dict[str, str]  # normalized output path without extension -> source key
    export_format: str  # project-wide; stamped onto each state copy before rendering
    rel_dirs: dict[str, Path]  # folder under export/ per source key
    unmatched_trigger: int = 0  # targets left in place because no trigger word is in their caption
    planned_masks: dict[str, str] = field(default_factory=dict)
    written: set[str] = field(default_factory=set)  # normalized paths written by this job
    skipped_excluded: int = 0


class ExportCollisionError(ValueError):
    pass


# Two exports at once clean up each other's files
_export_lock = threading.Lock()


@contextmanager
def _exporting() -> Iterator[None]:
    if not _export_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another export is still running.")
    try:
        yield
    finally:
        _export_lock.release()


def _trigger_folders(words: str) -> list[tuple[str, re.Pattern[str]]]:
    """(folder name, caption matcher) per trigger word, in the user's order of priority."""
    folders = []
    for word in words.split(","):
        key, folder = normalize_tag_key(word), sanitize_export_stem(word)
        if key and folder:
            folders.append((folder, re.compile(rf"(?<![\w-]){re.escape(key)}(?![\w-])")))
    return folders


def _trigger_folder(caption: str, folders: list[tuple[str, re.Pattern[str]]]) -> Path | None:
    text = normalize_tag_key(caption)
    return next((Path(folder) for folder, pattern in folders if pattern.search(text)), None)


def _plan_export(
    ws: OpenedWorkspace,
    *,
    mode: ExportMode,
    mask_suffix: str | None,
    names: list[str] | None = None,
    auto_rename: bool | None = None,
    rename_prefix: str | None = None,
    mask_folder: bool | None = None,
    trigger_folders: str | None = None,
) -> _ExportJob:
    images = _workspace_images()
    paths = [(p, rel) for rel, p in images.items()]
    allowed = set(_resolve_names(names, images)) if names is not None else None
    # A full export without options repeats what the UI does, or it would rename the user's exports
    record = _project_record(ws.out_dir) if names is None else None
    if auto_rename is None:
        auto_rename = bool(record and record.export_auto_rename)
    if rename_prefix is None:
        rename_prefix = (record and record.export_prefix) or ""
    export_format = _project_export_format(ws.out_dir)
    # Where files go is a project setting, so it applies to single and partial exports too
    if trigger_folders is None:
        project = _project_record(ws.out_dir)
        trigger_folders = project.export_trigger_folders if project else ""
    folders = _trigger_folders(trigger_folders)
    # "Export All" leaves only what it exports, so excluded images don't linger in the training folder
    if names is None and mode in ("all", "images"):
        _remove_excluded_exports(ws, folders)
    with session.lock:
        states = {
            rel: ws.states.get(rel, ImageEditState()).model_copy(update={"output_format": export_format})
            for _p, rel in paths
        }

    targets = [(p, rel) for p, rel in paths if (rel in allowed if allowed is not None else not states[rel].excluded)]
    skipped = sum(1 for _p, rel in paths if states[rel].excluded) if allowed is None else 0
    stems: dict[str, str | None] = {
        rel: (format_auto_export_stem(idx, len(targets), rename_prefix) if auto_rename else None)
        for idx, (_p, rel) in enumerate(targets, start=1)
    }

    out_root = ws.out_dir.resolve()
    target_rels = {rel for _p, rel in targets}
    planned: dict[str, str] = {}
    claims: dict[str, str] = {}

    exp_root = export_dir(ws.out_dir).resolve()

    def target_dir(path: Path, rel: str) -> Path:
        # Tags and masks belong beside the picture already exported; only re-exporting a picture moves it
        if mode in ("tags", "masks") and (exported := states[rel].exported_file):
            picture = (out_root / exported).resolve()
            if picture.is_file() and picture.is_relative_to(exp_root):
                return picture.parent.relative_to(exp_root)
        return _trigger_folder(states[rel].caption, folders) or path.relative_to(ws.root).parent

    rel_dirs = {rel: target_dir(path, rel) for path, rel in paths}
    unmatched = sum(1 for _p, rel in targets if folders and not _trigger_folder(states[rel].caption, folders))

    def out_path(path: Path, rel: str, stem: str | None) -> str:
        return _norm_path_key(
            expected_export_path(path, ws.out_dir, states[rel], rel_dir=rel_dirs[rel], override_stem=stem)
        )

    def exported_stem(rel: str) -> str | None:
        """Extension-less path of the export this image already has on disk."""
        exported = states[rel].exported_file
        if not exported or not (out_root / exported).is_file():
            return None
        return os.path.splitext(_norm_path_key(out_root / exported))[0]

    def claim(path: Path, rel: str, stem: str | None) -> None:
        key = out_path(path, rel, stem)
        claims[os.path.splitext(key)[0]] = rel
        planned[key] = rel

    # One owner per (folder, stem): the image, its caption and its mask are all named after it.
    # Auto-numbers are positional, so they come first and may displace anything.
    for path, rel in paths:
        if stems.get(rel):
            claim(path, rel, stems[rel])
    # Excluded images keep the names they already exported under
    for _path, rel in paths:
        if states[rel].excluded and rel not in target_rels and (held := exported_stem(rel)):
            claims.setdefault(held, rel)
    # Then images already holding the name they want, then everyone else in path order
    others = [(p, rel) for p, rel in paths if not stems.get(rel) and (rel in target_rels or not states[rel].excluded)]
    others.sort(key=lambda item: exported_stem(item[1]) != os.path.splitext(out_path(*item, None))[0])
    for path, rel in others:
        stem = None
        wanted = states[rel].export_stem or path.stem
        base, n = f"{wanted}_{path.suffix[1:].lower()}", 1
        while os.path.splitext(out_path(path, rel, stem))[0] in claims:
            stem = base if n == 1 else f"{base}_{n}"
            n += 1
        if stem:
            stems[rel] = stem
        claim(path, rel, stem)

    # Files excluded images exported earlier are not ours to overwrite with a mask or delete
    # (except by auto-numbers, which are positional)
    for rel, state in states.items():
        if state.excluded and not auto_rename:
            for exported in (state.exported_file, state.exported_mask_file):
                if exported and (ws.out_dir / exported).is_file():
                    planned.setdefault(_norm_path_key(ws.out_dir / exported), rel)

    if mask_folder is None:
        settings_record = _project_record(ws.out_dir)
        mask_folder = bool(settings_record and settings_record.export_mask_folder)
    return _ExportJob(
        ws=ws,
        mode=mode,
        mask_folder=mask_folder,
        mask_suffix=sanitize_mask_suffix(mask_suffix) if mask_suffix is not None else _project_mask_suffix(ws.out_dir),
        targets=targets,
        stems=stems,
        planned_images=planned,
        claims=claims,
        export_format=export_format,
        skipped_excluded=skipped,
        rel_dirs=rel_dirs,
        unmatched_trigger=unmatched,
    )


def _export_one(job: _ExportJob, path: Path, rel: str) -> tuple[Path | None, Path | None, Path | None, Any]:
    """Export one image, then settle what it replaced and record the result."""
    ws, out_dir = job.ws, job.ws.out_dir
    if job.mode in ("all", "images") and needs_matte(ws.snapshot(rel).chroma_key):
        _ensure_matte(ws, rel, path)
    state = ws.snapshot(rel)
    before = state.model_copy(deep=True)
    state.output_format = job.export_format
    rel_dir = job.rel_dirs[rel]
    stem = job.stems.get(rel)

    if job.mode != "tags" and resolve_mask_path(out_dir, state.mask_file) is not None:
        planned_mask = expected_mask_export_path(
            path,
            out_dir,
            state,
            rel_dir=rel_dir,
            override_stem=stem,
            mask_suffix=job.mask_suffix,
            mask_folder=job.mask_folder,
        )
        collision = _check_mask_collision(rel, planned_mask, job.planned_images, job.planned_masks)
        if collision:
            raise ExportCollisionError(collision)
        job.planned_masks[_norm_path_key(planned_mask)] = rel

    out_img, out_cap, out_mask, size = export_image(
        path,
        out_dir,
        state,
        rel_dir=rel_dir,
        override_stem=stem,
        mode=job.mode,
        mask_suffix=job.mask_suffix,
        mask_folder=job.mask_folder,
    )
    try:
        with ws.edit(rel) as live:
            target = expected_export_path(path, out_dir, state, rel_dir=rel_dir, override_stem=stem)
            # Edits made while rendering are not in the exported file
            ignored = {"exported", "exported_file", "exported_mask_file"}
            unchanged = live.model_dump(exclude=ignored) == before.model_dump(exclude=ignored)
            _settle_export(job, rel, live, target, out_img, out_cap, out_mask)
            if out_img is not None:
                live.exported = unchanged
                live.exported_file = out_img.resolve().relative_to(out_dir.resolve()).as_posix()
            if job.mode != "tags":
                live.exported_mask_file = (
                    out_mask.resolve().relative_to(out_dir.resolve()).as_posix() if out_mask else None
                )
    except HTTPException:
        # The image was deleted while rendering
        for written in (out_img, out_cap, out_mask):
            if written is not None:
                written.unlink(missing_ok=True)
        raise
    return out_img, out_cap, out_mask, size


def _settle_export(
    job: _ExportJob,
    rel: str,
    live: ImageEditState,
    target: Path,
    out_img: Path | None,
    out_cap: Path | None,
    out_mask: Path | None,
) -> None:
    """After writing `rel`, delete what that made stale and forget records that no longer hold.

    Call under session.lock, with `live` still holding the previous export's records.
    """
    out_root = job.ws.out_dir.resolve()

    # String joins only: resolving every state's paths would be O(n^2) disk access across a batch
    def key(file: str) -> str:
        return os.path.normcase(os.path.normpath(os.path.join(out_root, file)))

    def stem_of(file: str) -> str:
        return os.path.splitext(key(file))[0]

    def has_text(file: str, caption: str) -> bool:
        path = Path(file)
        return path.is_file() and path.read_text(encoding="utf-8", errors="replace") == caption.strip()

    new_stem = os.path.splitext(_norm_path_key(target))[0]
    written = {_norm_path_key(p) for p in (out_img, out_cap, out_mask) if p}
    job.written |= written
    others = [state for other_rel, state in job.ws.states.items() if other_rel != rel]
    stale: list[str | None] = []

    displaced = False
    for other in others:
        if out_img and other.exported_file and stem_of(other.exported_file) == new_stem:
            stale += [other.exported_file, other.exported_mask_file]
            other.exported, other.exported_file, other.exported_mask_file = False, None, None
            displaced = True
        if other.exported_file and key(other.exported_file) in written:
            other.exported, other.exported_file = False, None
        if other.exported_mask_file and key(other.exported_mask_file) in written:
            other.exported_mask_file = None

    if job.mode != "tags":
        stale.append(live.exported_mask_file)
        if out_mask is None:
            stale.append(str(mask_path_for(target, job.ws.out_dir, job.mask_suffix, job.mask_folder)))

    caption = f"{new_stem}.txt"
    if (job.mode in ("all", "tags") and out_cap is None) or (
        job.mode == "images" and displaced and not has_text(caption, live.caption)
    ):
        stale.append(caption)

    if out_img and live.exported_file:
        stale.append(live.exported_file)
        old_stem = stem_of(live.exported_file)
        claimant = job.claims.get(old_stem, rel)
        if (
            old_stem != new_stem
            and not any(o.exported_file and stem_of(o.exported_file) == old_stem for o in others)
            # A tags-only export may already have written the new owner's caption there
            and not (
                claimant != rel
                and has_text(f"{old_stem}.txt", job.ws.states.get(claimant, ImageEditState()).caption)
            )
        ):
            stale.append(f"{old_stem}.txt")

    recorded = {key(f) for o in others for f in (o.exported_file, o.exported_mask_file) if f}
    for file in filter(None, stale):
        path = (out_root / file).resolve()
        path_key = os.path.normcase(str(path))
        if is_export_file(job.ws.out_dir, path) and path_key not in job.written and path_key not in recorded:
            path.unlink(missing_ok=True)


def _remove_excluded_exports(ws: OpenedWorkspace, folders: list[tuple[str, re.Pattern[str]]]) -> None:
    """Delete what the app exported for excluded images: the picture, its caption and its mask."""
    with session.lock:
        out_root = ws.out_dir.resolve()

        def key(file: str) -> str:
            return os.path.normcase(os.path.normpath(os.path.join(out_root, file)))

        # Never delete what an included image also records
        kept = {
            key(f) for s in ws.states.values() if not s.excluded for f in (s.exported_file, s.exported_mask_file) if f
        }
        kept |= {f"{os.path.splitext(f)[0]}.txt" for f in kept}
        # A tags-only export may have put an included image's caption where an excluded record points
        captions = {s.caption.strip() for s in ws.states.values() if not s.excluded} - {""}
        changed = False
        for rel, state in ws.states.items():
            if not state.excluded:
                continue
            own = state.caption.strip()
            if state.exported_file:
                sidecars = [f"{os.path.splitext(state.exported_file)[0]}.txt"]
            else:
                # Tags-only exports leave no record, so the caption is only ours if its text matches
                rel_dirs = {Path(rel).parent, _trigger_folder(own, folders) or Path(rel).parent}
                sidecars = [
                    str(expected_export_path(Path(rel), ws.out_dir, state, rel_dir=d).with_suffix(".txt"))
                    for d in rel_dirs
                ]
            try:
                # The picture goes last: if anything is locked it stays, and gets reported as left over
                for file in filter(None, (*sidecars, state.exported_mask_file, state.exported_file)):
                    path = Path(key(file))
                    if not is_export_file(ws.out_dir, path.resolve()) or key(file) in kept:
                        continue
                    if path.suffix == ".txt" and path.is_file():
                        text = path.read_text(encoding="utf-8", errors="replace").strip()
                        if text in captions or (not state.exported_file and (not own or text != own)):
                            continue
                    path.unlink(missing_ok=True)
            except OSError:
                continue  # keep the record so a later export can retry
            if state.exported or state.exported_file or state.exported_mask_file:
                state.exported, state.exported_file, state.exported_mask_file = False, None, None
                changed = True
        if changed:
            save_manifest(ws.out_dir, ws.states)


def _captions_out_of_sync(job: _ExportJob) -> int:
    """Exported pictures whose .txt is missing, outdated, or left over from another caption."""
    with session.lock:
        exported = [
            (s.exported_file, s.caption.strip())
            for s in job.ws.states.values()
            if s.exported_file and not s.excluded
        ]
    count = 0
    for file, caption in exported:
        picture = job.ws.out_dir / file
        if not picture.is_file():
            continue
        sidecar = picture.with_suffix(".txt")
        found = sidecar.read_text(encoding="utf-8", errors="replace") if sidecar.is_file() else ""
        count += found.strip() != caption
    return count


def _excluded_exports_left(job: _ExportJob) -> int:
    """Excluded images' earlier exports are kept on purpose; count them so the user can be told."""
    with session.lock:
        return sum(
            1
            for state in job.ws.states.values()
            if state.excluded and state.exported_file and (job.ws.out_dir / state.exported_file).is_file()
        )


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
@_canonical_name
def export_single(
    name: str,
    mode: ExportMode = Query("all"),
    mask_suffix: str | None = Query(None),
) -> dict[str, Any]:
    source = session.resolve_source(name)
    with _exporting():
        job = _plan_export(session.current(), mode=mode, mask_suffix=mask_suffix, names=[name])
        try:
            out_img, out_cap, out_mask, size = _export_one(job, source, name)
        except ValueError as exc:  # filename collision, missing background
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "name": name,
        "mode": mode,
        "output_image": str(out_img) if out_img else None,
        "output_caption": str(out_cap) if out_cap else None,
        "output_mask": str(out_mask) if out_mask else None,
        "captions_out_of_sync": _captions_out_of_sync(job),
        "width": size[0] if size else None,
        "height": size[1] if size else None,
    }


@app.post("/api/export-all")
def export_all(req: BatchExportRequest | None = None) -> dict[str, Any]:
    with _exporting():
        return _export_batch(req or BatchExportRequest())


def _export_batch(req: BatchExportRequest) -> dict[str, Any]:
    job = _plan_export(session.current(), **req.model_dump(exclude={"project_id"}))
    exported = 0
    masks_exported = 0
    errors: list[str] = []
    for path, rel in job.targets:
        try:
            out_img, out_cap, out_mask, _ = _export_one(job, path, rel)
        except Exception as exc:
            errors.append(f"{rel}: {exc}")
            continue
        exported += any((out_img, out_cap, out_mask))
        masks_exported += out_mask is not None
    return {
        "mode": job.mode,
        "exported_count": exported,
        "masks_exported": masks_exported,
        "mask_suffix": job.mask_suffix,
        "skipped_excluded": job.skipped_excluded,
        "unmatched_trigger": job.unmatched_trigger,
        "excluded_exports_left": _excluded_exports_left(job),
        "captions_out_of_sync": _captions_out_of_sync(job),
        "errors": errors,
        "output_dir": str(job.ws.out_dir),
        "export_dir": str(export_dir(job.ws.out_dir)),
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

    if not _export_lock.acquire(blocking=False):
        await websocket.send_json({"type": "error", "detail": "Another export is still running."})
        await websocket.close()
        return
    try:
        _bind_project(req.project_id)
        await _run_export_ws(websocket, req, cancel_event)
    finally:
        _export_lock.release()


def _bind_project(project_id: str | None) -> None:
    """The WebSocket form of the X-Project-Id header."""
    _expected_project.set(project_id)
    _from_ui.set(project_id is not None)


async def _run_export_ws(websocket: WebSocket, req: BatchExportRequest, cancel_event: asyncio.Event) -> None:
    try:
        job = await anyio.to_thread.run_sync(
            lambda: _plan_export(session.current(), **req.model_dump(exclude={"project_id"}))
        )
    except Exception as exc:
        await websocket.send_json({"type": "error", "detail": getattr(exc, "detail", None) or str(exc)})
        await websocket.close()
        return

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
    total = len(job.targets)
    exported = 0
    masks_exported = 0
    errors: list[str] = []

    try:
        await websocket.send_json({"type": "start", "total": total})
        for idx, (path, rel) in enumerate(job.targets, start=1):
            if cancel_event.is_set():
                break
            try:
                out_img, out_cap, out_mask, _ = await anyio.to_thread.run_sync(_export_one, job, path, rel)
                exported += any((out_img, out_cap, out_mask))
                masks_exported += out_mask is not None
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
                    "skipped_excluded": job.skipped_excluded,
                    "unmatched_trigger": job.unmatched_trigger,
                    "excluded_exports_left": await anyio.to_thread.run_sync(_excluded_exports_left, job),
                    "captions_out_of_sync": await anyio.to_thread.run_sync(_captions_out_of_sync, job),
                    "cancelled": cancel_event.is_set(),
                    "errors": errors,
                    "output_dir": str(job.ws.out_dir),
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
@_canonical_name
def run_inpaint(name: str, req: InpaintRequest) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws = session.current()
    state = ws.snapshot(name)
    base_img = load_oriented_image(resolve_inpaint_path(ws.out_dir, state.inpainted_file) or source)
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

    # Full filename + extension so a.jpg and a.png never share a cache entry
    out_file = ws.out_dir / ".inpaint_cache" / f"{name}.png"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_image(result, out_file, format="PNG")
    with ws.edit(name) as live:
        live.inpainted_file = out_file.relative_to(ws.out_dir).as_posix()
        live.matte_file = None
        live.exported = False
        return {"name": name, "state": live.model_dump()}


@app.delete("/api/inpaint/{name:path}")
@_locked
@_canonical_name
def clear_inpaint(name: str) -> dict[str, Any]:
    session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    if state.inpainted_file:
        cached = resolve_inpaint_path(out_dir, state.inpainted_file)
        if cached is not None:
            cached.unlink()
        state.inpainted_file = None
        state.matte_file = None
        state.exported = False
        session.states[name] = state
        session.persist()
    return {"name": name, "state": state.model_dump()}


# --- Image editing (Qwen) ---
# A result is staged in .inpaint_cache/.pending until the user discards it, puts it in place of the base image,
# or saves it as a new source image. Reference images are only ever held for the request.
_EDIT_MAX_AREA = 2048 * 2048  # the model's native size; larger inputs would only cost VRAM
_REFERENCE_MAX_AREA = 1024 * 1024


@dataclass(frozen=True)
class _Candidate:
    out_dir: Path
    name: str
    orientation: ImageEditState  # rotate/flips the model saw
    base: tuple[Path, int]  # base image file and mtime it was made from
    base_size: tuple[int, int]


_candidates: dict[str, _Candidate] = {}  # the only ids that are ever turned into paths


def _candidate_path(out_dir: Path, candidate_id: str) -> Path:
    return out_dir / ".inpaint_cache" / ".pending" / f"{candidate_id}.png"


def _clear_candidates(out_dir: Path, keep: Container[str] = ()) -> None:
    for path in (out_dir / ".inpaint_cache" / ".pending").glob("*"):
        if path.stem not in keep:
            path.unlink(missing_ok=True)
            _candidates.pop(path.stem, None)


def _candidate(candidate_id: str) -> _Candidate:
    _, out_dir = session.require()
    found = _candidates.get(candidate_id)
    if found is None or found.out_dir != out_dir or not _candidate_path(out_dir, candidate_id).is_file():
        raise HTTPException(status_code=404, detail="That edit preview is gone. Generate it again.")
    return found


def _base_of(out_dir: Path, source: Path, inpainted_file: str | None) -> tuple[Path, int]:
    path = resolve_inpaint_path(out_dir, inpainted_file) or source
    return path, path.stat().st_mtime_ns


def _flatten(img: PILImage.Image) -> PILImage.Image:
    """RGB with transparency over white, as the model was trained."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    return PILImage.alpha_composite(PILImage.new("RGBA", img.size, "white"), img).convert("RGB")


def _fit_area(img: PILImage.Image, area: int) -> PILImage.Image:
    scale = math.sqrt(area / (img.width * img.height))
    if scale >= 1:
        return img
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), PILImage.Resampling.LANCZOS)


def _read_reference(upload: UploadFile) -> PILImage.Image:
    try:
        if (upload.size or 0) > _MAX_UPLOAD_BYTES:
            raise ValueError("over 50 MB")
        with PILImage.open(upload.file) as img:
            return _fit_area(_flatten(ImageOps.exif_transpose(img).convert("RGBA")), _REFERENCE_MAX_AREA)
    except (OSError, ValueError, PILImage.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail=f"Cannot read reference {upload.filename}: {exc}") from exc


def _read_references(uploads: list[UploadFile] | None) -> list[PILImage.Image]:
    if len(uploads or []) > MAX_REFERENCES:
        raise HTTPException(status_code=400, detail=f"At most {MAX_REFERENCES} reference images.")
    return [_read_reference(u) for u in uploads or []]


def _edit_base(
    ws: OpenedWorkspace, source: Path, state: ImageEditState
) -> tuple[tuple[Path, int], PILImage.Image, ImageEditState, PILImage.Image]:
    """What the model is shown: the base image, rotated and flipped but not straightened."""
    base = _base_of(ws.out_dir, source, state.inpainted_file)
    base_img = load_oriented_image(base[0])
    orientation = state.model_copy(update={"straighten": 0.0})
    return base, base_img, orientation, apply_orientation(base_img, orientation)


@app.post("/api/enhance/{name:path}")
@_canonical_name
def enhance_edit_prompt(
    name: str,
    prompt: Annotated[str, Form(min_length=1, max_length=8000)],
    references: Annotated[list[UploadFile] | None, File()] = None,
) -> dict[str, str]:
    """Suggest a more precise edit prompt. Changes nothing."""
    source = session.resolve_source(name)
    ws = session.current()
    refs = _read_references(references)
    oriented = _edit_base(ws, source, ws.snapshot(name))[3]
    text = genedit_service.enhance([_fit_area(_flatten(oriented), _REFERENCE_MAX_AREA), *refs], prompt)
    return {"prompt": text[:8000]}  # the most /api/edit takes


@app.post("/api/edit/{name:path}")
@_canonical_name
def run_edit(
    name: str,
    prompt: Annotated[str, Form(min_length=1, max_length=8000)],
    lora_strength: Annotated[float, Form(ge=0.0, le=4.0)] = 1.0,
    mask: UploadFile | None = None,
    references: Annotated[list[UploadFile] | None, File()] = None,
) -> dict[str, Any]:
    source = session.resolve_source(name)
    ws = session.current()
    state = ws.snapshot(name)
    refs = _read_references(references)

    base, base_img, orientation, oriented = _edit_base(ws, source, state)
    mask_img = None
    if mask is not None:
        try:
            raw = base64.b64encode(mask.file.read(_MAX_UPLOAD_BYTES + 1)).decode("ascii")
            mask_img = apply_orientation(inpaint_service.decode_mask(raw, base_img.size, state), orientation)
        except (OSError, ValueError, PILImage.DecompressionBombError) as exc:
            raise HTTPException(status_code=400, detail=f"Cannot read the mask: {exc}") from exc

    rgb = _flatten(oriented)
    result = genedit_service.edit([_fit_area(rgb, _EDIT_MAX_AREA), *refs], prompt, lora_strength)
    if mask_img is not None and mask_img.getbbox():  # a fully erased mask means no mask
        result = PILImage.composite(result.resize(rgb.size, PILImage.Resampling.LANCZOS), rgb, mask_img)
        if oriented.mode == "RGBA":
            result.putalpha(oriented.getchannel("A"))

    candidate_id = uuid.uuid4().hex
    path = _candidate_path(ws.out_dir, candidate_id)
    with session.lock:
        _clear_candidates(ws.out_dir)  # one staged result at a time
        path.parent.mkdir(parents=True, exist_ok=True)
        save_image(result, path, format="PNG")
        _candidates[candidate_id] = _Candidate(ws.out_dir, name, orientation, base, base_img.size)
    return {"candidate_id": candidate_id, "name": name, "width": result.width, "height": result.height}


@app.get("/api/edit-candidate/{candidate_id}")
def get_edit_candidate(candidate_id: str) -> FileResponse:
    found = _candidate(candidate_id)
    return FileResponse(_candidate_path(found.out_dir, candidate_id), media_type="image/png")


@app.delete("/api/edit-candidate/{candidate_id}")
@_locked
def discard_edit_candidate(candidate_id: str) -> dict[str, Any]:
    found = _candidate(candidate_id)
    _candidate_path(found.out_dir, candidate_id).unlink(missing_ok=True)
    del _candidates[candidate_id]
    return {"discarded": candidate_id}


class ApplyEditRequest(BaseModel):
    mode: Literal["replace", "new"]


@app.post("/api/edit-candidate/{candidate_id}/apply")
@_locked
def apply_edit_candidate(candidate_id: str, req: ApplyEditRequest) -> dict[str, Any]:
    found = _candidate(candidate_id)
    ws = session.current()
    path = _candidate_path(found.out_dir, candidate_id)
    if req.mode == "replace":
        source = session.resolve_source(found.name)
        if _base_of(ws.out_dir, source, ws.snapshot(found.name).inpainted_file) != found.base:
            raise HTTPException(
                status_code=409, detail="The image changed after this edit was made. Save it as new, or generate again."
            )
        result = unorient_image(load_oriented_image(path), found.orientation)
        if result.size != found.base_size:
            result = result.resize(found.base_size, PILImage.Resampling.LANCZOS)
        out_file = ws.out_dir / ".inpaint_cache" / f"{found.name}.png"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        save_image(result, out_file, format="PNG")
        with ws.edit(found.name) as live:
            live.inpainted_file = out_file.relative_to(ws.out_dir).as_posix()
            live.matte_file = None
            live.exported = False
            response = {"name": found.name, "state": live.model_dump()}
    else:
        folder = (ws.root / "generated").resolve()
        if (
            not folder.is_relative_to(ws.root)
            or folder.is_relative_to(ws.out_dir.resolve())
            or (folder.exists() and not folder.is_dir())
        ):
            raise HTTPException(status_code=409, detail="The 'generated' folder must be an ordinary folder in the dataset.")
        folder.mkdir(exist_ok=True)
        rel_folder = folder.relative_to(ws.root)
        stem = Path(found.name).stem
        number = 1
        # Never reuse a name: not an existing file, nor one the manifest still has edits for
        while (target := folder / f"{stem}_edit_{number:03d}.png").exists() or (
            rel_folder / target.name
        ).as_posix() in session.states:
            number += 1
        with atomic_path(target) as tmp:
            shutil.copyfile(path, tmp)
        response = {"name": (rel_folder / target.name).as_posix(), "state": None}
    path.unlink(missing_ok=True)
    del _candidates[candidate_id]
    return response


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
    save_image(mask_l.convert("L"), out_file, format="PNG")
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
@_canonical_name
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
@_locked
@_canonical_name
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
        _require_local("Loading a mask from a file path")
        if not Path(req.file_path).expanduser().is_absolute():
            raise HTTPException(status_code=400, detail="file_path must be an absolute path.")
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
            detail="No mask to change: provide mask_png_base64 or file_path (mask_feather alone needs an existing mask).",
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
@_locked
@_canonical_name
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
@_canonical_name
def create_training_mask_from_chroma_key(name: str) -> dict[str, Any]:
    """Training mask from background removal, whether chroma key or model matte."""
    source = session.resolve_source(name)
    opened = session.current()
    ck = opened.snapshot(name).chroma_key
    if not ck.enabled:
        raise HTTPException(status_code=400, detail="Background removal is not enabled for this image.")
    if needs_matte(ck):
        _ensure_matte(opened, name, source)  # before taking the lock: this runs the model
    with session.lock:
        ws, out_dir = session.require()
        if out_dir != opened.out_dir:
            raise HTTPException(status_code=409, detail="Another project was opened. Reload before making changes.")
        state = session.states.get(name, ImageEditState())
        if not state.chroma_key.enabled:
            raise HTTPException(status_code=409, detail="Background removal was turned off; try again.")
        img = load_oriented_image(session.active_image_path(name, use_inpaint=True))
        if needs_matte(state.chroma_key):
            matte = load_matte(out_dir, state, img.size)
            if matte is None:
                raise HTTPException(status_code=409, detail="The image changed during background removal; try again.")
            source_mask = apply_matte(img, matte)
        else:
            source_mask = compute_chroma_key_mask(img, state.chroma_key)
        saved_state, stats = _save_training_mask(name, source, ws, out_dir, source_mask)
    return {"name": name, "state": saved_state.model_dump(), "stats": stats}


@app.delete("/api/mask/{name:path}")
@_locked
@_canonical_name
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
def _hide_from_captioner(
    img: PILImage.Image, out_dir: Path, state: ImageEditState, cfg: CaptionConfig
) -> PILImage.Image:
    mask_path = resolve_mask_path(out_dir, state.mask_file)
    if cfg.mask_fill == "off" or mask_path is None:
        return img
    with PILImage.open(mask_path) as raw_m:
        mask = raw_m.convert("L")
    if cfg.use_edited:
        # Unfeathered, so the softened edge does not let hidden pixels back in
        mask = apply_mask_edits(mask, state, target_size=img.size, apply_feather=False)
    if not mask.getbbox():
        raise HTTPException(status_code=400, detail="The training mask excludes the whole image; nothing to caption")
    return hide_masked_regions(img, mask, cfg.mask_fill)


def _caption_image(
    ws: OpenedWorkspace,
    path: Path,
    rel: str,
    cfg: CaptionConfig,
    *,
    keep_existing: bool = False,
    record: dict[str, dict[str, tuple[Any, Any]]] | None = None,
) -> dict[str, str]:
    """Caption one image and merge the result into its current state."""
    state = ws.snapshot(rel)
    img = load_oriented_image(resolve_inpaint_path(ws.out_dir, state.inpainted_file) or path)
    if cfg.use_edited:
        if needs_matte(state.chroma_key):
            _ensure_matte(ws, rel, path)
            state = ws.snapshot(rel)
            img = load_oriented_image(resolve_inpaint_path(ws.out_dir, state.inpainted_file) or path)
            require_matte(ws.out_dir, state, img.size)
        img = apply_edits(img, state, allow_ai_upscale=False, output_dir=ws.out_dir)
        if state.chroma_key.enabled:
            img = flatten_alpha(img)  # a transparent background must not reappear to the captioner
    img = _hide_from_captioner(img, ws.out_dir, state, cfg)

    result = caption_service.generate(img, cfg)
    if load_settings().auto_filter_banned:
        result["caption"] = filter_tags_from_caption(result["caption"], (), precomputed_keys=get_banned_tag_keys())
    with ws.edit(rel) as live:
        before = live.caption
        if not (keep_existing and live.caption.strip()):
            live.caption = merge_caption(live.caption, result["caption"], cfg.write_mode)
        result["caption"] = live.caption
        if record is not None and live.caption != before:
            record[rel] = {"caption": (before, live.caption)}
    return result


def _keeps_existing_captions(req: BatchCaptionRequest) -> bool:
    return req.write_mode == "replace" and not req.overwrite


def _caption_targets(ws: OpenedWorkspace, req: BatchCaptionRequest) -> list[tuple[Path, str]]:
    images = _workspace_images()
    targets = []
    for rel in _targets(req.names, images):
        if _keeps_existing_captions(req) and ws.snapshot(rel).caption.strip():
            continue
        targets.append((images[rel], rel))
    return targets


def _with_project_config(req: BatchCaptionRequest) -> BatchCaptionRequest:
    if not req.use_project_config:
        return req
    _, out = session.require()
    record = _project_record(out)
    stored = (record and record.caption_config) or {}
    known = {k: v for k, v in stored.items() if k in CaptionConfig.model_fields}
    try:
        return BatchCaptionRequest.model_validate({**known, **req.model_dump(exclude_unset=True)})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"The project's captioning settings are invalid: {exc}") from exc


@app.post("/api/caption/{name:path}")
@_canonical_name
def caption_single(name: str, cfg: CaptionConfig) -> dict[str, Any]:
    return {"name": name, **_caption_image(session.current(), session.resolve_source(name), name, cfg)}


@app.post("/api/caption-batch")
def caption_batch(req: BatchCaptionRequest) -> dict[str, Any]:
    ws = session.current()
    req = _with_project_config(req)
    project_id = session.project_id
    errors: list[str] = []
    captions: dict[str, str] = {}
    changes: dict[str, dict[str, tuple[Any, Any]]] = {}
    for path, rel in _caption_targets(ws, req):
        try:
            keep = _keeps_existing_captions(req)
            captions[rel] = _caption_image(ws, path, rel, req, keep_existing=keep, record=changes)["caption"]
        except Exception as exc:
            errors.append(f"{rel}: {exc}")
    _remember("auto-caption", changes, project_id)
    return {"captioned_count": len(captions), "errors": errors, "captions": captions}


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

    _bind_project(req.project_id)
    try:
        ws = await anyio.to_thread.run_sync(session.current)
        req = await anyio.to_thread.run_sync(_with_project_config, req)
        targets = await anyio.to_thread.run_sync(_caption_targets, ws, req)
    except Exception as exc:
        await websocket.send_json({"type": "error", "detail": getattr(exc, "detail", None) or str(exc)})
        await websocket.close()
        return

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
    project_id = session.project_id
    changes: dict[str, dict[str, tuple[Any, Any]]] = {}
    captioned = 0
    errors: list[str] = []

    try:
        await websocket.send_json({"type": "start", "total": total})
        for idx, (path, rel) in enumerate(targets, start=1):
            if cancel_event.is_set():
                break
            try:
                result = await anyio.to_thread.run_sync(
                    functools.partial(
                        _caption_image,
                        ws,
                        path,
                        rel,
                        req,
                        keep_existing=_keeps_existing_captions(req),
                        record=changes,
                    )
                )
                caption = result["caption"]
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

        _remember("auto-caption", changes, project_id)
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
    except BaseException:
        # A dropped client aborts the loop; the captions already written must stay undoable
        _remember("auto-caption", changes, project_id)
        raise
    finally:
        listener.cancel()
        try:
            await websocket.close()
        except Exception:
            pass


def _apply_captions(label: str, captions: dict[str, str], dry_run: bool) -> dict[str, Any]:
    """Write the captions that differ, as one undoable edit."""
    changed = {name: cap for name, cap in captions.items() if cap != session.states[name].caption}
    sample = [
        {"name": name, "before": session.states[name].caption, "after": cap}
        for name, cap in list(changed.items())[:10]
    ]
    if changed and not dry_run:
        with _undoable(label, ("caption",), changed):
            for name, cap in changed.items():
                session.states[name].caption = cap
        session.persist()
    return {"updated_count": len(changed), "captions": changed, "sample": sample, "dry_run": dry_run}


@app.post("/api/captions/find-replace")
@_locked
def find_replace_captions(req: FindReplaceRequest) -> dict[str, Any]:
    if not req.find:
        raise HTTPException(status_code=400, detail="Search text cannot be empty.")
    targets = _targets(req.names, _workspace_images())
    pattern = re.compile(re.escape(req.find), 0 if req.case_sensitive else re.IGNORECASE)
    captions = {
        name: pattern.sub(lambda _m: req.replace, session.states[name].caption)
        for name in targets
        if session.states[name].caption
    }
    return _apply_captions("find & replace", captions, req.dry_run)


@app.post("/api/captions/bulk-edit")
@_locked
def bulk_edit_captions(req: BulkTagRequest) -> dict[str, Any]:
    targets = _targets(req.names, _workspace_images())
    remove_keys = (
        get_banned_tag_keys()
        if req.action == "strip_banned"
        else frozenset(normalize_tag_key(t) for t in req.tags if t.strip())
    )
    captions: dict[str, str] = {}
    for name in targets:
        orig = session.states[name].caption
        if req.action == "add_prefix":
            captions[name] = add_tags_to_caption(orig, req.tags, "prefix")
        elif req.action == "add_suffix":
            captions[name] = add_tags_to_caption(orig, req.tags, "suffix")
        else:
            captions[name] = filter_tags_from_caption(orig, (), precomputed_keys=remove_keys)
    return _apply_captions(req.action.replace("_", " "), captions, req.dry_run)


@app.post("/api/captions/set")
@_locked
def set_captions(req: SetCaptionsRequest) -> dict[str, Any]:
    names = _resolve_names(list(req.captions), _workspace_images())
    return _apply_captions("set captions", dict(zip(names, req.captions.values(), strict=True)), req.dry_run)


@app.post("/api/images/exclude")
@_locked
def set_excluded(req: ExcludeRequest) -> dict[str, Any]:
    targets = _targets(req.names, _workspace_images())
    changed = [name for name in targets if session.states[name].excluded != req.excluded]
    if changed:
        with _undoable("exclude" if req.excluded else "restore", ("excluded",), changed):
            for name in changed:
                session.states[name].excluded = req.excluded
        session.persist()
    return {"updated_count": len(changed), "names": changed, "excluded": req.excluded}


@app.post("/api/bulk/undo")
@_locked
def undo_bulk_edit() -> dict[str, Any]:
    """Revert the last bulk edit, leaving images that were changed again since."""
    session.require()
    if session.undo is None or session.undo[0] != session.project_id:
        raise HTTPException(status_code=409, detail="Nothing to undo.")
    _, label, changes = session.undo
    restored: dict[str, Any] = {}
    skipped = 0
    for name, diff in changes.items():
        state = session.states.get(name)
        if state is None or any(getattr(state, f) != after for f, (_, after) in diff.items()):
            skipped += 1
            continue
        for f, (before, _) in diff.items():
            setattr(state, f, copy.deepcopy(before))
        if set(diff) - {"caption", "excluded"}:
            state.exported = False
        restored[name] = state.model_dump()
    session.undo = None
    session.persist()
    return {"label": label, "restored_count": len(restored), "skipped_count": skipped, "states": restored}


@app.post("/api/transforms/bulk")
@_locked
def bulk_transform(req: BulkTransformRequest) -> dict[str, Any]:
    ws, out_dir = session.require()
    if req.upscale_model_path:
        _require_local("Choosing a custom upscaler model")
        try:
            ImageEditState(upscale_model_path=req.upscale_model_path)  # same path rules as single edits
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    images = _workspace_images()
    targets = _targets(req.names, images)
    with _undoable("transform", _TRANSFORM_FIELDS, targets):
        updated_states = _transform_images(req, images, targets)
    if updated_states:
        session.persist()
    return {"updated_count": len(updated_states), "states": updated_states}


_TRANSFORM_FIELDS = (
    "rotate90",
    "straighten",
    "flip_h",
    "flip_v",
    "crop",
    "target_mp",
    "round_to",
    "upscaler",
    "upscale_preset",
    "upscale_model_path",
)


def _transform_images(req: BulkTransformRequest, images: dict[str, Path], targets: list[str]) -> dict[str, Any]:
    updated_states: dict[str, Any] = {}

    for rel in targets:
        path = images[rel]
        state = session.states[rel]

        if req.reset_transforms:
            state.rotate90 = 0
            state.straighten = 0.0
            state.flip_h = False
            state.flip_v = False
            state.crop = None
        else:
            prev_rotate90 = state.rotate90
            if req.set_rotate90 is not None:
                state.rotate90 = req.set_rotate90
            elif req.rotate_delta:
                state.rotate90 = ((state.rotate90 + req.rotate_delta) % 360)  # type: ignore[assignment]
            if state.rotate90 != prev_rotate90:
                # Crops are post-orientation, so an old one would select a different region
                state.crop = None
            if req.flip_h is not None:
                state.flip_h = req.flip_h
            if req.flip_v is not None:
                state.flip_v = req.flip_v
            if req.straighten is not None:
                state.straighten = req.straighten

            if req.clear_crop:
                state.crop = None
            elif req.copy_crop is not None:
                state.crop = CropBox(**req.copy_crop.model_dump())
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

        state.exported = False
        updated_states[rel] = state.model_dump()

    return updated_states


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return load_settings().model_dump()


@app.put("/api/settings")
def update_settings(settings: AppSettings) -> dict[str, Any]:
    """Update the fields present in the body. The recent-projects list is only changed by opening and removing."""
    changes = {f: getattr(settings, f) for f in settings.model_fields_set - {"recent_projects"}}
    current = load_settings()
    # Compared by value: the UI sends every field, and LAN clients may still save the others
    if any(f in changes and changes[f] != getattr(current, f) for f in LOCAL_ONLY_SETTINGS):
        _require_local("Changing the ComfyUI address or model paths")
    saved = save_settings(current.model_copy(update=changes))
    return saved.model_dump()


def _unload_all_models() -> list[str]:
    return [
        *inpaint_service.unload(),
        *caption_service.unload(),
        *upscale_service.unload(),
        *matting_service.unload(),
    ]


def _free_gpu_for_job() -> None:
    _unload_all_models()
    free_comfy_memory()  # ComfyUI keeps its models loaded between runs


job_manager = JobManager(on_start=_free_gpu_for_job)
app.include_router(build_jobs_router(job_manager))


def _training_source() -> TrainingSource:
    ws = session.current()
    images = [(rel, path, ws.snapshot(rel)) for rel, path in _workspace_images().items()]

    def prepare(rel: str, path: Path, state: ImageEditState) -> ImageEditState:
        if needs_matte(state.chroma_key):
            _ensure_matte(ws, rel, path)
            state.matte_file = ws.snapshot(rel).matte_file
        return state

    return TrainingSource(
        ws.out_dir, [item for item in images if not item[2].excluded], prepare, _free_gpu_for_job
    )


def _curation_images() -> list[tuple[str, Path, ImageEditState]]:
    ws = session.current()
    return [(rel, path, ws.snapshot(rel)) for rel, path in _workspace_images().items()]


app.include_router(build_curation_router(_curation_images))
app.include_router(build_consistency_router(job_manager, _curation_images))
app.include_router(
    build_training_router(job_manager, _training_source, lambda: session.current().out_dir, _require_local)
)


@app.post("/api/models/unload")
def unload_models() -> dict[str, Any]:
    unloaded = _unload_all_models()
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
    out_w, out_h, upscaled = output_size(w, h, state)
    subfolder = name.rsplit("/", 1)[0] if "/" in name else ""
    summary: dict[str, Any] = {
        "name": name,
        "subfolder": subfolder,
        "width": w,
        "height": h,
        "output_width": out_w,
        "output_height": out_h,
        "upscaled": upscaled,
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
    include_excluded: Annotated[bool, Query()] = False,
    subfolder: Annotated[str | None, Query()] = None,
    has_tag: Annotated[str | None, Query()] = None,
    lacks_tag: Annotated[str | None, Query()] = None,
    caption_contains: Annotated[str | None, Query()] = None,
    names: Annotated[list[str] | None, Query()] = None,
    missing_caption: Annotated[bool, Query()] = False,
    has_mask: Annotated[bool | None, Query()] = None,
    compact: Annotated[bool, Query()] = False,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=2000)] = 200,
) -> dict[str, Any]:
    ws, out = session.require()
    images = _workspace_images()
    want_tag = normalize_tag_key(has_tag) if has_tag and has_tag.strip() else None
    unwanted_tag = normalize_tag_key(lacks_tag) if lacks_tag and lacks_tag.strip() else None
    want_text = caption_contains.lower() if caption_contains else None
    want_sub = subfolder.strip().strip("/") if subfolder is not None else None
    wanted = set(_resolve_names(names, images)) if names is not None else None

    excluded_count = 0
    matched: list[str] = []

    for rel in images:
        state = session.states[rel]
        if state.excluded:
            excluded_count += 1
            if not include_excluded and wanted is None:
                continue
        if wanted is not None and rel not in wanted:
            continue
        rel_sub = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if want_sub is not None and rel_sub != want_sub:
            continue
        if missing_caption and state.caption.strip():
            continue
        if has_mask is not None and bool(state.mask_file) != has_mask:
            continue
        if want_text is not None and want_text not in state.caption.lower():
            continue
        if want_tag is not None or unwanted_tag is not None:
            keys = {normalize_tag_key(t) for t in _caption_tags(state.caption)}
            if (want_tag is not None and want_tag not in keys) or unwanted_tag in keys:
                continue
        matched.append(rel)

    # Only the requested page is opened to read image sizes
    page: list[dict[str, Any]] = []
    for rel in matched[offset : offset + limit]:
        state = session.states[rel]
        if compact:
            page.append({"name": rel, "caption": state.caption, "excluded": state.excluded})
            continue
        try:
            page.append(_image_summary_dict(rel, images[rel], state))
        except Exception:
            continue

    return {
        "workspace_dir": str(ws),
        "output_dir": str(out),
        "total_images": len(images),
        "active_images": len(images) - excluded_count,
        "excluded_images": excluded_count,
        "matched_count": len(matched),
        "offset": offset,
        "limit": limit,
        "images": page,
    }


_ASPECTS = {"1:1": 1.0, "5:4": 1.25, "4:3": 4 / 3, "3:2": 1.5, "16:9": 16 / 9, "21:9": 21 / 9}


def _aspect_label(width: int, height: int) -> str:
    long, short = max(width, height), max(min(width, height), 1)
    label = min(_ASPECTS, key=lambda k: abs(math.log(long / short / _ASPECTS[k])))
    return label if width >= height else ":".join(reversed(label.split(":")))


@app.get("/api/dataset/overview")
def get_dataset_overview() -> dict[str, Any]:
    ws, out = session.require()
    images = _workspace_images()
    record = _project_record(out)
    active = [(rel, session.states[rel]) for rel in images if not session.states[rel].excluded]

    megapixels: Counter[str] = Counter()
    aspects: Counter[str] = Counter()
    upscaled: list[str] = []
    tag_counts: list[int] = []
    for rel, state in active:
        try:
            w, h = get_image_size(images[rel])
        except Exception:
            continue
        out_w, out_h, needs_upscale = output_size(w, h, state)
        mp = out_w * out_h / 1_000_000
        megapixels[next((label for limit, label in _MP_BUCKETS if mp < limit), "2+ MP")] += 1
        aspects[_aspect_label(out_w, out_h)] += 1
        if needs_upscale:
            upscaled.append(rel)
        tag_counts.append(len(_caption_tags(state.caption)))

    return {
        "project_name": record.name if record else ws.name,
        "workspace_dir": str(ws),
        "output_dir": str(out),
        "preferences": record.model_dump(
            include={
                "caption_config",
                "export_format",
                "export_auto_rename",
                "export_prefix",
                "export_mask_suffix",
                "export_mask_folder",
            }
        )
        if record
        else {},
        "counts": {
            "total": len(images),
            "active": len(active),
            "excluded": len(images) - len(active),
            "uncaptioned": sum(1 for _, st in active if not st.caption.strip()),
            "masked": sum(1 for _, st in active if st.mask_file),
            "inpainted": sum(1 for _, st in active if st.inpainted_file),
            "exported": sum(1 for _, st in active if st.exported),
            "orphaned_edits": sum(1 for key in session.states if _is_orphan(key, ws, images)),
        },
        "output_megapixels": dict(megapixels),
        "output_aspect_ratios": dict(aspects),
        "upscaled": {"count": len(upscaled), "names": upscaled[:50]},
        "tags_per_caption": {
            "min": min(tag_counts, default=0),
            "max": max(tag_counts, default=0),
            "mean": round(sum(tag_counts) / len(tag_counts), 1) if tag_counts else 0,
        },
        "subfolders": dict(Counter(rel.rsplit("/", 1)[0] for rel, _ in active if "/" in rel)),
    }


_MP_BUCKETS = ((0.25, "under 0.25 MP"), (0.5, "0.25-0.5 MP"), (1.0, "0.5-1 MP"), (2.0, "1-2 MP"))


@app.get("/api/image-info/{name:path}")
@_canonical_name
def get_image_info(name: str) -> dict[str, Any]:
    source = session.resolve_source(name)
    _, out_dir = session.require()
    state = session.states.get(name, ImageEditState())
    return _image_summary_dict(name, source, state, include_effects=True, out_dir=out_dir)


@app.get("/api/preview/{name:path}")
@_canonical_name
def get_preview(
    name: str,
    max_size: int = Query(1024, ge=128, le=2048),
    quality: int = Query(85, ge=50, le=95),
    apply_effects: bool = Query(True),
    show_mask: bool = Query(False),
    mask_opacity: float = Query(0.55, ge=0.0, le=1.0),
) -> Response:
    _preview_matte(name, apply_effects)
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
    include_excluded: Annotated[bool, Query()] = False,
    min_count: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=5000)] = 250,
    include_images: Annotated[bool, Query()] = True,
    tags: Annotated[list[str] | None, Query()] = None,
) -> dict[str, Any]:
    images = _workspace_images()
    only = {normalize_tag_key(t) for t in tags} if tags else None

    total_images = 0
    captioned_images = 0
    tag_images: dict[str, list[str]] = {}
    tag_spellings: dict[str, Counter[str]] = {}

    for rel in images:
        state = session.states[rel]
        if state.excluded and not include_excluded:
            continue
        total_images += 1
        caption_tags = _caption_tags(state.caption)
        if caption_tags:
            captioned_images += 1
        seen_in_image: set[str] = set()
        for raw_tag in caption_tags:
            key = normalize_tag_key(raw_tag)
            if not key or key in seen_in_image:
                continue
            seen_in_image.add(key)
            tag_images.setdefault(key, []).append(rel)
            tag_spellings.setdefault(key, Counter())[raw_tag] += 1

    entries: list[dict[str, Any]] = []
    for key, imgs in tag_images.items():
        if len(imgs) < min_count or (only is not None and key not in only):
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
@_locked
@_canonical_name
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
@_locked
def merge_tags(req: MergeTagsRequest) -> dict[str, Any]:
    mapping: dict[str, str] = {src: req.target_tag for src in req.source_tags if src.strip()}
    mapping.update(req.mapping)
    if not mapping:
        raise HTTPException(status_code=400, detail="Provide a non-empty mapping or source_tags.")
    captions = {
        name: replace_tags_in_caption(session.states[name].caption, mapping)
        for name in _targets(req.names, _workspace_images())
    }
    return _apply_captions("merge tags", captions, req.dry_run)


def _apply_visual_effects_patch(
    state: ImageEditState,
    req: PatchVisualEffectsRequest,
    out_dir: Path,
) -> bool:
    orig_color = state.color_adjust.model_dump()
    orig_ck = state.chroma_key.model_dump()

    nested_bg = (req.chroma_key or {}).get("bg_color_adjust")
    for label, values, model in (
        ("color_adjust", req.color_adjust, ColorAdjustments),
        ("chroma_key", req.chroma_key, ChromaKeySettings),
        ("bg_color_adjust", req.bg_color_adjust, ColorAdjustments),
        ("chroma_key.bg_color_adjust", nested_bg, ColorAdjustments),
    ):
        unknown = sorted(set(values or {}) - set(model.model_fields)) if isinstance(values, dict) else []
        if unknown:
            raise HTTPException(status_code=422, detail=f"Unknown {label} field(s): {', '.join(unknown)}")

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

    if new_ck.bg_image and not is_anchored(new_ck.bg_image):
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
@_locked
@_canonical_name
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
@_locked
def bulk_update_visual_effects(req: BulkVisualEffectsRequest) -> dict[str, Any]:
    _, out_dir = session.require()
    targets = _targets(req.names, _workspace_images())
    # Patch copies first: a bad value or a dry run leaves every image untouched
    states = {name: session.states[name].model_copy(deep=True) for name in targets}
    changed = [name for name in targets if _apply_visual_effects_patch(states[name], req, out_dir)]
    if changed and not req.dry_run:
        with _undoable("visual effects", ("color_adjust", "chroma_key"), changed):
            for name in changed:
                session.states[name] = states[name]
        session.persist()
    return {"updated_count": len(changed), "updated_images": changed, "dry_run": req.dry_run}


@app.patch("/api/transform/{name:path}")
@_locked
@_canonical_name
def patch_transform(name: str, req: PatchTransformRequest) -> dict[str, Any]:
    session.resolve_source(name)
    state = session.states.get(name, ImageEditState())
    def geometry() -> tuple[Any, ...]:
        return (state.crop, state.rotate90, state.straighten, state.flip_h, state.flip_v, state.target_mp, state.round_to)

    orig = geometry()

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
    if req.clear_target_mp:
        state.target_mp = None
    elif req.target_mp is not None:
        state.target_mp = req.target_mp
    if req.round_to is not None:
        state.round_to = req.round_to

    if geometry() != orig:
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
        "target_mp": state.target_mp,
        "round_to": state.round_to,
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

    def get_workspace(self, **filters: Any) -> dict[str, Any]:
        return get_workspace(**filters)

    def get_tag_summary(self, **filters: Any) -> dict[str, Any]:
        return get_tag_summary(**filters)

    def rescan_workspace(self) -> dict[str, Any]:
        return rescan_workspace()

    def get_dataset_overview(self) -> dict[str, Any]:
        return get_dataset_overview()

    def set_captions(self, payload: dict[str, Any]) -> dict[str, Any]:
        return set_captions(SetCaptionsRequest(**payload))

    def auto_caption(self, payload: dict[str, Any]) -> dict[str, Any]:
        return caption_batch(BatchCaptionRequest(**payload))

    def set_excluded(self, payload: dict[str, Any]) -> dict[str, Any]:
        return set_excluded(ExcludeRequest(**payload))

    def bulk_transform(self, payload: dict[str, Any]) -> dict[str, Any]:
        return bulk_transform(BulkTransformRequest(**payload))

    def undo_bulk_edit(self) -> dict[str, Any]:
        return undo_bulk_edit()

    def get_image_info_and_preview(
        self,
        name: str,
        max_size: int = 1024,
        apply_effects: bool = True,
        show_mask: bool = False,
    ) -> tuple[dict[str, Any], bytes]:
        meta = get_image_info(name)
        name = meta["name"]
        _preview_matte(name, apply_effects)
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
        dry_run: bool = False,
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
                dry_run=dry_run,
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
        target_mp: float | None = None,
        round_to: int | None = None,
        clear_target_mp: bool = False,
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
                target_mp=target_mp,
                round_to=round_to,
                clear_target_mp=clear_target_mp,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid transform parameters: {exc}") from exc
        return patch_transform(name, req)

    def export_images(
        self,
        *,
        names: list[str] | None = None,
        auto_rename: bool | None = None,
        rename_prefix: str | None = None,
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

    def merge_tags(
        self, mapping: dict[str, str], names: list[str] | None = None, dry_run: bool = False
    ) -> dict[str, Any]:
        return merge_tags(MergeTagsRequest(mapping=mapping, names=names, dry_run=dry_run))

    def bulk_edit_tags(
        self,
        action: Literal["add_prefix", "add_suffix", "remove_tags", "strip_banned"],
        tags: list[str] | None = None,
        names: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return bulk_edit_captions(BulkTagRequest(action=action, tags=tags or [], names=names, dry_run=dry_run))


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
