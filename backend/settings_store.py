from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import shutil
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, ValidationError, field_validator

SETTINGS_PATH = Path.home() / ".lora-dataset-studio-settings.json"
DEFAULT_SDXL_INPAINT_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
DEFAULT_QWEN_EDIT_ID = "Qwen/Qwen-Image-2.1"
DEFAULT_QWEN_PE_ID = "Qwen/Qwen-Image-2.1-PE-I2I"
DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"
# Where models run and what gets loaded: only this computer may change these (PUT /api/settings)
_MODEL_SETTINGS = (  # model names and paths: never UNC
    "sdxl_model",
    "comfyui_sdxl_checkpoint",
    "comfyui_inpaint_workflow",
    "qwen_model",
    "qwen_lora",
    "comfyui_qwen_unet",
    "comfyui_qwen_clip",
    "comfyui_qwen_vae",
    "comfyui_qwen_lora",
    "comfyui_edit_workflow",
    "qwen_pe_model",
    "comfyui_pe_clip",
    "comfyui_pe_workflow",
)
LOCAL_ONLY_SETTINGS = ("comfyui_url", *_MODEL_SETTINGS)

# In-memory cache keyed by (resolved_path, mtime_ns) so large banned lists aren't re-parsed per image
_CACHE_KEY: tuple[Path, int] | None = None
_CACHE_SETTINGS: AppSettings | None = None
_CACHE_BANNED_KEYS: frozenset[str] = frozenset()


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Yield a temp path that replaces `path` once fully written, so a crash never leaves a truncated file."""
    tmp = path.with_name(f".{uuid.uuid4().hex[:12]}.tmp")  # short: long target names must still fit
    try:
        yield tmp
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())  # or a power cut can leave the renamed file empty
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                # Windows: antivirus or another reader can hold the destination open briefly
                if attempt == 4:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def backup_damaged_file(path: Path) -> Path:
    """Copy a damaged JSON file aside before it gets overwritten (one copy per distinct content)."""
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:8]
    dest = path.with_name(f"{path.name}.{digest}.bak")
    if not dest.exists():
        shutil.copy2(path, dest)
    return dest


def validate_salvaging[M: BaseModel](model: type[M], data: object) -> tuple[M, bool]:
    """Validate `data`, dropping invalid list items and resetting other invalid fields. Returns (model, was_damaged)."""
    try:
        return model.model_validate(data), False
    except ValidationError as exc:
        if not isinstance(data, dict):
            return model(), True
        clean = dict(data)
        bad_items: dict[object, set[int]] = {}
        for err in exc.errors():
            if not err["loc"]:
                continue
            name, *rest = err["loc"]
            if rest and isinstance(rest[0], int) and isinstance(data.get(name), list):
                bad_items.setdefault(name, set()).add(rest[0])
            else:
                clean.pop(name, None)
        for name, indexes in bad_items.items():
            if name in clean:
                clean[name] = [v for i, v in enumerate(data[name]) if i not in indexes]
        return model.model_validate(clean), True


class ProjectRecord(BaseModel):
    name: str
    workspace_dir: str
    output_dir: str
    project_file: str
    last_opened: str
    image_count: int = 0
    caption_config: dict[str, object] = Field(default_factory=dict)
    thumb_size: int = 190
    export_auto_rename: bool = False
    export_prefix: str = ""
    export_mask_suffix: str = "_mask"
    export_mask_folder: bool = False  # masks in output/export_masks/ under the image's name
    export_format: Literal["png", "jpg", "webp"] | None = None  # None: app default
    export_trigger_folders: str = ""  # comma-separated trigger words; each gets a folder under export/


class AppSettings(BaseModel):
    banned_tags: list[str] = Field(default_factory=list)
    auto_filter_banned: bool = True
    default_target_mp: float | None = Field(1.0, gt=0.0, le=25.0)
    default_round_to: Literal[8, 16, 32, 64] = 64
    default_output_format: Literal["png", "jpg", "webp"] = "png"
    default_upscaler: Literal["lanczos", "spandrel"] = "lanczos"
    default_mask_suffix: str = "_mask"
    ui_font_scale: int = Field(100, ge=80, le=150)
    thumbnail_fit: Literal["cover", "contain"] = "cover"
    recent_projects: list[ProjectRecord] = Field(default_factory=list)
    # Generative backend. Global only: never read any of this from a project file.
    gen_backend: Literal["diffusers", "comfyui"] = "diffusers"
    comfyui_url: str = DEFAULT_COMFYUI_URL
    sdxl_model: str = DEFAULT_SDXL_INPAINT_ID  # HF id or local diffusers folder
    comfyui_sdxl_checkpoint: str = ""  # filename as ComfyUI lists it
    comfyui_inpaint_workflow: str = ""  # custom API-format JSON; empty: the bundled one
    # Qwen-Image-2.1 editing
    qwen_model: str = DEFAULT_QWEN_EDIT_ID  # HF id or local diffusers folder
    qwen_lora: str = ""  # LoRA file for diffusers
    comfyui_qwen_unet: str = ""  # empty: the file name in the workflow
    comfyui_qwen_clip: str = ""
    comfyui_qwen_vae: str = ""
    comfyui_qwen_lora: str = ""  # empty: no LoRA
    comfyui_edit_workflow: str = ""
    # Prompt enhancement for Qwen edits
    qwen_pe_model: str = DEFAULT_QWEN_PE_ID  # HF id or local folder; its system_prompt.txt is used by both backends
    comfyui_pe_clip: str = ""  # empty: the file name in the workflow
    comfyui_pe_workflow: str = ""

    @field_validator(*_MODEL_SETTINGS)
    @classmethod
    def _no_network_paths(cls, value: str) -> str:
        value = value.strip().strip('"').strip()  # Windows "Copy as path" adds quotes
        # Checked as text: merely touching \\host\share makes Windows contact that host
        if value.replace("/", "\\").startswith(("\\\\", "\\??")):
            raise ValueError("network (UNC) paths are not allowed")
        return value

    @field_validator("sdxl_model")
    @classmethod
    def _default_sdxl_model(cls, value: str) -> str:
        return value or DEFAULT_SDXL_INPAINT_ID

    @field_validator("qwen_model")
    @classmethod
    def _default_qwen_model(cls, value: str) -> str:
        return value or DEFAULT_QWEN_EDIT_ID

    @field_validator("qwen_pe_model")
    @classmethod
    def _default_qwen_pe_model(cls, value: str) -> str:
        return value or DEFAULT_QWEN_PE_ID

    @field_validator("comfyui_url")
    @classmethod
    def _local_comfyui_url(cls, value: str) -> str:
        """http(s) to this machine or a private address. Names other than localhost could resolve anywhere."""
        url = value.strip().rstrip("/") or DEFAULT_COMFYUI_URL
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError when out of range
        host = parts.hostname or ""
        if parts.scheme not in ("http", "https") or "@" in parts.netloc or parts.query or parts.fragment:
            raise ValueError("must be a plain http(s) URL")
        if host != "localhost":
            ip = ipaddress.ip_address(host)
            ip = getattr(ip, "ipv4_mapped", None) or ip
            # 6to4 and Teredo count as private but route to public IPv4 addresses
            tunnelled = getattr(ip, "sixtofour", None) or getattr(ip, "teredo", None)
            if tunnelled or not (ip.is_loopback or (ip.is_private and not ip.is_link_local and not ip.is_unspecified)):
                raise ValueError("must point to localhost or a private IP address")
        return url


def normalize_tag_key(tag: str) -> str:
    return " ".join(tag.lower().replace("_", " ").split())


def clean_tag_list(tags: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in tags:
        t = raw.strip()
        if not t:
            continue
        key = normalize_tag_key(t)
        if key not in seen:
            seen.add(key)
            cleaned.append(t)
    return cleaned


def _update_cache(target: Path, settings: AppSettings) -> None:
    global _CACHE_KEY, _CACHE_SETTINGS, _CACHE_BANNED_KEYS
    mtime = target.stat().st_mtime_ns if target.is_file() else -1
    _CACHE_KEY = (target, mtime)
    _CACHE_SETTINGS = settings
    _CACHE_BANNED_KEYS = frozenset(
        normalize_tag_key(t) for t in settings.banned_tags if t.strip()
    )


def load_settings(path: Path | None = None) -> AppSettings:
    target = (path or SETTINGS_PATH).resolve()
    mtime = target.stat().st_mtime_ns if target.is_file() else -1
    if _CACHE_KEY == (target, mtime) and _CACHE_SETTINGS is not None:
        return _CACHE_SETTINGS.model_copy(deep=True)

    if not target.is_file():
        settings = AppSettings()
    else:
        try:
            settings, damaged = validate_salvaging(AppSettings, json.loads(target.read_text(encoding="utf-8")))
        except ValueError:
            settings, damaged = AppSettings(), True
        if damaged:
            backup_damaged_file(target)

    _update_cache(target, settings)
    return settings.model_copy(deep=True)


def get_banned_tag_keys(path: Path | None = None) -> frozenset[str]:
    load_settings(path)
    return _CACHE_BANNED_KEYS


def save_settings(settings: AppSettings, path: Path | None = None) -> AppSettings:
    target = (path or SETTINGS_PATH).resolve()
    settings.banned_tags = clean_tag_list(settings.banned_tags)
    atomic_write_text(target, json.dumps(settings.model_dump(), indent=2))
    _update_cache(target, settings)
    return settings.model_copy(deep=True)


def filter_tags_from_caption(
    caption: str,
    tags_to_remove: Iterable[str],
    *,
    precomputed_keys: frozenset[str] | None = None,
) -> str:
    if not caption.strip():
        return caption
    remove_keys = (
        precomputed_keys
        if precomputed_keys is not None
        else frozenset(normalize_tag_key(t) for t in tags_to_remove if t.strip())
    )
    if not remove_keys:
        return caption

    out_lines: list[str] = []
    for line in caption.splitlines():
        kept = [
            p
            for raw in line.split(",")
            if (p := raw.strip()) and normalize_tag_key(p) not in remove_keys
        ]
        if kept:
            out_lines.append(", ".join(kept))
    return "\n".join(out_lines)


def add_tags_to_caption(caption: str, tags_to_add: list[str], position: Literal["prefix", "suffix"]) -> str:
    add_clean = clean_tag_list(tags_to_add)
    if not add_clean:
        return caption

    lines = caption.splitlines() if caption.strip() else [""]
    existing_keys = {
        normalize_tag_key(p)
        for line in lines
        for p in line.split(",")
        if p.strip()
    }
    new_tags = [t for t in add_clean if normalize_tag_key(t) not in existing_keys]
    if not new_tags:
        return caption

    if position == "prefix":
        first = lines[0].strip()
        lines[0] = ", ".join([*new_tags, first]) if first else ", ".join(new_tags)
    else:
        last = lines[-1].strip()
        lines[-1] = ", ".join([last, *new_tags]) if last else ", ".join(new_tags)
    return "\n".join(lines)


def replace_tags_in_caption(caption: str, mapping: dict[str, str]) -> str:
    """Tag-aware rename/merge/remove that preserves line breaks and prevents duplicates."""
    if not caption.strip() or not mapping:
        return caption
    norm_map: dict[str, str] = {}
    for old_tag, new_tag in mapping.items():
        key = normalize_tag_key(old_tag)
        if key:
            norm_map[key] = new_tag.strip()
    if not norm_map:
        return caption
    if not any(normalize_tag_key(p) in norm_map for line in caption.splitlines() for p in line.split(",")):
        return caption

    targets = {normalize_tag_key(new) for new in norm_map.values() if new}
    seen: set[str] = set()
    out_lines: list[str] = []
    for line in caption.splitlines():
        kept: list[str] = []
        for raw in line.split(","):
            part = raw.strip()
            if not part:
                continue
            key = normalize_tag_key(part)
            replacement = norm_map.get(key, part)
            if not replacement:
                continue
            rep_key = normalize_tag_key(replacement)
            if rep_key in targets:
                if rep_key in seen:
                    continue
                seen.add(rep_key)
            kept.append(replacement)
        if kept:
            out_lines.append(", ".join(kept))
    return "\n".join(out_lines)


def write_and_record_project(
    name: str,
    workspace_dir: Path,
    output_dir: Path,
    image_count: int,
    project_file: Path | None = None,
    caption_config: dict[str, object] | None = None,
    thumb_size: int | None = None,
    export_auto_rename: bool | None = None,
    export_prefix: str | None = None,
    export_mask_suffix: str | None = None,
    export_mask_folder: bool | None = None,
    export_format: Literal["png", "jpg", "webp"] | None = None,
    export_trigger_folders: str | None = None,
) -> ProjectRecord:
    output_dir.mkdir(parents=True, exist_ok=True)
    proj_path = (project_file or (output_dir / "project.loraproj.json")).resolve()

    settings = load_settings()

    # Preserve previously saved project preferences if caller didn't override them
    existing_cfg: dict[str, object] = {}
    existing_thumb = 190
    existing_auto_rename = False
    existing_prefix = ""
    existing_mask_suffix = settings.default_mask_suffix or "_mask"
    existing_format = settings.default_output_format
    existing_mask_folder = False
    existing_trigger_folders = ""
    if proj_path.is_file():
        try:
            prev = ProjectRecord.model_validate(json.loads(proj_path.read_text(encoding="utf-8")))
            existing_cfg = prev.caption_config
            existing_thumb = prev.thumb_size
            existing_auto_rename = prev.export_auto_rename
            existing_prefix = prev.export_prefix
            existing_mask_suffix = prev.export_mask_suffix
            existing_mask_folder = prev.export_mask_folder
            existing_trigger_folders = prev.export_trigger_folders
            existing_format = prev.export_format or existing_format
        except Exception:
            pass

    record = ProjectRecord(
        name=name.strip() or workspace_dir.name,
        workspace_dir=str(workspace_dir.resolve()),
        output_dir=str(output_dir.resolve()),
        project_file=str(proj_path),
        last_opened=datetime.now(UTC).isoformat(),
        image_count=image_count,
        caption_config=existing_cfg if caption_config is None else caption_config,
        thumb_size=existing_thumb if thumb_size is None else thumb_size,
        export_auto_rename=existing_auto_rename if export_auto_rename is None else export_auto_rename,
        export_prefix=existing_prefix if export_prefix is None else export_prefix,
        export_mask_suffix=existing_mask_suffix if export_mask_suffix is None else export_mask_suffix,
        export_format=export_format or existing_format,
        export_mask_folder=existing_mask_folder if export_mask_folder is None else export_mask_folder,
        export_trigger_folders=existing_trigger_folders if export_trigger_folders is None else export_trigger_folders,
    )
    atomic_write_text(proj_path, json.dumps(record.model_dump(), indent=2))

    ws_key = str(workspace_dir.resolve()).lower()
    out_key = str(output_dir.resolve()).lower()
    remaining = [
        p
        for p in settings.recent_projects
        if not (p.workspace_dir.lower() == ws_key and p.output_dir.lower() == out_key)
    ]
    settings.recent_projects = [record, *remaining][:20]
    save_settings(settings)
    return record


def remove_recent_project(
    project_file: str,
    *,
    delete_files: bool = False,
) -> tuple[list[ProjectRecord], list[str]]:
    settings = load_settings()
    key = project_file.lower()
    removed = [p for p in settings.recent_projects if p.project_file.lower() == key]
    settings.recent_projects = [
        p for p in settings.recent_projects if p.project_file.lower() != key
    ]
    save_settings(settings)

    deleted_files: list[str] = []
    if delete_files:
        # Determine output directory from the matching recent record or project_file path
        candidate_out_dirs: list[Path] = []
        proj_path = Path(project_file).expanduser()
        if removed:
            for rec in removed:
                candidate_out_dirs.append(Path(rec.output_dir).expanduser())
        elif proj_path.name.lower().endswith(".loraproj.json"):
            candidate_out_dirs.append(proj_path.parent)

        seen_dirs: set[Path] = set()
        for raw_dir in candidate_out_dirs:
            out_dir = raw_dir.resolve()
            if out_dir in seen_dirs or not out_dir.is_dir():
                continue
            seen_dirs.add(out_dir)

            # Remove only app-specific metadata & cache entries inside output_dir
            backups = [p.name for p in out_dir.glob(".studio_manifest.json.*.bak")]
            for fname in ("project.loraproj.json", ".studio_manifest.json", *backups):
                target = out_dir / fname
                if target.is_file():
                    target.unlink()
                    deleted_files.append(str(target))
            for dname in (".thumb_cache", ".inpaint_cache", ".bg_cache", ".mask_cache", ".matte_cache"):
                target = out_dir / dname
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                    deleted_files.append(str(target))

        # Also remove exact project_file if it lives outside the recorded output_dir
        if proj_path.is_file() and proj_path.name.lower().endswith(".loraproj.json"):
            proj_path.unlink()
            deleted_files.append(str(proj_path.resolve()))

    return settings.recent_projects, deleted_files

