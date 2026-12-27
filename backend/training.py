"""LoRA training with Fizgig (https://github.com/shootthesound/Fizgig), run as a background job.

Fizgig is installed by the user with its own Python environment; this only starts its command-line scripts.
Where it and the model files are is kept in a settings file of its own and is never read from a project.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

import settings_store
from image_ops import ImageEditState, export_image, sanitize_export_stem
from jobs import FINISHED, JobContext, JobManager

Family = Literal["sdxl", "anima", "zimage", "zimage_base", "qwen_image21", "klein"]
Optimizer = Literal["adamw8bit", "adamw", "automagic3", "automagic4", "prodigy", "prodigyplus", "muon"]

MASK_SUFFIX = "-masklabel"  # the name Fizgig looks for beside a picture
PAUSE_FLAG = ".pause_requested"
MODEL_FIELDS = ("dit", "vae", "text_encoder", "training_adapter", "speed_lora", "preview_checkpoint")
_STEP_LINE = re.compile(r"^steps:.*?(\d+)/(\d+) \[")
_LOSS = re.compile(r"avr_loss=([0-9.eE+-]+)")
_EPOCH_LINE = re.compile(r"\bepoch (\d+)/(\d+)\s+avr_loss=([0-9.eE+-]+)")


@dataclass(frozen=True)
class FamilyInfo:
    label: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()


FAMILIES: dict[str, FamilyInfo] = {
    "sdxl": FamilyInfo("SDXL", ("dit",), ("vae",)),
    "anima": FamilyInfo("Anima", ("dit", "vae", "text_encoder"), ("speed_lora",)),
    "zimage": FamilyInfo("Z-Image Turbo", ("dit", "vae", "text_encoder", "training_adapter")),
    "zimage_base": FamilyInfo("Z-Image Base", ("dit", "vae", "text_encoder"), ("preview_checkpoint",)),
    "qwen_image21": FamilyInfo("Qwen-Image 2.1", ("dit", "vae", "text_encoder"), ("training_adapter", "speed_lora")),
    "klein": FamilyInfo("FLUX.2 Klein 9B", ("dit", "vae", "text_encoder"), ("preview_checkpoint",)),
}


class Preset(BaseModel):
    """Training settings for one model family. Model files and the dataset are chosen elsewhere."""

    model_config = ConfigDict(extra="forbid")

    family: Family
    rank: int = Field(16, ge=1, le=512)
    alpha: float = Field(16, gt=0, le=512)
    learning_rate: float = Field(1e-4, gt=0, le=10)  # Prodigy takes about 1
    optimizer: Optimizer = "adamw"
    adaptive_lr_min: float | None = Field(None, gt=0, le=1)
    adaptive_lr_max: float | None = Field(None, gt=0, le=1)
    epochs: int = Field(30, ge=1, le=10_000)
    save_every: int = Field(1, ge=1, le=10_000)
    resolution: int = Field(1024, ge=256, le=2048, multiple_of=16)  # training area is resolution x resolution
    batch_size: int = Field(1, ge=1, le=8)
    num_repeats: int = Field(1, ge=1, le=1000)
    enable_bucket: bool = True
    bucket_no_upscale: bool = True
    ema_decay: float = Field(0.0, ge=0, lt=1)
    masked_training: bool = True  # used when the dataset has training masks
    mask_floor: float = Field(0.1, ge=0, le=1)
    seed: int = Field(42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _adaptive_range(self) -> Preset:
        low, high = self.adaptive_lr_min, self.adaptive_lr_max
        if (low is None) != (high is None):
            raise ValueError("Set both adaptive learning rate bounds, or neither.")
        if low is not None and high is not None:
            if low > high:
                raise ValueError("The adaptive learning rate minimum is above the maximum.")
            if self.optimizer.startswith(("automagic", "prodigy")):
                raise ValueError(f"{self.optimizer} sets its own learning rate, so adaptive bounds do not apply.")
        return self


# Starting points taken from the examples in Fizgig's docs/CLI.md
BUILTIN_PRESETS: dict[str, Preset] = {
    "SDXL Standard": Preset(family="sdxl", learning_rate=5e-5, alpha=8, epochs=50),
    "SDXL Strong": Preset(family="sdxl", rank=32, learning_rate=5e-5, epochs=50),
    "Anima Character": Preset(family="anima", epochs=50, ema_decay=0.98),
    "Z-Image Turbo": Preset(
        family="zimage", rank=8, alpha=8, adaptive_lr_min=2e-4, adaptive_lr_max=4e-4, ema_decay=0.98
    ),
    "Z-Image Base": Preset(
        family="zimage_base", rank=8, alpha=8, adaptive_lr_min=2e-4, adaptive_lr_max=4e-4, ema_decay=0.98
    ),
    "Qwen-Image 2.1": Preset(
        family="qwen_image21",
        rank=8,
        alpha=8,
        optimizer="adamw8bit",
        adaptive_lr_min=2e-4,
        adaptive_lr_max=4e-4,
        ema_decay=0.98,
    ),
    "Klein 9B Identity": Preset(
        family="klein", optimizer="adamw8bit", adaptive_lr_min=5e-5, adaptive_lr_max=4e-4, epochs=55
    ),
}


def _no_network_path(value: str) -> str:
    value = value.strip().strip('"').strip()  # Windows "Copy as path" adds quotes
    # Checked as text: merely touching \\host\share makes Windows contact that host
    if value.replace("/", "\\").startswith(("\\\\", "\\??")):
        raise ValueError("network (UNC) paths are not allowed")
    return value


class ModelFiles(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dit: str = ""  # for SDXL, the checkpoint
    vae: str = ""
    text_encoder: str = ""
    training_adapter: str = ""
    speed_lora: str = ""
    preview_checkpoint: str = ""

    _paths = field_validator(*MODEL_FIELDS)(_no_network_path)


class TrainingConfig(BaseModel):
    """Where Fizgig and the model files are on this computer."""

    fizgig_dir: str = ""
    fizgig_python: str = ""  # empty: the venv inside the Fizgig folder
    models: dict[Family, ModelFiles] = Field(default_factory=dict)

    _paths = field_validator("fizgig_dir", "fizgig_python")(_no_network_path)


class UserPreset(BaseModel):
    name: str
    preset: Preset


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    preset: Preset
    sample_prompts: list[str] = Field(default_factory=list, max_length=20)
    sample_every: int = Field(1, ge=1, le=10_000)


@dataclass(frozen=True)
class TrainingSource:
    """The open project's images, as they were when training was asked for."""

    out_dir: Path
    images: list[tuple[str, Path, ImageEditState]]  # (name, file, edit state); excluded images left out
    prepare: Callable[[str, Path, ImageEditState], ImageEditState]  # fills in what rendering needs (mattes)
    release_models: Callable[[], None]  # frees what rendering loaded


# --- Stored settings ---


def _store(name: str) -> Path:
    # Beside the main settings file, wherever that is
    return settings_store.SETTINGS_PATH.with_name(f"{settings_store.SETTINGS_PATH.stem}-{name}.json")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        settings_store.backup_damaged_file(path)  # before it gets overwritten
        return None


def load_config() -> TrainingConfig:
    data = _read_json(_store("training"))
    if not isinstance(data, dict):
        return TrainingConfig()
    return settings_store.validate_salvaging(TrainingConfig, data)[0]


def save_config(config: TrainingConfig) -> None:
    settings_store.atomic_write_text(_store("training"), config.model_dump_json(indent=2))


def load_user_presets() -> dict[str, Preset]:
    data = _read_json(_store("presets"))
    presets: dict[str, Preset] = {}
    for item in data if isinstance(data, list) else []:
        try:
            entry = UserPreset.model_validate(item)
        except ValidationError:
            continue
        presets[entry.name] = entry.preset
    return presets


def save_user_presets(presets: dict[str, Preset]) -> None:
    data = [{"name": name, "preset": preset.model_dump()} for name, preset in presets.items()]
    settings_store.atomic_write_text(_store("presets"), json.dumps(data, indent=2))


# --- Checks and commands ---


def fizgig_python(config: TrainingConfig) -> Path | None:
    if config.fizgig_python:
        path = Path(config.fizgig_python)
        return path if path.is_file() else None
    if not config.fizgig_dir:
        return None
    root = Path(config.fizgig_dir)
    candidates = (root / venv / sub for venv in ("venv", ".venv") for sub in ("Scripts/python.exe", "bin/python"))
    return next((path for path in candidates if path.is_file()), None)


def _script(config: TrainingConfig, name: str) -> Path:
    return Path(config.fizgig_dir) / "src" / "fizgig" / "families" / name


def check_setup(config: TrainingConfig, preset: Preset) -> tuple[list[str], list[str]]:
    """(errors, warnings) about Fizgig and the model files."""
    errors: list[str] = []
    warnings: list[str] = []
    if not config.fizgig_dir:
        errors.append("Set the Fizgig folder.")
    elif not _script(config, "train.py").is_file() or not _script(config, "cache.py").is_file():
        errors.append("The Fizgig folder has no src/fizgig/families/train.py. Point it at a current Fizgig install.")
    if config.fizgig_dir and fizgig_python(config) is None:
        errors.append("No Python found for Fizgig. Run its installer, or set the Python path.")

    info = FAMILIES[preset.family]
    files = config.models.get(preset.family, ModelFiles())
    for name in (*info.required, *info.optional):
        value = getattr(files, name)
        if not value:
            if name in info.required:
                errors.append(f"{info.label} needs a file for {name}.")
        elif not Path(value).is_file():
            errors.append(f"File not found for {name}: {value}")
    if preset.family == "qwen_image21" and not files.training_adapter:
        warnings.append("Without its training adapter, Qwen-Image 2.1 LoRAs tend to collapse part-way through.")
    return errors, warnings


def check_dataset(images: list[tuple[str, Path, ImageEditState]]) -> tuple[list[str], list[str]]:
    if not images:
        return ["No images to train on: every image is excluded, or the folder is empty."], []
    uncaptioned = sum(1 for _, _, state in images if not state.caption.strip())
    if uncaptioned == len(images):
        return ["None of the images has a caption."], []
    if uncaptioned:
        return [], [f"{uncaptioned} of {len(images)} images have no caption."]
    return [], []


def dataset_toml(preset: Preset, images: Path, cache: Path) -> str:
    def text(value: Path) -> str:
        return json.dumps(str(value), ensure_ascii=False)  # a JSON string is a valid TOML string

    def flag(value: bool) -> str:
        return "true" if value else "false"

    return (
        "[general]\n"
        f"resolution = [{preset.resolution}, {preset.resolution}]\n"
        'caption_extension = ".txt"\n'
        f"batch_size = {preset.batch_size}\n"
        f"num_repeats = {preset.num_repeats}\n"
        f"enable_bucket = {flag(preset.enable_bucket)}\n"
        f"bucket_no_upscale = {flag(preset.bucket_no_upscale)}\n\n"
        "[[datasets]]\n"
        f"image_directory = {text(images)}\n"
        f"cache_directory = {text(cache)}\n"
    )


def cache_commands(config: TrainingConfig, preset: Preset, run_dir: Path) -> list[tuple[str, list[str]]]:
    files = config.models[preset.family]
    sdxl = preset.family == "sdxl"  # its checkpoint holds the text encoders, and a VAE
    stages = (
        ("Caching images", "latents", files.vae or (files.dit if sdxl else "")),
        ("Caching captions", "text", files.dit if sdxl else files.text_encoder),
    )
    base = [str(fizgig_python(config)), str(_script(config, "cache.py")), "--family", preset.family]
    toml = str(run_dir / "dataset.toml")
    return [
        (label, [*base, "--stage", stage, "--dataset_config", toml, "--model", model]) for label, stage, model in stages
    ]


def train_command(
    config: TrainingConfig, request: TrainRequest, run_dir: Path, masked: bool, resume: Path | None = None
) -> list[str]:
    preset = request.preset
    files = config.models[preset.family]
    info = FAMILIES[preset.family]
    args: list[Any] = [
        fizgig_python(config),
        _script(config, "train.py"),
        "--family", preset.family,
        "--dataset_config", run_dir / "dataset.toml",
        "--dit", files.dit,
        "--output_dir", run_dir / "output",
        "--output_name", request.name,
        "--network_dim", preset.rank,
        "--network_alpha", preset.alpha,
        "--learning_rate", preset.learning_rate,
        "--optimizer_type", preset.optimizer,
        "--max_train_epochs", preset.epochs,
        "--save_every_n_epochs", preset.save_every,
        "--seed", preset.seed,
        "--precision", "auto",
        "--blocks_to_swap", -1,
        "--ema_decay", preset.ema_decay,
        "--save_state", "--save_state_on_train_end", "--keep_last_n_states", 2,
    ]  # fmt: skip
    for name in ("vae", "text_encoder", "training_adapter", "speed_lora", "preview_checkpoint"):
        if (value := getattr(files, name)) and name in (*info.required, *info.optional):
            args += [f"--{name}", value]
    if preset.adaptive_lr_min is not None:
        args += ["--adaptive_lr", "--adaptive_lr_min", preset.adaptive_lr_min]
        args += ["--adaptive_lr_max", preset.adaptive_lr_max]
    if masked:
        args += ["--masked_training", "--mask_floor", preset.mask_floor]
    if (run_dir / "sample_prompts.txt").is_file():
        args += ["--sample_prompts", run_dir / "sample_prompts.txt"]
        args += ["--sample_every_n_epochs", request.sample_every, "--sample_at_first"]
        args += ["--sample_width", preset.resolution, "--sample_height", preset.resolution]
        args += ["--sample_seed", preset.seed]
    if resume is not None:
        args += ["--resume", resume]
    return [str(a) for a in args]


# --- The job ---


def _write_dataset(ctx: JobContext, source: TrainingSource, folder: Path) -> bool:
    """Render the edited images, captions and masks into one flat folder. Returns whether any has a mask."""
    folder.mkdir(parents=True)
    used: set[str] = set()
    masked = False
    for done, (name, path, state) in enumerate(source.images, start=1):
        ctx.check_cancelled()
        base = sanitize_export_stem(state.export_stem) or Path(name).with_suffix("").as_posix()
        base = (sanitize_export_stem(base) or "image").removesuffix(MASK_SUFFIX)
        stem, n = base, 1
        while stem.casefold() in used:
            n += 1
            stem = f"{base}_{n}"
        used.add(stem.casefold())
        state = source.prepare(name, path, state)
        state.output_format = "png"
        mask = export_image(
            path, source.out_dir, state, override_stem=stem, mask_suffix=MASK_SUFFIX, destination=folder
        )[2]
        masked = masked or mask is not None
        ctx.set_progress(step=done, total=len(source.images))
    return masked


def _follow(ctx: JobContext) -> Callable[[str], None]:
    """Turn the trainer's output into progress."""

    def on_line(line: str) -> None:
        if match := _STEP_LINE.match(line):
            loss = _LOSS.search(line)
            ctx.set_progress(step=int(match[1]), total=int(match[2]), **({"loss": float(loss[1])} if loss else {}))
        # Not exclusive: Fizgig logs these on the end of the progress bar's line
        if match := _EPOCH_LINE.search(line):
            ctx.set_progress(epoch=int(match[1]), epochs=int(match[2]), loss=float(match[3]))
        if "[pause] requested" in line:
            ctx.set_progress(paused=True)

    return on_line


def _train(ctx: JobContext, config: TrainingConfig, argv: list[str]) -> None:
    ctx.set_progress(stage="Training", step=0, total=0)
    ctx.run_process(argv, cwd=Path(config.fizgig_dir), on_line=_follow(ctx))


def _latest_state(run_dir: Path, name: str) -> Path | None:
    pattern = re.compile(re.escape(name) + r"-(\d{6})-state")
    output = run_dir / "output"
    states = [p for p in output.iterdir() if p.is_dir() and pattern.fullmatch(p.name)] if output.is_dir() else []
    return max(states, key=lambda p: p.name, default=None)


def _new_run_dir(out_dir: Path, name: str) -> Path:
    root = out_dir / "training"
    root.mkdir(parents=True, exist_ok=True)
    base = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir, n = root / base, 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            n += 1
            run_dir = root / f"{base}-{n}"


def build_training_router(
    manager: JobManager,
    open_source: Callable[[], TrainingSource],
    current_out_dir: Callable[[], Path],
    require_local: Callable[[str], None],
) -> APIRouter:
    router = APIRouter(prefix="/api/training")

    def jobs_by_run(out_dir: Path) -> dict[str, dict[str, Any]]:
        """The newest job of each of this project's runs."""
        return {job["progress"]["run"]: job for job in manager.list() if job["progress"].get("project") == str(out_dir)}

    def run_dir_of(run: str) -> tuple[Path, Path]:
        out_dir = current_out_dir()
        root = (out_dir / "training").resolve()
        # Refused as text first: see _no_network_path
        if Path(run).name != run or run in ("", ".", "..") or ":" in run:
            raise HTTPException(status_code=404, detail="Training run not found.")
        run_dir = (root / run).resolve()
        if run_dir.parent != root or not (run_dir / "run.json").is_file():
            raise HTTPException(status_code=404, detail="Training run not found.")
        return out_dir, run_dir

    def read_request(run_dir: Path) -> tuple[TrainRequest, bool]:
        data = _read_json(run_dir / "run.json")
        try:
            return TrainRequest.model_validate(data["request"]), bool(data.get("masked"))
        except (ValidationError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail="This run's run.json is damaged.") from exc

    def checked_name(name: str) -> str:
        cleaned = sanitize_export_stem(name)
        # Spaces and other characters would end up in file names the trainer builds
        if not cleaned or not re.fullmatch(r"[\w][\w .-]*", cleaned):
            raise HTTPException(status_code=422, detail="Use letters, numbers, spaces, dots and dashes in the name.")
        return cleaned

    @router.get("/config")
    def get_config() -> dict[str, Any]:
        config = load_config()
        return {
            "config": config.model_dump(),
            "python": str(fizgig_python(config) or ""),
            "families": {
                k: {"label": f.label, "required": f.required, "optional": f.optional} for k, f in FAMILIES.items()
            },
        }

    @router.put("/config")
    def put_config(config: TrainingConfig) -> dict[str, Any]:
        require_local("Changing the Fizgig or model paths")
        save_config(config)
        return get_config()

    @router.get("/presets")
    def get_presets() -> dict[str, Any]:
        builtin = [{"name": n, "preset": p.model_dump(), "builtin": True} for n, p in BUILTIN_PRESETS.items()]
        user = [{"name": n, "preset": p.model_dump(), "builtin": False} for n, p in load_user_presets().items()]
        return {"presets": builtin + user}

    @router.put("/presets")
    def put_preset(entry: UserPreset) -> dict[str, Any]:
        name = entry.name.strip()
        if not name or len(name) > 80 or "/" in name:
            raise HTTPException(
                status_code=422, detail="Give the preset a name of up to 80 characters, without slashes."
            )
        if name in BUILTIN_PRESETS:
            raise HTTPException(status_code=409, detail="That is a built-in preset. Save under another name.")
        save_user_presets({**load_user_presets(), name: entry.preset})
        return get_presets()

    @router.delete("/presets/{name}")
    def delete_preset(name: str) -> dict[str, Any]:
        presets = load_user_presets()
        if presets.pop(name, None) is None:
            raise HTTPException(status_code=404, detail="Preset not found.")
        save_user_presets(presets)
        return get_presets()

    def check(request: TrainRequest) -> tuple[list[str], list[str], TrainingSource]:
        source = open_source()
        errors, warnings = check_setup(load_config(), request.preset)
        data_errors, data_warnings = check_dataset(source.images)
        return errors + data_errors, warnings + data_warnings, source

    @router.post("/check")
    def check_request(request: TrainRequest) -> dict[str, Any]:
        checked_name(request.name)
        errors, warnings, source = check(request)
        return {"errors": errors, "warnings": warnings, "images": len(source.images)}

    @router.post("/start")
    def start(request: TrainRequest) -> dict[str, Any]:
        request = request.model_copy(update={"name": checked_name(request.name)})
        errors, _, source = check(request)
        if errors:
            raise HTTPException(status_code=422, detail=" ".join(errors))
        config = load_config()
        run_dir = _new_run_dir(source.out_dir, request.name)

        def save_run(masked: bool) -> None:
            data = {"request": request.model_dump(), "masked": masked, "images": len(source.images)}
            settings_store.atomic_write_text(run_dir / "run.json", json.dumps(data, indent=2))

        save_run(False)

        def run(ctx: JobContext) -> None:
            images = run_dir / "dataset"
            ctx.set_progress(stage="Preparing the dataset")
            ctx.log(f"Rendering {len(source.images)} images into {images}")
            masked = _write_dataset(ctx, source, images) and request.preset.masked_training
            save_run(masked)
            source.release_models()
            toml = dataset_toml(request.preset, images, run_dir / "cache")
            settings_store.atomic_write_text(run_dir / "dataset.toml", toml)
            prompts = [" ".join(p.split()) for p in request.sample_prompts if p.strip()]
            if prompts:
                settings_store.atomic_write_text(run_dir / "sample_prompts.txt", "\n".join(prompts) + "\n")
            for label, argv in cache_commands(config, request.preset, run_dir):
                ctx.set_progress(stage=label, step=0, total=0)
                ctx.run_process(argv, cwd=Path(config.fizgig_dir))
            _train(ctx, config, train_command(config, request, run_dir, masked))

        progress = {"run": run_dir.name, "project": str(source.out_dir)}
        job = manager.submit("fizgig", f"Train {request.name}", run, progress=progress)
        return {"run": run_dir.name, "job": manager.summary(job)}

    @router.get("/runs")
    def list_runs() -> dict[str, Any]:
        out_dir = current_out_dir()
        root = out_dir / "training"
        jobs = jobs_by_run(out_dir)
        runs = []
        for run_dir in root.iterdir() if root.is_dir() else []:
            try:
                request, _ = read_request(run_dir)
            except HTTPException:
                continue
            output = run_dir / "output"
            job = jobs.get(run_dir.name)
            runs.append(
                {
                    "run": run_dir.name,
                    "name": request.name,
                    "family": request.preset.family,
                    "created": (run_dir / "dataset.toml" if (run_dir / "dataset.toml").is_file() else run_dir)
                    .stat()
                    .st_mtime,
                    "folder": str(output),
                    "loras": sorted(p.name for p in output.glob("*.safetensors")),
                    "samples": sorted(p.name for p in (output / "sample").glob("*.png")),
                    "resumable": _latest_state(run_dir, request.name) is not None,
                    "job": job,
                }
            )
        return {"runs": sorted(runs, key=lambda r: r["created"], reverse=True)}

    @router.get("/runs/{run}/samples/{file}")
    def get_sample(run: str, file: str) -> FileResponse:
        _, run_dir = run_dir_of(run)
        folder = (run_dir / "output" / "sample").resolve()
        if Path(file).name != file or ":" in file or not file.endswith(".png"):
            raise HTTPException(status_code=404, detail="Preview not found.")
        path = (folder / file).resolve()
        if path.parent != folder or not path.is_file():
            raise HTTPException(status_code=404, detail="Preview not found.")
        return FileResponse(path, media_type="image/png")

    @router.post("/runs/{run}/pause")
    def pause(run: str) -> dict[str, Any]:
        out_dir, run_dir = run_dir_of(run)
        job = jobs_by_run(out_dir).get(run_dir.name)
        if not job or job["status"] != "running":
            raise HTTPException(status_code=409, detail="This run is not training.")
        (run_dir / "output").mkdir(exist_ok=True)
        (run_dir / "output" / PAUSE_FLAG).touch()
        return {"pausing": True}

    @router.post("/runs/{run}/resume")
    def resume(run: str) -> dict[str, Any]:
        out_dir, run_dir = run_dir_of(run)
        job = jobs_by_run(out_dir).get(run_dir.name)
        if job and job["status"] not in FINISHED:
            raise HTTPException(status_code=409, detail="This run is already queued or training.")
        request, masked = read_request(run_dir)
        request = request.model_copy(update={"name": checked_name(request.name)})
        state = _latest_state(run_dir, request.name)
        if state is None or not (run_dir / "dataset.toml").is_file():
            raise HTTPException(status_code=409, detail="This run has no saved state to resume from.")
        config = load_config()
        errors, _ = check_setup(config, request.preset)
        if errors:
            raise HTTPException(status_code=422, detail=" ".join(errors))
        # Rebuilt from the preset and this computer's settings: a project file never says what to execute
        argv = train_command(config, request, run_dir, masked, resume=state)

        def run_job(ctx: JobContext) -> None:
            (run_dir / "output" / PAUSE_FLAG).unlink(missing_ok=True)
            _train(ctx, config, argv)

        progress = {"run": run_dir.name, "project": str(out_dir)}
        job_ = manager.submit("fizgig", f"Resume {request.name}", run_job, progress=progress)
        return {"run": run_dir.name, "job": manager.summary(job_)}

    return router
