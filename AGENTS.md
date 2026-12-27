# AGENTS.md — LoRA Dataset Studio

Local-first, **non-destructive** image prep, background removal/relighting, inpainting, upscaling, and captioning studio for LoRA datasets. Apache 2.0.

- **Backend:** `backend/` — FastAPI, PyTorch (CUDA), Pillow, NumPy, OpenCV/LaMa/SDXL, Spandrel, MCP (Python 3.13+, `uv`)
- **Frontend:** `frontend/` — React 19, TypeScript 5.7, Vite 6, Tailwind v4, Konva (`react-konva`), `lucide-react` (`pnpm`)

## Commands

```powershell
# Backend tests (use venv or uv)
backend\.venv\Scripts\pytest.exe backend -q

# Frontend type-check + build
pnpm --dir frontend run build

# Dev (FastAPI :8000 + Vite :5173) / Single-process (:8000)
python start.py
run.bat
```

## Core Rules

1. **Never modify source images.** All app state, caches, metadata, and exports live inside `output_dir` (default `<workspace>/output`). Only exception: Qwen generated new images save as *new* files in `<workspace>/generated/`.
2. **Keep state schema in sync:** `ImageEditState` in `backend/image_ops.py` ↔ `frontend/src/types.ts`.
3. **Image processing order:** oriented base (source or `output_dir/<inpainted_file>`) → `apply_visual_effects()` (bg removal; `color_adjust.apply_to == "foreground"` relights *before* composite, `"all"` *after*) → `apply_orientation()` (`rotate90` → flips → `straighten`) → normalized `crop` → `target_mp`/`round_to` resize (Spandrel only when upscaling, then Lanczos).
4. **Thumbnail & preview parity:** `_thumb_cache_key` and `/api/image/{name}?apply_effects=true` must reflect `chroma_key` and `color_adjust`. Use `apply_effects=false` for eyedropper sampling and Show Original.
5. **Path & host safety:** Verify `.is_relative_to(...)` before reading/serving/deleting. Reject `is_anchored` paths *before* any filesystem call (avoids UNC probes). Requests must use `127.0.0.1`/`localhost` (or private IPs/hostname with `--accept-lan` / `LORA_STUDIO_ACCEPT_LAN`); writes/WebSockets require same origin (keep Vite proxy `changeOrigin: false`). `LOCAL_ONLY_SETTINGS`, dialogs, `/mcp`, mask `file_path`, and `upscale_model_path` are loopback-only.
6. **Never lose user work:** Write via `atomic_path`; `PUT /api/state` and `/api/settings` are partial updates; UI sends `X-Project-Id` (409 after project switch; omitting it bumps `revision` so the UI reloads); recycle masks/inpaints instead of unlinking.
7. **Concurrency & bulk ops:** Slow work takes `ws = session.current()`, reads `ws.snapshot(name)`, and commits only its own fields inside `with ws.edit(name) as live:`. Quick read-modify-write handlers use `@_locked`. Wrap new bulk writes in `_undoable`; resolve names with `_targets` (unknown → 404).
8. **GPU & AI models:** Run model work under `gpu.model_lock`. Lazy-load on first use; unload via `POST /api/models/unload`. For `rembg`, always pass an explicit session (its default is non-commercial `bria-rmbg`). Long GPU work runs as a background job via `job_manager` (`backend/jobs.py`), holding `gpu.model_lock` for its whole run; other model work gets `GpuBusyError` (409) instead of waiting.
9. **Never touch the real user profile:** Tests/scripts must not read or write `~/.lora-dataset-studio-settings.json` or real datasets. Redirect `settings_store.SETTINGS_PATH` (or `HOME`/`USERPROFILE`) and use a temp workspace.
10. **Verification:** Run `pytest` and `pnpm --dir frontend run build` after changes. Keep verification cheap (diff review + tests + build); skip headless browsers/screenshots unless asked.

## Key Files

**Backend (`backend/`):**
- `main.py` — FastAPI app, `WorkspaceSession`, REST/WS routes, `/mcp` mount, `tkinter` dialogs, caches.
- `jobs.py` — `JobManager`: one queued/cancellable GPU job at a time (kills process tree, bounded log); `JobContext.run_process` streams output without a shell (`\r` replaces progress lines).
- `jobs_api.py` — Jobs router: `GET /api/jobs`, `GET/DELETE /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `WS /api/ws/jobs/{id}?since=<seq>`.
- `training.py` — Fizgig runner & `/api/training/*` router: presets, checks, dataset snapshot in `output/training/<run>/`, cache/train jobs, pause/resume. Paths live in a local-only settings file; never execute anything from a project folder.
- `curation.py` — Review scan & `GET /api/curation/scan?distance=`: duplicate groups, tiled Laplacian sharpness, size after crop. Read-only, CPU only.
- `consistency.py` — DINOv2 similarity (`/api/curation/consistency`): background job fills an in-memory embedding cache; scores are computed on request.
- `image_ops.py` — `ImageEditState` models, effects/chroma-key/orientation/edit/export pipeline, manifest I/O.
- `settings_store.py` — Global `AppSettings`, recent projects, banned tag filtering, project cleanup.
- `inpaint.py` — Mask decoding, OpenCV/LaMa inpainting (SDXL delegates to `genedit.py`).
- `genedit.py` — SDXL inpainting & Qwen-Image-2.1 editing/prompt enhance (diffusers or ComfyUI).
- `matting.py` — rembg sessions (BiRefNet/ISNet/U2Net) and matte cache naming.
- `captioner.py` — Booru taggers (PixAI, WD14 v3, JoyTag) & VLMs (Florence-2, JoyCaption, BLIP-2).
- `upscaler.py` — Spandrel tiled GPU upscaler.
- `mcp_server.py` — MCP tools (`/mcp` and stdio). Register via `tool(...)` so errors surface and unknown args fail.
- `test_backend.py` — Pytest suite (has autouse fixture redirecting `SETTINGS_PATH`).

**Frontend (`frontend/src/`):**
- `types.ts` — TS types & defaults mirroring backend state.
- `api.ts` — Fetch wrapper for backend REST endpoints.
- `App.tsx` — Workspace state, persistence, WS progress, view routing.
- `components/` — `EditorCanvas.tsx` (Konva crop/pan/eyedropper/mask brush), `ColorPanel.tsx`, `TransformPanel.tsx`, `InpaintPanel.tsx`, `CaptionPanel.tsx`, `GalleryLanding.tsx`, `BulkTransformView.tsx`, `BulkTagsView.tsx`, `SettingsView.tsx`, `Jobs.tsx` (header button & live log/cancel dialog), `TrainingView.tsx` (preset form, Fizgig paths, runs & previews), `CurationView.tsx` (Review tab), `ConsistencySection.tsx` (similarity ranking), `ShotSection.tsx` (shot type/angle counts from booru tags).

## Output Layout (`output_dir/`)

- `project.loraproj.json`, `.studio_manifest.json`
- `.thumb_cache/`, `.inpaint_cache/` (`.pending/` = unapplied preview), `.bg_cache/`, `.matte_cache/`, `.mask_cache/`
- `export/` (images + `.txt` captions mirroring subfolders), `export_masks/` (when `export_mask_folder` is on; cleanup accepts both via `is_export_file`)
- `training/<run>/` — Dataset copy, caches, `run.json`, and `output/` (LoRAs & previews); never deleted by project cleanup.
- Removing a project with `delete_files=True` deletes only the app files/caches above and `.studio_manifest.json.*.bak` — never sources, exports, or training runs.

## Gotchas

- **Export:** Format comes from project pref `export_format` (stamped at export; `ImageEditState.output_format` is not user-set). `export_trigger_folders` routes matching captions to `export/<word>/`. Stem collisions append source extension (`a.png` → `a_png.png`); re-export removes prior outputs. Full Export All (`names=None`, mode `all`/`images`) deletes excluded images' prior exports; partial/tags-only/masks-only keep them.
- **Path picking:** Browser pickers hide absolute paths; keep using `/api/dialog/pick-folder` and `/api/dialog/pick-file`.
- **EditorCanvas:** Reset zoom/pan only on `imageName` change, never on state edits.
- **ComfyUI workflows:** API-format JSON in `backend/workflows/`, nodes matched by `_meta.title` (`LDS_*`); inputs go to `temp`, outputs from `PreviewImage`/`PreviewAny`.
- **Tests:** Use `TestClient(app, base_url="http://127.0.0.1:8000")`.
