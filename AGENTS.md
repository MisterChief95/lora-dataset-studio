# AGENTS.md — LoRA Dataset Studio

Local-first, **non-destructive** image pre-processing, relighting/chroma-keying, inpainting, upscaling, and auto-captioning studio for LoRA training datasets.

- **Repo root:** `G:\AI\dataset-processor`
- **Backend:** FastAPI + PyTorch (CUDA) + Pillow + NumPy + OpenCV/LaMa/SDXL + Spandrel + MCP (`backend/`, Python 3.13+, managed with `uv`)
- **Frontend:** React 19 + TypeScript 5.7 + Vite 6 + Tailwind CSS v4 + Konva (`react-konva`) + `lucide-react` (`frontend/`, managed with `pnpm`)
- **License:** Apache 2.0

---

## Core Design Principles

1. **Source images are never modified.** Every edit, caption, inpaint result, background upload, thumbnail cache, project metadata, and export lives inside `output_dir` (default: `<workspace_dir>/output`). One owner-approved exception: **generated new images** (Qwen edit, "Save as new image") are written to `<workspace_dir>/generated/` so they join the dataset, only as new files, never over an existing one.
2. **Edit state lives in JSON (`output_dir/.studio_manifest.json`).** Pydantic model `ImageEditState` in `backend/image_ops.py` is the single source of truth; TypeScript mirror is `ImageEditState` in `frontend/src/types.ts`. Keep both in sync whenever adding/changing fields.
3. **Deterministic image processing order:**
   1. Load oriented base image (source or `output_dir/<inpainted_file>`).
   2. `apply_visual_effects()` — background removal (chroma-key & despill, or the cached model matte; `chroma_key.source`); if `color_adjust.apply_to == "foreground"`, relight the keyed subject *before* compositing onto the replacement background; if `"all"`, apply color adjustments *after* compositing.
   3. `apply_orientation()` — `rotate90` (0/90/180/270) → `flip_h` / `flip_v` → `straighten` (`-45°` to `+45°`).
   4. `crop` — normalized `[0..1]` `CropBox` in post-orientation space.
   5. `target_mp` + `round_to` resize (optional Spandrel AI upscale *only* when target dimensions exceed cropped dimensions, then Lanczos).
4. **Thumbnail & preview parity:** Thumbnails (`_thumb_cache_key` in `main.py`) and previews (`/api/image/{name}?apply_effects=true`) must include `chroma_key` and `color_adjust` state so the UI reflects edits immediately. Use `apply_effects=false` when sampling raw source pixels with the eyedropper or toggling **Show Original**.
5. **Safe path handling:** Always resolve candidate paths and verify `.is_relative_to(...)` before reading, serving, or deleting files (for workspace images, `.bg_cache/`, and project cleanup).
6. **Paths from requests or manifests:** reject anchored values (`is_anchored`) *before* any filesystem call; resolving a UNC path already contacts that host.
7. **Never lose the user's work.** Write through `atomic_path`; updates are partial (`PUT /api/state` and `/api/settings` change only the fields sent); the UI sends `X-Project-Id` and gets 409 after a project switch; recycle masks and inpaints instead of unlinking.
8. **Never hold or write back stale state.** Slow work (captioning, inpainting, export) takes `ws = session.current()`, reads from `ws.snapshot(name)`, and commits only its own fields inside `with ws.edit(name) as live:`. Quick read-modify-write handlers use `@_locked`. This keeps concurrent edits and project switches from losing data.
9. **Lazy model loading + explicit VRAM unload:** all model work runs under `gpu.model_lock`; AI models (captioners, LaMa, SDXL, Spandrel) load lazily on first use and unload via `POST /api/models/unload`.
10. **Long GPU work is a background job:** submit it to `job_manager` (`backend/jobs.py`) instead of running it in a request. A job holds `gpu.model_lock` for its whole run, and other model work gets `GpuBusyError` (409) instead of waiting.

---

## Repository Map

### Backend (`backend/`)
| File | Responsibility |
| :--- | :--- |
| `main.py` | FastAPI app, `WorkspaceSession`, REST & WebSocket endpoints, MCP Streamable HTTP mount (`/mcp`), native `tkinter` folder/file dialogs, thumbnail caching (`.thumb_cache/`), background upload/serve/delete (`.bg_cache/`). |
| `jobs.py` | `JobManager`: one GPU job at a time, queued, cancellable (kills the process tree), with a bounded log in memory. `JobContext.run_process` runs a program without a shell and streams its output; a line ended by `\r` (progress bar) is replaced by the next one. |
| `jobs_api.py` | Jobs router: `GET /api/jobs`, `GET/DELETE /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `WS /api/ws/jobs/{id}?since=<seq>`. |
| `training.py` | Fizgig runner and its router (`/api/training/*`): presets, checks, dataset snapshot in `output/training/<run>/`, cache and train commands run as a job, pause and resume. Fizgig and model paths live in their own local-only settings file; never take anything to execute from a project folder. |
| `curation.py` | Read-only quality scan and its route (`GET /api/curation/scan?distance=`): perceptual-hash duplicate groups, tiled Laplacian sharpness and size after crop. CPU only; results are cached until the file or its crop changes. |
| `image_ops.py` | `CropBox`, `ChromaKeySettings`, `ColorAdjustments`, `ImageEditState`, `apply_visual_effects`, `apply_chroma_key`, `apply_color_adjustments`, `apply_orientation`, `apply_edits`, `render_thumbnail_bytes`, `export_image`, manifest load/save, solid-border detection. |
| `settings_store.py` | Global `~/.lora-dataset-studio-settings.json` (`AppSettings`), `ProjectRecord`, `recent_projects`, banned tag filtering/normalization, `write_and_record_project`, `remove_recent_project(..., delete_files=False)`. |
| `inpaint.py` | Mask decoding (post-orientation natural resolution), OpenCV Telea/NS, LaMa ONNX; SDXL requests go to `genedit.py`. |
| `genedit.py` | Generative models (SDXL inpainting, Qwen-Image-2.1 editing and prompt enhancement) through diffusers or ComfyUI (`gen_backend`). ComfyUI workflows are API-format JSON in `backend/workflows/` whose nodes are found by `_meta.title` (`LDS_*`); inputs go to ComfyUI's `temp` folder and results come from `PreviewImage` (text from `PreviewAny`). The enhancer's system prompt is read from its Hugging Face repo, not vendored. |
| `matting.py` | rembg sessions for model background removal (BiRefNet, ISNet, U2Net; never `bria-rmbg`, non-commercial) and matte cache naming. Always pass an explicit session to rembg: its default model is `bria-rmbg`. Mattes are computed on the base image, outside `session.lock`, by `_ensure_matte` in `main.py`; export and `use_edited` captioning compute a missing one or fail. |
| `captioner.py` | Booru taggers (PixAI v1.0/v0.9, WD14 v3 ONNX, JoyTag) and VLMs (Florence-2, JoyCaption Alpha 2, BLIP-2), caption merging. |
| `upscaler.py` | Spandrel tiled GPU upscaler (`4x-UltraSharp`, `4x-NMKD-Siax`, `RealESRGAN x4plus`, custom `.pth`/`.safetensors`). |
| `mcp_server.py` | MCP server for dataset inspection, captioning, transforms, masks, export and undo (in-process at `/mcp` and as a stdio bridge). Register tools with `tool(...)` so errors reach the client and unknown arguments are rejected. |
| `test_backend.py` | Pytest suite covering megapixel math, edit/inpaint/export, Spandrel gating, captioning, bulk transforms, auto-rename/export WS, chroma-key/relighting/backgrounds, optional project file cleanup, and native dialog picker endpoints. |

### Frontend (`frontend/src/`)
| File | Responsibility |
| :--- | :--- |
| `types.ts` | TS interfaces & defaults (`DEFAULT_EDIT_STATE`, `DEFAULT_CHROMA_KEY`, `DEFAULT_COLOR_ADJUST`, `EditorTool`, `RightTab`, etc.). |
| `api.ts` | Fetch wrapper for all REST endpoints (`imageUrl`, `thumbnailUrl`, `listBackgrounds`, `uploadBackground`, `pickFolder`, `pickProjectFile`, `removeRecentProject`, etc.). |
| `App.tsx` | Top-level workspace state, debounced state/preferences persistence, WebSocket batch progress + cancel, view routing (`gallery`, `editor`, `bulk-transform`, `bulk-tags`, `settings`), editor toolbar (`Crop`, `Pan`, `Mask Brush`) and right inspector tabs (`Transform`, `Color`, `Inpaint`, `Caption`). |
| `components/Jobs.tsx` | Header button and dialog for background jobs: status, progress, live log, cancel. Hidden until there is a job. |
| `components/CurationView.tsx` | Review tab: duplicate groups, blurry and small images, with exclude buttons. |
| `components/TrainingView.tsx` | Training tab: preset form, Fizgig paths, start, and the project's runs with progress and previews. |
| `components/EditorCanvas.tsx` | Konva canvas with zoom-to-cursor (scroll wheel), pan (`Pan` tool, `Space+Drag`, middle-click drag), bottom HUD (`-`/`%`/`+`, `Fit`, `50%`, `100%`, `200%`), rule-of-thirds crop transformer, eyedropper color sampling against raw image, mask brush with `Ctrl+Scroll` resize and live zoom-scaled radius circle cursor. |
| `components/ColorPanel.tsx` | Relighting & color sliders (`Exposure`, `Contrast`, `Gamma`, `Highlights`, `Shadows`, `Saturation`, `Temperature`, `Tint`), `Foreground Only` vs `Whole Image` scope, **Show Original** toggle, and chroma-key controls (`key_color`, presets, eyedropper, `similarity`, `smoothness`, `despill`, `bg_mode` = `color` \| `image` \| `transparent`, BG upload gallery, `bg_fit`, `bg_blur`). |
| `components/TransformPanel.tsx` | Rotate/flip/straighten, aspect-locked crop presets + custom `W:H`, megapixel target + snap multiple, upscaler options, export stem, undo/reset/exclude/export actions. |
| `components/InpaintPanel.tsx` | Mask brush/eraser controls, removal pipeline selector (OpenCV Telea/NS, LaMa, SDXL), apply/revert. |
| `components/CaptionPanel.tsx` | Single/batch captioning config & editor. |
| `components/GalleryLanding.tsx` | Projects Home (recent projects, remove-project confirmation modal with optional app-file cleanup, native `Browse...` folder/file pickers, `.loraproj.json` loader) and active workspace Gallery grid. |
| `components/BulkTransformView.tsx` | Multi-select batch rotate/flip/straighten/border-trim/auto-trim/MP/upscaler. |
| `components/BulkTagsView.tsx` | Tag frequency table, filtering, add prefix/suffix, remove, find/replace, strip banned. |
| `components/SettingsView.tsx` | Banned tags, default transform/export settings, thumbnail fit, UI font scale, cache purge. |

---

## Project Output Directory Layout

Created inside `output_dir` (never in the source directory root):
- `project.loraproj.json` — Project metadata & persisted UI preferences
- `.studio_manifest.json` — Map of `<rel_path> -> ImageEditState`
- `.thumb_cache/` — Content-hashed JPEG thumbnails
- `.inpaint_cache/` — Non-destructive inpainted PNGs; `.pending/` holds the one unapplied edit preview
- `.bg_cache/` — Uploaded reusable replacement backgrounds
- `.matte_cache/` — Model background-removal mattes, per image, model and base image (`matte_file` in the manifest is server-managed)
- Exported images (`.png` / `.jpg` / `.webp`) + sidecar `.txt` captions mirroring source subfolders, under `export/`
- `training/<run>/` — Training runs: dataset copy, caches, `run.json`, and `output/` with the LoRAs and previews. Never deleted by project cleanup
- `export_masks/` — Masks under the image's name, when the project's `export_mask_folder` is on. Clean-up code must accept both folders (`is_export_file`)

When removing a project with `delete_files=True`, only the app-specific entries above plus `.mask_cache/`, `.matte_cache/` and damaged-manifest backups (`.studio_manifest.json.*.bak`) are deleted. Source images and exported images/captions are never deleted.

---

## Key Endpoints (Non-Exhaustive)

- **Workspace & Projects:** `POST /api/workspace/open`, `POST /api/workspace/rescan`, `PUT /api/project/preferences`, `GET /api/projects`, `POST /api/projects/open-file`, `POST /api/projects/remove` (`{ project_file, delete_files }`), `DELETE /api/project/thumb-cache`
- **Native Dialogs:** `POST /api/dialog/pick-folder`, `POST /api/dialog/pick-file` (`tkinter.filedialog` via worker thread; required because browser pickers cannot expose absolute OS paths)
- **Images & Backgrounds:** `GET /api/image/{name}?use_inpaint=true&apply_effects=true`, `GET /api/thumbnail/{name}`, `GET /api/backgrounds`, `POST /api/backgrounds/upload`, `GET /api/backgrounds/file/{rel}`, `DELETE /api/backgrounds/file/{rel}`
- **Bulk & dataset:** `POST /api/captions/set`, `POST /api/images/exclude`, `GET /api/dataset/overview`, `POST /api/bulk/undo` (one level, `session.undo`; wrap new bulk writes in `_undoable`). Bulk endpoints resolve names with `_targets` (unknown names 404) and forbid unknown fields.
- **State, Export & Inpaint:** `PUT /api/state/{name}`, `POST /api/export/{name}`, `POST /api/export-all`, `WS /api/ws/export-all`, `POST /api/matte/{name}`, `POST /api/inpaint/{name}`, `DELETE /api/inpaint/{name}`, `POST /api/edit/{name}` (multipart), `POST /api/enhance/{name}` (multipart), `GET/DELETE /api/edit-candidate/{id}`, `POST /api/edit-candidate/{id}/apply`, `POST /api/transforms/bulk`
- **Captioning & Tags:** `POST /api/caption/{name}`, `POST /api/caption-batch`, `WS /api/ws/caption-batch`, `PATCH /api/caption/{name}`, `POST /api/captions/find-replace`, `POST /api/captions/bulk-edit`, `POST /api/captions/merge-tags`, `GET /api/tags/summary`
- **System / AI:** `GET /api/health`, `GET /api/settings`, `PUT /api/settings`, `POST /api/models/unload`, `/mcp` (Streamable HTTP MCP server)

---

## Build, Run & Test Commands

```powershell
# Backend tests (use venv directly or uv)
backend\.venv\Scripts\pytest.exe backend -q
# or: uv run --project backend pytest backend/test_backend.py -v

# Frontend type-check + production build
pnpm --dir frontend run build

# Dev mode (FastAPI :8000 + Vite :5173)
python start.py   # or start.bat / ./start.sh

# Single-process local server (:8000)
run.bat
# or: uv run --project backend uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### Gotchas for Future Agents
- **Generative settings are global and local-only:** `LOCAL_ONLY_SETTINGS` (ComfyUI URL, model names, workflow path) can only be changed by a client on this computer and are never read from a project file. ComfyUI URLs must be loopback or private addresses; UNC paths are refused.
- **Local access only:** Requests must use a `127.0.0.1`/`localhost` Host, and WebSockets and writes must come from the app's own origin (same as the Host header, or `_ALLOWED_ORIGINS`), so the Vite proxy keeps `changeOrigin: false`. Non-loopback clients cannot use dialogs, `/mcp`, mask `file_path` or set `upscale_model_path`. The launchers' `--accept-lan` flag (env `LORA_STUDIO_ACCEPT_LAN`) also admits private IPs and this machine's name (`_is_trusted_host` in `main.py`), never other domains. Tests need `TestClient(app, base_url="http://127.0.0.1:8000")`.
- **Export format & cleanup:** The format is a project preference (`export_format`), stamped onto state copies at export; `ImageEditState.output_format` is not user-set. A full Export All (`names=None`, mode `all` or `images`) deletes the app's earlier exports of excluded images.
- **Trigger folders:** The project's `export_trigger_folders` (comma-separated) puts a picture with a matching caption in `export/<word>/`, replacing its source subfolder; this applies to every export. Tags-only and masks-only exports stay beside an already exported picture.
- **Export names:** An image, its `.txt` and its mask share a stem, so each stem per folder has one owner. An image that already exported under the name it wants keeps it; otherwise the first in path order gets it and later ones get their source extension appended (`a.jpg` → `a.png`, `a.png` → `a_png.png`). Re-exporting removes what an image exported previously. A full Export All (`all` or `images`) removes excluded images' exports; partial, tags-only and masks-only exports keep and report them, except that auto-numbers are positional and may replace them.
- **No browser-only path picking:** `<input webkitdirectory>` and `showDirectoryPicker()` hide absolute paths; keep using `/api/dialog/pick-folder` and `/api/dialog/pick-file` for filesystem paths.
- **Chroma-key on hair / translucent clothing:** `apply_chroma_key` uses YCbCr chroma distance + despill for saturated keys and RGB distance for neutral keys. Always apply `color_adjust` on the foreground *before* compositing when `apply_to == "foreground"`.
- **Keep `EditorCanvas` zoom/pan independent of `state` edits:** Only reset zoom/pan on `imageName` change, never when tweaking sliders or drawing masks.
- **Edits made outside the UI:** requests without `X-Project-Id` bump `revision` (see `/api/health`); the open page polls it and reloads.
- **Never touch the real user profile:** tests, scripts and manual checks must not read or write `~/.lora-dataset-studio-settings.json` or leave projects in the recent list. `test_backend.py` redirects `settings_store.SETTINGS_PATH` with an autouse fixture (keep it; new test files need the same). For ad-hoc scripts or a live server, redirect `SETTINGS_PATH` or set `HOME`/`USERPROFILE` to a temp folder first, and use a temp workspace, not the owner's datasets.
- **Verify changes:** Run both `pytest` and `pnpm --dir frontend run build` after any backend/frontend change.
- **Keep verification cheap:** Checker/reviewer agents verify by reading the diff and running `pytest` and the frontend build. No headless-browser harnesses, mock APIs or screenshots unless the user asks. Report what stayed untested instead.
