# LoRA Foundry

A local-first, **non-destructive** image pre-processing, inpainting, upscaling, and auto-captioning studio for LoRA training datasets — built with **FastAPI + PyTorch (CUDA)** on the backend and **React + TypeScript + Vite + Konva** on the frontend.

> **Your source images are never modified.** All edits, captions, inpaint results, thumbnail caches, project metadata, and exported files are stored in a separate `output/` folder (or a custom output directory you choose).

---

## Key Features

### Non-Destructive Projects & Workspace Management
- **Projects Home & `.loraproj.json`:** Re-open recent datasets in one click or load any saved `project.loraproj.json`. Per-project UI preferences (captioner settings, thumbnail size, batch auto-rename options) persist automatically.
- **Nested Subdirectory Support:** Organize concepts, outfits, or multi-character datasets in nested folders; directory structure is mirrored on export.
- **Rescan & Exclude:** Pick up newly added source images anytime with **Rescan**, and exclude unwanted images (one, or many from Bulk Transforms) from exports and bulk operations without deleting them.
- **Keyboard Review:** In the editor, `←`/`→` move, `X` excludes, `Del` moves to the Recycle Bin, `Ctrl+Z`/`Ctrl+Y` undo and redo, and `1`–`5` switch tabs.
- **Bulk Undo:** The last bulk edit (tags, captions, transforms, effects, exclusion), from the UI or an agent, can be reverted from the status bar.
- **Masked-Training Export:** Masks go beside each image with a suffix (set it to `-masklabel` for Fizgig or OneTrainer), or into `output/export_masks/` under the image's own name (kohya `conditioning_data_dir`).
- **Trigger-Word Folders:** Enter comma-separated trigger words in **Trigger folders** and each exported image (with its caption and mask) goes to `output/export/<word>/`, using the first word in your list found in its caption. Images matching none stay where they would otherwise go.
- **JSON-Level Renaming & Auto-Numbering:** Set a custom `Export Name` per image (click-to-rename inline in the Gallery, Editor header, or Inspector) or enable **Auto-number** on batch export for zero-padded sequential filenames with an optional prefix (e.g. `test_001.png` + `test_001.txt`).

### Single-Image & Bulk Transforms
- **Single-Image Editor:** Rotate (`±90°`), flip H/V, fine straighten (`-45°` to `+45°`), and interactive Konva crop box with aspect-locked handles (`Free`, `1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `3:5`, `5:3`, `9:16`, `16:9`, plus custom `W:H`) and live cropped resolution readout.
- **Megapixel Normalization & Snapping:** Resize to a target megapixel budget (`Orig`, `0.25`, `0.5`, `1.0`, `1.5`, `2.0` MP, or custom) rounded to multiples of `8`, `16`, `32`, or `64` pixels.
- **AI Upscaling (Spandrel):** Automatic warning when target dimensions exceed the cropped source size, with tiled GPU upscaling via `spandrel` (`4x-UltraSharp`, `4x_NMKD-Siax_200k`, `RealESRGAN_x4plus`, or any local `.pth`/`.safetensors` model).
- **Bulk Transform Tab:** Select multiple images (or all active) to batch-rotate, flip, straighten, inset-crop borders (`px` or `%`), auto-detect & trim solid borders, apply megapixel/upscaler settings, or copy one image's color and chroma-key settings.

### Background Removal
- **Chroma key** for solid backdrops, or a **model** (BiRefNet by default; ISNet and U2Net via [rembg](https://github.com/danielgatis/rembg)) for any background. Model weights download to `~/.u2net` on first use.
- Either one works with background replacement and can generate training masks.

### Tiered Inpainting
Paint masks directly on the canvas (brush, eraser, adjustable size) to remove watermarks, UI overlays, or unwanted objects:
- **OpenCV Telea / Navier-Stokes:** Instant CPU content-aware fill.
- **LaMa ONNX (`Carve/LaMa-ONNX`):** Fast GPU structural inpainting via `onnxruntime-gpu` with mask-bounding-box context cropping.
- **SDXL Inpainting:** Prompt-guided generative inpainting, with built-in `diffusers` (default model `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`) or through your own [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (Settings, Generative Backend). ComfyUI needs an SDXL checkpoint; a custom API-format workflow can replace the bundled one if it titles its nodes `LDS_IMAGE_1`, `LDS_MASK`, `LDS_PROMPT` and `LDS_OUTPUT` (a `PreviewImage`).
- **Image Edit (Qwen-Image-2.1):** Instruction edits of the current image with up to 9 reference images (never saved), an optional mask and an optional LoRA. Preview the result, then discard it, replace the base image (revertible) or save it as a new image in `<dataset>/generated/`. Runs through ComfyUI with your own model files (needs a ComfyUI with `TextEncodeQwenImage21`), or through `diffusers` from a Hugging Face id or diffusers folder (not loose ComfyUI weights). **Enhance** rewrites your instruction with Qwen's prompt enhancer (`Qwen-Image-2.1-PE-I2I`, 9B), looking at the image and references; it only fills the prompt box, with undo. With ComfyUI, put `qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors` ([Comfy-Org](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/main/text_encoders)) in `models/text_encoders`, or name your own file in Settings; the enhancer's small `system_prompt.txt` is fetched from Hugging Face once. The models are under the [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/LICENSE): research or evaluation use only.

### Auto-Captioning & Bulk Tag Management
- **Uses Edited Images:** Captions are generated from the inpainted, rotated, and cropped image (toggleable).
- **Mask-Aware:** Areas the training mask excludes are hidden from the captioner (gray by default; black, white, heavy blur or off), so it does not tag what you will not train on. Weights of 25% and up stay visible.
- **Booru Tagging Models:**
  - **PixAI Tagger v1.0** (`pixai-labs/pixai-tagger-v1.0`, default) & **PixAI v0.9** (`pixai-labs/pixai-tagger-v0.9`)
  - **WD14 v3 ONNX family:** `wd-eva02-large-tagger-v3`, `wd-vit-large-tagger-v3`, `wd-swinv2-tagger-v3`, `wd-convnext-tagger-v3`
  - **JoyTag** (`fancyfeast/joytag`)
- **Natural-Language VLMs:**
  - **Florence-2 Large & Base** (`florence-community/Florence-2-large` / `base`, with `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`)
  - **JoyCaption Alpha 2** (`fancyfeast/llama-joycaption-alpha-two-hf-llava`)
  - **BLIP-2** (`Salesforce/blip2-opt-2.7b`)
- **Flexible Combine & Write Modes:** Run Booru only, Natural only, or **Combined** (each on its own line); choose `Replace`, `Append (new line)`, or `Append (comma)` so you can layer multiple taggers.
- **Live WebSocket Progress + Cancel:** Batch captioning and batch exporting stream progress to a bottom status bar with a **Cancel** button.
- **Bulk Tags Tab:** Tag frequency table with click-to-filter and whole-tag rename/remove, add prefix/suffix tags, remove tags, find & replace, and strip banned tags.
- **Global Settings:** Import/export `.txt` banned/deprecated tag lists (automatically filtered during captioning), set new-image defaults, switch thumbnail fit (`cover` / `contain`), purge thumbnail cache, and scale UI font size (`80%–150%`).
- **VRAM Control:** Live GPU memory indicator and one-click **Unload VRAM** button.

### Dataset Review
The **Review** tab flags near-duplicate, blurry and small images, measured on the cropped region. It only suggests: you exclude one image, a whole list, or everything but the best of a duplicate group, and can undo it. These checks run on the CPU. **Compare images** also ranks them by how unlike the rest of the set (or your chosen reference images) they look, using DINOv2 as a background job. A breakdown of shot types and angles is counted from the booru tags in your captions.

### LoRA Training (Fizgig)
Train from the **Training** tab with your own [Fizgig](https://github.com/shootthesound/Fizgig) install, for SDXL, Anima, Z-Image (Turbo and Base), Qwen-Image 2.1 and FLUX.2 Klein 9B.
- Install Fizgig with its own installer and download the model files it needs. Set its folder and the file paths on the Training tab (only from the computer running the app).
- Each run trains on a copy of the edited images, captions and masks in `output/training/<run>/`, leaving your exports alone. LoRAs and previews are written to that run's `output/` folder.
- Built-in presets per model family, plus your own. **Check** reports missing files and incompatible settings before anything starts.
- Live log, loss and previews, with cancel, pause at the end of an epoch, and resume. Other GPU features wait until the run ends.

### AI-Addressable REST API & MCP Server
Connect an AI assistant (Antigravity, Claude Code, Claude Desktop, Cursor, VS Code) to visually inspect edited images alongside their tags, audit tag consistency, and clean up or merge tags safely.

---

## Requirements

- **OS:** Windows (tested) or Linux/macOS
- **Python:** `3.13+`
- **uv:** [Astral `uv`](https://docs.astral.sh/uv/) for fast Python environment & dependency management
- **Node.js & pnpm:** Node.js `18+` and `pnpm` (`11+` recommended)
- **GPU (recommended):** NVIDIA GPU with CUDA support for PyTorch (`cu132` index configured in `backend/pyproject.toml`) and `onnxruntime-gpu`. Models download lazily from Hugging Face on first use.

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd dataset-processor
   ```

2. **Install backend dependencies:**
   ```bash
   uv sync --project backend
   ```

3. **Install frontend dependencies and build the UI:**
   ```bash
   pnpm --dir frontend install
   pnpm --dir frontend build
   ```
   *(On Windows/macOS/Linux, `run.bat` / `./run.sh` automatically builds or rebuilds the UI when `frontend/dist` is missing, the git commit changes, or `frontend/` has uncommitted edits. Pass `--build-only` to only build.)*

---

## Running the App

### Production / Everyday Local Use (Single Process)
Serves the built frontend and API together on **`http://127.0.0.1:8000`**:

- **Windows:** Double-click or run:
  ```bat
  run.bat
  ```
  *(Automatically builds `frontend/dist` if missing, opens your browser, and starts Uvicorn.)*

- **Manual / Cross-platform:**
  ```bash
  uv run --project backend uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
  ```

### Development Mode (Hot Reload)
Runs FastAPI (`:8000`) and Vite (`:5173`) concurrently with `/api` and WebSocket proxying:
- **Windows:** `start.bat`
- **Linux/macOS:** `./start.sh`
- **Or directly:** `python start.py`

### Using the App from Another Device (LAN)
By default only this computer can reach the app. To use it from a laptop or phone on the same network, add `--accept-lan` to any launcher:

```bash
run.bat --accept-lan          # or ./run.sh --accept-lan, then open http://<PC's IP address>:8000
python start.py --accept-lan  # or start.bat / ./start.sh, then open http://<PC's IP address>:5173
```

- **There is no password.** Anyone on the network can open **any** folder on this PC, view its images, and edit or delete them. Use it only on networks you trust, and never forward the port to the internet.
- The native folder/file dialogs, loading a mask from a file path, choosing a custom upscaler model and the MCP server work only on this PC.
- Your firewall may ask to allow the connection the first time. On Windows, allow private networks only.
- **Browse...** buttons open the dialog on the PC, not on your device. From another device, choose a recent project or type the folder path.
- The `/mcp` endpoint still accepts connections from this computer only.

---

## Typical Workflow

1. **Open a Dataset:** On the **Projects Home** screen, paste or pick a source image folder (and optionally a custom output directory), or click a recent project.
2. **Cull & Organize (Gallery):** Toggle **Exclude** on unusable images, adjust thumbnail size with the slider, and optionally click any image's filename to set a custom non-destructive export name.
3. **Bulk Cleanup (Bulk Transform):** Fix shared rotation/flip issues, trim uniform borders (or use **Auto-Trim Solid Borders**), and set target MP across selected images.
4. **Fine-Tune Individual Images (Editor):** Click any thumbnail to crop with locked aspect ratios, straighten, or paint a mask and run **LaMa** / **OpenCV** / **SDXL** inpainting.
5. **Caption & Audit Tags (Editor / Bulk Tags):** Run **PixAI v1.0** or **WD14 v3** for booru tags, optionally append **Florence-2** / **JoyCaption** on a new line, and use **Bulk Tags** to add trigger words (`prefix`), normalize tags, and strip banned tags.
6. **Export:** Pick the project's **Format** (PNG by default), then click **Export All** in the Gallery (enable **Auto-number** + optional prefix if you want `prefix_001.png` / `prefix_001.txt`), or export individual images from the Editor.

---

## Connecting an AI Assistant (MCP & REST)

While the app is running on `http://127.0.0.1:8000`, it exposes an **MCP Streamable HTTP** endpoint at `/mcp` that shares the live workspace session with the UI.

### Streamable HTTP (Antigravity, Claude Code, Cursor, VS Code)
```json
{
  "mcpServers": {
    "lora-dataset-studio": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

### Stdio Bridge (Claude Desktop)
Keep `run.bat` (or `start.bat`) running, then configure:
```json
{
  "mcpServers": {
    "lora-dataset-studio": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "G:/AI/dataset-processor/backend",
        "python",
        "G:/AI/dataset-processor/backend/mcp_server.py"
      ]
    }
  }
}
```
*(Set `LORA_STUDIO_URL` if running on a custom host/port.)*

### Available MCP Tools
| Tool | Purpose |
| :--- | :--- |
| `list_projects` / `open_workspace` | List recent projects; open a dataset folder in the live session |
| `get_dataset_overview` | What is open: paths, export preferences, counts, output resolutions and aspects |
| `rescan_workspace` | Pick up images added to or removed from the source folder |
| `list_images` | Filter by subfolder, tag, caption text, names, missing caption or mask; compact mode |
| `get_tag_summary` | Tag frequency table; image lists for the tags you ask about |
| `inspect_image` / `inspect_images` | Edited JPEG previews with metadata, caption and mask status |
| `update_image_caption` / `set_captions` | Edit one image's tags, or write many captions at once |
| `auto_caption` | Caption up to 16 images with the local models and the project's settings |
| `merge_tags` / `bulk_edit_tags` | Tag-aware rename/merge/remove, prefix, suffix, strip banned (with `dry_run`) |
| `set_excluded` | Exclude images from the dataset, or restore them |
| `update_image_transform` / `bulk_update_transform` | Crop, rotate, flip, straighten, trim borders, set export megapixels |
| `update_visual_effects` / `bulk_update_visual_effects` | Color grading, background removal (chroma key or model), background replacement |
| `list_backgrounds` / `add_background_from_file` | Reusable replacement backgrounds |
| `update_training_mask` | Masked-training loss masks from shapes, files or background removal |
| `export_images` | Export images, captions and masks |
| `undo_last_bulk_edit` | Revert the last bulk edit |

Unknown arguments and unknown image names are errors, so a typo cannot widen an edit to the whole dataset.

### AI-Addressable REST Endpoints
In addition to the UI endpoints (documented interactively at `http://127.0.0.1:8000/docs`):
- `GET /api/workspace` — Filtered, paginated image & caption listing
- `GET /api/image-info/{name}` — Metadata, edit flags, and parsed tags for one image
- `GET /api/preview/{name}?max_size=1024` — Edited JPEG preview (cropped/rotated/inpainted)
- `GET /api/tags/summary` — Tag counts and image mappings
- `PATCH /api/caption/{name}` — Safe single-image tag/caption/exclude update
- `POST /api/captions/merge-tags` — Duplicate-safe tag merge/rename across active or selected images
- `POST /api/captions/set` — Write many captions at once
- `POST /api/images/exclude` — Exclude or restore several images
- `GET /api/dataset/overview` — Counts, output resolutions and aspect ratios
- `POST /api/bulk/undo` — Revert the last bulk edit

*(Changes made through MCP or REST show up in an open browser tab within a few seconds.)*

---

## Running Tests

```bash
uv run --project backend pytest backend -v
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
