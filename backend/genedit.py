"""Generative models, run either locally with diffusers or through a ComfyUI server (`gen_backend` setting).

ComfyUI workflows are API-format JSON; nodes to fill in or read back are found by their `_meta.title` (LDS_*).
To add a task: put a workflow in workflows/, call `load_workflow` + `run_comfy`; for diffusers use `_load`.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from PIL import Image

from gpu import free_vram, model_lock
from settings_store import AppSettings, load_settings

WORKFLOW_DIR = Path(__file__).parent / "workflows"
COMFY_JOB_TIMEOUT = 600.0
_MAX_RESPONSE_BYTES = 100 * 1024 * 1024
_MAX_WORKFLOW_BYTES = 2 * 1024 * 1024
_PE_MAX_NEW_TOKENS = 16384  # reasoning plus answer
DEFAULT_INPAINT_PROMPT = "seamless natural background, high quality, detailed"
MAX_REFERENCES = 9  # plus the image being edited: the 10 the Qwen encoder is used with


class GenEditError(RuntimeError):
    """A generative backend failure whose message is meant for the user."""


# --- ComfyUI client ---


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # a redirect could point anywhere; surfaces as an HTTPError


# Empty ProxyHandler: images must not leave through an environment proxy
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _http(url: str, data: bytes | None = None, content_type: str = "application/json", timeout: float = 30) -> bytes:
    headers = {"Content-Type": content_type} if data is not None else {}
    with _opener.open(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as res:
        body = res.read(_MAX_RESPONSE_BYTES + 1)
    if len(body) > _MAX_RESPONSE_BYTES:
        raise GenEditError("ComfyUI sent an oversized response.")
    return body


def _post_json(url: str, payload: dict[str, Any], timeout: float = 30) -> bytes:
    return _http(url, json.dumps(payload).encode(), timeout=timeout)


def _upload_temp(url: str, image: Image.Image, filename: str) -> str:
    """Upload to ComfyUI/temp under a fixed, overwritten name; returns the value a LoadImage node takes."""
    png = io.BytesIO()
    image.save(png, format="PNG")
    boundary = uuid.uuid4().hex
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in (("type", "temp"), ("overwrite", "true"))
    )
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode()
    body += png.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    info = json.loads(_http(f"{url}/upload/image", body, f"multipart/form-data; boundary={boundary}"))
    name = f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]
    return f"{name} [temp]"


def load_workflow(path: Path, required: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    """Read an API-format workflow and check it has each LDS_* title once, with one of the listed inputs.

    An empty tuple marks an output node, which must be a PreviewImage so nothing piles up in ComfyUI/output,
    or for LDS_TEXT a PreviewAny ("Preview as Text").
    """
    try:
        if path.stat().st_size > _MAX_WORKFLOW_BYTES:
            raise GenEditError(f"Workflow file is too large: {path.name}")
        workflow = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise GenEditError(f"Cannot read workflow {path}: {exc}") from exc
    if not isinstance(workflow, dict) or not all(
        isinstance(n, dict) and isinstance(n.get("class_type"), str) and isinstance(n.get("inputs"), dict)
        for n in workflow.values()
    ):
        raise GenEditError(f"{path.name} is not an API-format workflow (in ComfyUI use 'Export (API)').")
    for title, inputs in required.items():
        nodes = _titled(workflow, title)
        if len(nodes) != 1:
            raise GenEditError(f"{path.name} needs exactly one node titled {title}, found {len(nodes)}.")
        if inputs and not any(i in nodes[0]["inputs"] for i in inputs):
            raise GenEditError(f"{path.name}: node {title} has no '{inputs[0]}' input.")
        output_class = "PreviewAny" if title == "LDS_TEXT" else "PreviewImage"
        if not inputs and nodes[0]["class_type"] != output_class:
            raise GenEditError(f"{path.name}: node {title} must be a {output_class} node.")
    return workflow


def _title(node: dict[str, Any]) -> str | None:
    meta = node.get("_meta")
    return meta.get("title") if isinstance(meta, dict) else None


def _titled(workflow: dict[str, Any], title: str) -> list[dict[str, Any]]:
    return [n for n in workflow.values() if _title(n) == title]


def _drop_nodes(workflow: dict[str, Any], dropped: set[str], bypass: dict[str, Any] | None = None) -> dict[str, Any]:
    """Remove nodes; links to them are rewired through `bypass`, or else removed."""
    bypass = bypass or {}
    workflow = {k: n for k, n in workflow.items() if k not in dropped}
    for node in workflow.values():
        for key, value in list(node["inputs"].items()):
            if isinstance(value, list) and value and value[0] in dropped:
                if value[0] in bypass:
                    node["inputs"][key] = bypass[value[0]]
                else:
                    del node["inputs"][key]
    return workflow


def _rewritten_prompt(answer: str) -> str:
    """The prompt enhancer's answer: any reasoning removed, then the last JSON object's `rewritten_prompt`."""
    answer = answer.rpartition("</think>")[2].strip()
    if answer.startswith("<think>"):
        answer = ""  # cut off while still reasoning
    decoder = json.JSONDecoder()
    for start in reversed([i for i, ch in enumerate(answer) if ch == "{"]):
        try:
            obj = decoder.raw_decode(answer, start)[0]
        except ValueError:
            continue
        # `rewrited_prompt`: a typo the official parser also accepts
        text = obj.get("rewritten_prompt") or obj.get("rewrited_prompt")
        if isinstance(text, str) and text.strip():
            return text.strip()
    if not answer:
        raise GenEditError("The prompt enhancer gave no answer. Try again.")
    return answer  # not the expected JSON: show it, the user reviews the text anyway


def _pe_system_prompt(model_id: str) -> str:
    """The system prompt the enhancer was trained with, which ships beside its weights (only this file is fetched)."""
    try:
        folder = Path(model_id).expanduser()
        if folder.is_dir():
            path = folder / "system_prompt.txt"
        else:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(model_id, "system_prompt.txt"))
        return path.read_text(encoding="utf-8").strip()
    except Exception as exc:  # hub errors have many types
        raise GenEditError(f"Cannot get system_prompt.txt for {model_id}: {exc}") from exc


def _comfy_error(raw: bytes) -> str:
    """Readable text from a rejected POST /prompt."""
    try:
        body = json.loads(raw)
        parts = [body["error"]["message"]] if isinstance(body.get("error"), dict) else []
        for node in (body.get("node_errors") or {}).values():
            for err in node.get("errors", []):
                parts.append(f"{node.get('class_type')}: {err.get('message')} ({err.get('details')})")
        return "; ".join(parts) or raw.decode(errors="replace")[:500]
    except (ValueError, KeyError, AttributeError):
        return raw.decode(errors="replace")[:500]


def _wait_for(url: str, prompt_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + COMFY_JOB_TIMEOUT
    while time.monotonic() < deadline:
        entry = json.loads(_http(f"{url}/history/{prompt_id}")).get(prompt_id)
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                for kind, info in status.get("messages", []):
                    if kind == "execution_error":
                        raise GenEditError(
                            f"ComfyUI {info.get('node_type')} failed: {str(info.get('exception_message')).strip()}"
                        )
                raise GenEditError("ComfyUI job failed or was interrupted.")
            return entry.get("outputs") or {}
        time.sleep(0.5)
    for endpoint, payload in (("queue", {"delete": [prompt_id]}), ("interrupt", {"prompt_id": prompt_id})):
        try:
            _post_json(f"{url}/{endpoint}", payload, timeout=5)
        except (OSError, GenEditError):
            pass
    raise GenEditError(f"ComfyUI job did not finish within {COMFY_JOB_TIMEOUT:.0f} seconds.")


_comfy_used = False


def run_comfy(url: str, workflow: dict[str, Any], values: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Fill titled nodes, run the workflow and return the outputs of titled nodes, keyed by title.

    `values` is {title: {input: value}}. Only inputs a node already has are set; PIL images are uploaded first.
    """
    global _comfy_used
    with model_lock:  # one GPU: nothing local may run or load while ComfyUI works
        _unload_local_models()
        try:
            for title, inputs in values.items():
                for node in _titled(workflow, title):
                    for key, value in inputs.items():
                        if key not in node["inputs"]:
                            continue
                        if isinstance(value, Image.Image):
                            value = _upload_temp(url, value, f"{title.lower()}.png")
                        node["inputs"][key] = value
            _comfy_used = True
            queued = json.loads(_post_json(f"{url}/prompt", {"prompt": workflow, "client_id": uuid.uuid4().hex}))
            outputs = _wait_for(url, queued["prompt_id"])
        except urllib.error.HTTPError as exc:
            raise GenEditError(f"ComfyUI rejected the request ({exc.code}): {_comfy_error(exc.read(20_000))}") from exc
        except OSError as exc:
            raise GenEditError(f"Cannot reach ComfyUI at {url}: {getattr(exc, 'reason', exc)}") from exc
        except (ValueError, KeyError, AttributeError) as exc:
            raise GenEditError(f"Unexpected response from {url}; is it ComfyUI?") from exc
    return {
        title: out
        for node_id, out in outputs.items()
        if (title := _title(workflow.get(node_id, {})))
    }


def comfy_image(url: str, outputs: dict[str, dict[str, Any]], title: str = "LDS_OUTPUT") -> Image.Image:
    try:
        ref = outputs[title]["images"][0]
        query = urlencode({k: ref.get(k, "") for k in ("filename", "subfolder", "type")})
        return Image.open(io.BytesIO(_http(f"{url}/view?{query}"))).convert("RGB")
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise GenEditError(f"ComfyUI returned no image for {title}.") from exc
    except OSError as exc:
        raise GenEditError(f"Could not fetch the result from ComfyUI: {exc}") from exc


def _free_comfy_memory() -> None:
    """Ask ComfyUI to drop its models before we load one; best effort."""
    global _comfy_used
    if _comfy_used:
        _comfy_used = False  # once per ComfyUI job, so a stopped server doesn't stall later loads
        try:
            _post_json(f"{load_settings().comfyui_url}/free", {"unload_models": True, "free_memory": True}, timeout=2)
        except (OSError, GenEditError):
            pass


def _unload_local_models() -> None:
    from captioner import caption_service
    from inpaint import inpaint_service  # imports this module
    from matting import matting_service
    from upscaler import upscale_service

    inpaint_service.unload()  # includes genedit_service
    caption_service.unload()
    upscale_service.unload()
    matting_service.unload()


# --- Tasks ---


class GenEditService:
    def __init__(self) -> None:
        # One local generative pipeline at a time
        self._pipe: Any = None
        self._model_id: str | None = None
        self._lora = ""  # LoRA file loaded into the Qwen pipeline

    @property
    def loaded_models(self) -> list[str]:
        return [self._model_id] if self._pipe is not None and self._model_id else []

    def unload(self) -> list[str]:
        with model_lock:
            unloaded = self.loaded_models
            self._pipe = self._model_id = None
            self._lora = ""
        free_vram()
        return unloaded

    def _load(self, model_id: str, factory: Callable[[str], Any]) -> Any:
        """The cached pipeline for `model_id`, replacing whatever else was loaded. Call under model_lock."""
        if self._pipe is None or self._model_id != model_id:
            from matting import matting_service

            self.unload()
            matting_service.unload()
            _free_comfy_memory()
            try:
                self._pipe, self._model_id = factory(model_id), model_id
            except (OSError, ValueError) as exc:
                raise GenEditError(f"Cannot load model {model_id}: {exc}") from exc
        return self._pipe

    def inpaint(self, rgb: Image.Image, mask: Image.Image, prompt: str) -> Image.Image:
        """SDXL inpaint of an RGB image; pixels outside the mask are returned untouched."""
        settings = load_settings()
        orig_w, orig_h = rgb.size

        # Scale working resolution near 1024px (multiple of 8) for SDXL stability
        scale = min(1.0, 1024.0 / max(orig_w, orig_h))
        work = tuple(max(64, int(round((side * scale) / 8)) * 8) for side in (orig_w, orig_h))
        img_in = rgb.resize(work, Image.Resampling.LANCZOS)
        mask_in = mask.resize(work, Image.Resampling.NEAREST)
        prompt = prompt.strip() or DEFAULT_INPAINT_PROMPT

        if settings.gen_backend == "comfyui":
            result = self._inpaint_comfy(settings, img_in, mask_in, prompt)
        else:
            result = self._inpaint_diffusers(settings.sdxl_model, img_in, mask_in, prompt)

        result = result.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        # Composite strictly inside the mask so unmasked regions remain untouched
        return Image.composite(result, rgb, mask)

    def _inpaint_comfy(self, settings: AppSettings, image: Image.Image, mask: Image.Image, prompt: str) -> Image.Image:
        custom = settings.comfyui_inpaint_workflow
        checkpoint = settings.comfyui_sdxl_checkpoint
        if not custom and not checkpoint:
            raise GenEditError("Set the ComfyUI SDXL inpaint checkpoint in Settings.")
        required = {
            "LDS_IMAGE_1": ("image",),
            "LDS_MASK": ("image",),
            "LDS_PROMPT": ("text", "prompt", "value"),
            "LDS_OUTPUT": (),
        }
        if not custom:
            required["LDS_CHECKPOINT"] = ("ckpt_name",)
        path = Path(custom).expanduser() if custom else WORKFLOW_DIR / "sdxl_inpaint_api.json"
        seed = random.randrange(2**53)  # a fixed seed would just replay ComfyUI's cached result
        values: dict[str, dict[str, Any]] = {
            "LDS_IMAGE_1": {"image": image},
            "LDS_MASK": {"image": mask.convert("RGB")},
            "LDS_PROMPT": dict.fromkeys(required["LDS_PROMPT"], prompt),
            "LDS_SEED": {"seed": seed, "noise_seed": seed},
        }
        if checkpoint:
            values["LDS_CHECKPOINT"] = {"ckpt_name": checkpoint}
        outputs = run_comfy(settings.comfyui_url, load_workflow(path, required), values)
        return comfy_image(settings.comfyui_url, outputs)

    def _inpaint_diffusers(self, model_id: str, image: Image.Image, mask: Image.Image, prompt: str) -> Image.Image:
        with model_lock:
            pipe = self._load(model_id, _load_sdxl)
            return pipe(
                prompt=prompt,
                image=image,
                mask_image=mask,
                width=image.width,
                height=image.height,
                num_inference_steps=25,
                strength=0.95,
            ).images[0]

    def enhance(self, images: list[Image.Image], prompt: str) -> str:
        """Rewrite an edit instruction with Qwen's prompt enhancer. `images` as for `edit`, at most 1 MP each."""
        settings = load_settings()
        system = _pe_system_prompt(settings.qwen_pe_model)
        if settings.gen_backend == "comfyui":
            answer = self._enhance_comfy(settings, images, prompt, system)
        else:
            with model_lock:
                _unload_local_models()  # 9B: leftovers would push it onto the CPU
                try:
                    answer = _run_pe(self._load(settings.qwen_pe_model, _load_pe), images, prompt, system)
                finally:
                    self.unload()  # the editor needs the VRAM next
        return _rewritten_prompt(answer)

    def _enhance_comfy(self, settings: AppSettings, images: list[Image.Image], prompt: str, system: str) -> str:
        custom = settings.comfyui_pe_workflow
        required = {f"LDS_IMAGE_{i}": ("image",) for i in range(1, len(images) + 1)}
        required |= {"LDS_PROMPT": ("prompt",), "LDS_TEXT": ()}
        path = Path(custom).expanduser() if custom else WORKFLOW_DIR / "qwen_enhance_api.json"
        workflow = load_workflow(path, required)
        unused = {f"LDS_IMAGE_{i}" for i in range(len(images) + 1, MAX_REFERENCES + 2)}
        workflow = _drop_nodes(workflow, {k for k, n in workflow.items() if _title(n) in unused})

        values: dict[str, dict[str, Any]] = {f"LDS_IMAGE_{i}": {"image": img} for i, img in enumerate(images, 1)}
        values["LDS_PROMPT"] = {
            "prompt": prompt,
            "system_prompt": system,
            "sampling_mode.seed": random.randrange(2**53),
        }
        if settings.comfyui_pe_clip:
            values["LDS_CLIP"] = {"clip_name": settings.comfyui_pe_clip}
        outputs = run_comfy(settings.comfyui_url, workflow, values)
        try:
            return str(outputs["LDS_TEXT"]["text"][0])
        except (KeyError, IndexError, TypeError) as exc:
            raise GenEditError("ComfyUI returned no text for LDS_TEXT.") from exc

    def edit(self, images: list[Image.Image], prompt: str, lora_strength: float = 1.0) -> Image.Image:
        """Qwen-Image-2.1 edit of `images[0]`, with `images[1:]` as references. All RGB, already sized.

        The result follows the shape of `images[0]`, rounded to the model's grid. Strength 0 skips the LoRA.
        """
        settings = load_settings()
        if settings.gen_backend == "comfyui":
            return self._edit_comfy(settings, images, prompt, lora_strength)
        return self._edit_diffusers(settings, images, prompt, lora_strength)

    def _edit_comfy(
        self, settings: AppSettings, images: list[Image.Image], prompt: str, lora_strength: float
    ) -> Image.Image:
        custom = settings.comfyui_edit_workflow
        lora = settings.comfyui_qwen_lora if lora_strength else ""
        required = {f"LDS_IMAGE_{i}": ("image",) for i in range(1, len(images) + 1)}
        required |= {"LDS_PROMPT": ("prompt", "text", "value"), "LDS_OUTPUT": ()}
        if lora:
            required["LDS_LORA"] = ("lora_name",)
        path = Path(custom).expanduser() if custom else WORKFLOW_DIR / "qwen_edit_api.json"
        workflow = load_workflow(path, required)

        # Drop the unused reference and LoRA nodes: ComfyUI would reject their empty file names
        unused = {f"LDS_IMAGE_{i}" for i in range(len(images) + 1, MAX_REFERENCES + 2)}
        # A custom workflow's own LoRA stays, unless its name is blank or the strength is 0
        bypass = {
            k: n["inputs"]["model"]
            for k, n in workflow.items()
            if not lora
            and _title(n) == "LDS_LORA"
            and "model" in n["inputs"]
            and (not custom or not lora_strength or not n["inputs"].get("lora_name"))
        }
        dropped = {k for k, n in workflow.items() if _title(n) in unused} | bypass.keys()
        workflow = _drop_nodes(workflow, dropped, bypass)

        seed = random.randrange(2**53)
        values: dict[str, dict[str, Any]] = {f"LDS_IMAGE_{i}": {"image": img} for i, img in enumerate(images, 1)}
        values["LDS_PROMPT"] = dict.fromkeys(required["LDS_PROMPT"], prompt)
        values["LDS_SEED"] = {"seed": seed, "noise_seed": seed}
        # Empty setting: keep the file name the workflow already has
        for title, key, name in (
            ("LDS_UNET", "unet_name", settings.comfyui_qwen_unet),
            ("LDS_CLIP", "clip_name", settings.comfyui_qwen_clip),
            ("LDS_VAE", "vae_name", settings.comfyui_qwen_vae),
        ):
            if name:
                values[title] = {key: name}
        if lora:
            values["LDS_LORA"] = {"lora_name": lora, "strength_model": lora_strength}
        return comfy_image(settings.comfyui_url, run_comfy(settings.comfyui_url, workflow, values))

    def _edit_diffusers(
        self, settings: AppSettings, images: list[Image.Image], prompt: str, lora_strength: float
    ) -> Image.Image:
        lora = settings.qwen_lora if lora_strength else ""
        width, height = (max(32, round(side / 32) * 32) for side in images[0].size)
        with model_lock:
            pipe = self._load(settings.qwen_model, _load_qwen)
            if lora != self._lora:
                self._lora = ""
                pipe.unload_lora_weights()
                if lora:
                    try:
                        pipe.load_lora_weights(lora, adapter_name="edit")
                    except Exception as exc:  # PEFT and diffusers raise many types for a bad file
                        pipe.unload_lora_weights()
                        raise GenEditError(f"Cannot load LoRA {lora}: {exc}") from exc
                    self._lora = lora
            if lora:
                pipe.set_adapters(["edit"], [lora_strength])
            return pipe(
                prompt=prompt,
                image=images,
                width=width,
                height=height,
                # Also the size every input is resized to
                output_resolution=round(math.sqrt(width * height) / 32) * 32,
                num_inference_steps=25,
                true_cfg_scale=1.0,
            ).images[0].convert("RGB")


def _load_pe(model_id: str) -> Any:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cuda = torch.cuda.is_available()
    model = AutoModelForImageTextToText.from_pretrained(
        os.path.expanduser(model_id), dtype=torch.bfloat16 if cuda else torch.float32, device_map="auto" if cuda else None
    )
    return AutoProcessor.from_pretrained(os.path.expanduser(model_id)), model.eval()


def _run_pe(loaded: Any, images: list[Image.Image], prompt: str, system: str) -> str:
    """One generation with the settings of the official prompt_rewrite/run_transformers.py."""
    import torch

    processor, model = loaded
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        # Images first and in order: the system prompt calls them <image1>, <image2>, ...
        {"role": "user", "content": [*({"type": "image", "image": i} for i in images), {"type": "text", "text": prompt}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=True,
    ).to(model.device)
    if "mm_token_type_ids" not in inputs and hasattr(processor, "create_mm_token_type_ids"):
        inputs["mm_token_type_ids"] = processor.create_mm_token_type_ids(inputs["input_ids"])
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=_PE_MAX_NEW_TOKENS, do_sample=True, temperature=1.0, top_p=0.95, top_k=20
        )
    text = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    # The template opens the reasoning block; without its end the answer never started
    return text if "</think>" in text else ""


def _load_qwen(model_id: str) -> Any:
    import torch
    from diffusers import QwenImage21Pipeline

    if not torch.cuda.is_available():
        return QwenImage21Pipeline.from_pretrained(model_id, torch_dtype=torch.float32)
    pipe = QwenImage21Pipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    return pipe


def _load_sdxl(model_id: str) -> Any:
    import torch
    from diffusers import AutoPipelineForInpainting

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        pipe = AutoPipelineForInpainting.from_pretrained(
            model_id, torch_dtype=dtype, variant="fp16" if device == "cuda" else None
        )
    except (OSError, ValueError):
        if device != "cuda":
            raise
        pipe = AutoPipelineForInpainting.from_pretrained(model_id, torch_dtype=dtype)  # no fp16 files
    return pipe.to(device)


genedit_service = GenEditService()
