from __future__ import annotations

import csv
import gc
import json
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from gpu import model_lock
from image_ops import MaskFill

CaptionMode = Literal["booru", "natural", "combined"]
CaptionWriteMode = Literal["replace", "append_line", "append_comma"]
BooruModel = Literal[
    "pixai_v1",
    "pixai_v09",
    "wd14_eva02",
    "wd14_vit_large",
    "wd14_swinv2",
    "wd14_convnext",
    "joytag",
    # Legacy aliases
    "pixai",
    "wd14",
]
NaturalModel = Literal[
    "florence2_large",
    "florence2_base",
    "joycaption",
    "blip2",
    # Legacy alias
    "florence2",
]
FlorenceTask = Literal["<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"]

PIXAI_V1_REPO = "pixai-labs/pixai-tagger-v1.0"
# This repo ships Python that runs on load (trust_remote_code). Review the new code before moving the pin.
PIXAI_V1_REVISION = "9fe10addf9326e292da8a85a98ea74cd91b41771"
PIXAI_V09_REPO = "pixai-labs/pixai-tagger-v0.9"
JOYTAG_REPO = "fancyfeast/joytag"
JOYCAPTION_REPO = "fancyfeast/llama-joycaption-alpha-two-hf-llava"
BLIP2_REPO = "Salesforce/blip2-opt-2.7b"

WD14_REPOS: dict[str, str] = {
    "wd14": "SmilingWolf/wd-eva02-large-tagger-v3",
    "wd14_eva02": "SmilingWolf/wd-eva02-large-tagger-v3",
    "wd14_vit_large": "SmilingWolf/wd-vit-large-tagger-v3",
    "wd14_swinv2": "SmilingWolf/wd-swinv2-tagger-v3",
    "wd14_convnext": "SmilingWolf/wd-convnext-tagger-v3",
}

FLORENCE_REPOS: dict[str, str] = {
    "florence2": "florence-community/Florence-2-large",
    "florence2_large": "florence-community/Florence-2-large",
    "florence2_base": "florence-community/Florence-2-base",
}


class CaptionConfig(BaseModel):
    mode: CaptionMode = "booru"
    booru_model: BooruModel = "pixai_v1"
    natural_model: NaturalModel = "florence2_large"
    florence_task: FlorenceTask = "<DETAILED_CAPTION>"
    threshold: float = Field(0.35, ge=0.05, le=0.95)
    replace_underscores: bool = True
    prefix: str = ""
    suffix: str = ""
    use_edited: bool = True
    mask_fill: MaskFill = "gray"  # what the models see where the training mask excludes; "off" shows everything
    write_mode: CaptionWriteMode = "replace"


def merge_caption(existing: str, generated: str, write_mode: CaptionWriteMode) -> str:
    gen = generated.strip()
    cur = existing.strip()
    if not cur or write_mode == "replace":
        return gen
    if not gen:
        return cur
    if write_mode == "append_line":
        return f"{cur}\n{gen}"
    return f"{cur}, {gen}"


def _format_tag(tag: str, replace_underscores: bool) -> str:
    if replace_underscores and len(tag) > 3:
        return tag.replace("_", " ")
    return tag


def _apply_affixes(text: str, prefix: str, suffix: str) -> str:
    parts = [p.strip() for p in (prefix, text, suffix) if p and p.strip()]
    return ", ".join(parts)


class CaptionService:
    def __init__(self) -> None:
        self._wd14: dict[str, tuple[object, list[tuple[str, int]]]] = {}
        self._joytag: tuple[object, list[str]] | None = None
        self._pixai_v1: object | None = None
        self._pixai_v09: tuple[object, list[str], object] | None = None
        self._florence: dict[str, tuple[object, object, str, object]] = {}
        self._joycaption: tuple[object, object, str, object] | None = None
        self._blip2: tuple[object, object, str, object] | None = None

    @property
    def loaded_models(self) -> list[str]:
        names: list[str] = list(self._wd14.keys()) + list(self._florence.keys())
        if self._pixai_v1 is not None:
            names.append(PIXAI_V1_REPO)
        if self._pixai_v09 is not None:
            names.append(PIXAI_V09_REPO)
        if self._joytag is not None:
            names.append(JOYTAG_REPO)
        if self._joycaption is not None:
            names.append(JOYCAPTION_REPO)
        if self._blip2 is not None:
            names.append(BLIP2_REPO)
        return names

    def unload(self) -> list[str]:
        with model_lock:
            unloaded = self.loaded_models
            self._drop_except(set())
        return unloaded

    def _drop_except(self, keep: set[str]) -> None:
        for cache in (self._wd14, self._florence):
            for repo in [r for r in cache if r not in keep]:
                del cache[repo]
        for repo, attr in (
            (PIXAI_V1_REPO, "_pixai_v1"),
            (PIXAI_V09_REPO, "_pixai_v09"),
            (JOYTAG_REPO, "_joytag"),
            (JOYCAPTION_REPO, "_joycaption"),
            (BLIP2_REPO, "_blip2"),
        ):
            if repo not in keep:
                setattr(self, attr, None)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _repos_for(cfg: CaptionConfig) -> set[str]:
        repos: set[str] = set()
        if cfg.mode in ("booru", "combined"):
            named = {"pixai_v1": PIXAI_V1_REPO, "pixai": PIXAI_V1_REPO, "pixai_v09": PIXAI_V09_REPO, "joytag": JOYTAG_REPO}
            repos.add(named.get(cfg.booru_model) or WD14_REPOS[cfg.booru_model])
        if cfg.mode in ("natural", "combined"):
            named = {"joycaption": JOYCAPTION_REPO, "blip2": BLIP2_REPO}
            repos.add(named.get(cfg.natural_model) or FLORENCE_REPOS[cfg.natural_model])
        return repos

    def generate(self, image: Image.Image, cfg: CaptionConfig) -> dict[str, str]:
        with model_lock:
            needed = self._repos_for(cfg)
            # Make room before loading, or switching models piles them up until VRAM runs out
            if not needed <= set(self.loaded_models):
                self._drop_except(needed)
                from inpaint import inpaint_service
                from matting import matting_service
                from upscaler import upscale_service

                inpaint_service.unload()
                upscale_service.unload()
                matting_service.unload()
            return self._generate(image, cfg)

    def _generate(self, image: Image.Image, cfg: CaptionConfig) -> dict[str, str]:
        rgb = image.convert("RGB")
        booru_text = ""
        natural_text = ""

        if cfg.mode in ("booru", "combined"):
            if cfg.booru_model in ("pixai_v1", "pixai"):
                booru_text = self._run_pixai_v1(rgb, cfg.threshold, cfg.replace_underscores)
            elif cfg.booru_model == "pixai_v09":
                booru_text = self._run_pixai_v09(rgb, cfg.threshold, cfg.replace_underscores)
            elif cfg.booru_model == "joytag":
                booru_text = self._run_joytag(rgb, cfg.threshold, cfg.replace_underscores)
            else:
                repo = WD14_REPOS[cfg.booru_model]
                booru_text = self._run_wd14(repo, rgb, cfg.threshold, cfg.replace_underscores)

        if cfg.mode in ("natural", "combined"):
            if cfg.natural_model == "joycaption":
                natural_text = self._run_joycaption(rgb)
            elif cfg.natural_model == "blip2":
                natural_text = self._run_blip2(rgb)
            else:
                repo = FLORENCE_REPOS[cfg.natural_model]
                natural_text = self._run_florence(repo, rgb, cfg.florence_task)

        if cfg.mode == "combined":
            line1 = _apply_affixes(natural_text, cfg.prefix, "")
            line2 = _apply_affixes(booru_text, "", cfg.suffix)
            caption = "\n".join(line for line in (line1, line2) if line)
        elif cfg.mode == "booru":
            caption = _apply_affixes(booru_text, cfg.prefix, cfg.suffix)
        else:
            caption = _apply_affixes(natural_text, cfg.prefix, cfg.suffix)

        return {
            "caption": caption,
            "booru": booru_text,
            "natural": natural_text,
        }

    # --- PixAI Tagger v1.0 (Custom Transformers Pipeline) ---
    def _get_pixai_v1(self):
        if self._pixai_v1 is None:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            self._pixai_v1 = pipeline(
                model=PIXAI_V1_REPO,
                image_processor=PIXAI_V1_REPO,
                trust_remote_code=True,
                revision=PIXAI_V1_REVISION,
                device=device,
            )
        return self._pixai_v1

    def _run_pixai_v1(self, rgb: Image.Image, threshold: float, replace_underscores: bool) -> str:
        pipe = self._get_pixai_v1()
        thresholds = {
            "general": threshold,
            "character": threshold,
            "style": threshold,
            "copyright": threshold,
            "meta": 1.0,
            "rating": 1.0,
        }
        try:
            output = pipe(rgb, threshold=thresholds)
        except TypeError:
            output = pipe(rgb)

        scored: list[tuple[str, float]] = []
        if isinstance(output, dict) and isinstance(output.get("results"), dict):
            results = output["results"]
            for cat in ("character", "general", "style", "copyright"):
                cat_tags = results.get(cat)
                if isinstance(cat_tags, dict):
                    for tag, score in cat_tags.items():
                        if float(score) >= threshold:
                            scored.append((_format_tag(str(tag), replace_underscores), float(score)))
                elif isinstance(cat_tags, list):
                    for tag in cat_tags:
                        scored.append((_format_tag(str(tag), replace_underscores), 1.0))
        elif isinstance(output, list):
            for item in output:
                if isinstance(item, dict) and float(item.get("score", 0.0)) >= threshold:
                    scored.append((_format_tag(str(item["label"]), replace_underscores), float(item["score"])))

        scored.sort(key=lambda item: item[1], reverse=True)
        return ", ".join(tag for tag, _ in scored)

    # --- WD14 v3 ONNX Family ---
    def _get_wd14(self, repo_id: str):
        if repo_id not in self._wd14:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=repo_id, filename="model.onnx")
            tags_path = hf_hub_download(repo_id=repo_id, filename="selected_tags.csv")

            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            session = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])

            tags: list[tuple[str, int]] = []
            with open(tags_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    tags.append((row["name"], int(row["category"])))

            self._wd14[repo_id] = (session, tags)
        return self._wd14[repo_id]

    def _run_wd14(self, repo_id: str, rgb: Image.Image, threshold: float, replace_underscores: bool) -> str:
        session, tags = self._get_wd14(repo_id)
        input_meta = session.get_inputs()[0]
        target_size = int(input_meta.shape[1]) if isinstance(input_meta.shape[1], int) else 448

        max_dim = max(rgb.size)
        canvas = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        canvas.paste(rgb, ((max_dim - rgb.width) // 2, (max_dim - rgb.height) // 2))
        resized = canvas.resize((target_size, target_size), Image.Resampling.BICUBIC)

        arr = np.asarray(resized, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
        arr = np.expand_dims(arr, axis=0)

        probs = session.run(None, {input_meta.name: arr})[0][0]
        scored: list[tuple[str, float]] = []
        for idx, (name, cat) in enumerate(tags):
            if cat in (0, 4) and idx < len(probs) and float(probs[idx]) >= threshold:
                scored.append((_format_tag(name, replace_underscores), float(probs[idx])))

        scored.sort(key=lambda item: item[1], reverse=True)
        return ", ".join(tag for tag, _ in scored)

    # --- JoyTag ONNX ---
    def _get_joytag(self):
        if self._joytag is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=JOYTAG_REPO, filename="model.onnx")
            tags_path = hf_hub_download(repo_id=JOYTAG_REPO, filename="top_tags.txt")

            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            session = ort.InferenceSession(model_path, providers=providers or ["CPUExecutionProvider"])

            with open(tags_path, encoding="utf-8") as f:
                tags = [line.strip() for line in f if line.strip()]

            self._joytag = (session, tags)
        return self._joytag

    def _run_joytag(self, rgb: Image.Image, threshold: float, replace_underscores: bool) -> str:
        session, tags = self._get_joytag()
        max_dim = max(rgb.size)
        canvas = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        canvas.paste(rgb, ((max_dim - rgb.width) // 2, (max_dim - rgb.height) // 2))
        resized = canvas.resize((448, 448), Image.Resampling.BICUBIC)

        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 448, 448)

        input_name = session.get_inputs()[0].name
        logits = session.run(None, {input_name: tensor})[0][0]
        # Convert logits to probabilities via sigmoid if outside [0, 1]
        if float(logits.min()) < 0.0 or float(logits.max()) > 1.0:
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        else:
            probs = logits

        scored = [
            (_format_tag(tags[i], replace_underscores), float(p))
            for i, p in enumerate(probs)
            if i < len(tags) and float(p) >= threshold
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return ", ".join(tag for tag, _ in scored)

    # --- PixAI Tagger v0.9 ---
    def _get_pixai_v09(self):
        if self._pixai_v09 is None:
            import timm
            import torch
            import torch.nn as nn
            from huggingface_hub import hf_hub_download

            weights_path = hf_hub_download(repo_id=PIXAI_V09_REPO, filename="model_v0.9.pth")
            tags_path = hf_hub_download(repo_id=PIXAI_V09_REPO, filename="tags_v0.9_13k.json")

            raw_tags = json.loads(open(tags_path, encoding="utf-8").read())
            tag_map = raw_tags.get("tag_map", raw_tags) if isinstance(raw_tags, dict) else {}
            if isinstance(tag_map, dict):
                ordered_tags = [""] * len(tag_map)
                for tag_name, idx in tag_map.items():
                    if isinstance(idx, int) and 0 <= idx < len(ordered_tags):
                        ordered_tags[idx] = tag_name
            else:
                ordered_tags = list(raw_tags)

            num_classes = len(ordered_tags)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            encoder = timm.create_model(
                "hf_hub:SmilingWolf/wd-eva02-large-tagger-v3",
                pretrained=False,
                num_classes=0,
            )
            in_features = getattr(encoder, "num_features", 1024)

            class PixAITagger(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.encoder = encoder
                    self.head = nn.Sequential(nn.Linear(in_features, num_classes))

                def forward(self, x):
                    feats = self.encoder(x)
                    return torch.sigmoid(self.head(feats))

            model = PixAITagger()
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            missing, _ = model.load_state_dict(state_dict, strict=False)
            if len(missing) > len(state_dict) // 2:
                remapped = {
                    (f"encoder.{k}" if not k.startswith(("encoder.", "head.")) else k): v
                    for k, v in state_dict.items()
                }
                model.load_state_dict(remapped, strict=False)

            model.eval().to(device)
            self._pixai_v09 = (model, ordered_tags, device)
        return self._pixai_v09

    def _run_pixai_v09(self, rgb: Image.Image, threshold: float, replace_underscores: bool) -> str:
        import torch
        from torchvision import transforms

        model, ordered_tags, device = self._get_pixai_v09()
        transform = transforms.Compose(
            [
                transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        tensor = transform(rgb).unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = model(tensor)[0].float().cpu().numpy()

        scored = [
            (_format_tag(ordered_tags[i], replace_underscores), float(p))
            for i, p in enumerate(probs)
            if i < len(ordered_tags) and ordered_tags[i] and float(p) >= threshold
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return ", ".join(tag for tag, _ in scored)

    # --- Florence-2 (Base / Large, native transformers) ---
    def _get_florence(self, repo_id: str):
        if repo_id not in self._florence:
            import torch
            from transformers import Florence2ForConditionalGeneration, Florence2Processor

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            processor = Florence2Processor.from_pretrained(repo_id)
            model = Florence2ForConditionalGeneration.from_pretrained(
                repo_id,
                dtype=dtype,
            ).to(device)
            model.eval()
            self._florence[repo_id] = (model, processor, device, dtype)
        return self._florence[repo_id]

    def _run_florence(self, repo_id: str, rgb: Image.Image, task: FlorenceTask) -> str:
        import torch

        model, processor, device, dtype = self._get_florence(repo_id)
        inputs = processor(text=task, images=rgb, return_tensors="pt")
        inputs = {
            k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=512,
                num_beams=3,
                do_sample=False,
            )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(generated_text, task=task, image_size=rgb.size)
        result = parsed.get(task, "")
        return result.strip() if isinstance(result, str) else str(result).strip()

    # --- JoyCaption ---
    def _get_joycaption(self):
        if self._joycaption is None:
            import torch
            from transformers import AutoProcessor, LlavaForConditionalGeneration

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            processor = AutoProcessor.from_pretrained(JOYCAPTION_REPO)
            model = LlavaForConditionalGeneration.from_pretrained(
                JOYCAPTION_REPO,
                torch_dtype=dtype,
            ).to(device)
            model.eval()
            self._joycaption = (model, processor, device, dtype)
        return self._joycaption

    def _run_joycaption(self, rgb: Image.Image) -> str:
        import torch

        model, processor, device, dtype = self._get_joycaption()
        convo = [
            {"role": "system", "content": "You are a helpful image captioner."},
            {
                "role": "user",
                "content": "Write a descriptive caption for this image in a formal tone suitable for LoRA training.",
            },
        ]
        prompt = processor.tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[rgb], return_tensors="pt")
        inputs = {
            k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1] :]
        return processor.tokenizer.decode(generated, skip_special_tokens=True).strip()

    # --- BLIP-2 ---
    def _get_blip2(self):
        if self._blip2 is None:
            import torch
            from transformers import Blip2ForConditionalGeneration, Blip2Processor

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            processor = Blip2Processor.from_pretrained(BLIP2_REPO)
            model = Blip2ForConditionalGeneration.from_pretrained(
                BLIP2_REPO,
                torch_dtype=dtype,
            ).to(device)
            model.eval()
            self._blip2 = (model, processor, device, dtype)
        return self._blip2

    def _run_blip2(self, rgb: Image.Image) -> str:
        import torch

        model, processor, device, dtype = self._get_blip2()
        inputs = processor(images=rgb, return_tensors="pt")
        inputs = {
            k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=120)
        return processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


caption_service = CaptionService()
