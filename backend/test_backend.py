from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from PIL import Image

from image_ops import CropBox, ImageEditState, compute_target_dimensions
from main import app

BASE_URL = "http://127.0.0.1:8000"
# websocket_connect ignores base_url, so the Host header is set explicitly too
client = TestClient(app, base_url=BASE_URL, headers={"Host": "127.0.0.1:8000"})


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path: Path, monkeypatch):
    """No test may read or write the real settings file, or its project ends up in the recent list."""
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")


def _make_image(path: Path, size: tuple[int, int] = (1200, 800), color=(40, 120, 200)) -> None:
    Image.new("RGB", size, color).save(path, format="PNG")


def _make_mask_b64(size: tuple[int, int]) -> str:
    mask = Image.new("L", size, 0)
    for x in range(size[0] // 4, size[0] // 2):
        for y in range(size[1] // 4, size[1] // 2):
            mask.putpixel((x, y), 255)
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_megapixel_math():
    assert compute_target_dimensions(1000, 1000, 0.25, 64) == (512, 512)
    assert compute_target_dimensions(2000, 2000, 1.0, 64) == (1024, 1024)
    w, h = compute_target_dimensions(1920, 1080, 1.0, 64)
    assert w % 64 == 0 and h % 64 == 0
    assert abs((w * h) / 1_000_000 - 1.0) < 0.15


def test_workspace_edit_inpaint_and_export(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "dataset"
    src_dir.mkdir()
    src_img = src_dir / "sample.png"
    _make_image(src_img, (1200, 800))
    orig_bytes = src_img.read_bytes()

    # Open workspace
    res = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert res.status_code == 200
    body = res.json()
    assert len(body["images"]) == 1
    assert body["images"][0]["width"] == 1200

    # Save non-destructive edits (rotate 90, crop, 0.5 MP, caption)
    state = ImageEditState(
        rotate90=90,
        flip_h=True,
        crop=CropBox(x=0.1, y=0.1, width=0.8, height=0.8),
        target_mp=0.5,
        round_to=64,
        caption="ohwx style, blue square",
    )
    res = client.put("/api/state/sample.png", json=state.model_dump())
    assert res.status_code == 200

    # OpenCV inpaint (mask is in post-rotate90 space: 800x1200)
    mask_b64 = _make_mask_b64((800, 1200))
    res = client.post(
        "/api/inpaint/sample.png",
        json={"mask_png_base64": mask_b64, "method": "opencv_telea", "radius": 5, "prompt": ""},
    )
    assert res.status_code == 200
    assert res.json()["state"]["inpainted_file"] == ".inpaint_cache/sample.png.png"

    # Batch find & replace
    res = client.post(
        "/api/captions/find-replace",
        json={"find": "blue", "replace": "cerulean", "case_sensitive": False},
    )
    assert res.status_code == 200
    assert res.json()["updated_count"] == 1
    assert "cerulean" in res.json()["captions"]["sample.png"]

    # Export
    res = client.post("/api/export/sample.png")
    assert res.status_code == 200
    exp = res.json()
    assert exp["width"] % 64 == 0 and exp["height"] % 64 == 0
    assert Path(exp["output_image"]).is_file()
    assert Path(exp["output_caption"]).read_text(encoding="utf-8") == "ohwx style, cerulean square"

    # Original file must be 100% untouched
    assert src_img.read_bytes() == orig_bytes

    # Revert inpaint
    res = client.delete("/api/inpaint/sample.png")
    assert res.status_code == 200
    assert res.json()["state"]["inpainted_file"] is None


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_spandrel_upscale_only_when_smaller(monkeypatch):
    import upscaler
    from image_ops import apply_edits

    calls = []

    def fake_upscale(img, preset="4x-ultrasharp", custom_path=None):
        calls.append((img.size, preset))
        return img.resize((img.width * 4, img.height * 4), Image.Resampling.NEAREST)

    monkeypatch.setattr(upscaler.upscale_service, "upscale", fake_upscale)

    # Larger image -> downscaling should NOT invoke spandrel
    big = Image.new("RGB", (2000, 2000), (10, 20, 30))
    state = ImageEditState(target_mp=1.0, round_to=64, upscaler="spandrel")
    out_big = apply_edits(big, state)
    assert out_big.size == (1024, 1024)
    assert len(calls) == 0

    # Smaller image -> upscaling SHOULD invoke spandrel, then snap to exact target
    small = Image.new("RGB", (512, 512), (10, 20, 30))
    out_small = apply_edits(small, state)
    assert out_small.size == (1024, 1024)
    assert calls == [((512, 512), "4x-ultrasharp")]


def test_bulk_tags_and_banned_filter(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")

    src_dir = tmp_path / "ds"
    src_dir.mkdir()
    _make_image(src_dir / "a.png", (512, 512))
    _make_image(src_dir / "b.png", (512, 512))

    # Save global banned tags
    res = client.put(
        "/api/settings",
        json={
            "banned_tags": ["bad_hands", "watermark"],
            "auto_filter_banned": True,
            "default_target_mp": 1.0,
            "default_round_to": 64,
            "default_output_format": "png",
            "default_upscaler": "lanczos",
        },
    )
    assert res.status_code == 200
    assert client.get("/api/settings").json()["banned_tags"] == ["bad_hands", "watermark"]

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Bulk prepend tags
    res = client.post(
        "/api/captions/bulk-edit",
        json={"action": "add_prefix", "tags": ["ohwx", "bad hands", "1girl", "watermark"]},
    )
    assert res.status_code == 200
    assert res.json()["updated_count"] == 2

    # Strip banned tags (should match "bad hands" even though banned list has "bad_hands")
    res = client.post("/api/captions/bulk-edit", json={"action": "strip_banned"})
    assert res.status_code == 200
    assert res.json()["updated_count"] == 2
    assert res.json()["captions"]["a.png"] == "ohwx, 1girl"
    assert res.json()["captions"]["b.png"] == "ohwx, 1girl"


def test_projects_persistence_and_open_file(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "my_lora"
    src_dir.mkdir()
    _make_image(src_dir / "img1.png", (640, 640))

    res = client.post(
        "/api/workspace/open",
        json={"workspace_dir": str(src_dir), "project_name": "Character LoRA"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["project_name"] == "Character LoRA"
    proj_file = Path(body["project_file"])
    assert proj_file.is_file()

    # Listed in recent projects
    listed = client.get("/api/projects").json()["projects"]
    assert len(listed) == 1
    assert listed[0]["name"] == "Character LoRA"
    assert listed[0]["exists"] is True

    # Reopen directly from .loraproj.json
    reopened = client.post("/api/projects/open-file", json={"project_file": str(proj_file)})
    assert reopened.status_code == 200
    assert reopened.json()["project_name"] == "Character LoRA"
    assert len(reopened.json()["images"]) == 1

    # Remove from recent list (keeps file on disk)
    removed = client.post("/api/projects/remove", json={"project_file": str(proj_file)})
    assert removed.status_code == 200
    assert removed.json()["projects"] == []
    assert proj_file.is_file()


def test_excluded_image_skipped_in_batch_export_and_bulk_tags(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "cull_ds"
    src_dir.mkdir()
    _make_image(src_dir / "keep.png", (512, 512))
    _make_image(src_dir / "skip.png", (512, 512))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Mark skip.png as excluded
    excluded_state = ImageEditState(excluded=True)
    assert client.put("/api/state/skip.png", json=excluded_state.model_dump()).status_code == 200

    # Bulk tag edit should only touch keep.png
    res = client.post(
        "/api/captions/bulk-edit", json={"action": "add_prefix", "tags": ["ohwx"]}
    )
    assert res.status_code == 200
    assert list(res.json()["captions"].keys()) == ["keep.png"]

    # Batch export should export only keep.png and report skipped_excluded == 1
    exp = client.post("/api/export-all").json()
    assert exp["exported_count"] == 1
    assert exp["skipped_excluded"] == 1
    export_root = Path(exp["export_dir"])
    assert (export_root / "keep.png").is_file()
    assert not (export_root / "skip.png").exists()


def test_bulk_transform_rotate_border_trim_and_auto_trim(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "game_shots"
    src_dir.mkdir()

    # Create a 200x100 image with a 10px black border around a bright interior
    img = Image.new("RGB", (200, 100), (0, 0, 0))
    for x in range(10, 190):
        for y in range(10, 90):
            img.putpixel((x, y), (200, 150, 100))
    img.save(src_dir / "shot1.png", format="PNG")

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Bulk rotate +90 and auto-trim solid border
    res = client.post(
        "/api/transforms/bulk",
        json={"rotate_delta": 90, "auto_trim_border": True, "auto_trim_tolerance": 10},
    )
    assert res.status_code == 200
    st = res.json()["states"]["shot1.png"]
    assert st["rotate90"] == 90
    # After 90deg rotation, image is 100x200 with 10px border -> x=0.10, y=0.05, w=0.80, h=0.90
    assert abs(st["crop"]["x"] - 0.10) < 0.01
    assert abs(st["crop"]["y"] - 0.05) < 0.01
    assert abs(st["crop"]["width"] - 0.80) < 0.01
    assert abs(st["crop"]["height"] - 0.90) < 0.01

    # Pixel border trim (20px on all sides of 100x200 -> x=0.20, y=0.10, w=0.60, h=0.80)
    res2 = client.post(
        "/api/transforms/bulk",
        json={"border_trim": {"top": 20, "right": 20, "bottom": 20, "left": 20, "unit": "px"}},
    )
    assert res2.status_code == 200
    st2 = res2.json()["states"]["shot1.png"]
    assert abs(st2["crop"]["x"] - 0.20) < 0.01
    assert abs(st2["crop"]["y"] - 0.10) < 0.01


def test_caption_merge_modes():
    from captioner import merge_caption

    assert merge_caption("1girl, solo", "A portrait.", "replace") == "A portrait."
    assert merge_caption("1girl, solo", "A portrait.", "append_line") == "1girl, solo\nA portrait."
    assert merge_caption("1girl, solo", "detailed", "append_comma") == "1girl, solo, detailed"
    assert merge_caption("", "A portrait.", "append_line") == "A portrait."


def test_rescan_picks_up_new_images(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "growing_ds"
    src_dir.mkdir()
    _make_image(src_dir / "first.png", (512, 512))

    res = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert res.status_code == 200
    assert len(res.json()["images"]) == 1

    # Drop a new image into the folder while project is open
    _make_image(src_dir / "second.png", (512, 512))

    rescanned = client.post("/api/workspace/rescan")
    assert rescanned.status_code == 200
    names = [img["name"] for img in rescanned.json()["images"]]
    assert names == ["first.png", "second.png"]


def test_nested_subdirectories_mirrored_export_and_inpaint(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "uber_lora"
    (src_dir / "outfit_a").mkdir(parents=True)
    (src_dir / "outfit_b").mkdir(parents=True)
    (src_dir / ".hidden").mkdir(parents=True)
    _make_image(src_dir / "outfit_a" / "01.png", (512, 512))
    _make_image(src_dir / "outfit_b" / "01.png", (512, 512))
    _make_image(src_dir / ".hidden" / "ignore.png", (512, 512))

    res = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert res.status_code == 200
    names = [img["name"] for img in res.json()["images"]]
    assert names == ["outfit_a/01.png", "outfit_b/01.png"]

    # Fetch image & thumbnail via nested path route
    assert client.get("/api/image/outfit_a/01.png").status_code == 200
    assert client.get("/api/thumbnail/outfit_b/01.png").status_code == 200

    # Tag only outfit_a/01.png
    res = client.post(
        "/api/captions/bulk-edit",
        json={"action": "add_prefix", "tags": ["casual dress"], "names": ["outfit_a/01.png"]},
    )
    assert res.status_code == 200

    # Inpaint outfit_a/01.png -> cache should mirror subdir
    inp = client.post(
        "/api/inpaint/outfit_a/01.png",
        json={"mask_png_base64": _make_mask_b64((512, 512)), "method": "opencv_telea", "radius": 3},
    )
    assert inp.status_code == 200
    assert inp.json()["state"]["inpainted_file"] == ".inpaint_cache/outfit_a/01.png.png"

    # Batch export mirrors both subdirs and never re-scans output/ on rescan
    exp = client.post("/api/export-all").json()
    assert exp["exported_count"] == 2
    export_root = Path(exp["export_dir"])
    assert (export_root / "outfit_a" / "01.png").is_file()
    assert (export_root / "outfit_a" / "01.txt").read_text(encoding="utf-8") == "casual dress"
    assert (export_root / "outfit_b" / "01.png").is_file()

    # Rescan must still exclude output/
    rescanned = client.post("/api/workspace/rescan").json()
    assert [img["name"] for img in rescanned["images"]] == ["outfit_a/01.png", "outfit_b/01.png"]


def test_websocket_batch_caption_and_cancel(tmp_path: Path, monkeypatch):
    import captioner
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "ws_ds"
    src_dir.mkdir()
    _make_image(src_dir / "1.png", (256, 256))
    _make_image(src_dir / "2.png", (256, 256))
    _make_image(src_dir / "3.png", (256, 256))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    monkeypatch.setattr(
        captioner.caption_service,
        "generate",
        lambda img, cfg: {"caption": "mock_tag, test", "booru": "mock_tag, test", "natural": ""},
    )

    with client.websocket_connect("/api/ws/caption-batch") as ws:
        ws.send_json({"mode": "booru", "booru_model": "pixai_v1", "overwrite": True})
        start = ws.receive_json()
        assert start == {"type": "start", "total": 3}

        first = ws.receive_json()
        assert first["type"] == "progress" and first["done"] == 1 and first["caption"] == "mock_tag, test"

        # Cancel remaining items after the first image completes
        ws.send_json({"type": "cancel"})
        # Drain until done
        done_msg = None
        for _ in range(5):
            msg = ws.receive_json()
            if msg["type"] == "done":
                done_msg = msg
                break
        assert done_msg is not None
        assert done_msg["cancelled"] is True
        assert done_msg["captioned_count"] < 3


def test_websocket_batch_export_and_cancel(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "ws_export_ds"
    src_dir.mkdir()
    _make_image(src_dir / "a.png", (256, 256))
    _make_image(src_dir / "b.png", (256, 256))
    _make_image(src_dir / "c.png", (256, 256))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200
    # Mark c.png excluded so total should be 2
    assert client.put("/api/state/c.png", json=ImageEditState(excluded=True).model_dump()).status_code == 200

    with client.websocket_connect("/api/ws/export-all") as ws:
        ws.send_json({"names": None})
        assert ws.receive_json() == {"type": "start", "total": 2}
        first = ws.receive_json()
        assert first["type"] == "progress" and first["done"] == 1 and first["name"] == "a.png"
        ws.send_json({"type": "cancel"})
        done_msg = None
        for _ in range(5):
            msg = ws.receive_json()
            if msg["type"] == "done":
                done_msg = msg
                break
        assert done_msg is not None
        assert done_msg["cancelled"] is True
        assert done_msg["skipped_excluded"] == 1
        assert (Path(done_msg["output_dir"]) / "export" / "a.png").is_file()


def test_project_preferences_persistence(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "prefs_ds"
    src_dir.mkdir()
    _make_image(src_dir / "img.png", (256, 256))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Save prefix/suffix and thumb_size
    res = client.put(
        "/api/project/preferences",
        json={"caption_config": {"prefix": "ohwx style", "suffix": "masterpiece"}, "thumb_size": 240},
    )
    assert res.status_code == 200

    # Reopen project -> preferences restored
    reopened = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).json()
    assert reopened["caption_config"]["prefix"] == "ohwx style"
    assert reopened["caption_config"]["suffix"] == "masterpiece"
    assert reopened["thumb_size"] == 240

    # Clear prefix/suffix -> stays cleared on reopen
    assert client.put(
        "/api/project/preferences",
        json={"caption_config": {"prefix": "", "suffix": ""}},
    ).status_code == 200
    reopened2 = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).json()
    assert reopened2["caption_config"]["prefix"] == ""
    assert reopened2["caption_config"]["suffix"] == ""
    assert reopened2["thumb_size"] == 240


def test_edited_thumbnail_reflects_rotation_and_crop(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "thumb_ds"
    src_dir.mkdir()
    _make_image(src_dir / "wide.png", (400, 200))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Original thumbnail should be landscape (width > height)
    r1 = client.get("/api/thumbnail/wide.png")
    assert r1.status_code == 200
    t1 = Image.open(io.BytesIO(r1.content))
    assert t1.width > t1.height

    # Rotate 90deg -> edited thumbnail should now be portrait (height > width)
    assert client.put("/api/state/wide.png", json=ImageEditState(rotate90=90).model_dump()).status_code == 200
    r2 = client.get("/api/thumbnail/wide.png")
    assert r2.status_code == 200
    t2 = Image.open(io.BytesIO(r2.content))
    assert t2.height > t2.width

    # Cache should have 2 entries (original + rotated) and purge cleanly
    cache_dir = src_dir / "output" / ".thumb_cache"
    assert cache_dir.is_dir() and len(list(cache_dir.glob("*.jpg"))) == 2
    purged = client.delete("/api/project/thumb-cache").json()
    assert purged["purged_count"] == 2
    assert not cache_dir.exists()


def test_ai_rest_endpoints_and_tag_merge(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "ai_rest_ds"
    (src_dir / "outfit_a").mkdir(parents=True)
    _make_image(src_dir / "outfit_a" / "a.png", (800, 400))
    _make_image(src_dir / "b.png", (600, 600))
    _make_image(src_dir / "c.png", (500, 500))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Set initial states: a.png has rotation + crop + tags, b.png has synonym tag + second line, c.png is excluded
    assert client.put(
        "/api/state/outfit_a/a.png",
        json=ImageEditState(
            rotate90=90,
            crop=CropBox(x=0.0, y=0.0, width=1.0, height=0.5),
            caption="1girl, very long hair, long hair, bad_tag",
        ).model_dump(),
    ).status_code == 200
    assert client.put(
        "/api/state/b.png",
        json=ImageEditState(caption="1girl, very_long_hair\nA portrait outdoors.").model_dump(),
    ).status_code == 200
    assert client.put(
        "/api/state/c.png",
        json=ImageEditState(caption="1girl, excluded_only", excluded=True).model_dump(),
    ).status_code == 200

    # GET /api/workspace excludes excluded by default and supports filters
    ws = client.get("/api/workspace").json()
    assert ws["total_images"] == 3
    assert ws["active_images"] == 2
    assert ws["excluded_images"] == 1
    assert [i["name"] for i in ws["images"]] == ["b.png", "outfit_a/a.png"]

    sub = client.get("/api/workspace", params={"subfolder": "outfit_a"}).json()
    assert [i["name"] for i in sub["images"]] == ["outfit_a/a.png"]

    by_tag = client.get("/api/workspace", params={"has_tag": "very_long_hair"}).json()
    assert len(by_tag["images"]) == 2

    # GET /api/preview applies rotation + crop (800x400 -> rot90 400x800 -> top half 400x400)
    prev = client.get("/api/preview/outfit_a/a.png", params={"max_size": 256})
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/jpeg"
    prev_img = Image.open(io.BytesIO(prev.content))
    assert prev_img.size == (256, 256)

    # GET /api/tags/summary ignores excluded by default
    summary = client.get("/api/tags/summary").json()
    assert summary["total_images"] == 2
    tag_map = {t["key"]: t for t in summary["tags"]}
    assert tag_map["1girl"]["count"] == 2
    assert tag_map["very long hair"]["count"] == 2
    assert "excluded only" not in tag_map

    # PATCH /api/caption updates tags without clobbering crop/rotation
    patched = client.patch(
        "/api/caption/outfit_a/a.png",
        json={
            "remove_tags": ["bad_tag"],
            "add_prefix": ["ohwx"],
            "add_suffix": ["solo"],
        },
    )
    assert patched.status_code == 200
    assert patched.json()["caption"] == "ohwx, 1girl, very long hair, long hair, solo"
    # Verify crop & rotate90 survived untouched
    info = client.get("/api/image-info/outfit_a/a.png").json()
    assert info["rotate90"] == 90
    assert info["has_crop"] is True

    # POST /api/captions/merge-tags merges synonyms without duplicating and preserves line 2
    merged = client.post(
        "/api/captions/merge-tags",
        json={"mapping": {"very long hair": "long hair"}},
    )
    assert merged.status_code == 200
    assert merged.json()["updated_count"] == 2
    assert merged.json()["captions"]["outfit_a/a.png"] == "ohwx, 1girl, long hair, solo"
    assert merged.json()["captions"]["b.png"] == "1girl, long hair\nA portrait outdoors."
    # Excluded c.png should remain untouched
    assert client.get("/api/image-info/c.png").json()["caption"] == "1girl, excluded_only"


def test_mcp_streamable_http_and_stdio_adapter(tmp_path: Path, monkeypatch):
    import json as _json

    import settings_store
    from mcp_server import HttpStudioBackend

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "mcp_ds"
    (src_dir / "nested").mkdir(parents=True)
    _make_image(src_dir / "nested" / "hero.png", (600, 300), color=(200, 40, 40))

    mcp_headers = {
        "Accept": "application/json, text/event-stream",
        "Host": "127.0.0.1:8000",
    }

    with TestClient(app, base_url=BASE_URL) as tc:
        # 1. tools/list works directly at /mcp with no 307 redirect
        r_list = tc.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers=mcp_headers,
            follow_redirects=False,
        )
        assert r_list.status_code == 200
        tool_names = {t["name"] for t in r_list.json()["result"]["tools"]}
        assert {
            "list_projects",
            "open_workspace",
            "list_images",
            "get_tag_summary",
            "inspect_image",
            "update_image_caption",
            "merge_tags",
            "bulk_edit_tags",
        }.issubset(tool_names)

        # 2. open_workspace + update_image_caption + inspect_image via MCP
        r_open = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "open_workspace", "arguments": {"workspace_dir": str(src_dir)}},
            },
            headers=mcp_headers,
        )
        assert r_open.status_code == 200
        assert r_open.json()["result"]["isError"] is False

        # Rotate image via REST, then edit tags via MCP and inspect visually via MCP
        assert tc.put(
            "/api/state/nested/hero.png",
            json=ImageEditState(rotate90=90, caption="1girl, red_dress").model_dump(),
        ).status_code == 200

        r_upd = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "update_image_caption",
                    "arguments": {
                        "name": "nested/hero.png",
                        "replace_tags": {"red_dress": "crimson dress"},
                        "add_suffix": ["looking at viewer"],
                    },
                },
            },
            headers=mcp_headers,
        )
        assert r_upd.status_code == 200
        assert r_upd.json()["result"]["isError"] is False

        r_insp = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "inspect_image", "arguments": {"name": "nested/hero.png", "max_size": 300}},
            },
            headers=mcp_headers,
        )
        assert r_insp.status_code == 200
        blocks = r_insp.json()["result"]["content"]
        assert len(blocks) == 2
        assert blocks[0]["type"] == "text"
        meta = _json.loads(blocks[0]["text"])
        assert meta["caption"] == "1girl, crimson dress, looking at viewer"
        assert meta["rotate90"] == 90

        assert blocks[1]["type"] == "image"
        assert blocks[1]["mimeType"] == "image/jpeg"
        decoded = Image.open(io.BytesIO(base64.b64decode(blocks[1]["data"])))
        # Original 600x300 rotated 90deg -> 300x600 -> scaled to max_size=300 -> 150x300
        assert decoded.size == (150, 300)

        # 3. Verify stdio HttpStudioBackend adapter talks cleanly to the REST endpoints
        bridge = HttpStudioBackend(base_url=BASE_URL)
        monkeypatch.setattr(bridge, "_request", lambda method, path, **kw: tc.request(method, path, **kw))
        meta2, raw_jpg = bridge.get_image_info_and_preview("nested/hero.png", max_size=200)
        assert meta2["name"] == "nested/hero.png"
        assert Image.open(io.BytesIO(raw_jpg)).size == (100, 200)
        merged = bridge.merge_tags({"crimson dress": "red dress"})
        assert merged["updated_count"] == 1
        assert merged["captions"]["nested/hero.png"] == "1girl, red dress, looking at viewer"


def test_non_destructive_export_rename_and_auto_number(tmp_path: Path, monkeypatch):
    import settings_store
    from image_ops import format_auto_export_stem

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")

    # Exact user example: 13th export of 105 with prefix 'test' -> test_013; without prefix -> 013
    assert format_auto_export_stem(13, 105, "test") == "test_013"
    assert format_auto_export_stem(13, 105, "") == "013"
    assert format_auto_export_stem(1, 9, "char-") == "char-01"

    src_dir = tmp_path / "rename_ds"
    src_dir.mkdir()
    _make_image(src_dir / "raw_alpha.png", (300, 300))
    _make_image(src_dir / "raw_beta.png", (300, 300))
    _make_image(src_dir / "raw_skip.png", (300, 300))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # Non-destructive per-image JSON rename (export_stem)
    assert client.put(
        "/api/state/raw_alpha.png",
        json=ImageEditState(export_stem="custom_hero", caption="1girl, hero").model_dump(),
    ).status_code == 200
    assert client.put(
        "/api/state/raw_beta.png",
        json=ImageEditState(caption="1boy, sidekick").model_dump(),
    ).status_code == 200
    assert client.put(
        "/api/state/raw_skip.png",
        json=ImageEditState(excluded=True, caption="ignored").model_dump(),
    ).status_code == 200

    single = client.post("/api/export/raw_alpha.png")
    assert single.status_code == 200
    assert (src_dir / "output" / "export" / "custom_hero.png").is_file()
    assert (src_dir / "output" / "export" / "custom_hero.txt").read_text(encoding="utf-8") == "1girl, hero"
    # Original source filename stays untouched
    assert (src_dir / "raw_alpha.png").is_file()

    # Persist project-level auto-rename preferences
    prefs = client.put(
        "/api/project/preferences",
        json={"export_auto_rename": True, "export_prefix": "test"},
    )
    assert prefs.status_code == 200
    reopened = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).json()
    assert reopened["export_auto_rename"] is True
    assert reopened["export_prefix"] == "test"

    # WebSocket batch export with auto_rename + prefix (2 active images -> test_01, test_02)
    with client.websocket_connect("/api/ws/export-all") as ws:
        ws.send_json({"names": None, "auto_rename": True, "rename_prefix": "test"})
        events = []
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] == "done":
                break
        assert events[-1]["exported_count"] == 2
        assert events[-1]["skipped_excluded"] == 1

    assert (src_dir / "output" / "export" / "test_01.png").is_file()
    assert (src_dir / "output" / "export" / "test_01.txt").read_text(encoding="utf-8") == "1girl, hero"
    assert (src_dir / "output" / "export" / "test_02.png").is_file()
    assert (src_dir / "output" / "export" / "test_02.txt").read_text(encoding="utf-8") == "1boy, sidekick"

    # Rescan preserves exported=True for auto-renamed files via exported_file
    rescanned = client.post("/api/workspace/rescan").json()
    by_name = {img["name"]: img["state"] for img in rescanned["images"]}
    assert by_name["raw_alpha.png"]["exported"] is True
    assert by_name["raw_alpha.png"]["exported_file"] == "export/test_01.png"

    # Deleting the exported file on disk makes rescan report exported=False
    (src_dir / "output" / "export" / "test_01.png").unlink()
    rescanned2 = client.post("/api/workspace/rescan").json()
    by_name2 = {img["name"]: img["state"] for img in rescanned2["images"]}
    assert by_name2["raw_alpha.png"]["exported"] is False
    assert by_name2["raw_alpha.png"]["exported_file"] is None


def test_chroma_key_color_adjust_and_background_upload(tmp_path: Path, monkeypatch):
    import settings_store
    from image_ops import ChromaKeySettings, ColorAdjustments, apply_visual_effects

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "dataset"
    src_dir.mkdir()

    # Create a green-screen image with a red square subject in the center
    gs = Image.new("RGB", (200, 200), (0, 255, 0))
    for x in range(70, 130):
        for y in range(70, 130):
            gs.putpixel((x, y), (200, 40, 40))
    gs_path = src_dir / "greenscreen.png"
    gs.save(gs_path, format="PNG")

    res = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert res.status_code == 200

    # Upload a blue background image
    bg_img = Image.new("RGB", (300, 200), (20, 60, 220))
    buf = io.BytesIO()
    bg_img.save(buf, format="PNG")
    bg_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    up = client.post("/api/backgrounds/upload", json={"filename": "sky.png", "data_base64": bg_b64})
    assert up.status_code == 200
    bg_rel = up.json()["path"]
    assert bg_rel.startswith(".bg_cache/")

    listed = client.get("/api/backgrounds")
    assert listed.status_code == 200
    assert any(b["path"] == bg_rel for b in listed.json()["backgrounds"])

    # Apply chroma-key with uploaded background + foreground-only exposure boost
    state = ImageEditState(
        chroma_key=ChromaKeySettings(
            enabled=True,
            key_color="#00ff00",
            similarity=0.25,
            smoothness=0.1,
            despill=0.5,
            bg_mode="image",
            bg_image=bg_rel,
            bg_blur=2.0,
        ),
        color_adjust=ColorAdjustments(
            exposure=0.5,
            contrast=0.1,
            gamma=1.1,
            apply_to="foreground",
        ),
        target_mp=None,
    )
    assert client.put("/api/state/greenscreen.png", json=state.model_dump()).status_code == 200

    # Verify visual effects directly: corner should now be blue (bg), center still reddish (fg)
    processed = apply_visual_effects(gs, state, output_dir=src_dir / "output")
    cr, cg, cb = processed.getpixel((5, 5))
    assert cb > 180 and cg < 100
    sr, sg, sb = processed.getpixel((100, 100))
    assert sr > 200 and sg < 100

    # Verify preview endpoint with apply_effects=true vs false
    prev_eff = client.get("/api/image/greenscreen.png?apply_effects=true")
    assert prev_eff.status_code == 200
    prev_raw = client.get("/api/image/greenscreen.png?apply_effects=false")
    assert prev_raw.status_code == 200
    assert prev_eff.content != prev_raw.content

    # Verify path traversal outside .bg_cache is ignored and falls back to bg_color
    outside_bg = src_dir / "secret.png"
    Image.new("RGB", (200, 200), (255, 255, 0)).save(outside_bg, format="PNG")
    traversal_state = state.model_copy(
        update={
            "chroma_key": state.chroma_key.model_copy(
                update={"bg_image": "../secret.png", "bg_color": "#102030"}
            )
        }
    )
    trav_processed = apply_visual_effects(gs, traversal_state, output_dir=src_dir / "output")
    tr, tg, tb = trav_processed.getpixel((5, 5))
    assert (tr, tg, tb) == (0x10, 0x20, 0x30)

    # Verify background zoom/pan/rotation fills exposed edges with bg_color
    xform_state = state.model_copy(
        update={
            "chroma_key": state.chroma_key.model_copy(
                update={
                    "bg_color": "#112233",
                    "bg_scale": 0.5,
                    "bg_offset_x": 0.25,
                    "bg_rotate": 45.0,
                    "bg_blur": 0.0,
                }
            )
        }
    )
    xform_processed = apply_visual_effects(gs, xform_state, output_dir=src_dir / "output")
    # Far left corner is exposed by panning right and zooming out
    assert xform_processed.getpixel((5, 5)) == (0x11, 0x22, 0x33)

    # Verify independent bg_color_adjust affects only the background, not the subject
    bg_relit_state = state.model_copy(
        update={
            "chroma_key": state.chroma_key.model_copy(
                update={
                    "bg_blur": 0.0,
                    "bg_color_adjust": ColorAdjustments(exposure=1.5),
                }
            )
        }
    )
    relit_processed = apply_visual_effects(gs, bg_relit_state, output_dir=src_dir / "output")
    assert relit_processed.getpixel((100, 100)) == processed.getpixel((100, 100))
    # Background blue/red channels should be brighter than before
    assert sum(relit_processed.getpixel((5, 5))) > sum(processed.getpixel((5, 5)))

    # Verify already-transparent RGBA image can swap background with chroma_key disabled
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for x in range(20, 44):
        for y in range(20, 44):
            # Intentionally green subject to prove chroma-key did NOT run
            rgba.putpixel((x, y), (0, 255, 0, 255))
    bg_only_state = ImageEditState(
        chroma_key=ChromaKeySettings(
            enabled=False,
            key_color="#00ff00",
            bg_enabled=True,
            bg_mode="color",
            bg_color="#123456",
        ),
        target_mp=None,
    )
    bg_only_out = apply_visual_effects(rgba, bg_only_state)
    assert bg_only_out.getpixel((2, 2)) == (0x12, 0x34, 0x56)
    assert bg_only_out.getpixel((32, 32)) == (0, 255, 0)

    # Verify legacy manifest {"enabled": True} backfills bg_enabled=True
    legacy_ck = ChromaKeySettings.model_validate({"enabled": True, "bg_mode": "color"})
    assert legacy_ck.bg_enabled is True
    # Verify explicit bg_enabled=False with enabled=True outputs transparent RGBA
    key_only_ck = ChromaKeySettings(enabled=True, bg_enabled=False, bg_mode="color")
    key_only_out = apply_visual_effects(gs, ImageEditState(chroma_key=key_only_ck, target_mp=None))
    assert key_only_out.mode == "RGBA"
    assert key_only_out.getpixel((5, 5))[3] == 0

    # Verify midtones adjustment lifts mid-gray strongly while leaving black/white anchored
    ramp = Image.new("RGB", (3, 1))
    ramp.putpixel((0, 0), (0, 0, 0))
    ramp.putpixel((1, 0), (128, 128, 128))
    ramp.putpixel((2, 0), (255, 255, 255))
    mid_out = apply_visual_effects(
        ramp, ImageEditState(color_adjust=ColorAdjustments(midtones=0.5), target_mp=None)
    )
    assert mid_out.getpixel((0, 0)) == (0, 0, 0)
    assert mid_out.getpixel((2, 0)) == (255, 255, 255)
    assert mid_out.getpixel((1, 0))[0] > 165

    # Delete background
    assert client.delete(f"/api/backgrounds/file/{bg_rel}").status_code == 409  # still in use
    del_res = client.delete(f"/api/backgrounds/file/{bg_rel}?force=true")
    assert del_res.status_code == 200


def test_remove_project_optional_file_cleanup(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "dataset"
    src_dir.mkdir()
    src_img = src_dir / "hero.png"
    _make_image(src_img, (256, 256))

    opened = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert opened.status_code == 200
    proj_file = opened.json()["project_file"]
    out_dir = Path(opened.json()["output_dir"])

    # Create manifest, caches, and an exported image/caption
    assert client.put("/api/state/hero.png", json=ImageEditState(caption="test").model_dump()).status_code == 200
    assert client.post("/api/export/hero.png").status_code == 200
    (out_dir / ".thumb_cache").mkdir(exist_ok=True)
    (out_dir / ".thumb_cache" / "abc.jpg").write_bytes(b"thumb")
    (out_dir / ".inpaint_cache").mkdir(exist_ok=True)
    (out_dir / ".bg_cache").mkdir(exist_ok=True)

    # 1. delete_files=False keeps app files
    r1 = client.post("/api/projects/remove", json={"project_file": proj_file, "delete_files": False})
    assert r1.status_code == 200
    assert r1.json()["deleted_files"] == []
    assert Path(proj_file).is_file()
    assert (out_dir / ".studio_manifest.json").is_file()

    # Re-add project and remove with delete_files=True
    opened2 = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert opened2.status_code == 200
    r2 = client.post("/api/projects/remove", json={"project_file": proj_file, "delete_files": True})
    assert r2.status_code == 200
    assert len(r2.json()["deleted_files"]) >= 4

    # App-specific files/caches are gone
    assert not (out_dir / "project.loraproj.json").exists()
    assert not (out_dir / ".studio_manifest.json").exists()
    assert not (out_dir / ".thumb_cache").exists()
    assert not (out_dir / ".inpaint_cache").exists()
    assert not (out_dir / ".bg_cache").exists()

    # Source image & exported image/caption remain untouched
    assert src_img.is_file()
    assert (out_dir / "export" / "hero.png").is_file()
    assert (out_dir / "export" / "hero.txt").is_file()


def test_dialog_picker_endpoints(monkeypatch):
    import main

    calls = []

    def fake_dialog(kind, title, initial_dir):
        calls.append((kind, title, initial_dir))
        return "G:/AI/datasets/sample" if kind == "folder" else "G:/AI/datasets/sample/output/project.loraproj.json"

    monkeypatch.setattr(main, "_open_native_dialog", fake_dialog)

    r_folder = client.post("/api/dialog/pick-folder", json={"title": "Pick Dataset", "initial_dir": "G:/AI"})
    assert r_folder.status_code == 200
    assert r_folder.json()["path"] == "G:/AI/datasets/sample"

    r_file = client.post("/api/dialog/pick-file", json={"title": "Pick Project"})
    assert r_file.status_code == 200
    assert r_file.json()["path"].endswith("project.loraproj.json")

    assert calls[0] == ("folder", "Pick Dataset", "G:/AI")
    assert calls[1] == ("file", "Pick Project", None)


def test_security_hardening(tmp_path: Path, monkeypatch):
    import main
    import settings_store
    from image_ops import ChromaKeySettings

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")

    parent_dir = tmp_path / "root"
    src_dir = parent_dir / "dataset"
    src_dir.mkdir(parents=True)
    _make_image(src_dir / "hero.png", (120, 120), color=(200, 30, 30))

    # 1. Ancestor output_dir is rejected
    bad_out = client.post(
        "/api/workspace/open",
        json={"workspace_dir": str(src_dir), "output_dir": str(parent_dir)},
    )
    assert bad_out.status_code == 400

    # Open workspace normally
    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

    # 2. CORS blocks external origins and allows local origins
    evil = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert evil.status_code == 200
    assert "access-control-allow-origin" not in evil.headers

    local = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8000"})
    assert local.status_code == 200
    assert local.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

    # 3. inpainted_file path traversal cannot read or delete outside .inpaint_cache
    canary = tmp_path / "canary.png"
    _make_image(canary, (120, 120), color=(0, 0, 255))
    rel_escape = "../../canary.png"
    put_res = client.put(
        "/api/state/hero.png",
        json=ImageEditState(inpainted_file=rel_escape, target_mp=None).model_dump(),
    )
    assert put_res.status_code == 200
    assert put_res.json()["state"]["inpainted_file"] is None
    # A hand-edited manifest could still contain one
    main.session.states["hero.png"].inpainted_file = rel_escape

    # Serving /api/image ignores escaped inpainted_file and serves the red source image
    img_res = client.get("/api/image/hero.png?apply_effects=false")
    assert img_res.status_code == 200
    served = Image.open(io.BytesIO(img_res.content)).convert("RGB")
    sr, _, sb = served.getpixel((60, 60))
    assert sr > 150 and sb < 80

    # Exporting ignores escaped inpainted_file
    exp_res = client.post("/api/export/hero.png")
    assert exp_res.status_code == 200
    exported_img = Image.open(exp_res.json()["output_image"]).convert("RGB")
    er, _, eb = exported_img.getpixel((60, 60))
    assert er > 150 and eb < 80

    # DELETE /api/inpaint clears state without deleting canary outside .inpaint_cache
    del_res = client.delete("/api/inpaint/hero.png")
    assert del_res.status_code == 200
    assert del_res.json()["state"]["inpainted_file"] is None
    assert canary.is_file()

    # 4. Upload payload limits return 413
    monkeypatch.setattr(main, "_MAX_UPLOAD_BYTES", 32)
    oversized = base64.b64encode(b"x" * 64).decode("ascii")
    bg_413 = client.post("/api/backgrounds/upload", json={"filename": "big.png", "data_base64": oversized})
    assert bg_413.status_code == 413
    inp_413 = client.post("/api/inpaint/hero.png", json={"mask_png_base64": oversized})
    assert inp_413.status_code == 413

    # 5. /api/preview renders custom replacement backgrounds (output_dir wired)
    monkeypatch.setattr(main, "_MAX_UPLOAD_BYTES", 50 * 1024 * 1024)
    gs = Image.new("RGB", (120, 120), (0, 255, 0))
    gs.save(src_dir / "hero.png", format="PNG")
    bg_buf = io.BytesIO()
    Image.new("RGB", (120, 120), (20, 40, 230)).save(bg_buf, format="PNG")
    bg_b64 = base64.b64encode(bg_buf.getvalue()).decode("ascii")
    bg_rel = client.post("/api/backgrounds/upload", json={"filename": "blue.png", "data_base64": bg_b64}).json()["path"]
    assert client.put(
        "/api/state/hero.png",
        json=ImageEditState(
            chroma_key=ChromaKeySettings(enabled=True, bg_enabled=True, bg_mode="image", bg_image=bg_rel),
            target_mp=None,
        ).model_dump(),
    ).status_code == 200
    prev = client.get("/api/preview/hero.png?max_size=128")
    assert prev.status_code == 200
    prev_img = Image.open(io.BytesIO(prev.content)).convert("RGB")
    pr, pg, pb = prev_img.getpixel((60, 60))
    assert pb > 180 and pg < 80


def test_delete_image_to_trash_and_prune_orphans(tmp_path: Path, monkeypatch):
    import main
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")

    trashed: list[Path] = []

    def fake_trash(p: Path) -> None:
        trashed.append(p)
        p.unlink()

    monkeypatch.setattr(main, "_move_to_trash", fake_trash)

    src_dir = tmp_path / "ds_del"
    src_dir.mkdir()
    _make_image(src_dir / "keep.png", (120, 120), color=(20, 180, 20))
    _make_image(src_dir / "trash_me.png", (120, 120), color=(180, 20, 20))
    _make_image(src_dir / "external_del.png", (120, 120), color=(20, 20, 180))
    outside = tmp_path / "outside.png"
    _make_image(outside, (100, 100))

    opened = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert opened.status_code == 200
    assert opened.json()["orphan_count"] == 0

    out_dir = src_dir / "output"
    (out_dir / ".inpaint_cache").mkdir(parents=True, exist_ok=True)
    _make_image(out_dir / ".inpaint_cache" / "trash_me.png", (120, 120))
    _make_image(out_dir / ".inpaint_cache" / "external_del.png", (120, 120))
    _make_image(out_dir / ".inpaint_cache" / "stray_unreferenced.png", (120, 120))

    for name in ("keep.png", "trash_me.png", "external_del.png"):
        inp = f".inpaint_cache/{name}" if name != "keep.png" else None
        assert client.put(
            f"/api/state/{name}",
            json=ImageEditState(caption="1girl, test", target_mp=None).model_dump(),
        ).status_code == 200
        main.session.states[name].inpainted_file = inp  # server-managed: PUT cannot set it
        assert client.post(f"/api/export/{name}").status_code == 200

    # 1. Path traversal delete is rejected
    assert client.delete("/api/image/%2e%2e/%2e%2e/outside.png").status_code == 404
    assert outside.is_file()

    # 2. DELETE /api/image/{name} trashes source and cleans manifest + inpaint + export + sidecar
    del_res = client.delete("/api/image/trash_me.png")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] == "trash_me.png"
    assert trashed == [src_dir / "trash_me.png", (out_dir / ".inpaint_cache" / "trash_me.png").resolve()]
    assert not (src_dir / "trash_me.png").exists()
    assert not (out_dir / ".inpaint_cache" / "trash_me.png").exists()
    assert not (out_dir / "export" / "trash_me.png").exists()
    assert not (out_dir / "export" / "trash_me.txt").exists()

    # 3. External deletion -> rescan reports orphan_count == 1; bulk tag edits skip orphan
    (src_dir / "external_del.png").unlink()
    rescan1 = client.post("/api/workspace/rescan")
    assert rescan1.status_code == 200
    assert rescan1.json()["orphan_count"] == 1

    bulk_tag = client.post("/api/captions/bulk-edit", json={"action": "add_suffix", "tags": ["solo"]})
    assert bulk_tag.status_code == 200
    assert list(bulk_tag.json()["captions"].keys()) == ["keep.png"]

    # 4. Prune orphans removes manifest entry, inpaint cache, stray cache, and exported files
    pruned = client.post("/api/project/prune-orphans", json={"delete_exports": True})
    assert pruned.status_code == 200
    pdata = pruned.json()
    assert pdata["pruned_count"] == 1
    assert pdata["pruned_entries"] == ["external_del.png"]
    assert not (out_dir / ".inpaint_cache" / "external_del.png").exists()
    assert not (out_dir / ".inpaint_cache" / "stray_unreferenced.png").exists()
    assert not (out_dir / "export" / "external_del.png").exists()
    assert not (out_dir / "export" / "external_del.txt").exists()

    # Live file and its exports stay intact
    assert (src_dir / "keep.png").is_file()
    assert (out_dir / "export" / "keep.png").is_file()
    assert (out_dir / "export" / "keep.txt").is_file()

    # Subsequent rescan shows 0 orphans
    rescan2 = client.post("/api/workspace/rescan")
    assert rescan2.status_code == 200
    assert rescan2.json()["orphan_count"] == 0



def test_mcp_visual_effects_backgrounds_and_export(tmp_path: Path, monkeypatch):
    import json as _json

    import settings_store
    from mcp_server import HttpStudioBackend

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "mcp_fx_ds"
    src_dir.mkdir()
    # Green-screen image with red center subject + a second active image + an excluded image
    gs = Image.new("RGB", (200, 200), (0, 255, 0))
    for x in range(70, 130):
        for y in range(70, 130):
            gs.putpixel((x, y), (200, 40, 40))
    gs.save(src_dir / "hero.png", format="PNG")
    _make_image(src_dir / "second.png", (200, 200), color=(0, 255, 0))
    _make_image(src_dir / "skip.png", (200, 200), color=(0, 255, 0))

    bg_src = tmp_path / "studio_blue.png"
    Image.new("RGB", (200, 200), (20, 50, 230)).save(bg_src, format="PNG")

    mcp_headers = {
        "Accept": "application/json, text/event-stream",
        "Host": "127.0.0.1:8000",
    }

    with TestClient(app, base_url=BASE_URL) as tc:
        r_list = tc.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers=mcp_headers,
        )
        assert r_list.status_code == 200
        tool_names = {t["name"] for t in r_list.json()["result"]["tools"]}
        assert {
            "inspect_images",
            "list_backgrounds",
            "add_background_from_file",
            "update_visual_effects",
            "bulk_update_visual_effects",
            "export_images",
        }.issubset(tool_names)

        # Open workspace and seed caption/rotation + excluded flag
        assert tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "open_workspace", "arguments": {"workspace_dir": str(src_dir)}},
            },
            headers=mcp_headers,
        ).status_code == 200

        assert tc.put(
            "/api/state/hero.png",
            json=ImageEditState(rotate90=90, caption="1girl, studio", target_mp=None).model_dump(),
        ).status_code == 200
        assert tc.put(
            "/api/state/skip.png",
            json=ImageEditState(excluded=True, target_mp=None).model_dump(),
        ).status_code == 200

        # Import a background file via MCP and list backgrounds
        r_add_bg = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "add_background_from_file", "arguments": {"file_path": str(bg_src)}},
            },
            headers=mcp_headers,
        )
        assert r_add_bg.status_code == 200
        bg_info = _json.loads(r_add_bg.json()["result"]["content"][0]["text"])
        bg_rel = bg_info["path"]
        assert bg_rel.startswith(".bg_cache/")

        r_bgs = tc.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_backgrounds", "arguments": {}}},
            headers=mcp_headers,
        )
        assert any(b["path"] == bg_rel for b in _json.loads(r_bgs.json()["result"]["content"][0]["text"])["backgrounds"])

        # Update visual effects (chroma key + image BG + relighting + bg_color_adjust)
        r_fx = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "update_visual_effects",
                    "arguments": {
                        "name": "hero.png",
                        "color_adjust": {"exposure": 0.4, "midtones": 0.2, "apply_to": "foreground"},
                        "chroma_key": {
                            "enabled": True,
                            "key_color": "#00ff00",
                            "bg_enabled": True,
                            "bg_mode": "image",
                            "bg_image": bg_rel,
                            "bg_scale": 1.2,
                            "bg_blur": 1.5,
                        },
                        "bg_color_adjust": {"temperature": -0.1},
                    },
                },
            },
            headers=mcp_headers,
        )
        assert r_fx.status_code == 200
        assert r_fx.json()["result"]["isError"] is False

        # Inspect with apply_effects=True -> corner is blue, metadata has full effects & untouched caption/rotate90
        r_insp_eff = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "inspect_image", "arguments": {"name": "hero.png", "max_size": 200, "apply_effects": True}},
            },
            headers=mcp_headers,
        )
        blocks_eff = r_insp_eff.json()["result"]["content"]
        meta_eff = _json.loads(blocks_eff[0]["text"])
        assert meta_eff["caption"] == "1girl, studio"
        assert meta_eff["rotate90"] == 90
        assert meta_eff["has_chroma_key"] is True
        assert meta_eff["has_bg_replacement"] is True
        assert meta_eff["has_color_adjust"] is True
        assert meta_eff["chroma_key"]["bg_image"] == bg_rel
        assert meta_eff["chroma_key"]["bg_color_adjust"]["temperature"] == -0.1
        assert meta_eff["color_adjust"]["midtones"] == 0.2
        img_eff = Image.open(io.BytesIO(base64.b64decode(blocks_eff[1]["data"]))).convert("RGB")
        er, eg, eb = img_eff.getpixel((10, 10))
        assert eb > 160 and eg < 100

        # Inspect with apply_effects=False -> corner is original green
        r_insp_raw = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "inspect_image", "arguments": {"name": "hero.png", "max_size": 200, "apply_effects": False}},
            },
            headers=mcp_headers,
        )
        blocks_raw = r_insp_raw.json()["result"]["content"]
        img_raw = Image.open(io.BytesIO(base64.b64decode(blocks_raw[1]["data"]))).convert("RGB")
        rr, rg, rb = img_raw.getpixel((10, 10))
        assert rg > 180 and rb < 80

        # Inspect with compare_original=True -> returns meta + raw (green) + edited (blue) in one call
        r_cmp = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 71,
                "method": "tools/call",
                "params": {"name": "inspect_image", "arguments": {"name": "hero.png", "max_size": 200, "compare_original": True}},
            },
            headers=mcp_headers,
        )
        cmp_blocks = r_cmp.json()["result"]["content"]
        assert len(cmp_blocks) == 5
        assert cmp_blocks[2]["type"] == "image" and cmp_blocks[4]["type"] == "image"
        cmp_orig = Image.open(io.BytesIO(base64.b64decode(cmp_blocks[2]["data"]))).convert("RGB")
        cmp_edit = Image.open(io.BytesIO(base64.b64decode(cmp_blocks[4]["data"]))).convert("RGB")
        assert cmp_orig.getpixel((10, 10))[1] > 180
        assert cmp_edit.getpixel((10, 10))[2] > 160

        # Batch inspect_images returns interleaved meta + image blocks, and enforces max 8 cap
        r_batch = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 72,
                "method": "tools/call",
                "params": {"name": "inspect_images", "arguments": {"names": ["hero.png", "second.png"], "max_size": 200}},
            },
            headers=mcp_headers,
        )
        batch_blocks = r_batch.json()["result"]["content"]
        assert len(batch_blocks) == 4
        assert _json.loads(batch_blocks[0]["text"])["name"] == "hero.png"
        assert batch_blocks[1]["type"] == "image"
        assert _json.loads(batch_blocks[2]["text"])["name"] == "second.png"
        assert batch_blocks[3]["type"] == "image"

        r_batch_over = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 73,
                "method": "tools/call",
                "params": {"name": "inspect_images", "arguments": {"names": ["hero.png"] * 9}},
            },
            headers=mcp_headers,
        )
        assert r_batch_over.json()["result"]["isError"] is True

        # Bulk update visual effects applies to active images only (not excluded skip.png)
        r_bulk = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "bulk_update_visual_effects",
                    "arguments": {"chroma_key": {"enabled": True, "bg_enabled": True, "bg_mode": "color", "bg_color": "#ffffff"}},
                },
            },
            headers=mcp_headers,
        )
        bulk_data = _json.loads(r_bulk.json()["result"]["content"][0]["text"])
        assert bulk_data["updated_count"] == 2
        assert "skip.png" not in bulk_data["updated_images"]

        # Export via MCP
        r_exp = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "export_images", "arguments": {"names": ["hero.png"]}},
            },
            headers=mcp_headers,
        )
        exp_data = _json.loads(r_exp.json()["result"]["content"][0]["text"])
        assert exp_data["exported_count"] == 1
        assert (src_dir / "output" / "export" / "hero.png").is_file()

        # REST validation guards: path traversal in bg_image -> 400; out-of-range exposure -> 422
        bad_bg = tc.patch("/api/effects/hero.png", json={"chroma_key": {"bg_image": "../../studio_blue.png"}})
        assert bad_bg.status_code == 400
        bad_val = tc.patch("/api/effects/hero.png", json={"color_adjust": {"exposure": 99.0}})
        assert bad_val.status_code == 422

        # Stdio HttpStudioBackend bridge round-trip
        bridge = HttpStudioBackend(base_url=BASE_URL)
        monkeypatch.setattr(bridge, "_request", lambda method, path, **kw: tc.request(method, path, **kw))
        assert len(bridge.list_backgrounds()["backgrounds"]) >= 1
        added = bridge.add_background_from_file(str(bg_src))
        assert added["path"].startswith(".bg_cache/")
        patched = bridge.patch_visual_effects("second.png", color_adjust={"temperature": 0.25})
        assert patched["color_adjust"]["temperature"] == 0.25
        bulk_res = bridge.bulk_update_visual_effects(names=["second.png"], reset_color=True)
        assert bulk_res["updated_count"] == 1
        exp_res = bridge.export_images(names=["second.png"])
        assert exp_res["exported_count"] == 1


def test_mcp_transform_controls(tmp_path: Path, monkeypatch):
    import json as _json

    import settings_store
    from mcp_server import HttpStudioBackend

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "mcp_xf_ds"
    (src_dir / "sub").mkdir(parents=True)
    _make_image(src_dir / "hero.png", (400, 200), color=(20, 120, 220))
    _make_image(src_dir / "sub" / "nested.png", (200, 200), color=(80, 180, 90))

    mcp_headers = {
        "Accept": "application/json, text/event-stream",
        "Host": "127.0.0.1:8000",
    }

    with TestClient(app, base_url=BASE_URL) as tc:
        r_list = tc.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers=mcp_headers,
        )
        assert r_list.status_code == 200
        tool_names = {t["name"] for t in r_list.json()["result"]["tools"]}
        assert "update_image_transform" in tool_names

        assert tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "open_workspace", "arguments": {"workspace_dir": str(src_dir)}},
            },
            headers=mcp_headers,
        ).status_code == 200

        # Seed caption & color_adjust to verify transform edits preserve them
        assert tc.put(
            "/api/state/hero.png",
            json=ImageEditState(caption="1girl, portrait", target_mp=None).model_dump(),
        ).status_code == 200
        assert tc.patch(
            "/api/effects/hero.png",
            json={"color_adjust": {"exposure": 0.3}},
        ).status_code == 200

        # Rotate, flip, straighten, and crop via MCP
        r_xf = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "update_image_transform",
                    "arguments": {
                        "name": "hero.png",
                        "rotate90": 90,
                        "flip_h": True,
                        "flip_v": False,
                        "straighten": 2.5,
                        "crop": {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6},
                    },
                },
            },
            headers=mcp_headers,
        )
        assert r_xf.status_code == 200
        xf_data = _json.loads(r_xf.json()["result"]["content"][0]["text"])
        assert xf_data["rotate90"] == 90
        assert xf_data["flip_h"] is True
        assert xf_data["flip_v"] is False
        assert xf_data["straighten"] == 2.5
        assert xf_data["crop"] == {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6}

        # inspect_image exposes crop/straighten and preserves caption & color_adjust
        r_info = tc.get("/api/image-info/hero.png")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["caption"] == "1girl, portrait"
        assert info["color_adjust"]["exposure"] == 0.3
        assert info["has_crop"] is True
        assert info["crop"] == {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6}
        assert info["straighten"] == 2.5
        assert info["rotate90"] == 90
        assert info["flip_h"] is True

        # Preview dimensions reflect rotate90 (400x200 -> 200x400) then crop (0.5x0.6 -> 100x240)
        from io import BytesIO

        r_prev = tc.get("/api/preview/hero.png", params={"max_size": 1024})
        assert r_prev.status_code == 200
        with Image.open(BytesIO(r_prev.content)) as prev_img:
            assert prev_img.size == (100, 240)

        # exported flag: no-op preserves exported=True, real edit flips exported=False
        assert tc.post("/api/export/hero.png").status_code == 200
        assert tc.get("/api/image-info/hero.png").json()["exported"] is True
        assert tc.patch("/api/transform/hero.png", json={"rotate90": 90}).status_code == 200
        assert tc.get("/api/image-info/hero.png").json()["exported"] is True
        assert tc.patch("/api/transform/hero.png", json={"flip_v": True}).status_code == 200
        assert tc.get("/api/image-info/hero.png").json()["exported"] is False

        # clear_crop keeps orientation
        r_clear = tc.patch("/api/transform/hero.png", json={"clear_crop": True})
        assert r_clear.status_code == 200
        assert r_clear.json()["crop"] is None
        assert r_clear.json()["rotate90"] == 90

        # Validation guards -> 422
        assert tc.patch("/api/transform/hero.png", json={"crop": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.5}}).status_code == 422
        assert tc.patch("/api/transform/hero.png", json={"crop": {"x": 0.8, "y": 0.0, "width": 0.5, "height": 0.5}}).status_code == 422
        assert tc.patch("/api/transform/hero.png", json={"crop": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}}).status_code == 422
        assert tc.patch("/api/transform/hero.png", json={"crop": {"x": 0.2}}).status_code == 422
        assert tc.patch(
            "/api/transform/hero.png",
            json={"clear_crop": True, "crop": {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5}},
        ).status_code == 422
        assert tc.patch("/api/transform/hero.png", json={"rotate90": 45}).status_code == 422
        assert tc.patch("/api/transform/hero.png", json={"straighten": 46.0}).status_code == 422

        # Missing / traversal path -> rejected
        assert tc.patch("/api/transform/missing.png", json={"flip_h": True}).status_code == 404
        assert tc.patch("/api/transform/%2e%2e/hero.png", json={"flip_h": True}).status_code in (400, 403, 404)

        # Invalid crop via /mcp surfaces error
        r_bad_mcp = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "update_image_transform",
                    "arguments": {
                        "name": "hero.png",
                        "crop": {"x": 0.8, "y": 0.0, "width": 0.5, "height": 0.5},
                    },
                },
            },
            headers=mcp_headers,
        )
        assert r_bad_mcp.status_code == 200
        assert r_bad_mcp.json()["result"]["isError"] is True

        # Stdio HttpStudioBackend bridge round-trip + subfolder + reset_transform combined with rotate90
        bridge = HttpStudioBackend(base_url=BASE_URL)
        monkeypatch.setattr(bridge, "_request", lambda method, path, **kw: tc.request(method, path, **kw))
        sub_res = bridge.patch_transform("sub/nested.png", flip_h=True)
        assert sub_res["flip_h"] is True
        reset = bridge.patch_transform("hero.png", reset_transform=True, rotate90=180)
        assert reset == {
            "name": "hero.png",
            "crop": None,
            "rotate90": 180,
            "straighten": 0.0,
            "flip_h": False,
            "flip_v": False,
            "target_mp": None,
            "round_to": 64,
        }


def test_export_modes_all_images_and_tags(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "modes_ds"
    src_dir.mkdir()
    Image.new("RGB", (64, 64), (20, 80, 140)).save(src_dir / "a.png")
    Image.new("RGB", (64, 64), (140, 80, 20)).save(src_dir / "b.png")

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200
    assert client.patch("/api/caption/a.png", json={"caption": "1girl, smile"}).status_code == 200

    export_root = src_dir / "output" / "export"

    # 1. mode="tags" writes only .txt for captioned images, skips images, leaves exported=False
    r_tags = client.post("/api/export-all", json={"mode": "tags"}).json()
    assert r_tags["mode"] == "tags"
    assert r_tags["exported_count"] == 1
    assert (export_root / "a.txt").read_text(encoding="utf-8") == "1girl, smile"
    assert not (export_root / "a.png").exists()
    assert not (export_root / "b.txt").exists()
    assert client.get("/api/image-info/a.png").json()["exported"] is False

    # 2. mode="images" writes only images without overwriting existing .txt
    assert client.patch("/api/caption/a.png", json={"caption": "1girl, updated"}).status_code == 200
    r_imgs = client.post("/api/export-all", json={"mode": "images"}).json()
    assert r_imgs["mode"] == "images"
    assert r_imgs["exported_count"] == 2
    assert (export_root / "a.png").is_file()
    assert (export_root / "b.png").is_file()
    assert (export_root / "a.txt").read_text(encoding="utf-8") == "1girl, smile"
    assert client.get("/api/image-info/a.png").json()["exported"] is True

    # 3. WebSocket mode="tags" updates .txt without touching exported image mtime/content
    (export_root / "a.png").write_bytes(b"SENTINEL")
    with client.websocket_connect("/api/ws/export-all") as ws:
        ws.send_json({"mode": "tags"})
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] in ("done", "error"):
                break
        assert events[-1]["type"] == "done"
        assert events[-1]["mode"] == "tags"
        assert events[-1]["exported_count"] == 1
    assert (export_root / "a.txt").read_text(encoding="utf-8") == "1girl, updated"
    assert (export_root / "a.png").read_bytes() == b"SENTINEL"

    # 4. mode="all" re-exports both cleanly
    r_all = client.post("/api/export-all", json={"mode": "all"}).json()
    assert r_all["mode"] == "all"
    assert r_all["exported_count"] == 2
    assert (export_root / "a.png").read_bytes() != b"SENTINEL"
    assert (export_root / "a.txt").read_text(encoding="utf-8") == "1girl, updated"


def test_training_mask_lifecycle_transforms_export_and_cleanup(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "mask_ds"
    src_dir.mkdir()
    # Create a green-screen image with a centered red square so chroma-key mask is testable
    im = Image.new("RGB", (400, 200), (0, 255, 0))
    for x in range(150, 250):
        for y in range(50, 150):
            im.putpixel((x, y), (220, 40, 40))
    im.save(src_dir / "hero.png", format="PNG")
    _make_image(src_dir / "plain.png", (400, 200), color=(100, 100, 100))

    # Set default mask suffix in global settings before opening workspace
    res = client.put(
        "/api/settings",
        json={
            "banned_tags": [],
            "auto_filter_banned": True,
            "default_target_mp": 0.25,
            "default_round_to": 64,
            "default_output_format": "jpg",
            "default_upscaler": "lanczos",
            "default_mask_suffix": "-trainmask",
        },
    )
    assert res.status_code == 200
    assert res.json()["default_mask_suffix"] == "-trainmask"

    opened = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).json()
    assert opened["export_mask_suffix"] == "-trainmask"
    proj_file = opened["project_file"]

    # Override project-level mask suffix
    pref = client.put("/api/project/preferences", json={"export_mask_suffix": "_lossmask"}).json()
    assert pref["export_mask_suffix"] == "_lossmask"

    # Rotate 90 clockwise (400x200 -> 200x400) and crop top half
    assert (
        client.patch(
            "/api/transform/hero.png",
            json={"rotate90": 90, "crop": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 0.5}},
        ).status_code
        == 200
    )

    # Create grayscale mask via shapes in post_crop space (bottom-right quadrant of cropped frame = 50% weight, top-left = 0%)
    r_shapes = client.post(
        "/api/mask/hero.png/shapes",
        json={
            "base": "white",
            "space": "post_crop",
            "mask_feather": 2.0,
            "shapes": [
                {"type": "rect", "x": 0.0, "y": 0.0, "width": 0.5, "height": 0.5, "weight": 0.0},
                {"type": "rect", "x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5, "weight": 0.5},
            ],
        },
    )
    assert r_shapes.status_code == 200
    body = r_shapes.json()
    assert body["state"]["mask_file"] == ".mask_cache/hero.png.png"
    assert body["state"]["mask_feather"] == 2.0
    assert 0.0 < body["stats"]["excluded_fraction"] < 0.5

    # GET /api/mask returns post-orientation grayscale PNG (200x400)
    r_get = client.get("/api/mask/hero.png")
    assert r_get.status_code == 200
    assert r_get.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(r_get.content)) as m_img:
        assert m_img.mode == "L"
        assert m_img.size == (200, 400)
        # Top-left quadrant of cropped top half -> (50, 50) should be black (0)
        assert m_img.getpixel((50, 50)) < 10
        # Bottom-right quadrant of cropped top half -> (150, 150) should be ~128 (50%)
        assert 115 <= m_img.getpixel((150, 150)) <= 140
        # Top-right quadrant -> (150, 50) should be white (255)
        assert m_img.getpixel((150, 50)) > 245

    # Export all: hero gets .jpg + lossless _lossmask.png with matching dimensions; plain gets no mask
    r_exp = client.post("/api/export-all", json={"mode": "all"}).json()
    assert r_exp["exported_count"] == 2
    assert r_exp["masks_exported"] == 1
    assert r_exp["mask_suffix"] == "_lossmask"
    export_root = src_dir / "output" / "export"
    hero_img_path = export_root / "hero.jpg"
    hero_mask_path = export_root / "hero_lossmask.png"
    assert hero_img_path.is_file()
    assert hero_mask_path.is_file()
    assert not (export_root / "plain_lossmask.png").exists()

    with Image.open(hero_img_path) as exp_im, Image.open(hero_mask_path) as exp_mask:
        assert exp_mask.mode == "L"
        assert exp_mask.size == exp_im.size
        mw, mh = exp_mask.size
        # Verify alignment after crop + resize
        assert exp_mask.getpixel((mw // 4, mh // 4)) < 20
        assert 105 <= exp_mask.getpixel((mw * 3 // 4, mh * 3 // 4)) <= 150
        assert exp_mask.getpixel((mw * 3 // 4, mh // 4)) > 235

    # mode="masks" exports only masks (with custom override suffix)
    r_masks = client.post("/api/export-all", json={"mode": "masks", "mask_suffix": "_m"}).json()
    assert r_masks["exported_count"] == 1
    assert r_masks["masks_exported"] == 1
    assert (export_root / "hero_m.png").is_file()
    assert not (export_root / "plain_m.png").exists()

    # Generate mask from chroma key (green screen -> center red square is white, corners are black)
    assert (
        client.patch(
            "/api/effects/hero.png",
            json={"chroma_key": {"enabled": True, "key_color": "#00ff00", "similarity": 0.28}},
        ).status_code
        == 200
    )
    r_ck = client.post("/api/mask/hero.png/from-chroma-key")
    assert r_ck.status_code == 200
    with Image.open(src_dir / "output" / ".mask_cache" / "hero.png.png") as ck_mask:
        assert ck_mask.size == (400, 200)
        assert ck_mask.getpixel((200, 100)) > 240  # foreground red square
        assert ck_mask.getpixel((10, 10)) < 15     # green backdrop

    # Verify workspace filter has_mask=True/False
    w_masked = client.get("/api/workspace", params={"has_mask": True}).json()
    assert [i["name"] for i in w_masked["images"]] == ["hero.png"]
    assert w_masked["images"][0]["has_mask"] is True
    w_unmasked = client.get("/api/workspace", params={"has_mask": False}).json()
    assert [i["name"] for i in w_unmasked["images"]] == ["plain.png"]

    # Preview with show_mask=True renders without error and differs from show_mask=False
    p_plain = client.get("/api/preview/hero.png", params={"show_mask": False}).content
    p_masked = client.get("/api/preview/hero.png", params={"show_mask": True}).content
    assert p_plain != p_masked

    # Delete mask via API
    r_del = client.delete("/api/mask/hero.png")
    assert r_del.status_code == 200
    assert r_del.json()["state"]["mask_file"] is None
    assert not (src_dir / "output" / ".mask_cache" / "hero.png.png").exists()

    # Recreate a mask, then verify remove_recent_project(delete_files=True) cleans .mask_cache/
    assert (
        client.post(
            "/api/mask/hero.png/shapes",
            json={"base": "black", "shapes": [{"type": "ellipse", "cx": 0.5, "cy": 0.5, "rx": 0.3, "ry": 0.3, "weight": 1.0}]},
        ).status_code
        == 200
    )
    assert (src_dir / "output" / ".mask_cache").is_dir()
    removed = client.post(
        "/api/projects/remove",
        json={"project_file": proj_file, "delete_files": True},
    ).json()
    assert not (src_dir / "output" / ".mask_cache").exists()
    assert any(".mask_cache" in p for p in removed["deleted_files"])
    # Exports and source images remain untouched
    assert (src_dir / "hero.png").is_file()
    assert (export_root / "hero_m.png").is_file()


def test_mcp_training_mask_tools_and_stdio_bridge(tmp_path: Path, monkeypatch):
    import json as _json
    import settings_store
    from mcp_server import HttpStudioBackend

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "mcp_mask_ds"
    src_dir.mkdir()
    _make_image(src_dir / "char.png", (300, 300), color=(60, 100, 180))
    # External grayscale mask PNG on disk (left half white, right half black)
    ext_mask_path = tmp_path / "ext_mask.png"
    ext_m = Image.new("L", (300, 300), 0)
    for x in range(150):
        for y in range(300):
            ext_m.putpixel((x, y), 255)
    ext_m.save(ext_mask_path, format="PNG")

    mcp_headers = {"Accept": "application/json, text/event-stream"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as tc:
        assert tc.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200

        # Author mask via MCP update_training_mask using polygon + stroke primitives
        r_tool = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "update_training_mask",
                    "arguments": {
                        "name": "char.png",
                        "base": "white",
                        "mask_feather": 1.5,
                        "shapes": [
                            {
                                "type": "polygon",
                                "points": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
                                "weight": 0.0,
                            },
                            {
                                "type": "stroke",
                                "points": [[0.6, 0.6], [0.9, 0.9]],
                                "width": 0.1,
                                "weight": 0.5,
                            },
                        ],
                    },
                },
            },
            headers=mcp_headers,
        )
        assert r_tool.status_code == 200
        res_payload = r_tool.json()["result"]
        assert res_payload.get("isError") is not True
        tool_data = res_payload.get("structuredContent") or _json.loads(res_payload["content"][0]["text"])
        assert tool_data["state"]["mask_file"] == ".mask_cache/char.png.png"
        assert tool_data["state"]["mask_feather"] == 1.5
        assert tool_data["stats"]["excluded_fraction"] > 0.2

        # Inspect image with show_mask=True returns mask_stats + JPEG overlay
        r_insp = tc.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "inspect_image",
                    "arguments": {"name": "char.png", "show_mask": True, "max_size": 256},
                },
            },
            headers=mcp_headers,
        )
        assert r_insp.status_code == 200
        blocks = r_insp.json()["result"]["content"]
        meta = _json.loads(blocks[0]["text"])
        assert meta["has_mask"] is True
        assert "mask_stats" in meta
        assert blocks[1]["type"] == "image"

        # Stdio HttpStudioBackend bridge: import file_path in source space, export masks, then clear
        bridge = HttpStudioBackend(base_url=BASE_URL)
        monkeypatch.setattr(bridge, "_request", lambda method, path, **kw: tc.request(method, path, **kw))
        imp = bridge.update_training_mask("char.png", file_path=str(ext_mask_path), space="source")
        assert abs(imp["stats"]["included_fraction"] - 0.5) < 0.02

        exp = bridge.export_images(mode="masks", mask_suffix="_seg")
        assert exp["masks_exported"] == 1
        assert (src_dir / "output" / "export" / "char_seg.png").is_file()

        cleared = bridge.update_training_mask("char.png", clear=True)
        assert cleared["state"]["mask_file"] is None


def test_training_mask_review_regressions(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "reg_ds"
    src_dir.mkdir()
    _make_image(src_dir / "same.png", (200, 200), color=(20, 40, 200))
    Image.new("RGB", (200, 200), (200, 40, 20)).save(src_dir / "same.jpg", format="JPEG")
    _make_image(src_dir / "hero.png", (200, 200), color=(40, 180, 40))
    _make_image(src_dir / "hero_mask.png", (200, 200), color=(220, 220, 40))

    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200
    export_root = src_dir / "output" / "export"

    # #7: same.png and same.jpg get distinct .mask_cache files and never overwrite each other
    r_png = client.post(
        "/api/mask/same.png/shapes",
        json={"base": "white", "shapes": [{"type": "rect", "x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0, "weight": 0.0}]},
    )
    r_jpg = client.post(
        "/api/mask/same.jpg/shapes",
        json={"base": "black", "shapes": [{"type": "rect", "x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0, "weight": 1.0}]},
    )
    assert r_png.status_code == 200 and r_jpg.status_code == 200
    assert r_png.json()["state"]["mask_file"] == ".mask_cache/same.png.png"
    assert r_jpg.json()["state"]["mask_file"] == ".mask_cache/same.jpg.png"
    with Image.open(io.BytesIO(client.get("/api/mask/same.png").content)) as m_png:
        assert m_png.getpixel((25, 100)) < 10 and m_png.getpixel((175, 100)) > 245
    with Image.open(io.BytesIO(client.get("/api/mask/same.jpg").content)) as m_jpg:
        assert m_jpg.getpixel((25, 100)) > 245 and m_jpg.getpixel((175, 100)) < 10

    # #3: PUT /api/state/{name} with stale mask_file=None preserves server's mask_file
    stale_state = ImageEditState(mask_file=None, caption="kept")
    r_put = client.put("/api/state/same.png", json=stale_state.model_dump())
    assert r_put.status_code == 200
    assert r_put.json()["state"]["mask_file"] == ".mask_cache/same.png.png"
    assert r_put.json()["state"]["caption"] == "kept"

    # #6: Straighten preserves existing source mask corners outside the rotated frame
    all_white_buf = io.BytesIO()
    Image.new("L", (200, 200), 255).save(all_white_buf, format="PNG")
    all_white_b64 = "data:image/png;base64," + base64.b64encode(all_white_buf.getvalue()).decode("ascii")
    assert client.put("/api/mask/hero.png", json={"mask_png_base64": all_white_b64, "space": "source"}).status_code == 200
    assert client.patch("/api/transform/hero.png", json={"straighten": 20.0}).status_code == 200
    # Re-save an all-white mask in post_orientation space while straightened 20 deg
    assert client.put("/api/mask/hero.png", json={"mask_png_base64": all_white_b64, "space": "post_orientation"}).status_code == 200
    # Un-straighten and verify the source corners are still white (not blacked out)
    assert client.patch("/api/transform/hero.png", json={"straighten": 0.0}).status_code == 200
    with Image.open(io.BytesIO(client.get("/api/mask/hero.png", params={"orient": False}).content)) as m_hero:
        assert m_hero.getpixel((0, 0)) > 240
        assert m_hero.getpixel((199, 0)) > 240
        assert m_hero.getpixel((0, 199)) > 240
        assert m_hero.getpixel((199, 199)) > 240

    # #9: Name collision (hero.png mask -> hero_mask.png collides with source hero_mask.png)
    r_col_single = client.post("/api/export/hero.png")
    assert r_col_single.status_code == 409
    assert "collision" in r_col_single.json()["detail"].lower()

    r_col_batch = client.post("/api/export-all", json={"mode": "all", "names": ["hero.png", "hero_mask.png"]}).json()
    assert len(r_col_batch["errors"]) == 1
    assert "collision" in r_col_batch["errors"][0].lower()
    # hero_mask.png must be the real yellow RGB image, NOT overwritten by hero.png's grayscale mask!
    with Image.open(export_root / "hero_mask.png") as real_img:
        assert real_img.mode == "RGB"
        r, g, b = real_img.getpixel((10, 10))
        assert r > 200 and g > 200 and b < 80

    # #8 & #10: Suffix change removes old exported mask, deleting mask removes stale export,
    # and prune-orphans cleans exported_mask_file even after suffix changed or exported via mode="masks"
    r_m1 = client.post("/api/export/hero.png", params={"mode": "masks", "mask_suffix": "_v1"})
    assert r_m1.status_code == 200
    assert (export_root / "hero_v1.png").is_file()

    r_m2 = client.post("/api/export/hero.png", params={"mode": "masks", "mask_suffix": "_v2"})
    assert r_m2.status_code == 200
    assert not (export_root / "hero_v1.png").exists()
    assert (export_root / "hero_v2.png").is_file()

    # Delete mask and re-export -> stale hero_v2.png must be removed
    assert client.delete("/api/mask/hero.png").status_code == 200
    assert client.post("/api/export/hero.png", params={"mode": "images", "mask_suffix": "_v2"}).status_code == 200
    assert not (export_root / "hero_v2.png").exists()

    # Export mask with mode="masks", change project suffix, delete source file, then prune orphans
    assert client.put("/api/mask/hero.png", json={"mask_png_base64": all_white_b64, "space": "source"}).status_code == 200
    assert client.post("/api/export/hero.png", params={"mode": "masks", "mask_suffix": "_old"}).status_code == 200
    assert (export_root / "hero_old.png").is_file()
    assert client.put("/api/project/preferences", json={"export_mask_suffix": "_new"}).status_code == 200
    (src_dir / "hero.png").unlink()
    pruned = client.post("/api/project/prune-orphans").json()
    assert "hero.png" in pruned["pruned_entries"]
    assert not (export_root / "hero_old.png").exists()
    assert not (src_dir / "output" / ".mask_cache" / "hero.png.png").exists()






















def test_export_never_deletes_excluded_images_export(tmp_path: Path, monkeypatch):
    import settings_store
    from image_ops import export_dir

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "excl_ds"
    src_dir.mkdir()
    _make_image(src_dir / "hero.png", (100, 100))
    _make_image(src_dir / "hero_mask.png", (100, 100))
    _make_image(src_dir / "face.jpg", (100, 100))
    _make_image(src_dir / "face.png", (100, 100))
    opened = client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)})
    assert opened.status_code == 200
    unexported = {i["name"]: i["state"] for i in opened.json()["images"]}

    exported = client.post("/api/export/hero_mask.png")
    assert exported.status_code == 200
    kept = export_dir(src_dir / "output") / "hero_mask.png"
    assert kept.is_file()
    # The UI never receives exported_file after an export, so it saves null
    state = {**unexported["hero_mask.png"], "excluded": True}
    assert state["exported_file"] is None
    assert client.put("/api/state/hero_mask.png", json=state).status_code == 200

    assert client.post("/api/export/hero.png").status_code == 200
    assert kept.is_file()

    # An excluded image's exported mask survives another image's export
    shapes = {"base": "white", "shapes": []}
    assert client.post("/api/mask/face.jpg/shapes", json=shapes).status_code == 200
    assert client.post("/api/export/face.jpg").status_code == 200
    kept_mask = export_dir(src_dir / "output") / "face_mask.png"
    assert kept_mask.is_file()
    state = {**unexported["face.jpg"], "excluded": True}
    assert client.put("/api/state/face.jpg", json=state).status_code == 200
    assert client.post("/api/export/face.png").status_code == 200
    assert kept_mask.is_file()


def test_stale_mask_cleanup_keeps_the_picture_just_exported(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / "rename_ds"
    src_dir.mkdir()
    _make_image(src_dir / "hero.png", (100, 100))
    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200
    shapes = {"base": "white", "shapes": []}
    painted = client.post("/api/mask/hero.png/shapes", json=shapes)
    assert painted.status_code == 200
    assert client.post("/api/export/hero.png").status_code == 200

    state = {**painted.json()["state"], "export_stem": "hero_mask"}
    assert client.put("/api/state/hero.png", json=state).status_code == 200
    export_root = src_dir / "output" / "export"
    for url in ("/api/export/hero.png", "/api/export-all"):
        assert client.post(url).status_code == 200
        assert (export_root / "hero_mask.png").is_file(), url


def _open_tmp_workspace(client: TestClient, tmp_path: Path, monkeypatch) -> Path:
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    _make_image(ws / "a.png", (64, 64))
    res = client.post("/api/workspace/open", json={"workspace_dir": str(ws)})
    assert res.status_code == 200, res.text
    return ws


def test_find_replace_is_literal(tmp_path: Path, monkeypatch):
    with TestClient(app, base_url=BASE_URL) as client:
        _open_tmp_workspace(client, tmp_path, monkeypatch)
        client.patch("/api/caption/a.png", json={"caption": "tag"})
        for replacement in (r"C:\dir", r"a\nb"):
            res = client.post("/api/captions/find-replace", json={"find": "tag", "replace": replacement})
            assert res.status_code == 200, res.text
            assert res.json()["captions"]["a.png"] == replacement
            client.patch("/api/caption/a.png", json={"caption": "tag"})


def test_background_upload_applies_exif_orientation(tmp_path: Path, monkeypatch):
    with TestClient(app, base_url=BASE_URL) as client:
        ws = _open_tmp_workspace(client, tmp_path, monkeypatch)
        exif = Image.Exif()
        exif[274] = 6  # rotate 90 degrees
        buf = io.BytesIO()
        Image.new("RGB", (40, 20)).save(buf, format="JPEG", exif=exif)
        res = client.post(
            "/api/backgrounds/upload",
            json={"filename": "bg.jpg", "data_base64": base64.b64encode(buf.getvalue()).decode()},
        )
        assert res.status_code == 200, res.text
        with Image.open(ws / "output" / res.json()["path"]) as saved:
            assert saved.size == (20, 40)


def test_image_endpoints_use_canonical_name(tmp_path: Path, monkeypatch):
    import main

    with TestClient(app, base_url=BASE_URL) as client:
        ws = _open_tmp_workspace(client, tmp_path, monkeypatch)
        # "%2E%2E" stops the HTTP client from collapsing ".." before it reaches the server
        names = ["sub/%2E%2E/a.png"]
        if (ws / "A.PNG").is_file():  # case-insensitive filesystem
            names.append("A.PNG")
        for i, name in enumerate(names):
            res = client.patch(f"/api/caption/{name}", json={"caption": f"c{i}"})
            assert res.status_code == 200, res.text
            assert res.json()["name"] == "a.png"
            assert list(main.session.states) == ["a.png"]
            assert main.session.states["a.png"].caption == f"c{i}"
        meta, _ = main._InProcessStudioBackend().get_image_info_and_preview("sub/../a.png")
        assert meta["name"] == "a.png" and meta["caption"] == f"c{len(names) - 1}"


def test_list_images_skips_unreadable_directory(tmp_path: Path, monkeypatch):
    import pytest

    from image_ops import list_images

    (tmp_path / "locked").mkdir()
    _make_image(tmp_path / "a.png", (8, 8))
    real_iterdir = Path.iterdir

    def fake_iterdir(self: Path):
        if self.name == "locked":
            raise PermissionError(self)
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fake_iterdir)
    assert [p.name for p in list_images(tmp_path)] == ["a.png"]
    with pytest.raises(PermissionError):
        list_images(tmp_path, strict=True)


def _open_dataset(tmp_path: Path, monkeypatch, images: dict[str, tuple[int, int, int]], name: str = "ds") -> Path:
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    src_dir = tmp_path / name
    src_dir.mkdir()
    for file, color in images.items():
        Image.new("RGB", (200, 100), color).save(src_dir / file)
    assert client.post("/api/workspace/open", json={"workspace_dir": str(src_dir)}).status_code == 200
    return src_dir


def _exported_names(src_dir: Path) -> set[str]:
    return {p.name for p in (src_dir / "output" / "export").iterdir()}


RED, BLUE = (255, 0, 0), (0, 0, 255)


def test_damaged_manifest_keeps_other_edits_and_a_backup(tmp_path: Path, monkeypatch):
    import json

    src_dir = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": RED})
    for name in ("a.png", "b.png"):
        client.patch(f"/api/caption/{name}", json={"caption": f"keep {name}"})
    manifest = src_dir / "output" / ".studio_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["a.png"]["round_to"] = 128
    damaged = json.dumps(data)
    manifest.write_text(damaged, encoding="utf-8")

    images = client.post("/api/workspace/rescan").json()["images"]
    assert [i["state"]["caption"] for i in images] == ["keep a.png", "keep b.png"]
    assert images[0]["state"]["round_to"] == 64
    backups = list(manifest.parent.glob("*.bak"))
    assert [b.read_text(encoding="utf-8") for b in backups] == [damaged]

    manifest.write_text('{"a.png": {"capt', encoding="utf-8")
    assert client.post("/api/workspace/rescan").status_code == 200
    assert len(list(manifest.parent.glob("*.bak"))) == 2
    assert not list(manifest.parent.glob("*.tmp"))


def test_slow_work_does_not_overwrite_concurrent_edits(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})

    def edit(**patch):
        state = {**main.session.states["a.png"].model_dump(), **patch}
        assert client.put("/api/state/a.png", json=state).status_code == 200

    def slow_caption(img, cfg):
        edit(rotate90=90)
        return {"caption": "generated", "booru": "", "natural": ""}

    monkeypatch.setattr(main.caption_service, "generate", slow_caption)
    assert client.post("/api/caption/a.png", json={}).json()["caption"] == "generated"
    assert main.session.states["a.png"].rotate90 == 90

    real_run = main.inpaint_service.run

    def slow_inpaint(*args, **kwargs):
        edit(flip_h=True)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(main.inpaint_service, "run", slow_inpaint)
    res = client.post("/api/inpaint/a.png", json={"mask_png_base64": _make_mask_b64((100, 200))})
    assert res.json()["state"]["flip_h"] is True and res.json()["state"]["inpainted_file"]

    real_export = main.export_image

    def slow_export(*args, **kwargs):
        out = real_export(*args, **kwargs)
        edit(flip_v=True)
        return out

    monkeypatch.setattr(main, "export_image", slow_export)
    assert client.post("/api/export/a.png").status_code == 200
    state = main.session.states["a.png"]
    assert state.flip_v is True and state.exported_file
    assert state.exported is False  # the file on disk predates the edit


def test_batches_stay_on_their_own_project(tmp_path: Path, monkeypatch):
    import json

    import main

    first = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": RED}, "first")
    client.patch("/api/caption/b.png", json={"caption": "from first"})
    second = tmp_path / "second"
    second.mkdir()
    Image.new("RGB", (50, 50), BLUE).save(second / "b.png")
    real_export = main.export_image

    def switching_export(*args, **kwargs):
        out = real_export(*args, **kwargs)
        main.open_workspace(main.OpenWorkspaceRequest(workspace_dir=str(second)))
        return out

    monkeypatch.setattr(main, "export_image", switching_export)
    with client.websocket_connect("/api/ws/export-all") as ws:
        ws.send_json({})
        while (msg := ws.receive_json())["type"] != "done":
            pass
    assert msg["exported_count"] == 2 and msg["errors"] == []
    assert (first / "output" / "export" / "b.txt").read_text(encoding="utf-8") == "from first"
    saved = json.loads((first / "output" / ".studio_manifest.json").read_text(encoding="utf-8"))
    assert saved["a.png"]["exported"] and saved["b.png"]["exported"]
    assert set(main.session.states) == {"b.png"} and not main.session.states["b.png"].exported


def test_same_stem_images_do_not_share_exports_or_inpaints(tmp_path: Path, monkeypatch):
    src_dir = _open_dataset(tmp_path, monkeypatch, {"a.jpg": RED, "a.png": BLUE})
    assert client.post("/api/export-all").json()["exported_count"] == 2
    assert _exported_names(src_dir) == {"a.png", "a_png.png"}
    # Exporting one alone uses the same names as the batch
    assert Path(client.post("/api/export/a.png").json()["output_image"]).name == "a_png.png"

    for name in ("a.jpg", "a.png"):
        res = client.post(f"/api/inpaint/{name}", json={"mask_png_base64": _make_mask_b64((200, 100))})
        assert res.status_code == 200
    shown = Image.open(io.BytesIO(client.get("/api/image/a.jpg").content)).convert("RGB").getpixel((5, 5))
    assert shown[0] > 200 and shown[2] < 50


def test_transparency_survives_jpg_upscale_and_inpaint(tmp_path: Path, monkeypatch):
    import torch

    from image_ops import ChromaKeySettings, export_image
    from inpaint import inpaint_service
    from upscaler import upscale_service

    class FakeUpscaler:
        scale = 4
        supports_half = False

        def __call__(self, tensor):
            return torch.nn.functional.interpolate(tensor, scale_factor=4)

    monkeypatch.setattr(upscale_service, "_get_model", lambda *_: (FakeUpscaler(), torch.device("cpu")))
    src = tmp_path / "green.png"
    Image.new("RGB", (128, 128), (0, 255, 0)).save(src)
    keyed = {"chroma_key": ChromaKeySettings(enabled=True, bg_enabled=False), "target_mp": 0.25}

    jpg = export_image(src, tmp_path / "o1", ImageEditState(output_format="jpg", **keyed))[0]
    r, g, b = Image.open(jpg).getpixel((60, 60))
    assert max(r, g, b) < 40
    png = export_image(src, tmp_path / "o2", ImageEditState(upscaler="spandrel", **keyed))[0]
    assert Image.open(png).getchannel("A").getextrema() == (0, 0)

    clear = Image.new("RGBA", (50, 50), (255, 0, 0, 0))
    result = inpaint_service.run(clear, Image.new("L", (50, 50), 0))
    assert result.getchannel("A").getextrema() == (0, 0)


def test_empty_names_selects_nothing(tmp_path: Path, monkeypatch):
    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    client.patch("/api/caption/a.png", json={"caption": "x"})
    for url, body, key in (
        ("/api/transforms/bulk", {"rotate_delta": 90}, "updated_count"),
        ("/api/effects/bulk", {"color_adjust": {"exposure": 1}}, "updated_count"),
        ("/api/captions/bulk-edit", {"action": "add_prefix", "tags": ["t"]}, "updated_count"),
        ("/api/captions/find-replace", {"find": "x", "replace": "y"}, "updated_count"),
        ("/api/captions/merge-tags", {"mapping": {"x": "y"}}, "updated_count"),
        ("/api/caption-batch", {"overwrite": True}, "captioned_count"),
        ("/api/export-all", {}, "exported_count"),
    ):
        res = client.post(url, json={**body, "names": []})
        assert res.status_code == 200 and res.json()[key] == 0, url


def test_reexport_replaces_the_previous_files(tmp_path: Path, monkeypatch):
    src_dir = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": RED, "c.png": RED})
    for name in ("a.png", "b.png", "c.png"):
        client.patch(f"/api/caption/{name}", json={"caption": name})
    numbered = {"auto_rename": True}
    client.post("/api/export-all", json=numbered)
    assert _exported_names(src_dir) == {f"0{i}.{ext}" for i in (1, 2, 3) for ext in ("png", "txt")}

    # Dropping the first image shifts every number; each file must still belong to the right image
    client.patch("/api/caption/a.png", json={"excluded": True})
    client.patch("/api/caption/c.png", json={"caption": ""})
    _set_format("webp")
    res = client.post("/api/export-all", json=numbered).json()
    # Numbers are positional: b.png takes 01 and displaces excluded a.png's earlier export
    assert _exported_names(src_dir) == {"01.webp", "01.txt", "02.webp"}
    assert (src_dir / "output" / "export" / "01.txt").read_text(encoding="utf-8") == "b.png"
    assert res["excluded_exports_left"] == 0

    # A plain rename moves the image and its caption
    client.post("/api/export-all")
    assert _exported_names(src_dir) == {"b.webp", "b.txt", "c.webp"}


def test_bulk_rotate_clears_the_old_crop(tmp_path: Path, monkeypatch):
    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    crop = {"x": 0, "y": 0, "width": 0.25, "height": 1}

    def bulk(**body):
        return client.post("/api/transforms/bulk", json=body).json()["states"]["a.png"]

    assert bulk(copy_crop=crop)["crop"] is not None
    assert bulk(set_rotate90=0)["crop"] is not None
    assert bulk(rotate_delta=90)["crop"] is None
    assert bulk(rotate_delta=90, copy_crop=crop)["crop"] is not None


def test_other_websites_cannot_reach_the_api(tmp_path: Path, monkeypatch):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    for origin in ("https://evil.example", "http://localhost.evil.example", "null"):
        assert client.post("/api/workspace/rescan", headers={"Origin": origin}).status_code == 403
        for url in ("/api/ws/export-all", "/api/ws/caption-batch"):
            with pytest.raises(WebSocketDisconnect), client.websocket_connect(url, headers={"Origin": origin}):
                pass
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400

    # Dev mode is same-origin (the Vite proxy keeps Host); another port on this computer is not ours
    vite = {"Origin": "http://localhost:5173"}
    assert client.post("/api/workspace/rescan", headers=vite).status_code == 403
    assert client.post("/api/workspace/rescan", headers={**vite, "Host": "localhost:5173"}).status_code == 200

    for origin in ("http://127.0.0.1:8000",):
        assert client.post("/api/workspace/rescan", headers={"Origin": origin}).status_code == 200
        with client.websocket_connect("/api/ws/export-all", headers={"Origin": origin}) as ws:
            ws.send_json({})
            assert ws.receive_json()["type"] == "start"


GREEN = (0, 255, 0)


def _put_mask(name: str, value: int) -> None:
    buf = io.BytesIO()
    Image.new("L", (200, 100), value).save(buf, format="PNG")
    body = {"mask_png_base64": base64.b64encode(buf.getvalue()).decode("ascii")}
    assert client.put(f"/api/mask/{name}", json=body).status_code == 200


def _caption(name: str, **body) -> None:
    assert client.patch(f"/api/caption/{name}", json=body).status_code == 200


def _exported(src_dir: Path) -> dict[str, object]:
    """Export folder content: caption text, mask grey level or image colour (rounded for JPEG)."""
    found: dict[str, object] = {}
    for p in (src_dir / "output" / "export").iterdir():
        if p.suffix == ".txt":
            found[p.name] = p.read_text(encoding="utf-8")
            continue
        with Image.open(p) as im:
            if im.mode == "L":
                found[p.name] = im.getpixel((5, 5))
            else:
                found[p.name] = tuple(255 if c > 127 else 0 for c in im.convert("RGB").getpixel((5, 5)))
    return found


def _add_image(src_dir: Path, name: str, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (200, 100), color).save(src_dir / name)
    assert client.post("/api/workspace/rescan").status_code == 200


def _set_state(name: str, **changes) -> None:
    import main

    body = {**main.session.states[name].model_dump(), **changes}
    assert client.put(f"/api/state/{name}", json=body).status_code == 200


def _export_all(**body) -> dict:
    res = client.post("/api/export-all", json=body).json()
    assert res["errors"] == []
    return res


def test_same_stem_different_formats_keep_their_sidecars(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.jpg": RED, "a.png": BLUE})
    _caption("a.jpg", caption="red")
    _put_mask("a.jpg", 100)
    expected = {"a.png": RED, "a.txt": "red", "a_mask.png": 100, "a_png.png": BLUE}
    for _ in range(2):
        _export_all()
        assert _exported(src) == expected


def test_export_stem_cannot_take_another_images_name(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"x.png": RED, "y.png": BLUE})
    _caption("y.png", caption="blue")
    _export_all()
    _set_state("x.png", export_stem="y")
    assert client.post("/api/export/x.png").status_code == 200
    assert _exported(src) == {"y.png": BLUE, "y.txt": "blue", "y_png.png": RED}


def test_excluded_never_exported_sibling_claims_nothing(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    _caption("a.png", caption="red")
    _export_all()
    _add_image(src, "a.jpg", BLUE)
    _caption("a.jpg", excluded=True)
    _export_all()
    assert _exported(src) == {"a.png": RED, "a.txt": "red"}


def test_renumbering_keeps_fresh_masks(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"b.png": BLUE, "c.png": GREEN})
    _put_mask("b.png", 100)
    _put_mask("c.png", 150)
    _export_all(auto_rename=True)
    _add_image(src, "a.png", RED)
    _put_mask("a.png", 50)
    _export_all(auto_rename=True)
    assert _exported(src) == {
        "01.png": RED, "01_mask.png": 50,
        "02.png": BLUE, "02_mask.png": 100,
        "03.png": GREEN, "03_mask.png": 150,
    }  # fmt: skip


def test_renumbering_after_excluding_the_first_image(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE, "c.png": GREEN})
    for value, name in ((50, "a.png"), (100, "b.png"), (150, "c.png")):
        _caption(name, caption=name)
        _put_mask(name, value)
    _export_all(auto_rename=True)
    _caption("a.png", excluded=True)
    assert _export_all(auto_rename=True)["excluded_exports_left"] == 0
    assert _exported(src) == {
        "01.png": BLUE, "01.txt": "b.png", "01_mask.png": 100,
        "02.png": GREEN, "02.txt": "c.png", "02_mask.png": 150,
    }  # fmt: skip


def test_single_export_of_a_new_sibling_keeps_the_earlier_export(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    _caption("a.png", caption="red")
    _put_mask("a.png", 100)
    _export_all()
    _add_image(src, "a.jpg", BLUE)
    _caption("a.jpg", caption="blue")
    assert client.post("/api/export/a.jpg").status_code == 200
    assert _exported(src) == {"a.png": RED, "a.txt": "red", "a_mask.png": 100, "a_jpg.png": BLUE, "a_jpg.txt": "blue"}


def test_tags_then_images_export_keeps_captions_after_renames(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"x.png": RED, "y.png": BLUE})
    _caption("x.png", caption="red")
    _caption("y.png", caption="blue")
    _export_all()

    for stems in (("y", "x"), ("p", "q"), ("q", "r")):
        _set_state("x.png", export_stem=stems[0])
        _set_state("y.png", export_stem=stems[1])
        _export_all(mode="tags")
        _export_all(mode="images")
        assert _exported(src) == {
            f"{stems[0]}.png": RED, f"{stems[0]}.txt": "red",
            f"{stems[1]}.png": BLUE, f"{stems[1]}.txt": "blue",
        }  # fmt: skip


def test_image_deleted_during_export_stays_deleted(tmp_path: Path, monkeypatch):
    import main

    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="red")
    _put_mask("a.png", 100)
    _export_all(names=["b.png"])
    monkeypatch.setattr(main, "_move_to_trash", lambda p: p.unlink())
    real_export = main.export_image

    def export_then_delete(*args, **kwargs):
        result = real_export(*args, **kwargs)
        main.delete_image("a.png")
        return result

    monkeypatch.setattr(main, "export_image", export_then_delete)
    res = client.post("/api/export/a.png")
    assert res.status_code == 404
    assert "deleted" in res.json()["detail"]
    assert "a.png" not in main.session.states
    assert _exported(src) == {"b.png": BLUE}


def test_one_bad_recent_project_keeps_the_others(tmp_path: Path, monkeypatch):
    import json

    import settings_store

    good = {"name": "ok", "workspace_dir": "w", "output_dir": "o", "project_file": "p", "last_opened": "t"}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"banned_tags": ["x"], "recent_projects": [{"name": "bad"}, good]}))
    monkeypatch.setattr(settings_store, "SETTINGS_PATH", path)
    settings = settings_store.load_settings()
    assert [p.name for p in settings.recent_projects] == ["ok"]
    assert settings.banned_tags == ["x"]


def test_new_image_does_not_inherit_a_siblings_exported_caption(tmp_path: Path, monkeypatch):
    src_dir = _open_dataset(tmp_path, monkeypatch, {"a.png": BLUE})
    client.patch("/api/caption/a.png", json={"caption": "blue"})
    client.post("/api/export-all")
    Image.new("RGB", (200, 100), RED).save(src_dir / "a.jpg")
    images = client.post("/api/workspace/rescan").json()["images"]
    assert {i["name"]: i["state"]["caption"] for i in images} == {"a.jpg": "", "a.png": "blue"}


def test_accept_lan_allows_local_network_devices_only(tmp_path: Path, monkeypatch):
    import socket

    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})

    def write(host: str, origin: str | None = None) -> int:
        headers = {"Host": host, "Origin": origin or f"http://{host}"}
        return client.post("/api/workspace/rescan", headers=headers).status_code

    lan_hosts = ["192.168.1.20:8000", "10.0.0.5:8000", "100.101.102.103:8000", "[fe80::1]:8000"]
    monkeypatch.setattr(socket, "gethostname", lambda: "Studio-PC.local")  # macOS includes the suffix
    lan_hosts += ["studio-pc:8000", "Studio-PC.local:8000"]
    assert {write(host) for host in lan_hosts} == {400}

    monkeypatch.setattr(main, "_ACCEPT_LAN", True)
    assert {write(host) for host in [*lan_hosts, "127.0.0.1:8000"]} == {200}
    # The Vite dev proxy keeps the page's Host header, so dev mode is same-origin too
    assert write("192.168.1.20:5173") == 200
    with client.websocket_connect(
        "/api/ws/export-all", headers={"Host": "192.168.1.20:8000", "Origin": "http://192.168.1.20:8000"}
    ) as ws:
        ws.send_json({})
        assert ws.receive_json()["type"] == "start"

    for host in ("evil.example", "192.168.1.20.evil.example", "8.8.8.8", ""):
        assert write(host, "http://127.0.0.1:8000") == 400, host
    for origin in ("https://evil.example", "http://8.8.8.8", "null"):
        assert write("192.168.1.20:8000", origin) == 403, origin

    # /mcp stays on this computer even if a LAN device fakes a local Host header
    for address, allowed in (("192.168.1.50", False), ("127.0.0.1", True)):
        peer = TestClient(main.app, base_url="http://127.0.0.1:8000", client=(address, 5000))
        assert (peer.post("/mcp", json={}).status_code != 403) is allowed
        # A chunked body has no Content-Length to limit, so LAN devices may not send one
        chunked = peer.post("/api/workspace/rescan", headers={"Transfer-Encoding": "chunked"})
        assert (chunked.status_code == 411) is not allowed


def _set_format(fmt: str) -> None:
    assert client.put("/api/project/preferences", json={"export_format": fmt}).status_code == 200


def test_project_format_applies_to_every_export(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _export_all()
    _set_format("jpg")
    _export_all()
    assert _exported_names(src) == {"a.jpg", "b.jpg"}
    assert client.post("/api/export/a.png").json()["output_image"].endswith("a.jpg")
    # Saved with the project, not the image
    assert client.post("/api/workspace/rescan").json()["export_format"] == "jpg"


@pytest.mark.parametrize("mode", ["all", "images"])
def test_export_all_removes_excluded_images_exports(tmp_path: Path, monkeypatch, mode: str):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="red")
    _put_mask("a.png", 100)
    _export_all()
    (src / "output" / "export" / "notes.txt").write_text("mine", encoding="utf-8")
    _caption("a.png", excluded=True)

    # Partial exports don't clean up
    assert _export_all(names=["b.png"])["excluded_exports_left"] == 1
    assert "a.png" in _exported_names(src)

    assert _export_all(mode=mode)["excluded_exports_left"] == 0
    assert _exported(src) == {"b.png": BLUE, "notes.txt": "mine"}


def test_excluded_cleanup_keeps_an_included_images_caption(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="red")
    _caption("b.png", caption="blue")
    _export_all(auto_rename=True)
    _caption("a.png", excluded=True)
    _export_all(auto_rename=True, mode="tags")
    _export_all(auto_rename=True, mode="images")
    assert _exported(src) == {"01.png": BLUE, "01.txt": "blue"}


def test_locked_excluded_export_does_not_abort_export_all(tmp_path: Path, monkeypatch):
    import main

    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE, "c.png": GREEN})
    _export_all()
    _caption("a.png", excluded=True)
    _caption("b.png", excluded=True)
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == "a.png":
            raise PermissionError("in use")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert _export_all()["excluded_exports_left"] == 1
    assert _exported_names(src) == {"a.png", "c.png"}
    saved = main.load_manifest(src / "output")
    assert saved["a.png"].exported_file and saved["b.png"].exported_file is None


def test_excluded_cleanup_removes_tags_only_captions(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="red")
    _caption("b.png", caption="blue")
    _export_all(mode="tags")
    (src / "output" / "export" / "b.txt").write_text("mine", encoding="utf-8")
    _caption("a.png", excluded=True)
    _caption("b.png", excluded=True)
    _export_all(mode="images")
    assert {p.name for p in (src / "output" / "export").iterdir()} == {"b.txt"}


def test_export_reports_captions_out_of_sync(tmp_path: Path, monkeypatch):
    _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="red")
    assert _export_all()["captions_out_of_sync"] == 0
    _caption("a.png", caption="changed")
    assert _export_all(mode="images")["captions_out_of_sync"] == 1
    assert _export_all()["captions_out_of_sync"] == 0


def test_network_paths_are_refused_before_touching_the_filesystem(tmp_path: Path, monkeypatch):
    import main
    from image_ops import is_anchored, load_manifest

    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    for bad in (r"\\host\share\x.png", "//host/share/x.png", r"C:\x.png", "/x.png"):
        assert is_anchored(bad), bad
    assert not is_anchored("sub/a.png")

    # Resolving a UNC path already contacts the host, so resolve() must never see one
    real_resolve = Path.resolve

    def guarded(self: Path, *args, **kwargs):
        assert "evil" not in str(self), f"resolved {self}"
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", guarded)
    unc = "%5C%5Cevil%5Cshare%5Cx.png"
    for url in (f"/api/image/{unc}", f"/api/thumbnail/{unc}", f"/api/backgrounds/file/{unc}"):
        assert client.get(url).status_code == 404, url
    body = {"inpainted_file": r"\\evil\share\x.png"}
    assert client.put("/api/state/a.png", json=body).status_code == 422
    assert client.put("/api/state/a.png", json={"upscale_model_path": "//evil/share/m.pth"}).status_code == 422

    out = src / "output"
    out.mkdir(exist_ok=True)
    (out / ".studio_manifest.json").write_text(
        '{"//evil/share/a.png": {}, "a.png": {"exported_file": "//evil/share/a.png", "caption": "kept"}}'
    )
    states = load_manifest(out)
    assert list(states) == ["a.png"] and states["a.png"].exported_file is None
    assert states["a.png"].caption == "kept"
    assert main.session.project_id


def test_writes_only_from_own_origin_and_current_project(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    other_port = {"Origin": "http://localhost:3000"}
    assert client.post("/api/workspace/rescan", headers=other_port).status_code == 403
    huge = {"Content-Length": str(main._MAX_BODY_BYTES + 1)}
    assert client.post("/api/workspace/rescan", headers=huge).status_code == 413

    health = client.get("/api/health").json()
    ui = {"X-Project-Id": health["project_id"]}
    assert client.put("/api/state/a.png", json={"caption": "from ui"}, headers=ui).status_code == 200
    assert client.get("/api/health").json()["revision"] == health["revision"]  # the page's own edits
    assert client.put("/api/state/a.png", json={"caption": "from agent"}).status_code == 200
    assert client.get("/api/health").json()["revision"] > health["revision"]

    stale = {"X-Project-Id": "0" * 16}
    assert client.put("/api/state/a.png", json={"caption": "stale"}, headers=stale).status_code == 409
    assert client.delete("/api/image/a.png", headers=stale).status_code == 409
    assert client.post("/api/workspace/rescan", headers=stale).status_code == 200  # how a page catches up
    with client.websocket_connect("/api/ws/export-all") as ws:
        ws.send_json({"project_id": "0" * 16})
        assert ws.receive_json()["type"] == "error"
    assert main.session.states["a.png"].caption == "from agent"


def test_partial_state_and_settings_updates_keep_the_rest(tmp_path: Path, monkeypatch):
    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    assert client.put("/api/state/a.png", json={"caption": "keep me", "excluded": True}).status_code == 200
    state = client.put("/api/state/a.png", json={"rotate90": 90}).json()["state"]
    assert (state["caption"], state["excluded"], state["rotate90"]) == ("keep me", True, 90)

    before = client.put("/api/settings", json={"banned_tags": ["x"]}).json()
    after = client.put("/api/settings", json={"ui_font_scale": 110, "recent_projects": []}).json()
    assert after["banned_tags"] == ["x"] and after["recent_projects"] == before["recent_projects"] != []


def test_prune_refuses_when_the_source_folder_is_gone_or_empty(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    _caption("a.png", caption="precious")
    (src / "a.png").rename(tmp_path / "moved.png")
    assert client.post("/api/project/prune-orphans").status_code == 409  # empty
    out = tmp_path / "out"
    assert client.post("/api/workspace/open", json={"workspace_dir": str(src), "output_dir": str(out)}).status_code == 200
    src.rename(tmp_path / "unplugged")
    assert client.post("/api/project/prune-orphans").status_code == 409  # missing


def test_two_datasets_cannot_share_an_output_folder(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    other = tmp_path / "other"
    other.mkdir()
    out = str(tmp_path / "shared_out")
    assert client.post("/api/workspace/open", json={"workspace_dir": str(src), "output_dir": out}).status_code == 200
    body = {"workspace_dir": str(other), "output_dir": out}
    assert client.post("/api/workspace/open", json=body).status_code == 409
    src.rename(tmp_path / "moved_ds")  # a moved dataset may take its output folder along
    assert client.post("/api/workspace/open", json=body).status_code == 200


def test_links_out_of_the_dataset_are_not_listed(tmp_path: Path, monkeypatch):
    import subprocess
    import sys

    from image_ops import list_images

    outside, ws = tmp_path / "private", tmp_path / "ws"
    outside.mkdir()
    ws.mkdir()
    _make_image(outside / "secret.png", (16, 16))
    _make_image(ws / "a.png", (16, 16))
    for link, target in ((ws / "away", outside), (ws / "loop", ws)):
        if sys.platform == "win32":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
        else:
            link.symlink_to(target, target_is_directory=True)
    assert [p.name for p in list_images(ws)] == ["a.png"]


def test_edits_of_images_behind_links_out_of_the_dataset_are_not_orphans(tmp_path: Path, monkeypatch):
    import subprocess
    import sys

    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    (src / "sub").mkdir()
    Image.new("RGB", (200, 100), BLUE).save(src / "sub" / "b.png")
    client.post("/api/workspace/rescan")
    _caption("sub/b.png", caption="precious")
    outside = tmp_path / "moved_out"
    (src / "sub").rename(outside)
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(src / "sub"), str(outside)], check=True, capture_output=True)
    else:
        (src / "sub").symlink_to(outside, target_is_directory=True)

    rescanned = client.post("/api/workspace/rescan").json()
    assert [i["name"] for i in rescanned["images"]] == ["a.png"]
    assert rescanned["orphan_count"] == 0
    assert client.get("/api/dataset/overview").json()["counts"]["orphaned_edits"] == 0
    assert client.post("/api/project/prune-orphans").json()["pruned_count"] == 0

    (outside / "b.png").unlink()  # really gone
    assert client.post("/api/project/prune-orphans").json()["pruned_entries"] == ["sub/b.png"]


def test_atomic_writes_allow_long_file_names(tmp_path: Path):
    from settings_store import atomic_path

    with atomic_path(tmp_path / ("x" * 100 + ".png")) as tmp:
        assert len(tmp.name) < 32 and tmp.suffix == ".tmp"
        tmp.write_bytes(b"ok")


def test_batch_caption_keeps_a_caption_written_while_it_ran(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})

    def slow_generate(image, cfg):
        _caption("a.png", caption="typed by hand")
        return {"caption": "from model", "booru": "", "natural": ""}

    monkeypatch.setattr(main.caption_service, "generate", slow_generate)
    assert client.post("/api/caption-batch", json={}).status_code == 200
    assert main.session.states["a.png"].caption == "typed by hand"


def test_merge_leaves_unrelated_captions_alone():
    from settings_store import replace_tags_in_caption

    natural = "a cat, a hat, a cat\ncat, hat"
    assert replace_tags_in_caption(natural, {"dog": "puppy"}) == natural
    assert replace_tags_in_caption(natural, {"hat": "cap"}) == "a cat, a hat, a cat\ncat, cap"
    assert replace_tags_in_caption("red hair, crimson hair, x, x", {"crimson hair": "red hair"}) == "red hair, x, x"


def test_lan_clients_cannot_reach_host_paths(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    monkeypatch.setattr(main, "_ACCEPT_LAN", True)
    host = "192.168.1.2:8000"
    lan = TestClient(main.app, base_url=f"http://{host}", client=("192.168.1.50", 5000))
    local = TestClient(main.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000))
    assert lan.post("/api/dialog/pick-folder", json={}).status_code == 403
    mask = {"file_path": str(tmp_path / "ds" / "a.png"), "space": "source"}
    assert lan.put("/api/mask/a.png", json=mask).status_code == 403
    assert local.put("/api/mask/a.png", json=mask).status_code == 200
    model = {"upscale_model_path": str(tmp_path / "m.pth")}
    assert lan.put("/api/state/a.png", json=model).status_code == 403
    assert lan.post("/api/transforms/bulk", json=model).status_code == 403
    assert lan.put("/api/state/a.png", json={"caption": "fine"}).status_code == 200
    assert local.put("/api/state/a.png", json=model).status_code == 200


def test_second_export_is_refused_while_one_runs(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    with main._exporting():
        assert client.post("/api/export-all").status_code == 409
        assert client.post("/api/export/a.png").status_code == 409
    assert client.post("/api/export-all").status_code == 200


def _mcp_call(server, tool: str, arguments: dict):
    """Call an MCP tool; returns (ok, decoded result or error text)."""
    import asyncio
    import json

    from mcp.server.mcpserver.exceptions import ToolError

    try:
        result = asyncio.run(server.call_tool(tool, arguments))
    except ToolError as exc:
        return False, str(exc)
    content = result.content if hasattr(result, "content") else result[0] if isinstance(result, tuple) else result
    return True, json.loads(content[0].text)


def test_mcp_errors_are_visible_and_typos_cannot_widen_a_bulk_edit(tmp_path: Path, monkeypatch):
    import main
    from mcp_server import build_mcp_server

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    server = build_mcp_server(main._InProcessStudioBackend())
    _caption("a.png", caption="1girl, solo")
    _caption("b.png", caption="1girl")

    ok, err = _mcp_call(server, "merge_tags", {"mapping": {"1girl": "woman"}, "name": ["a.png"]})
    assert not ok and "Unknown argument" in err
    ok, err = _mcp_call(server, "merge_tags", {"mapping": {"1girl": "woman"}, "names": ["typo.png"]})
    assert not ok and "typo.png" in err
    ok, err = _mcp_call(server, "update_visual_effects", {"name": "a.png", "color_adjust": {"brightness": 0.5}})
    assert not ok and "brightness" in err
    ok, err = _mcp_call(server, "update_training_mask", {"name": "a.png", "from_chroma_key": True})
    assert not ok and "Background removal is not enabled" in err
    ok, err = _mcp_call(server, "update_training_mask", {"name": "a.png", "clear": True, "from_chroma_key": True})
    assert not ok and "only one of" in err
    assert client.post("/api/captions/bulk-edit", json={"action": "add_suffix", "name": ["a.png"]}).status_code == 422
    assert [main.session.states[n].caption for n in ("a.png", "b.png")] == ["1girl, solo", "1girl"]

    ok, res = _mcp_call(server, "merge_tags", {"mapping": {"1girl": "woman"}, "names": ["./A.PNG"], "dry_run": True})
    assert ok and res["updated_count"] == 1 and "captions" not in res
    assert res["sample"] == [{"name": "a.png", "before": "1girl, solo", "after": "woman, solo"}]
    assert main.session.states["a.png"].caption == "1girl, solo"


def test_mcp_new_tools_and_bulk_undo(tmp_path: Path, monkeypatch):
    import main
    from mcp_server import build_mcp_server

    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    server = build_mcp_server(main._InProcessStudioBackend())

    # An image added after opening gets its sidecar caption, not an empty one
    _make_image(src / "c.png", (200, 100))
    (src / "c.txt").write_text("from sidecar")
    ok, res = _mcp_call(server, "rescan_workspace", {})
    assert ok and res["added"] == ["c.png"] and res["image_count"] == 3
    assert main.session.states["c.png"].caption == "from sidecar"

    ok, res = _mcp_call(server, "set_captions", {"captions": {"a.png": "cat", "b.png": "dog"}})
    assert ok and res["updated_count"] == 2
    ok, res = _mcp_call(server, "list_images", {"lacks_tag": "cat", "compact": True})
    assert ok and [i["name"] for i in res["images"]] == ["b.png", "c.png"]
    ok, res = _mcp_call(server, "get_tag_summary", {"tags": ["dog"]})
    assert ok and [(t["tag"], t["images"]) for t in res["tags"]] == [("dog", ["b.png"])]

    ok, res = _mcp_call(server, "set_excluded", {"names": ["b.png"], "excluded": True})
    assert ok and res["updated_count"] == 1
    ok, res = _mcp_call(server, "get_dataset_overview", {})
    assert ok and res["counts"]["active"] == 2 and res["counts"]["excluded"] == 1
    assert res["output_aspect_ratios"]
    ok, res = _mcp_call(server, "undo_last_bulk_edit", {})
    assert ok and res["restored_count"] == 1 and not main.session.states["b.png"].excluded

    ok, res = _mcp_call(server, "bulk_update_transform", {"set_rotate90": 90, "target_mp": 0.5})
    assert ok and res["updated_count"] == 3 and main.session.states["a.png"].target_mp == 0.5
    _caption("a.png", caption="edited since")  # a later single edit of another field does not block undo
    client.put("/api/state/b.png", json={"rotate90": 180})
    ok, res = _mcp_call(server, "undo_last_bulk_edit", {})
    assert ok and (res["restored_count"], res["skipped_count"]) == (2, 1)
    assert main.session.states["a.png"].rotate90 == 0 and main.session.states["b.png"].rotate90 == 180
    ok, err = _mcp_call(server, "undo_last_bulk_edit", {})
    assert not ok and "Nothing to undo" in err


def test_mcp_auto_caption_uses_project_settings(tmp_path: Path, monkeypatch):
    import main
    from mcp_server import build_mcp_server

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    server = build_mcp_server(main._InProcessStudioBackend())
    body = {"caption_config": {"mode": "natural", "prefix": "ohwx", "legacy_key": 1}}
    assert client.put("/api/project/preferences", json=body).status_code == 200
    seen = []

    def fake(image, cfg):
        seen.append(cfg)
        return {"caption": "generated", "booru": "", "natural": ""}

    monkeypatch.setattr(main.caption_service, "generate", fake)
    ok, res = _mcp_call(server, "auto_caption", {"names": ["a.png"], "config": {"threshold": 0.5}})
    assert ok and res["captioned_count"] == 1
    assert (seen[0].mode, seen[0].prefix, seen[0].threshold) == ("natural", "ohwx", 0.5)
    ok, res = _mcp_call(server, "undo_last_bulk_edit", {})
    assert ok and main.session.states["a.png"].caption == ""


def test_full_export_without_options_follows_project_rename_settings(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    body = {"export_auto_rename": True, "export_prefix": "set"}
    assert client.put("/api/project/preferences", json=body).status_code == 200
    assert client.post("/api/export-all").status_code == 200
    names = _exported_names(src)
    assert names and all(n.startswith("set") for n in names), names


def test_masks_can_export_to_their_own_folder_with_matching_names(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    shapes = {"shapes": [{"type": "rect", "x": 0, "y": 0, "width": 0.5, "height": 1, "weight": 0}]}
    assert client.post("/api/mask/a.png/shapes", json=shapes).status_code == 200
    out = src / "output"

    assert client.post("/api/export-all").status_code == 200
    assert (out / "export" / "a_mask.png").is_file()

    assert client.put("/api/project/preferences", json={"export_mask_folder": True}).status_code == 200
    assert client.post("/api/export-all").status_code == 200
    assert (out / "export_masks" / "a.png").is_file() and not (out / "export" / "a_mask.png").exists()

    assert client.put("/api/project/preferences", json={"export_mask_folder": False}).status_code == 200
    assert client.post("/api/export-all").status_code == 200
    assert (out / "export" / "a_mask.png").is_file() and not (out / "export_masks" / "a.png").exists()

    # Excluding the image removes its export from either folder
    assert client.put("/api/project/preferences", json={"export_mask_folder": True}).status_code == 200
    assert client.post("/api/export-all").status_code == 200
    assert client.post("/api/images/exclude", json={"names": ["a.png"], "excluded": True}).status_code == 200
    assert client.post("/api/export-all").status_code == 200
    assert not (out / "export_masks" / "a.png").exists()


def _fake_caption(image, cfg):
    return {"caption": "generated", "booru": "", "natural": ""}


def test_mcp_auto_caption_append_comma(tmp_path: Path, monkeypatch):
    import main
    from mcp_server import build_mcp_server

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    _caption("a.png", caption="keep")
    server = build_mcp_server(main._InProcessStudioBackend())
    monkeypatch.setattr(main.caption_service, "generate", _fake_caption)
    ok, res = _mcp_call(server, "auto_caption", {"names": ["a.png"], "write_mode": "append_comma"})
    assert ok and res["captioned_count"] == 1, res
    assert main.session.states["a.png"].caption == "keep, generated"


def test_caption_batch_rejects_unknown_fields(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="keep")
    monkeypatch.setattr(main.caption_service, "generate", _fake_caption)
    res = client.post("/api/caption-batch", json={"name": ["b.png"], "overwrite": True})
    assert res.status_code == 422
    assert main.session.states["a.png"].caption == "keep"
    assert main.session.states["b.png"].caption == ""


def test_disconnected_caption_batch_can_be_undone(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    monkeypatch.setattr(main.caption_service, "generate", _fake_caption)
    send_json = main.WebSocket.send_json

    async def drop_client(self, data, *args, **kwargs):
        if data["type"] == "progress":
            raise WebSocketDisconnect(1001)
        await send_json(self, data, *args, **kwargs)

    monkeypatch.setattr(main.WebSocket, "send_json", drop_client)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/ws/caption-batch") as ws:
        ws.send_json({"overwrite": True})
        ws.receive_json()  # start
        ws.receive_json()
    assert main.session.states["a.png"].caption == "generated"
    assert client.post("/api/bulk/undo").status_code == 200
    assert main.session.states["a.png"].caption == ""


def test_rescan_reports_changes_since_the_last_listing(tmp_path: Path, monkeypatch):
    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    _caption("a.png", caption="saved edit")
    (src / "a.png").unlink()
    Image.new("RGB", (200, 100), RED).save(src / "c.png")
    assert client.get("/api/workspace").status_code == 200
    first = client.post("/api/workspace/rescan").json()
    assert (first["added"], first["removed"]) == (["c.png"], ["a.png"])
    second = client.post("/api/workspace/rescan").json()
    assert (second["added"], second["removed"]) == ([], [])


def test_bulk_copy_crop_rejects_out_of_bounds(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    crop = {"x": 0.9, "y": 0, "width": 0.5, "height": 1}
    assert client.post("/api/transforms/bulk", json={"copy_crop": crop}).status_code == 422
    assert main.session.states["a.png"].crop is None
    assert client.post("/api/transforms/bulk", json={"copy_crop": {**crop, "x": 0.5}}).status_code == 200
    assert main.session.states["a.png"].crop.x == 0.5


def test_vite_proxied_lan_clients_cannot_reach_host_paths(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    monkeypatch.setattr(main, "_ACCEPT_LAN", True)
    proxied = TestClient(main.app, base_url="http://192.168.1.2:5173", client=("127.0.0.1", 5000))
    mask = {"file_path": str(tmp_path / "ds" / "a.png"), "space": "source"}
    model = {"upscale_model_path": str(tmp_path / "m.pth")}

    # Vite forwards LAN requests over loopback with X-Forwarded-For; even a spoofed prefix cannot look local
    for xff in ("192.168.1.50", "127.0.0.1, 192.168.1.50"):
        hdr = {"X-Forwarded-For": xff}
        assert proxied.post("/api/dialog/pick-folder", json={}, headers=hdr).status_code == 403
        assert proxied.put("/api/mask/a.png", json=mask, headers=hdr).status_code == 403
        assert proxied.put("/api/state/a.png", json=model, headers=hdr).status_code == 403
        assert proxied.post("/api/workspace/rescan", headers={**hdr, "Transfer-Encoding": "chunked"}).status_code == 411

    local_xff = {"X-Forwarded-For": "127.0.0.1"}
    assert proxied.put("/api/mask/a.png", json=mask, headers=local_xff).status_code == 200
    assert proxied.put("/api/state/a.png", json=model, headers=local_xff).status_code == 200


def test_ws_caption_batch_uses_project_config(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    body = {"caption_config": {"mode": "natural", "prefix": "ohwx"}}
    assert client.put("/api/project/preferences", json=body).status_code == 200
    seen = []

    def fake(image, cfg):
        seen.append(cfg)
        return {"caption": "generated", "booru": "", "natural": ""}

    monkeypatch.setattr(main.caption_service, "generate", fake)
    with client.websocket_connect("/api/ws/caption-batch") as ws:
        ws.send_json({"use_project_config": True, "threshold": 0.5})
        while ws.receive_json()["type"] != "done":
            pass
    assert len(seen) == 1 and (seen[0].mode, seen[0].prefix, seen[0].threshold) == ("natural", "ohwx", 0.5)


def test_manifest_rejects_parent_traversal_keys_and_broken_links_are_skipped(tmp_path: Path, monkeypatch):
    from image_ops import list_images, load_manifest

    out = tmp_path / "out"
    out.mkdir()
    (out / ".studio_manifest.json").write_text('{"../secret.png": {"caption": "bad"}, "a.png": {"caption": "ok"}}')
    states = load_manifest(out)
    assert list(states) == ["a.png"]

    ws = tmp_path / "ws"
    ws.mkdir()
    _make_image(ws / "a.png", (16, 16))
    broken = ws / "broken_link"
    broken.mkdir()
    real_is_symlink = Path.is_symlink
    real_resolve = Path.resolve
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == broken or real_is_symlink(self))

    def fail_broken(self: Path, *args, **kwargs):
        if self == broken:
            raise OSError("symlink loop")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fail_broken)
    assert [p.name for p in list_images(ws)] == ["a.png"]


def test_bulk_undo_preserves_exported_flag_for_exclude_and_captions(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    assert client.post("/api/export-all").status_code == 200
    assert main.session.states["a.png"].exported is True

    assert client.post("/api/images/exclude", json={"names": ["a.png"], "excluded": True}).status_code == 200
    assert client.post("/api/bulk/undo").status_code == 200
    assert main.session.states["a.png"].excluded is False
    assert main.session.states["a.png"].exported is True

    assert client.post("/api/transforms/bulk", json={"set_rotate90": 90}).status_code == 200
    assert client.post("/api/bulk/undo").status_code == 200
    assert main.session.states["a.png"].exported is False


def test_cleanup_skips_files_recorded_by_another_image_and_failed_recycles(tmp_path: Path, monkeypatch):
    import main

    src = _open_dataset(tmp_path, monkeypatch, {"a.png": RED, "b.png": BLUE})
    out = src / "output"
    exp = out / "export"
    exp.mkdir(parents=True, exist_ok=True)
    shared = exp / "shared.png"
    shared.write_bytes(b"img")
    (exp / "shared.txt").write_text("keep")
    inpaint = out / ".inpaint_cache" / "a.png"
    inpaint.parent.mkdir(parents=True, exist_ok=True)
    inpaint.write_bytes(b"inpaint")

    main.session.states["a.png"].exported_file = "export/shared.png"
    main.session.states["a.png"].inpainted_file = ".inpaint_cache/a.png"
    main.session.states["b.png"].exported_file = "export/shared.png"

    def fail_trash(path: Path) -> None:
        if path.name == "a.png" and path.parent == src:
            path.unlink()
            return
        raise OSError("no recycle bin")

    monkeypatch.setattr(main, "_move_to_trash", fail_trash)
    res = client.delete("/api/image/a.png")
    assert res.status_code == 200
    assert res.json()["deleted_artifacts"] == []
    assert shared.is_file() and (exp / "shared.txt").is_file() and inpaint.is_file()
    assert client.post("/api/workspace/rescan").json()["removed"] == []


def test_captioner_does_not_see_masked_out_areas(tmp_path: Path, monkeypatch):
    import main

    workspace = tmp_path / "ws"
    workspace.mkdir()
    Image.new("RGB", (64, 64), (200, 0, 0)).save(workspace / "a.png")

    seen: list[Image.Image] = []

    def fake(img, cfg):
        seen.append(img.convert("RGB"))
        return {"caption": "tag", "booru": "tag", "natural": ""}

    monkeypatch.setattr(main.caption_service, "generate", fake)
    client = TestClient(app, base_url=BASE_URL)
    assert client.post("/api/workspace/open", json={"workspace_dir": str(workspace)}).status_code == 200
    # Exclude the left half, then crop to the middle so the mask has to follow the crop
    mask = Image.new("L", (64, 64), 255)
    mask.paste(0, (0, 0, 32, 64))
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode()
    assert client.put("/api/mask/a.png", json={"mask_png_base64": encoded}).status_code == 200
    crop = {"x": 0.25, "y": 0.0, "width": 0.5, "height": 1.0}
    assert client.put("/api/state/a.png", json={"crop": crop, "target_mp": None}).status_code == 200

    assert client.post("/api/caption/a.png", json={}).status_code == 200
    assert seen[-1].size == (32, 64)
    assert seen[-1].getpixel((2, 30)) == (127, 127, 127) and seen[-1].getpixel((29, 30)) == (200, 0, 0)

    assert client.post("/api/caption/a.png", json={"mask_fill": "off"}).status_code == 200
    assert seen[-1].getpixel((2, 30)) == (200, 0, 0)

    # Without edits the model sees the whole source, so the mask stays uncropped
    assert client.post("/api/caption/a.png", json={"use_edited": False, "mask_fill": "black"}).status_code == 200
    assert seen[-1].size == (64, 64)
    assert seen[-1].getpixel((2, 30)) == (0, 0, 0) and seen[-1].getpixel((60, 30)) == (200, 0, 0)

    # A mask that leaves nothing is reported instead of captioning a blank picture
    assert client.put("/api/state/a.png", json={"crop": {**crop, "x": 0.0}}).status_code == 200
    calls = len(seen)
    response = client.post("/api/caption/a.png", json={})
    assert response.status_code == 400 and "excludes the whole image" in response.json()["detail"]
    assert len(seen) == calls


def test_trigger_word_folders_group_and_move_exports(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    out = tmp_path / "out"
    captions = {"a.png": "Ohwx_Man, outdoors", "sub/b.png": "a photo of sks dog, grass", "sub/c.png": "sksx, sks-style"}
    for name, caption in captions.items():
        Image.new("RGB", (64, 64), "red").save(ws / name)
        (ws / name).with_suffix(".txt").write_text(caption, encoding="utf-8")

    client = TestClient(app, base_url="http://127.0.0.1:8000")
    assert client.post("/api/workspace/open", json={"workspace_dir": str(ws), "output_dir": str(out)}).status_code == 200
    prefs = client.put("/api/project/preferences", json={"export_trigger_folders": "ohwx man, sks"})
    assert prefs.json()["export_trigger_folders"] == "ohwx man, sks"

    res = client.post("/api/export-all").json()
    assert res["errors"] == []
    assert res["unmatched_trigger"] == 1
    exp = out / "export"
    assert (exp / "ohwx man" / "a.png").is_file()
    assert (exp / "ohwx man" / "a.txt").is_file()
    assert (exp / "sks" / "b.png").is_file()
    assert (exp / "sub" / "c.png").is_file()

    # A new trigger word moves nothing on a tags-only export, and moves everything on a full one
    client.put("/api/state/a.png", json={"caption": "sks, indoors"})
    client.post("/api/export-all", json={"mode": "tags"})
    assert (exp / "ohwx man" / "a.txt").read_text(encoding="utf-8") == "sks, indoors"
    assert not (exp / "sks" / "a.txt").exists()
    assert client.post("/api/export/a.png").status_code == 200
    assert (exp / "sks" / "a.png").is_file()
    assert (exp / "sks" / "a.txt").is_file()
    assert not (exp / "ohwx man" / "a.png").exists()
    assert not (exp / "ohwx man" / "a.txt").exists()

    # An empty setting turns the folders off again
    client.put("/api/project/preferences", json={"export_trigger_folders": ""})
    client.post("/api/export-all")
    assert (exp / "a.png").is_file()
    assert (exp / "sub" / "b.png").is_file()
    assert not (exp / "sks" / "a.png").exists()


def test_generative_settings_are_validated_and_local_only(tmp_path: Path, monkeypatch):
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    for bad in (
        {"comfyui_url": "http://8.8.8.8:8188"},
        {"comfyui_url": "http://example.com"},
        {"comfyui_url": "http://169.254.169.254"},
        {"comfyui_url": "http://[2002:808:808::1]:8188"},
        {"sdxl_model": '" \\\\host\\share"'},
        {"comfyui_url": "file:///etc/passwd"},
        {"comfyui_url": "http://127.0.0.1@8.8.8.8"},
        {"sdxl_model": "\\\\host\\share"},
        {"comfyui_inpaint_workflow": "//host/share/w.json"},
    ):
        assert client.put("/api/settings", json=bad).status_code == 422, bad

    monkeypatch.setattr(main, "_ACCEPT_LAN", True)
    lan = TestClient(main.app, base_url="http://192.168.1.2:8000", client=("192.168.1.50", 5000))
    for change in ({"comfyui_url": "http://192.168.1.9:8188"}, {"sdxl_model": "other/model"}):
        assert lan.put("/api/settings", json=change).status_code == 403
    # The settings page sends every field, so unchanged ones must not block a LAN client
    current = lan.get("/api/settings").json()
    assert lan.put("/api/settings", json=current | {"ui_font_scale": 110}).status_code == 200
    local = TestClient(main.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000))
    assert local.put("/api/settings", json={"comfyui_url": "http://192.168.1.9:8188/"}).json()[
        "comfyui_url"
    ] == "http://192.168.1.9:8188"


class _FakeComfy:
    """Stands in for genedit._http."""

    def __init__(self, error: str | None = None, text: str | None = None):
        self.error = error
        self.text = text
        self.uploads: list[bytes] = []
        self.workflow: dict = {}
        self.calls: list[str] = []

    def __call__(self, url, data=None, content_type="application/json", timeout=30):
        import json

        path = url.split("8188/", 1)[1]
        self.calls.append(path.split("?")[0])
        if path == "upload/image":
            self.uploads.append(data)
            return json.dumps({"name": f"up{len(self.uploads)}.png", "subfolder": "", "type": "temp"}).encode()
        if path == "prompt":
            self.workflow = json.loads(data)["prompt"]
            return b'{"prompt_id": "p1"}'
        if path == "history/p1":
            if self.error:
                info = {"node_type": "KSampler", "exception_message": self.error}
                status = {"status_str": "error", "messages": [["execution_error", info]]}
                return json.dumps({"p1": {"status": status, "outputs": {}}}).encode()
            if self.text is not None:
                return json.dumps({"p1": {"outputs": {"3": {"text": [self.text]}}}}).encode()
            image = {"filename": "o.png", "subfolder": "", "type": "temp"}
            return json.dumps({"p1": {"outputs": {"10": {"images": [image]}}}}).encode()
        if path.startswith("view?"):
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (0, 255, 0)).save(buf, format="PNG")
            return buf.getvalue()
        return b"{}"


def test_comfyui_inpaint(tmp_path: Path, monkeypatch):
    import genedit

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    fake = _FakeComfy()
    monkeypatch.setattr(genedit, "_http", fake)
    mask = _make_mask_b64((64, 64))
    body = {"mask_png_base64": mask, "method": "sdxl", "prompt": "a tree"}
    client.put("/api/settings", json={"gen_backend": "comfyui"})

    res = client.post("/api/inpaint/a.png", json=body)
    assert res.status_code == 502 and "checkpoint" in res.json()["detail"]
    client.put("/api/settings", json={"comfyui_sdxl_checkpoint": "xl.safetensors"})
    res = client.post("/api/inpaint/a.png", json=body)
    assert res.status_code == 200, res.text

    wf = fake.workflow
    assert wf["1"]["inputs"]["ckpt_name"] == "xl.safetensors"
    assert wf["2"]["inputs"]["image"] == "up1.png [temp]" and wf["3"]["inputs"]["image"] == "up2.png [temp]"
    assert wf["5"]["inputs"]["text"] == "a tree" and wf["8"]["inputs"]["seed"] != 0
    assert all(b'name="type"\r\n\r\ntemp' in u for u in fake.uploads)
    with Image.open(tmp_path / "ds" / "output" / res.json()["state"]["inpainted_file"]) as out:
        assert out.getpixel((out.width * 3 // 8, out.height * 3 // 8)) == (0, 255, 0)  # inside the mask
        assert out.getpixel((0, 0)) == Image.open(tmp_path / "ds" / "a.png").convert("RGB").getpixel((0, 0))

    monkeypatch.setattr(genedit, "_http", _FakeComfy(error="out of memory"))
    res = client.post("/api/inpaint/a.png", json=body)
    assert res.status_code == 502 and "KSampler failed: out of memory" in res.json()["detail"]

    # A custom workflow is checked before anything is sent
    bad = tmp_path / "wf.json"
    bad.write_text('{"1": {"class_type": "LoadImage", "inputs": {"image": ""}}}')
    client.put("/api/settings", json={"comfyui_inpaint_workflow": str(bad)})
    fake = _FakeComfy()
    monkeypatch.setattr(genedit, "_http", fake)
    res = client.post("/api/inpaint/a.png", json=body)
    assert res.status_code == 502 and "LDS_IMAGE_1" in res.json()["detail"]
    assert not fake.calls


def _png_bytes(size: tuple[int, int], color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_qwen_edit_stages_then_replaces_or_saves_new(tmp_path: Path, monkeypatch):
    import genedit
    import main

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    source = tmp_path / "ds" / "a.png"
    _make_image(source, (320, 160), color=RED)
    original = source.read_bytes()
    seen: list = []

    def fake_edit(images, prompt, lora_strength=1.0):
        seen.append((images, prompt))
        return Image.new("RGB", (images[0].width, images[0].height), (0, 255, 0))

    monkeypatch.setattr(genedit.genedit_service, "edit", fake_edit)
    client.put("/api/state/a.png", json={"rotate90": 90, "flip_h": True, "straighten": 10})

    def generate(**files):
        res = client.post("/api/edit/a.png", data={"prompt": "a hat"}, files=files or None)
        assert res.status_code == 200, res.text
        return res.json()["candidate_id"]

    # Rotated (not straightened) image first, then the references
    first = generate(references=("r.png", _png_bytes((2000, 2000), RED), "image/png"))
    images = seen[-1][0]
    assert [i.size for i in images] == [(160, 320), (1024, 1024)]
    second = generate()
    assert client.get(f"/api/edit-candidate/{first}").status_code == 404  # only one is staged
    assert client.get(f"/api/edit-candidate/{second}").status_code == 200

    too_many = [("references", ("r.png", _png_bytes((8, 8), RED), "image/png"))] * 10
    assert client.post("/api/edit/a.png", data={"prompt": "x"}, files=too_many).status_code == 400
    assert client.get("/api/edit-candidate/..%2F..%2Fa").status_code == 404

    main.session.states["a.png"].matte_file = ".matte_cache/a.png.u2net.old.png"  # a matte of the old base
    res = client.post(f"/api/edit-candidate/{second}/apply", json={"mode": "replace"})
    assert res.status_code == 200, res.text
    assert res.json()["state"]["matte_file"] is None
    with Image.open(tmp_path / "ds" / "output" / res.json()["state"]["inpainted_file"]) as out:
        assert out.size == (320, 160)  # back in the base image's orientation and size
    assert source.read_bytes() == original

    third = generate()
    client.delete("/api/inpaint/a.png")  # the base changed under the preview
    assert client.post(f"/api/edit-candidate/{third}/apply", json={"mode": "replace"}).status_code == 409
    assert client.post(f"/api/edit-candidate/{third}/apply", json={"mode": "new"}).json()["name"] == (
        "generated/a_edit_001.png"
    )
    saved = tmp_path / "ds" / "generated" / "a_edit_001.png"
    before = saved.read_bytes()
    fourth = generate()
    assert client.post(f"/api/edit-candidate/{fourth}/apply", json={"mode": "new"}).json()["name"] == (
        "generated/a_edit_002.png"
    )
    assert saved.read_bytes() == before
    assert "generated/a_edit_002.png" in [i["name"] for i in client.post("/api/workspace/rescan").json()["images"]]

    fifth = generate()
    assert client.delete(f"/api/edit-candidate/{fifth}").status_code == 200
    assert not list((tmp_path / "ds" / "output" / ".inpaint_cache" / ".pending").iterdir())


def test_qwen_edit_mask_limits_the_change(tmp_path: Path, monkeypatch):
    import genedit

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    _make_image(tmp_path / "ds" / "a.png", (64, 64), color=RED)
    monkeypatch.setattr(genedit.genedit_service, "edit", lambda images, *a: Image.new("RGB", images[0].size, (0, 255, 0)))
    mask = base64.b64decode(_make_mask_b64((64, 64)).split(",")[1])
    res = client.post("/api/edit/a.png", data={"prompt": "x"}, files={"mask": ("m.png", mask, "image/png")})
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(client.get(f"/api/edit-candidate/{res.json()['candidate_id']}").content))
    assert out.getpixel((24, 24)) == (0, 255, 0) and out.getpixel((0, 0)) == RED[:3]


def test_comfyui_edit_prunes_unused_nodes(tmp_path: Path, monkeypatch):
    import genedit

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    fake = _FakeComfy()
    monkeypatch.setattr(genedit, "_http", fake)
    client.put("/api/settings", json={"gen_backend": "comfyui", "comfyui_qwen_vae": "v.safetensors"})
    ref = [("references", ("r.png", _png_bytes((64, 64), RED), "image/png"))]

    res = client.post("/api/edit/a.png", data={"prompt": "a hat"}, files=ref)
    assert res.status_code == 200, res.text
    wf = fake.workflow
    assert "4" not in wf and wf["5"]["inputs"]["model"] == ["1", 0]  # no LoRA set
    assert [k for k in wf["6"]["inputs"] if k.startswith("images.")] == ["images.image_1", "images.image_2"]
    assert "13" not in wf and wf["12"]["inputs"]["image"] == "up2.png [temp]"
    assert wf["6"]["inputs"]["prompt"] == "a hat" and wf["3"]["inputs"]["vae_name"] == "v.safetensors"

    client.put("/api/settings", json={"comfyui_qwen_lora": "swap.safetensors"})
    assert client.post("/api/edit/a.png", data={"prompt": "x", "lora_strength": "0.8"}).status_code == 200
    assert fake.workflow["4"]["inputs"] == {"model": ["1", 0], "lora_name": "swap.safetensors", "strength_model": 0.8}
    assert fake.workflow["5"]["inputs"]["model"] == ["4", 0]


def test_enhanced_prompt_drops_reasoning():
    import genedit

    answer = '{"rewritten_prompt": "Add a {red} hat", "wh_ratio": "", "ratio_follow": "<image1>"}'
    for raw in (answer, f"<think>{{'rewritten_prompt'}} hmm</think>\n```json\n{answer}\n```"):
        assert genedit._rewritten_prompt(raw) == "Add a {red} hat"
    assert genedit._rewritten_prompt("<think>x</think>just text") == "just text"
    for empty in ("", "<think>never finished"):
        with pytest.raises(genedit.GenEditError):
            genedit._rewritten_prompt(empty)


def test_comfyui_enhance(tmp_path: Path, monkeypatch):
    import genedit

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    _make_image(tmp_path / "ds" / "a.png", (2000, 1000), color=RED)
    monkeypatch.setattr(genedit, "_pe_system_prompt", lambda model: f"system of {model}")
    fake = _FakeComfy(text='{"rewritten_prompt": "Put a blue hat on the person", "ratio_follow": "<image1>"}')
    monkeypatch.setattr(genedit, "_http", fake)
    client.put("/api/settings", json={"gen_backend": "comfyui", "comfyui_pe_clip": "pe.safetensors"})
    ref = [("references", ("r.png", _png_bytes((64, 64), RED), "image/png"))]

    res = client.post("/api/enhance/a.png", data={"prompt": "hat"}, files=ref)
    assert res.status_code == 200, res.text
    assert res.json() == {"prompt": "Put a blue hat on the person"}
    wf = fake.workflow
    assert wf["1"]["inputs"]["clip_name"] == "pe.safetensors"
    node = wf["2"]["inputs"]
    assert node["prompt"] == "hat" and node["system_prompt"] == "system of Qwen/Qwen-Image-2.1-PE-I2I"
    assert [k for k in node if k.startswith("images.")] == ["images.image1", "images.image2"]
    assert "13" not in wf and wf["12"]["inputs"]["image"] == "up2.png [temp]"

    assert client.put("/api/settings", json={"qwen_pe_model": "\\\\host\\share"}).status_code == 422


def test_diffusers_enhance_unloads_the_model(tmp_path: Path, monkeypatch):
    import genedit

    _open_dataset(tmp_path, monkeypatch, {"a.png": RED})
    monkeypatch.setattr(genedit, "_pe_system_prompt", lambda model: "system")
    monkeypatch.setattr(genedit, "_load_pe", lambda model: object())
    seen: list = []

    def fake_run(loaded, images, prompt, system):
        seen.append(genedit.genedit_service.loaded_models)
        if prompt == "boom":
            raise genedit.GenEditError("out of memory")
        return '<think></think>{"rewritten_prompt": "better"}'

    monkeypatch.setattr(genedit, "_run_pe", fake_run)
    assert client.post("/api/enhance/a.png", data={"prompt": "x"}).json() == {"prompt": "better"}
    assert client.post("/api/enhance/a.png", data={"prompt": "boom"}).status_code == 502
    assert seen == [["Qwen/Qwen-Image-2.1-PE-I2I"]] * 2
    assert genedit.genedit_service.loaded_models == []


def _fake_rembg(monkeypatch) -> list[str]:
    """Stand in for rembg: the left half of every image is foreground. Returns the models run."""
    import rembg
    from matting import matting_service

    runs: list[str] = []

    def remove(img, session, only_mask):
        runs.append(session)
        matte = Image.new("L", img.size, 0)
        matte.paste(255, (0, 0, img.width // 2, img.height))
        return matte

    monkeypatch.setattr(rembg, "new_session", lambda model, providers: model)
    monkeypatch.setattr(rembg, "remove", remove)
    matting_service.unload()
    return runs


def test_model_background_removal(tmp_path: Path, monkeypatch):
    import main
    from matting import matting_service

    src_dir = _open_dataset(tmp_path, monkeypatch, {"a.png": (40, 120, 200)})
    out = src_dir / "output"
    runs = _fake_rembg(monkeypatch)
    ck = {"enabled": True, "source": "model", "model": "u2net", "bg_enabled": False}

    # Saving the choice stays fast: no inference, and the client cannot set the pointer
    res = client.put("/api/state/a.png", json={"chroma_key": ck, "matte_file": "x.png", "target_mp": None})
    assert res.status_code == 200
    assert res.json()["state"]["matte_file"] is None and runs == []
    assert client.put("/api/state/a.png", json={"chroma_key": {**ck, "model": "bria-rmbg"}}).status_code == 422

    # Export computes the missing matte
    res = client.post("/api/export/a.png")
    assert res.status_code == 200, res.text
    with Image.open(res.json()["output_image"]) as img:
        assert img.getpixel((0, 0))[3] == 255 and img.getpixel((img.width - 1, 0))[3] == 0
    assert runs == ["u2net"]
    assert matting_service.loaded_models == ["u2net"]

    # Cached per model: switching away and back does not run a model again
    client.put("/api/state/a.png", json={"chroma_key": {**ck, "model": "isnet-anime"}})
    assert client.post("/api/matte/a.png").status_code == 200
    client.put("/api/state/a.png", json={"chroma_key": ck})
    assert ".u2net." in client.post("/api/matte/a.png").json()["state"]["matte_file"]
    assert runs == ["u2net", "isnet-anime"]

    # An agent's preview computes the matte too
    client.put("/api/state/a.png", json={"chroma_key": {**ck, "model": "birefnet-portrait"}})
    assert client.get("/api/preview/a.png").status_code == 200
    assert runs[-1] == "birefnet-portrait"
    client.put("/api/state/a.png", json={"chroma_key": ck})

    res = client.post("/api/mask/a.png/from-chroma-key")
    assert res.status_code == 200, res.text
    assert res.json()["stats"]["zero_weight_fraction"] == pytest.approx(0.5, abs=0.01)

    # A new base image invalidates the matte
    with Image.open(src_dir / "a.png") as source:
        mask_b64 = _make_mask_b64(source.size)
    res = client.post("/api/inpaint/a.png", json={"mask_png_base64": mask_b64, "method": "opencv_telea"})
    assert res.json()["state"]["matte_file"] is None

    # A failing model fails the export instead of writing an unmatted image
    def boom(*args, **kwargs):
        raise RuntimeError("no weights")

    monkeypatch.setattr(main.matting_service, "run", boom)
    res = client.post("/api/export/a.png")
    assert res.status_code == 500 and "no weights" in res.json()["detail"]
    errors = client.post("/api/export-all").json()["errors"]
    assert errors and "no weights" in errors[0]

    assert "birefnet-portrait" in client.post("/api/models/unload").json()["unloaded"]

    # Prune drops unreferenced mattes
    assert list((out / ".matte_cache").iterdir())
    client.post("/api/project/prune-orphans")
    assert not list((out / ".matte_cache").iterdir())


def test_caption_use_edited_computes_the_matte(tmp_path: Path, monkeypatch):
    from captioner import caption_service

    _open_dataset(tmp_path, monkeypatch, {"a.png": (40, 120, 200)})
    runs = _fake_rembg(monkeypatch)
    seen: list[tuple] = []

    def generate(img, cfg):
        seen.append(img.getpixel((img.width - 1, 0)))
        return {"caption": "x"}

    monkeypatch.setattr(caption_service, "generate", generate)
    client.put("/api/state/a.png", json={"chroma_key": {"enabled": True, "source": "model", "bg_enabled": False}})
    res = client.post("/api/caption/a.png", json={"use_edited": True})
    assert res.status_code == 200, res.text
    assert runs == ["birefnet-general"] and seen == [(24, 24, 27)]  # background hidden


def test_generative_models_unload_background_removal(monkeypatch):
    import genedit
    from matting import matting_service

    monkeypatch.setattr(genedit, "_comfy_used", False)
    matting_service._session = ("u2net", object())
    genedit._unload_local_models()  # before a ComfyUI job
    assert matting_service.loaded_models == []

    matting_service._session = ("u2net", object())
    service = genedit.GenEditService()
    service._load("some/model", lambda _: object())  # before a local pipeline
    assert matting_service.loaded_models == []
