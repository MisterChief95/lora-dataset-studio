from __future__ import annotations

import json
import sys
import time
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import training
from jobs import FINISHED
from main import app, job_manager

client = TestClient(app, base_url="http://127.0.0.1:8000", headers={"Host": "127.0.0.1:8000"})

# Stand-ins for Fizgig's two scripts: they record their arguments and behave like the real ones outwardly
FAKE_CACHE = """
import json, sys
with open("calls.jsonl", "a") as f:
    f.write(json.dumps(["cache", *sys.argv[1:]]) + "\\n")
"""

FAKE_TRAIN = """
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
get = lambda flag: args[args.index(flag) + 1]
with open("calls.jsonl", "a") as f:
    f.write(json.dumps(["train", *args]) + "\\n")
out, name = Path(get("--output_dir")), get("--output_name")
(out / "sample").mkdir(parents=True, exist_ok=True)
sys.stdout.write("\\rsteps:  50%|#####     | 1/2 [00:01<00:01, 1.0it/s, avr_loss=0.1200]\\n")
sys.stdout.flush()
(out / "sample" / f"{name}_e000001_00_20260101000000_42.png").write_bytes(b"png")
(out / f"{name}.safetensors").write_bytes(b"lora")
(out / f"{name}-000001-state").mkdir(exist_ok=True)
if Path("wait").exists():
    while not (out / ".pause_requested").exists():
        time.sleep(0.05)
    print("[pause] requested at epoch 1. Exiting cleanly")
    sys.exit(0)
print("\\rsteps: 100%|##########| 2/2 [00:02<00:00, 1.0it/s, avr_loss=0.1100]INFO:__main__:epoch 2/2  avr_loss=0.1000")
"""


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch):
    import settings_store

    monkeypatch.setattr(settings_store, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(job_manager, "on_start", None)
    yield
    job_manager.shutdown()
    _wait_for_jobs()
    for job in job_manager.list():
        job_manager.remove(job_manager.get(job["id"]))


def _wait_for_jobs() -> None:
    deadline = time.monotonic() + 30
    while any(job["status"] not in FINISHED for job in job_manager.list()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.fixture
def fizgig(tmp_path: Path) -> Path:
    root = tmp_path / "Fizgig"
    scripts = root / "src" / "fizgig" / "families"
    scripts.mkdir(parents=True)
    (scripts / "cache.py").write_text(FAKE_CACHE)
    (scripts / "train.py").write_text(FAKE_TRAIN)
    (root / "model.safetensors").write_bytes(b"model")
    config = {
        "fizgig_dir": str(root),
        "fizgig_python": sys.executable,
        "models": {"sdxl": {"dit": str(root / "model.safetensors")}},
    }
    assert client.put("/api/training/config", json=config).status_code == 200
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    src = tmp_path / "dataset"
    (src / "sub").mkdir(parents=True)
    for name, color in (("a.png", "red"), ("sub/a.jpg", "blue"), ("skip.png", "green")):
        Image.new("RGB", (640, 640), color).save(src / name)
    assert client.post("/api/workspace/open", json={"workspace_dir": str(src)}).status_code == 200
    client.patch("/api/caption/a.png", json={"caption": "ohwx, red"})
    client.patch("/api/caption/sub/a.jpg", json={"caption": "ohwx, blue"})
    client.patch("/api/caption/skip.png", json={"excluded": True})
    return src


def _request(**preset) -> dict:
    return {
        "name": "my lora",
        "preset": {"family": "sdxl", "resolution": 512, "epochs": 2, **preset},
        "sample_prompts": ["ohwx, a portrait", "  "],
    }


def _calls(fizgig: Path) -> list[list[str]]:
    return [json.loads(line) for line in (fizgig / "calls.jsonl").read_text().splitlines()]


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_training_run_from_dataset_to_lora(fizgig: Path, dataset: Path):
    res = client.post("/api/training/start", json=_request())
    assert res.status_code == 200, res.text
    _wait_for_jobs()
    job = client.get("/api/jobs").json()["jobs"][-1]
    assert job["status"] == "succeeded", job["error"]
    assert (job["progress"]["epoch"], job["progress"]["loss"]) == (2, 0.1)

    run_dir = dataset / "output" / "training" / res.json()["run"]
    assert sorted(p.name for p in (run_dir / "dataset").iterdir()) == ["a.png", "a.txt", "sub_a.png", "sub_a.txt"]
    toml = tomllib.loads((run_dir / "dataset.toml").read_text(encoding="utf-8"))
    assert toml["general"]["resolution"] == [512, 512]
    assert toml["datasets"][0]["image_directory"] == str(run_dir / "dataset")
    assert (run_dir / "sample_prompts.txt").read_text() == "ohwx, a portrait\n"

    latents, text, train = _calls(fizgig)
    assert (_flag(latents, "--stage"), _flag(text, "--stage")) == ("latents", "text")
    assert _flag(train, "--network_dim") == "16"
    assert "--masked_training" not in train and "--resume" not in train
    # Making the training copy must not count as exporting
    state = json.loads((dataset / "output" / ".studio_manifest.json").read_text())["a.png"]
    assert not state["exported"] and not state["exported_file"]
    assert not (dataset / "output" / "export").exists()

    run = client.get("/api/training/runs").json()["runs"][0]
    assert run["loras"] == ["my lora.safetensors"] and run["resumable"]
    assert client.get(f"/api/training/runs/{run['run']}/samples/{run['samples'][0]}").content == b"png"


def test_masks_are_written_beside_their_images(fizgig: Path, dataset: Path):
    shapes = {"shapes": [{"type": "rect", "x": 0.2, "y": 0.2, "width": 0.5, "height": 0.5}]}
    assert client.post("/api/mask/a.png/shapes", json=shapes).status_code == 200
    run = client.post("/api/training/start", json=_request()).json()["run"]
    _wait_for_jobs()
    assert (dataset / "output" / "training" / run / "dataset" / "a-masklabel.png").is_file()
    assert "--masked_training" in _calls(fizgig)[-1]


def test_pause_then_resume(fizgig: Path, dataset: Path):
    (fizgig / "wait").touch()
    run = client.post("/api/training/start", json=_request()).json()["run"]
    deadline = time.monotonic() + 30
    while not client.get("/api/training/runs").json()["runs"][0]["loras"]:
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)
    assert client.post(f"/api/training/runs/{run}/resume").status_code == 409
    assert client.post(f"/api/training/runs/{run}/pause").status_code == 200
    _wait_for_jobs()
    assert client.get("/api/jobs").json()["jobs"][-1]["progress"]["paused"] is True

    (fizgig / "wait").unlink()
    assert client.post(f"/api/training/runs/{run}/resume").status_code == 200
    _wait_for_jobs()
    assert _flag(_calls(fizgig)[-1], "--resume").endswith("my lora-000001-state")
    assert client.get("/api/jobs").json()["jobs"][-1]["status"] == "succeeded"


def test_check_reports_what_is_missing(dataset: Path):
    res = client.post("/api/training/check", json=_request())
    assert res.json()["errors"] == ["Set the Fizgig folder.", "SDXL needs a file for dit."]
    assert client.post("/api/training/start", json=_request()).status_code == 422
    assert not (dataset / "output" / "training").exists()


@pytest.mark.parametrize(
    "preset",
    [
        {"adaptive_lr_min": 1e-4},
        {"adaptive_lr_min": 4e-4, "adaptive_lr_max": 1e-4},
        {"adaptive_lr_min": 1e-4, "adaptive_lr_max": 2e-4, "optimizer": "prodigy"},
        {"resolution": 500},
        {"family": "flux1"},
    ],
)
def test_incompatible_settings_are_refused(preset: dict):
    assert client.post("/api/training/check", json=_request(**preset)).status_code == 422


@pytest.mark.parametrize("name", ["../x", "-rf", ".."])
def test_run_names_cannot_escape_or_look_like_flags(name: str, fizgig: Path, dataset: Path):
    res = client.post("/api/training/start", json={**_request(), "name": name})
    if res.status_code == 200:  # "../x" is cleaned to a plain name
        assert Path(res.json()["run"]).name == res.json()["run"]
    else:
        assert res.status_code == 422


def test_paths_are_local_only_and_never_network_shares(monkeypatch):
    assert client.put("/api/training/config", json={"fizgig_dir": "\\\\host\\share"}).status_code == 422
    import main

    monkeypatch.setattr(main, "_is_remote_client", lambda scope: True)
    assert client.put("/api/training/config", json={"fizgig_dir": "/x"}).status_code == 403


def test_user_presets_round_trip():
    body = {"name": "Mine", "preset": {"family": "anima", "rank": 4}}
    assert client.put("/api/training/presets", json=body).status_code == 200
    mine = [p for p in client.get("/api/training/presets").json()["presets"] if not p["builtin"]]
    assert mine[0]["name"] == "Mine" and mine[0]["preset"]["rank"] == 4
    assert client.put("/api/training/presets", json={**body, "name": "SDXL Standard"}).status_code == 409
    assert client.delete("/api/training/presets/Mine").status_code == 200
    assert client.delete("/api/training/presets/Mine").status_code == 404


def test_builtin_presets_are_valid():
    for preset in training.BUILTIN_PRESETS.values():
        training.Preset.model_validate(preset.model_dump())
