import time

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from consistency import Consistency, build_consistency_router, prepare, similarity_scores
from image_ops import CropBox, ImageEditState
from jobs import JobManager


def test_the_odd_one_out_scores_lowest_with_or_without_references():
    vectors = {
        "a": np.array([1.0, 0.0]),
        "b": np.array([0.9, 0.1]),
        "c": np.array([2.0, 0.1]),  # length must not matter
        "odd": np.array([0.0, 1.0]),
    }
    scores = similarity_scores(vectors, [])
    assert min(scores, key=scores.get) == "odd"

    scores = similarity_scores(vectors, ["odd"])
    assert scores["odd"] == 1.0
    assert scores["a"] < 0.1

    # With several references a reference is judged against the others, not itself
    scores = similarity_scores(vectors, ["a", "odd"])
    assert scores["odd"] < 0.1
    assert scores["b"] > 0.9


def test_input_keeps_the_edges_of_a_wide_image_and_follows_the_crop(tmp_path):
    image = Image.new("RGB", (400, 100), "black")
    image.paste((255, 255, 255), (0, 0, 40, 100))
    image.save(tmp_path / "wide.png")

    whole = prepare(tmp_path / "wide.png", ImageEditState())
    assert whole.shape == (3, 224, 224)
    assert whole[0, 112, 2] > 2  # the white left edge survived
    cropped = prepare(tmp_path / "wide.png", ImageEditState(crop=CropBox(x=0.5, y=0, width=0.5, height=1)))
    assert cropped.max() < 1


def test_job_embeds_once_and_references_rescore_without_the_model(tmp_path):
    images = []
    for name, colour in (("a", "red"), ("b", "red"), ("c", "blue"), ("d", "green")):
        Image.new("RGB", (32, 32), colour).save(tmp_path / f"{name}.png")
        images.append((name, tmp_path / f"{name}.png", ImageEditState(excluded=name == "d")))
    loads = []

    def load():
        loads.append(1)
        return lambda batch: batch.mean(axis=(2, 3)) + 5

    jobs = JobManager()
    app = FastAPI()
    app.include_router(build_consistency_router(jobs, lambda: images, Consistency(load)))
    client = TestClient(app)
    assert client.get("/api/curation/consistency").json() == {"scores": {}, "missing": 3}

    def run():
        job = jobs.get(client.post("/api/curation/consistency").json()["job_id"])
        deadline = time.monotonic() + 5
        while jobs.summary(job)["status"] not in ("succeeded", "failed") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert jobs.summary(job)["status"] == "succeeded", jobs.summary(job)["error"]

    run()
    report = client.get("/api/curation/consistency").json()
    assert report["missing"] == 0
    assert min(report["scores"], key=report["scores"].get) == "c"
    assert "d" not in report["scores"]
    by_blue = client.get("/api/curation/consistency", params={"reference": "c"}).json()["scores"]
    assert by_blue["c"] == 1.0
    run()
    assert loads == [1]
    jobs.shutdown()
