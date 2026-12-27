from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import gpu
from jobs import FINISHED, Job, JobContext, JobManager
from main import app, job_manager

BASE_URL = "http://127.0.0.1:8000"
client = TestClient(app, base_url=BASE_URL, headers={"Host": "127.0.0.1:8000"})


@pytest.fixture(autouse=True)
def _clean_jobs(monkeypatch):
    monkeypatch.setattr(job_manager, "on_start", None)
    yield
    job_manager.shutdown()
    for summary in job_manager.list():
        _wait(job_manager.get(summary["id"]))
    for summary in job_manager.list():
        job_manager.remove(job_manager.get(summary["id"]))


def _until(condition, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def _wait(job: Job) -> Job:
    _until(lambda: job.status in FINISHED)
    return job


def _block(release: threading.Event):
    def run(ctx: JobContext) -> None:
        while not release.wait(0.02):
            ctx.check_cancelled()

    return run


def _python(code: str, **kwargs):
    return lambda ctx: ctx.run_process([sys.executable, "-c", code], **kwargs)


def _texts(job: Job) -> list[str]:
    return [line["text"] for line in job_manager.snapshot(job)[2]]


def test_jobs_run_one_at_a_time_in_order():
    release = threading.Event()
    first = job_manager.submit("test", "first", _block(release))
    second = job_manager.submit("test", "second", lambda ctx: ctx.log("ran"))
    _until(lambda: first.status == "running")
    assert second.status == "queued"
    release.set()
    assert _wait(first).status == "succeeded"
    assert _wait(second).status == "succeeded"
    assert second.started_at >= first.finished_at


def test_process_output_is_logged_and_progress_bars_collapse():
    seen: list[str] = []
    code = "import sys; sys.stdout.write('loading\\n\\r10%\\r50%\\r100%\\nsaved\\r\\nno newline')"
    job = _wait(job_manager.submit("test", "output", _python(code, on_line=seen.append)))
    assert job.status == "succeeded", job.error
    assert _texts(job) == ["loading", "100%", "saved", "no newline"]
    assert not any(line.transient for line in job.log)
    assert [s for s in seen if s.endswith("%")] == ["10%", "50%", "100%"]


def test_failing_process_fails_the_job():
    job = _wait(job_manager.submit("test", "boom", _python("import sys; print('oh no'); sys.exit(3)")))
    assert job.status == "failed"
    assert "code 3" in job.error
    assert "oh no" in _texts(job)


def test_missing_program_fails_the_job_and_the_next_one_runs(tmp_path: Path):
    bad = job_manager.submit("test", "bad", lambda ctx: ctx.run_process([str(tmp_path / "nope")]))
    good = job_manager.submit("test", "good", lambda ctx: None)
    assert _wait(bad).status == "failed"
    assert _wait(good).status == "succeeded"


def test_cancel_stops_the_process_and_its_children(tmp_path: Path):
    marker = tmp_path / "child-finished"
    child = f"import time, pathlib; time.sleep(3); pathlib.Path({str(marker)!r}).touch()"
    code = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); print('up'); time.sleep(60)"
    job = job_manager.submit("test", "long", _python(code))
    _until(lambda: "up" in _texts(job))
    assert client.post(f"/api/jobs/{job.id}/cancel").status_code == 200
    assert _wait(job).status == "cancelled"
    assert job.error is None
    time.sleep(4)
    assert not marker.exists()


@pytest.mark.skipif(os.name == "nt", reason="taskkill cannot find the children of an exited process")
def test_cancel_reaches_a_child_that_outlived_its_parent():
    code = (
        "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); print('up')"
    )
    job = job_manager.submit("test", "orphan", _python(code))
    _until(lambda: "up" in _texts(job))
    time.sleep(0.5)
    job_manager.cancel(job)
    assert _wait(job).status == "cancelled"


def test_cancel_a_queued_job():
    release = threading.Event()
    first = job_manager.submit("test", "first", _block(release))
    queued = job_manager.submit("test", "queued", lambda ctx: pytest.fail("must not run"))
    job_manager.cancel(queued)
    assert queued.status == "cancelled"
    release.set()
    assert _wait(first).status == "succeeded"


def test_running_job_owns_the_gpu():
    release = threading.Event()
    job = job_manager.submit("test", "Training", _block(release))
    _until(lambda: job.status == "running" and gpu.model_lock._owner is not None)
    with pytest.raises(gpu.GpuBusyError, match="Training"):
        with gpu.model_lock:
            pass
    res = client.post("/api/models/unload")
    assert res.status_code == 409
    assert "Training" in res.json()["detail"]
    release.set()
    _wait(job)
    with gpu.model_lock:
        pass


def test_job_waits_for_model_work_already_running():
    with gpu.model_lock:
        job = job_manager.submit("test", "waits", lambda ctx: None)
        _until(lambda: gpu.model_lock._owner is not None)
        with gpu.model_lock:  # work in progress may take the lock again
            pass
        time.sleep(0.3)
        assert job.status == "running"
    assert _wait(job).status == "succeeded"


def test_models_are_unloaded_before_a_job(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(job_manager, "on_start", lambda: calls.append("unload"))
    _wait(job_manager.submit("test", "after", lambda ctx: calls.append("run")))
    assert calls == ["unload", "run"]


def test_rest_and_websocket_resume_after_a_reload():
    release = threading.Event()

    def run(ctx: JobContext) -> None:
        ctx.log("one")
        ctx.set_progress(step=1, total=2)
        _block(release)(ctx)
        ctx.log("two")

    job = job_manager.submit("test", "stream", run)
    _until(lambda: "one" in _texts(job))
    assert [j["id"] for j in client.get("/api/jobs").json()["jobs"]] == [job.id]
    assert client.delete(f"/api/jobs/{job.id}").status_code == 409

    with client.websocket_connect(f"/api/ws/jobs/{job.id}") as ws:
        first = ws.receive_json()
    assert [line["text"] for line in first["lines"]] == ["one"]
    assert first["job"]["progress"] == {"step": 1, "total": 2}

    since = first["lines"][-1]["seq"]
    with client.websocket_connect(f"/api/ws/jobs/{job.id}?since={since}") as ws:
        assert ws.receive_json()["lines"] == []
        release.set()
        received: list[str] = []
        while True:
            message = ws.receive_json()
            received += [line["text"] for line in message["lines"]]
            if message["job"]["status"] == "succeeded":
                break
    assert received == ["two"]
    assert client.get(f"/api/jobs/{job.id}?since={since}").json()["lines"][0]["text"] == "two"
    assert client.delete(f"/api/jobs/{job.id}").status_code == 200
    assert client.get(f"/api/jobs/{job.id}").status_code == 404


def test_old_finished_jobs_are_forgotten():
    manager = JobManager()
    jobs = [manager.submit("test", str(i), lambda ctx: None) for i in range(25)]
    _wait(jobs[-1])
    _until(lambda: len(manager.list()) == 20)
    assert manager.list()[0]["title"] == "5"
