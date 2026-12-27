"""Long-running GPU jobs, such as LoRA training: one at a time, queued, cancellable, with a log.

Jobs live in memory, so they survive a page reload but not a server restart.
"""

from __future__ import annotations

import codecs
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from gpu import model_lock

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
FINISHED: tuple[JobStatus, ...] = ("succeeded", "failed", "cancelled")

MAX_LOG_LINES = 5000
MAX_LINE_CHARS = 4000
MAX_FINISHED_JOBS = 20
_KILL_GRACE_SECONDS = 10.0
_LINE_END = re.compile(r"(\r\n|\n|\r)")


class JobCancelled(Exception):
    pass


@dataclass
class LogLine:
    seq: int
    text: str
    # Ended by "\r" (a progress bar): the next line replaces it
    transient: bool = False


@dataclass(eq=False)
class Job:
    id: str
    kind: str
    title: str
    run: Callable[[JobContext], None]
    status: JobStatus = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    # Bumped on every change, so a stream knows when to send
    version: int = 0
    log: deque[LogLine] = field(default_factory=lambda: deque(maxlen=MAX_LOG_LINES))
    next_seq: int = 1
    cancel_event: threading.Event = field(default_factory=threading.Event)
    process: subprocess.Popen[bytes] | None = None


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop a process and everything it started (trainers start data loader workers)."""
    if os.name == "nt":
        if process.poll() is None:  # taskkill cannot find the children of a process that has exited
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
        return

    def send(sig: signal.Signals) -> bool:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return False
        return True

    # The whole group, even if its leader has exited: a child left behind keeps the output pipe open
    if send(signal.SIGTERM):
        force = threading.Timer(_KILL_GRACE_SECONDS, send, args=(signal.SIGKILL,))
        force.daemon = True
        force.start()


class JobContext:
    """What a running job uses to report and to start its process."""

    def __init__(self, manager: JobManager, job: Job) -> None:
        self._manager = manager
        self._job = job

    @property
    def cancelled(self) -> bool:
        return self._job.cancel_event.is_set()

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelled

    def log(self, text: str, transient: bool = False) -> None:
        self._manager._append(self._job, text, transient)

    def set_progress(self, **values: Any) -> None:
        self._manager._update(self._job, progress={**self._job.progress, **values})

    def run_process(
        self,
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> None:
        """Run a program, streaming its output into the log. Raises if it fails or the job is cancelled.

        `args` is never passed through a shell. `on_line` sees every line, progress bar updates included.
        """
        self.check_cancelled()
        process = subprocess.Popen(
            list(args),
            cwd=cwd,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env or {})},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        with self._manager._lock:
            self._job.process = process
        try:
            if self.cancelled:  # cancelled while it was starting
                _kill_tree(process)
            self._read_output(process, on_line)
            code = process.wait()
        finally:
            _kill_tree(process)  # does nothing unless reading or on_line raised
            process.wait()
            process.stdout.close()
            with self._manager._lock:
                self._job.process = None
        self.check_cancelled()
        if code != 0:
            raise RuntimeError(f"{Path(args[0]).name} exited with code {code}. The log has the details.")

    def _read_output(self, process: subprocess.Popen[bytes], on_line: Callable[[str], None] | None) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        while True:
            chunk = process.stdout.read1(65536)
            pending += decoder.decode(chunk, final=not chunk)
            *parts, pending = _LINE_END.split(pending)
            for text, end in zip(parts[::2], parts[1::2], strict=True):
                self.log(text, transient=end == "\r")
                if on_line and text:
                    on_line(text)
            if len(pending) > MAX_LINE_CHARS:
                self.log(pending)
                pending = ""
            if not chunk:
                break
        if pending:
            self.log(pending)
            if on_line:
                on_line(pending)


class JobManager:
    """Runs jobs one at a time on a worker thread, holding the GPU for each."""

    def __init__(self, on_start: Callable[[], None] | None = None) -> None:
        self.on_start = on_start  # frees the GPU before a job runs
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._jobs: dict[str, Job] = {}  # in creation order
        self._queue: deque[Job] = deque()
        self._worker: threading.Thread | None = None

    def submit(
        self, kind: str, title: str, run: Callable[[JobContext], None], progress: dict[str, Any] | None = None
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, kind=kind, title=title, run=run, progress=dict(progress or {}))
        with self._lock:
            self._jobs[job.id] = job
            self._queue.append(job)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, name="job-worker", daemon=True)
                self._worker.start()
            self._wake.notify()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def summary(self, job: Job) -> dict[str, Any]:
        with self._lock:
            return {
                "id": job.id,
                "kind": job.kind,
                "title": job.title,
                "status": job.status,
                "created_at": job.created_at,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
                "error": job.error,
                "progress": dict(job.progress),
                "cancelling": job.cancel_event.is_set() and job.status not in FINISHED,
            }

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self.summary(job) for job in self._jobs.values()]

    def snapshot(self, job: Job, since: int = 0) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
        """(version, summary, log lines after `since`), taken together."""
        with self._lock:
            lines = [vars(line).copy() for line in job.log if line.seq > since]
            return job.version, self.summary(job), lines

    def cancel(self, job: Job) -> None:
        with self._lock:
            if job.status in FINISHED:
                return
            job.cancel_event.set()
            job.version += 1
            if job.status == "queued":
                self._queue.remove(job)
                self._finish(job, "cancelled")
            process = job.process
        if process is not None:
            _kill_tree(process)

    def remove(self, job: Job) -> bool:
        """Forget a finished job."""
        with self._lock:
            if job.status not in FINISHED:
                return False
            self._jobs.pop(job.id, None)
            return True

    def shutdown(self) -> None:
        """Cancel everything, so no trainer outlives the app."""
        with self._lock:
            jobs = [job for job in self._jobs.values() if job.status not in FINISHED]
        for job in reversed(jobs):  # queued first, so none of them starts
            self.cancel(job)

    def _append(self, job: Job, text: str, transient: bool) -> None:
        text = text[:MAX_LINE_CHARS]
        with self._lock:
            last = job.log[-1] if job.log else None
            if not text:
                # A bare newline after a progress bar keeps the bar's last state
                if transient or last is None or not last.transient:
                    return
                text = last.text
            if last is not None and last.transient:
                job.log.pop()
            job.log.append(LogLine(job.next_seq, text, transient))
            job.next_seq += 1
            job.version += 1

    def _update(self, job: Job, **values: Any) -> None:
        with self._lock:
            for name, value in values.items():
                setattr(job, name, value)
            job.version += 1

    def _finish(self, job: Job, status: JobStatus, error: str | None = None) -> None:
        self._update(job, status=status, error=error, finished_at=time.time())
        finished = [j for j in self._jobs.values() if j.status in FINISHED]
        for old in finished[:-MAX_FINISHED_JOBS]:
            del self._jobs[old.id]

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue:
                    self._wake.wait()
                job = self._queue.popleft()
                self._update(job, status="running", started_at=time.time())
            self._run(job)

    def _run(self, job: Job) -> None:
        status: JobStatus = "succeeded"
        error = None
        context = JobContext(self, job)
        try:
            with model_lock.reserve(job.title, job.cancel_event) as reserved:
                context.check_cancelled()
                assert reserved
                if self.on_start:
                    self.on_start()
                job.run(context)
                context.check_cancelled()
        except JobCancelled:
            status = "cancelled"
        except BaseException as exc:  # the worker must survive anything a job does
            # Killing a job's process can surface as some other error
            status = "cancelled" if job.cancel_event.is_set() else "failed"
            if status == "failed":
                error = str(exc) or type(exc).__name__
                context.log(f"Error: {error}")
        with self._lock:
            self._finish(job, status, error)
