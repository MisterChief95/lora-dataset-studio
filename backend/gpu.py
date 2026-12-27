from __future__ import annotations

import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager


class GpuBusyError(RuntimeError):
    """A background job owns the GPU."""


class _GpuLock:
    """Reentrant lock around model work that a background job can reserve for a whole run.

    While it is reserved, other threads get GpuBusyError instead of waiting, possibly for hours.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._guard = threading.Lock()
        self._local = threading.local()
        self._owner: int | None = None
        self._label = ""

    def _check(self) -> None:
        # A thread already inside the lock finishes its work, including the locks it takes on the way
        if getattr(self._local, "depth", 0) or self._owner in (None, threading.get_ident()):
            return
        raise GpuBusyError(f"The GPU is busy with a background job: {self._label}. Cancel it or wait for it to finish.")

    def __enter__(self) -> None:
        while True:
            self._check()
            if self._lock.acquire(timeout=0.2):
                break
        try:
            self._check()  # reserved while this thread waited
        except GpuBusyError:
            self._lock.release()
            raise
        self._local.depth = getattr(self._local, "depth", 0) + 1

    def __exit__(self, *exc: object) -> None:
        self._local.depth -= 1
        self._lock.release()

    @contextmanager
    def reserve(self, label: str, cancelled: threading.Event) -> Iterator[bool]:
        """Keep the GPU for this thread. Waits for current model work; yields False if cancelled first."""
        with self._guard:
            if self._owner is not None:
                raise GpuBusyError(f"The GPU is busy with a background job: {self._label}.")
            self._owner, self._label = threading.get_ident(), label
        acquired = False
        try:
            while not acquired and not cancelled.is_set():
                acquired = self._lock.acquire(timeout=0.2)
            yield acquired
        finally:
            if acquired:
                self._lock.release()
            self._owner = None


# One model runs at a time: there is one GPU, and unloading must not pull a model out from under inference.
model_lock = _GpuLock()


def free_vram() -> None:
    """Release the memory of models that have just been dropped."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
