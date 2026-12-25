from __future__ import annotations

import gc
import threading

# One model runs at a time: there is one GPU, and unloading must not pull a model out from under inference.
model_lock = threading.RLock()


def free_vram() -> None:
    """Release the memory of models that have just been dropped."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
