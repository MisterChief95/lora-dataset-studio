from __future__ import annotations

import threading

# One model runs at a time: there is one GPU, and unloading must not pull a model out from under inference.
model_lock = threading.RLock()
