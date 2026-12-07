"""Sharing the GPU: cap this process's memory so other users of the card (e.g. a Whisper service) keep room, and
survive CUDA OOM by splitting work instead of crashing.

VERITLT_GPU_GB (default 12) = the most PyTorch may allocate in this process (plus ~0.5 GB CUDA context).
"""
from __future__ import annotations

import os

_DONE = False


def limit_gpu(default_gb: float = 12.0) -> None:
    global _DONE
    import torch
    if _DONE or not torch.cuda.is_available():
        return
    gb = float(os.environ.get("VERITLT_GPU_GB", default_gb))
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    if gb < total:
        torch.cuda.set_per_process_memory_fraction(gb / total, 0)
    _DONE = True
    print(f"GPU cap: {min(gb, total):.1f} of {total:.1f} GiB (VERITLT_GPU_GB)", flush=True)


def oom_safe(fn, items: list) -> list:
    """fn(list) -> list of the same length. On CUDA OOM the list is halved recursively; a single item that still
    does not fit raises (the caller's resumable loop then stops cleanly and can be rerun with a smaller cap / chunk)."""
    import torch
    try:
        return fn(items)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(items) <= 1:
            raise
        h = len(items) // 2
        return oom_safe(fn, items[:h]) + oom_safe(fn, items[h:])
