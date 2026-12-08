"""Synthetic loads to validate meters: known on/off power steps."""

from __future__ import annotations

import multiprocessing as mp
import os
import time


def _spin(seconds: float) -> int:
    end = time.perf_counter() + seconds
    n = 0
    x = 1.0001
    while time.perf_counter() < end:
        for _ in range(10_000):
            x = x * 1.0000001 % 7.0
        n += 1
    return n


def cpu_burn(seconds: float, workers: int | None = None) -> int:
    """Busy-loop on ``workers`` processes (default: all logical CPUs)."""
    workers = workers or os.cpu_count() or 1
    if workers == 1:
        return _spin(seconds)
    ctx = mp.get_context("spawn")  # same behaviour on Windows and Linux
    with ctx.Pool(workers) as pool:
        return sum(pool.map(_spin, [seconds] * workers))


def gpu_available() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "torch not installed (GPU load needs PyTorch with CUDA)"
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False (CPU-only torch build or no driver)"
    return True, torch.cuda.get_device_name(0)


def gpu_burn(seconds: float, size: int = 4096, dtype: str = "float16") -> int:
    """Repeated matmuls on the GPU for ``seconds`` (synchronized)."""
    import torch

    dt = getattr(torch, dtype)
    a = torch.randn(size, size, device="cuda", dtype=dt)
    b = torch.randn(size, size, device="cuda", dtype=dt)
    torch.cuda.synchronize()
    end = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < end:
        for _ in range(10):
            a = (a @ b).clamp_(-1, 1)
        torch.cuda.synchronize()
        n += 10
    del a, b
    torch.cuda.empty_cache()
    return n


def gpu_warmup() -> None:
    """Create the CUDA context outside the measurement (it costs seconds and joules)."""
    import torch

    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
