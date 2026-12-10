"""TTS adapter interface. One small adapter per model family.

The worker process calls, in order::

    a = Adapter()
    a.check(device, precision, language)   # None, or a reason it is unsupported
    a.cache_status(params)                  # what is / is not in the local cache (no network)
    a.prefetch(params, allow_download)      # resolve local files; download only if allowed (NOT measured)
    a.load(device, precision, params)       # measured as "model load"
    a.synthesize(text, language)            # measured, many times
    a.sync()                                # called inside the measurement: wait for the device
    a.unload()

``synthesize`` must return the complete audio (no lazy generators), so that all
work happens inside the measured block.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from typing import Any, ClassVar


class NotCachedError(RuntimeError):
    """Model files are missing from the local cache and downloading was not allowed."""

    def __init__(self, items: list[dict[str, Any]]):
        self.items = items
        names = ", ".join(i["name"] for i in items)
        super().__init__(f"not in local cache: {names}")


@dataclass
class Audio:
    samples: Any  # 1-D float array (numpy) or list of floats in [-1, 1]
    sample_rate: int
    meta: dict[str, Any] = field(default_factory=dict)  # e.g. {"n_chunks": 3}

    @property
    def duration_s(self) -> float:
        n = len(self.samples)
        return n / self.sample_rate if self.sample_rate else 0.0


class TTSAdapter:
    name: ClassVar[str] = "base"
    supported_devices: ClassVar[tuple[str, ...]] = ("cpu",)
    supported_precisions: ClassVar[tuple[str, ...]] = ("fp32",)
    #: language codes; empty = any
    supported_languages: ClassVar[tuple[str, ...]] = ()
    sample_rate: int = 0

    def __init__(self) -> None:
        self.device: str | None = None
        self.precision: str | None = None
        self.params: dict[str, Any] = {}

    # -- capability ------------------------------------------------------------------
    def check(self, device: str, precision: str, languages: list[str] | None = None) -> str | None:
        if device not in self.supported_devices:
            return f"device {device!r} not supported by {self.name} (supports {list(self.supported_devices)})"
        if precision not in self.supported_precisions:
            return (f"precision {precision!r} not supported by {self.name} "
                    f"(supports {list(self.supported_precisions)})")
        if self.supported_languages:
            bad = [lang for lang in (languages or []) if lang not in self.supported_languages]
            if bad:
                return f"language(s) {bad} not supported by {self.name} (supports {list(self.supported_languages)})"
        if device == "cuda":
            try:
                import torch
            except ImportError:
                return "device 'cuda' needs PyTorch with CUDA in the worker environment"
            if not torch.cuda.is_available():
                return "device 'cuda' requested but torch.cuda.is_available() is False"
        return None

    # -- lifecycle -------------------------------------------------------------------
    def cache_status(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Files/packages the model needs, checked locally without network access.

        One dict per item: ``{"name", "cached": bool, "size_mb": approx or None, "path": ...}``.
        Empty list = nothing to download.
        """
        return []

    def prefetch(self, params: dict[str, Any], allow_download: bool = False) -> None:
        """Resolve everything ``load`` needs to local files, so that ``load`` does no network I/O.

        Raises NotCachedError if something is missing and ``allow_download`` is False.
        """
        missing = [i for i in self.cache_status(params) if not i["cached"]]
        if missing and not allow_download:
            raise NotCachedError(missing)

    def load(self, device: str, precision: str, params: dict[str, Any]) -> None:
        raise NotImplementedError

    def synthesize(self, text: str, language: str) -> Audio:
        raise NotImplementedError

    def unload(self) -> None:
        pass

    # -- helpers ---------------------------------------------------------------------
    def info(self) -> dict[str, Any]:
        """Static facts for the results (model revision, voice, ...)."""
        return {"adapter": self.name, "sample_rate": self.sample_rate}

    def sync(self) -> None:
        """Block until queued device work is done (so timings and energy are complete)."""
        if self.device == "cuda" and "torch" in sys.modules:
            import torch

            torch.cuda.synchronize()

    def set_seed(self, seed: int) -> None:
        random.seed(seed)
        if "numpy" in sys.modules:
            import numpy as np

            np.random.seed(seed % 2**32)
        if "torch" in sys.modules:
            import torch

            torch.manual_seed(seed)

    def reset_peak_memory(self) -> None:
        if self.device == "cuda" and "torch" in sys.modules:
            import torch

            torch.cuda.reset_peak_memory_stats()

    def peak_memory_mb(self) -> float | None:
        if self.device == "cuda" and "torch" in sys.modules:
            import torch

            return torch.cuda.max_memory_allocated() / 2**20
        return None
