"""Dummy TTS: a sine tone whose length is proportional to the text, after a short
CPU busy-wait. For tests and for checking the pipeline without a real model."""

from __future__ import annotations

import math
import os
import time
from typing import Any

from .base import Audio, TTSAdapter


class DummyAdapter(TTSAdapter):
    name = "dummy"
    supported_devices = ("cpu",)
    supported_precisions = ("fp32",)
    sample_rate = 8000

    def cache_status(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        # Optional fake "weights" file, to test the cache / download flow without a real model.
        f = params.get("cache_file")
        if not f:
            return []
        return [{"name": "dummy weights", "cached": os.path.exists(f), "size_mb": 1.0, "path": f}]

    def prefetch(self, params: dict[str, Any], allow_download: bool = False) -> None:
        super().prefetch(params, allow_download)
        f = params.get("cache_file")
        if f and not os.path.exists(f):
            print(f"dummy: downloading {f}")
            with open(f, "w") as fh:
                fh.write("weights")

    def load(self, device: str, precision: str, params: dict[str, Any]) -> None:
        self.device, self.precision, self.params = device, precision, dict(params)
        self.audio_s_per_char = float(params.get("audio_s_per_char", 0.06))
        self.work_s_per_char = float(params.get("work_s_per_char", 0.0002))
        self.fail_on = params.get("fail_on")  # substring that raises, to test error handling
        self.crash_on = params.get("crash_on")  # substring that kills the process, to test recovery
        time.sleep(float(params.get("load_s", 0.05)))
        print("dummy: loaded")  # libraries print to stdout; the worker must keep its protocol clean

    def synthesize(self, text: str, language: str) -> Audio:
        if self.fail_on and self.fail_on in text:
            raise RuntimeError(f"dummy failure on {text[:20]!r}")
        if self.crash_on and self.crash_on in text:
            os._exit(3)
        end = time.perf_counter() + self.work_s_per_char * len(text)
        while time.perf_counter() < end:
            pass
        n = max(1, int(len(text) * self.audio_s_per_char * self.sample_rate))
        w = 2 * math.pi * 220.0 / self.sample_rate
        samples = [0.3 * math.sin(w * i) for i in range(n)]
        return Audio(samples, self.sample_rate, {"n_chunks": 1})
