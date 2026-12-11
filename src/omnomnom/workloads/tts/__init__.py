"""TTS adapters. Adapters are imported lazily, inside the worker process, so the
core package never imports torch or model libraries."""

from __future__ import annotations

import importlib

from .base import Audio, NotCachedError, TTSAdapter

ADAPTERS = {
    "kokoro": "omnomnom.workloads.tts.kokoro_adapter:KokoroAdapter",
    "piper": "omnomnom.workloads.tts.piper_adapter:PiperAdapter",
    "qwen3_tts": "omnomnom.workloads.tts.qwen3_tts_adapter:Qwen3TTSAdapter",
    "dummy": "omnomnom.workloads.tts.dummy:DummyAdapter",
}


def get_adapter_class(name: str) -> type[TTSAdapter]:
    """Look up an adapter by registry name or by ``package.module:Class``."""
    target = ADAPTERS.get(name, name)
    if ":" not in target:
        raise KeyError(f"unknown adapter {name!r} (known: {', '.join(ADAPTERS)}; or use 'module:Class')")
    mod, cls = target.split(":", 1)
    return getattr(importlib.import_module(mod), cls)


__all__ = ["ADAPTERS", "Audio", "NotCachedError", "TTSAdapter", "get_adapter_class"]
