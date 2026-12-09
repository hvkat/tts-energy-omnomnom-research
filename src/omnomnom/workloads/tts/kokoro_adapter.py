"""Kokoro-82M (hexgrad/Kokoro-82M) via the ``kokoro`` package (>= 0.9.4).

Install in the worker environment: ``pip install -e ".[kokoro]"`` plus PyTorch
(CUDA build for ``cuda``). Python 3.10-3.12.

Params (all optional):
    voice          "af_heart"           Kokoro voice; first letter = accent (a: US, b: UK, ...)
    speed          1.0
    lang_code      derived from voice   Kokoro pipeline language code (a, b, e, f, h, i, j, p, z)
    repo_id        "hexgrad/Kokoro-82M"
    split_pattern  "\\n+"               Kokoro splits input text on this before its own chunking
    cpu_threads    null                 torch.set_num_threads(n) when set

Notes on what is measured: ``synthesize`` covers the whole user-visible cost,
i.e. grapheme-to-phoneme conversion (misaki + spaCy, always on CPU) *and* the
neural model (on ``device``). Kokoro chunks long text internally (about 510
phonemes per chunk); the number of chunks is reported as ``n_chunks``.
"""

from __future__ import annotations

import re
from typing import Any

from .base import Audio, TTSAdapter

#: omnomnom language code -> Kokoro lang codes that speak it
LANG_TO_KOKORO = {"en": ("a", "b"), "es": ("e",), "fr": ("f",), "hi": ("h",), "it": ("i",),
                  "pt": ("p",), "ja": ("j",), "zh": ("z",)}
MODEL_FILES = {"hexgrad/Kokoro-82M": "kokoro-v1_0.pth", "hexgrad/Kokoro-82M-v1.1-zh": "kokoro-v1_1-zh.pth"}


class KokoroAdapter(TTSAdapter):
    name = "kokoro"
    supported_devices = ("cpu", "cuda")
    supported_precisions = ("fp32",)  # fp16 / int8 (ONNX) are phase 2
    supported_languages = tuple(LANG_TO_KOKORO)
    sample_rate = 24000

    def __init__(self) -> None:
        super().__init__()
        self._files: dict[str, str] = {}
        self.model = None
        self.pipeline = None

    # ------------------------------------------------------------------------------
    @staticmethod
    def _settings(params: dict[str, Any]) -> dict[str, Any]:
        voice = params.get("voice", "af_heart")
        repo = params.get("repo_id", "hexgrad/Kokoro-82M")
        return {
            "voice": voice,
            "repo_id": repo,
            "lang_code": params.get("lang_code") or voice[0],
            "speed": float(params.get("speed", 1.0)),
            "split_pattern": params.get("split_pattern", r"\n+"),
            "cpu_threads": params.get("cpu_threads"),
        }

    def check(self, device: str, precision: str, languages: list[str] | None = None) -> str | None:
        reason = super().check(device, precision, languages)
        if reason:
            return reason
        try:
            import kokoro  # noqa: F401
        except ImportError as e:
            return f"kokoro is not installed in the worker environment ({e}); pip install -e \".[kokoro]\""
        return None

    def _check_language(self, s: dict[str, Any], language: str) -> None:
        ok = LANG_TO_KOKORO.get(language, ())
        if s["lang_code"] not in ok:
            raise ValueError(f"voice {s['voice']!r} / lang_code {s['lang_code']!r} does not speak {language!r} "
                             f"(expected lang_code in {list(ok)})")

    def prefetch(self, params: dict[str, Any]) -> None:
        from huggingface_hub import hf_hub_download
        from kokoro import KPipeline

        s = self._settings(params)
        repo = s["repo_id"]
        self._files = {
            "config": hf_hub_download(repo_id=repo, filename="config.json"),
            "model": hf_hub_download(repo_id=repo, filename=MODEL_FILES.get(repo, "kokoro-v1_0.pth")),
            "voice": hf_hub_download(repo_id=repo, filename=f"voices/{s['voice']}.pt"),
        }
        # A model-less pipeline initialises the G2P (downloads the spaCy model on first use).
        KPipeline(lang_code=s["lang_code"], repo_id=repo, model=False)

    def load(self, device: str, precision: str, params: dict[str, Any]) -> None:
        import torch
        from kokoro import KModel, KPipeline

        self.device, self.precision, self.params = device, precision, dict(params)
        s = self._s = self._settings(params)
        if s["cpu_threads"]:
            torch.set_num_threads(int(s["cpu_threads"]))
        if not self._files:  # load() without prefetch(): let kokoro download
            self.prefetch(params)
        self.model = KModel(repo_id=s["repo_id"], config=self._files["config"], model=self._files["model"])
        self.model = self.model.to(device).eval()
        self.pipeline = KPipeline(lang_code=s["lang_code"], repo_id=s["repo_id"], model=self.model)
        self.pipeline.load_voice(self._files["voice"])  # local path: no network in the measured block
        self.sync()

    def synthesize(self, text: str, language: str) -> Audio:
        import numpy as np
        import torch

        s = self._s
        self._check_language(s, language)
        parts, n_chunks, n_phonemes = [], 0, 0
        with torch.inference_mode():
            for r in self.pipeline(text, voice=self._files["voice"], speed=s["speed"],
                                   split_pattern=s["split_pattern"]):
                if r.audio is None:
                    continue
                parts.append(r.audio.detach().float().cpu())
                n_chunks += 1
                n_phonemes += len(r.phonemes or "")
        samples = torch.cat(parts).numpy() if parts else np.zeros(0, dtype="float32")
        return Audio(samples, self.sample_rate, {"n_chunks": n_chunks, "n_phonemes": n_phonemes})

    def unload(self) -> None:
        self.model = self.pipeline = None
        if self.device == "cuda":
            import torch

            torch.cuda.empty_cache()

    def info(self) -> dict[str, Any]:
        d = super().info()
        s = self._settings(self.params)
        d.update({k: s[k] for k in ("voice", "repo_id", "lang_code", "speed")})
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", self._files.get("model", ""))
        d["model_revision"] = m.group(1) if m else None
        d["files"] = dict(self._files)
        try:
            import importlib.metadata as md

            d["kokoro_version"] = md.version("kokoro")
            d["misaki_version"] = md.version("misaki")
        except Exception:
            pass
        return d
