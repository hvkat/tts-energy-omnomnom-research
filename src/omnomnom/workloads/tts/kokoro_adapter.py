"""Kokoro-82M (hexgrad/Kokoro-82M) via the ``kokoro`` package (>= 0.9.4).

Install in the worker environment: ``pip install -e ".[kokoro]"`` plus PyTorch
(CUDA build for ``cuda``). Python 3.10-3.12.

Params (all optional):
    voice          "af_heart"           Kokoro voice; first letter = accent (a: US, b: UK, ...)
    speed          1.0
    lang_code      derived from voice   Kokoro pipeline language code (a, b, e, f, h, i, j, p, z)
    repo_id        "hexgrad/Kokoro-82M"
    revision       null                 pin a Hugging Face commit (null = whatever is cached / latest)
    model_dir      null                 local folder with config.json, kokoro-v1_0.pth, voices/<voice>.pt;
                                        when set, Hugging Face (and its cache) is not used at all
    split_pattern  "\\n+"               Kokoro splits input text on this before its own chunking
    cpu_threads    null                 torch.set_num_threads(n) when set

Notes on what is measured: ``synthesize`` covers the whole user-visible cost,
i.e. grapheme-to-phoneme conversion (misaki + spaCy, always on CPU) *and* the
neural model (on ``device``). Kokoro chunks long text internally (about 510
phonemes per chunk); the number of chunks is reported as ``n_chunks``. Exception:
for Japanese it looks for ASCII sentence ends only and would silently cut long text
off, so the adapter splits it first (sentences grouped up to 130 characters).
Japanese also needs the ``ja`` extra: ``pip install -e ".[ja]"``.

Cache: weights live in the Hugging Face cache (``~/.cache/huggingface``, or
``HF_HOME``), the G2P needs the spaCy package ``en_core_web_sm``. ``cache_status``
checks both without network access; ``load`` only ever reads local files, so a
fully cached model works offline and never contacts Hugging Face. With
``model_dir`` the weights come from that folder instead (``omnomnom cache
--download`` can fill it). spaCy's model is a pip package either way; offline,
install it from a wheel: ``pip install en_core_web_sm-3.8.0-py3-none-any.whl``.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

from ... import japanese
from .base import Audio, NotCachedError, TTSAdapter

#: omnomnom language code -> Kokoro lang codes that speak it
LANG_TO_KOKORO = {"en": ("a", "b"), "es": ("e",), "fr": ("f",), "hi": ("h",), "it": ("i",),
                  "pt": ("p",), "ja": ("j",), "zh": ("z",)}
MODEL_FILES = {"hexgrad/Kokoro-82M": "kokoro-v1_0.pth", "hexgrad/Kokoro-82M-v1.1-zh": "kokoro-v1_1-zh.pth"}
SPACY_EN = "en_core_web_sm"
MAX_PHONEMES = 510  # per chunk; for non-English text Kokoro cuts off the rest
#: approximate download sizes, for the "about to download" message
APPROX_MB = {"config": 0.01, "model": 327.0, "voice": 0.5, "spacy": 13.0}


def spacy_model_installed(name: str = SPACY_EN) -> bool:
    return importlib.util.find_spec(name) is not None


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
            "revision": params.get("revision"),
            "model_dir": params.get("model_dir"),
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

    @staticmethod
    def _hf_files(s: dict[str, Any]) -> dict[str, str]:
        repo = s["repo_id"]
        return {"config": "config.json", "model": MODEL_FILES.get(repo, "kokoro-v1_0.pth"),
                "voice": f"voices/{s['voice']}.pt"}

    def cache_status(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        s = self._settings(params)
        items = []
        for key, fname in self._hf_files(s).items():
            if s["model_dir"]:
                p = Path(s["model_dir"]) / fname
                ok, path, name = p.is_file(), str(p.resolve()), str(p)
            else:
                from huggingface_hub import try_to_load_from_cache

                path = try_to_load_from_cache(repo_id=s["repo_id"], filename=fname, revision=s["revision"])
                ok = isinstance(path, str)  # None or a "known missing" sentinel otherwise
                name = f"{s['repo_id']}/{fname}"
            items.append({"name": name, "key": key, "cached": ok, "path": path if ok else None,
                          "size_mb": APPROX_MB[key]})
        if s["lang_code"] in "ab":  # English G2P (misaki) needs spaCy's small English model
            items.append({"name": f"spaCy package {SPACY_EN}", "key": "spacy",
                          "cached": spacy_model_installed(), "path": None,
                          "size_mb": APPROX_MB["spacy"]})
        if s["lang_code"] == "j":
            items.append(japanese.package_item(japanese.KOKORO_MODULES))
        return items

    def prefetch(self, params: dict[str, Any], allow_download: bool = False) -> None:
        s = self._settings(params)
        items = self.cache_status(params)
        missing = [i for i in items if not i["cached"]]
        if missing and (not allow_download or any(i["key"] == "ja_packages" for i in missing)):
            raise NotCachedError(missing)  # pip packages are never installed from here
        files = {i["key"]: i["path"] for i in items if i["cached"] and i["path"]}
        if missing:
            from huggingface_hub import hf_hub_download

            names = self._hf_files(s)
            for i in missing:
                print(f"kokoro: downloading {i['name']} (~{i['size_mb']:g} MB)")
                if i["key"] == "spacy":
                    import spacy.cli

                    spacy.cli.download(SPACY_EN)
                    importlib.invalidate_caches()
                else:
                    files[i["key"]] = hf_hub_download(repo_id=s["repo_id"], filename=names[i["key"]],
                                                      revision=s["revision"], local_dir=s["model_dir"])
        self._files = {k: files[k] for k in ("config", "model", "voice")}

    def load(self, device: str, precision: str, params: dict[str, Any]) -> None:
        import torch
        from kokoro import KModel, KPipeline

        self.device, self.precision, self.params = device, precision, dict(params)
        s = self._s = self._settings(params)
        if s["cpu_threads"]:
            torch.set_num_threads(int(s["cpu_threads"]))
        if not self._files:  # load() without prefetch(): local files only
            self.prefetch(params, allow_download=False)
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
        pieces: str | list[str] = text
        if s["lang_code"] == "j":
            pieces = [p for seg in re.split(s["split_pattern"], text) for p in japanese.split_text(seg)]
        with torch.inference_mode():
            for r in self.pipeline(pieces, voice=self._files["voice"], speed=s["speed"],
                                   split_pattern=s["split_pattern"]):
                if s["lang_code"] not in "ab" and len(r.phonemes or "") >= MAX_PHONEMES:
                    raise ValueError(f"Kokoro cut a chunk at {MAX_PHONEMES} phonemes, part of the text would be "
                                     f"missing: {r.graphemes[:40]!r}...")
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
        d.update({k: s[k] for k in ("voice", "repo_id", "revision", "model_dir", "lang_code", "speed")})
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", self._files.get("model", ""))  # None for model_dir
        d["model_revision"] = m.group(1) if m else None
        d["files"] = dict(self._files)
        try:
            import importlib.metadata as md

            d["kokoro_version"] = md.version("kokoro")
            d["misaki_version"] = md.version("misaki")
        except Exception:
            pass
        return d
