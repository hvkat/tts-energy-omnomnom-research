"""Qwen3-TTS (Qwen/Qwen3-TTS-12Hz-*) via the ``qwen-tts`` package.

Install in its **own** worker environment: ``qwen-tts`` pins ``transformers``
(0.1.x: ==4.57.3), which may clash with other models'. See README (venv per model).
PyTorch first (CUDA build for ``cuda``), then ``pip install -e ".[qwen3]"``.

MVP scope: the **CustomVoice** checkpoints (preset speakers, no reference clip).
The Base checkpoints (voice cloning) and VoiceDesign are phase 2 (RQ13).

Params (all optional):
    repo_id              "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    speaker              "Ryan"            preset speaker; Ryan / Aiden are English-native
    instruct             null              style instruction (ignored by the 0.6B models)
    revision             null              pin a Hugging Face commit
    model_dir            null              local folder with the full repo contents (no HF cache)
    attn_implementation  "sdpa"            or "flash_attention_2" (Linux, needs flash-attn), "eager"
    do_sample            null              null = the checkpoint's generate_config.json (sampling on);
                                           false = greedy, deterministic but can loop on long text
    max_new_tokens       null              codec tokens (12.5 per second of audio); null = checkpoint default
    generate_kwargs      {}                anything else for generate() (top_k, temperature, ...)
    cpu_threads          null              torch.set_num_threads(n) when set

Precisions: fp32 (cpu, cuda), bf16 (cuda; Ampere+), fp16 (cuda). On a 6 GB
laptop GPU the 0.6B model fits in bf16/fp32.

What is measured: ``synthesize`` = text tokenization + autoregressive codec
generation (talker + sub-talker) + the speech-tokenizer decoder to 24 kHz audio.
Sampling is seeded (the worker reseeds before each measurement), so repetitions
are reproducible on the same machine. Long texts are generated in one call
(no chunking; ``n_chunks`` = 1).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import Audio, NotCachedError, TTSAdapter

#: omnomnom language code -> Qwen3-TTS language name
LANGUAGES = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "de": "German",
             "fr": "French", "ru": "Russian", "pt": "Portuguese", "es": "Spanish", "it": "Italian"}
DEFAULT_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
#: approximate repo sizes, for the "about to download" message
APPROX_MB = {"0.6B": 2500, "1.7B": 4500}


class Qwen3TTSAdapter(TTSAdapter):
    name = "qwen3_tts"
    supported_devices = ("cpu", "cuda")
    supported_precisions = ("fp32", "bf16", "fp16")
    supported_languages = tuple(LANGUAGES)
    sample_rate = 24000

    def __init__(self) -> None:
        super().__init__()
        self.folder: str | None = None
        self.model = None

    @staticmethod
    def _settings(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "repo_id": params.get("repo_id", DEFAULT_REPO),
            "speaker": params.get("speaker", "Ryan"),
            "instruct": params.get("instruct"),
            "revision": params.get("revision"),
            "model_dir": params.get("model_dir"),
            "attn_implementation": params.get("attn_implementation", "sdpa"),
            "do_sample": params.get("do_sample"),
            "max_new_tokens": params.get("max_new_tokens"),
            "generate_kwargs": dict(params.get("generate_kwargs") or {}),
            "cpu_threads": params.get("cpu_threads"),
        }

    def check(self, device: str, precision: str, languages: list[str] | None = None) -> str | None:
        reason = super().check(device, precision, languages)
        if reason:
            return reason
        if device == "cpu" and precision == "fp16":
            return "precision 'fp16' on cpu is not supported for qwen3_tts (use fp32, or bf16)"
        if device == "cuda" and precision == "bf16":
            import torch

            if not torch.cuda.is_bf16_supported():
                return "precision 'bf16' needs an Ampere or newer GPU (torch.cuda.is_bf16_supported() is False)"
        try:
            import qwen_tts  # noqa: F401
        except ImportError as e:
            return f"qwen-tts is not installed in the worker environment ({e}); pip install -e \".[qwen3]\""
        return None

    # -- cache -----------------------------------------------------------------------
    @staticmethod
    def _complete(folder: Path) -> dict[str, bool]:
        """Which parts of a checkpoint folder are present."""
        return {
            "config": (folder / "config.json").is_file(),
            "weights": any(folder.glob("*.safetensors")),
            "speech_tokenizer": (folder / "speech_tokenizer" / "config.json").is_file()
            and any((folder / "speech_tokenizer").glob("*.safetensors")),
        }

    def _folder(self, s: dict[str, Any]) -> Path | None:
        if s["model_dir"]:
            return Path(s["model_dir"])
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(repo_id=s["repo_id"], filename="config.json", revision=s["revision"])
        return Path(p).parent if isinstance(p, str) else None

    def cache_status(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        s = self._settings(params)
        folder = self._folder(s)
        have = self._complete(folder) if folder else dict.fromkeys(("config", "weights", "speech_tokenizer"), False)
        size = next((v for k, v in APPROX_MB.items() if k in s["repo_id"]), None)
        where = str(folder) if s["model_dir"] else s["repo_id"]
        names = {"config": "config.json", "weights": "model weights (*.safetensors)",
                 "speech_tokenizer": "speech_tokenizer/"}
        sizes = {"config": 0.01, "weights": size * 0.7 if size else None,
                 "speech_tokenizer": size * 0.3 if size else None}
        return [{"name": f"{where}/{names[k]}", "key": k, "cached": ok,
                 "path": str(folder.resolve()) if ok and folder else None, "size_mb": sizes[k]}
                for k, ok in have.items()]

    def prefetch(self, params: dict[str, Any], allow_download: bool = False) -> None:
        s = self._settings(params)
        missing = [i for i in self.cache_status(params) if not i["cached"]]
        if missing and not allow_download:
            raise NotCachedError(missing)
        if missing:
            from huggingface_hub import snapshot_download

            print(f"qwen3_tts: downloading {s['repo_id']} (~{sum(i['size_mb'] or 0 for i in missing):,.0f} MB)")
            snapshot_download(repo_id=s["repo_id"], revision=s["revision"], local_dir=s["model_dir"])
            missing = [i for i in self.cache_status(params) if not i["cached"]]
            if missing:
                raise NotCachedError(missing)
        self.folder = str(self._folder(s))

    # -- model -----------------------------------------------------------------------
    def load(self, device: str, precision: str, params: dict[str, Any]) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel

        self.device, self.precision, self.params = device, precision, dict(params)
        s = self._s = self._settings(params)
        if s["cpu_threads"]:
            torch.set_num_threads(int(s["cpu_threads"]))
        if self.folder is None:  # load() without prefetch(): local files only
            self.prefetch(params, allow_download=False)
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        kw = {"device_map": "cuda:0" if device == "cuda" else "cpu",
              "attn_implementation": s["attn_implementation"], "local_files_only": True}
        try:
            self.model = Qwen3TTSModel.from_pretrained(self.folder, dtype=dtype, **kw)
        except TypeError:  # older transformers: torch_dtype
            self.model = Qwen3TTSModel.from_pretrained(self.folder, torch_dtype=dtype, **kw)
        mtype = getattr(self.model.model, "tts_model_type", None)
        if mtype != "custom_voice":
            raise ValueError(f"{s['repo_id']} is a {mtype!r} checkpoint; this adapter supports CustomVoice "
                             "checkpoints (preset speakers) only, e.g. Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
        speakers = self.model.get_supported_speakers()
        if speakers is not None and s["speaker"].lower() not in speakers:
            raise ValueError(f"speaker {s['speaker']!r} not in this checkpoint (has: {speakers})")
        self.sync()

    def synthesize(self, text: str, language: str) -> Audio:
        import numpy as np
        import torch

        s = self._s
        if language not in LANGUAGES:
            raise ValueError(f"qwen3_tts does not speak {language!r} (supports {list(LANGUAGES)})")
        kw = dict(s["generate_kwargs"])
        for k in ("do_sample", "max_new_tokens"):
            if s[k] is not None:
                kw[k] = s[k]
        with torch.inference_mode():
            wavs, sr = self.model.generate_custom_voice(text=text, speaker=s["speaker"],
                                                        language=LANGUAGES[language], instruct=s["instruct"], **kw)
        self.sample_rate = int(sr)
        w = wavs[0]
        if hasattr(w, "detach"):
            w = w.detach().float().cpu().numpy()
        samples = np.asarray(w, dtype="float32").reshape(-1)
        return Audio(samples, self.sample_rate, {"n_chunks": 1})

    def unload(self) -> None:
        self.model = None
        if self.device == "cuda":
            import torch

            torch.cuda.empty_cache()

    def info(self) -> dict[str, Any]:
        d = super().info()
        s = self._settings(self.params)
        d.update({k: v for k, v in s.items() if k != "cpu_threads"})
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", self.folder or "")
        d["model_revision"] = m.group(1) if m else None
        d["folder"] = self.folder
        if self.model is not None:
            inner = self.model.model
            d.update({k: getattr(inner, k, None) for k in ("tts_model_type", "tts_model_size", "tokenizer_type")})
            d["generate_defaults"] = getattr(self.model, "generate_defaults", None)
        try:
            import importlib.metadata as md

            d["qwen_tts_version"] = md.version("qwen-tts")
            d["transformers_version"] = md.version("transformers")
        except Exception:
            pass
        return d
