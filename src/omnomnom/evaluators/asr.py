"""ASR backends for the intelligibility round-trip (TTS audio -> text -> WER/CER).

Runs inside the ASR worker process (``omnomnom.evaluators.asr_worker``), after the
energy measurements, so ASR cost is never part of a measured run.

Backends:
    transformers  (default) Whisper via Hugging Face ``transformers`` + PyTorch.
                  Same cache rules as the TTS models: ``load`` reads local files
                  only; ``omnomnom cache``/``run --download`` fetch them.
    dummy         returns a fixed transcript; for tests of the plumbing only.

Settings (``evaluation.asr`` in the config):
    model      "large-v3-turbo"   short name (-> openai/whisper-<name>) or a repo id
    device     "cuda"             falls back to nothing: unavailable CUDA is an error
    precision  "auto"             fp16 on CUDA, fp32 on CPU; or fp32 / fp16 / bf16
    revision   null               pin a Hugging Face commit
    model_dir  null               local folder with the Whisper files (no HF cache)
    num_beams  1                  1 = greedy (deterministic, temperature 0)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from .text import simple_normalize

SAMPLE_RATE = 16000
#: files checked in the Hugging Face cache (all openai/whisper-* repos have them)
WHISPER_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt", "normalizer.json", "model.safetensors")
#: what a ``model_dir`` must hold at least (``save_pretrained`` layouts differ between versions)
MODEL_DIR_FILES = ("config.json", "tokenizer_config.json", "model.safetensors")
#: what a download fetches from the repo (no other weight formats)
DOWNLOAD_PATTERNS = ["*.json", "*.txt", "model.safetensors"]
#: approximate weight sizes in MB, for the "about to download" message
APPROX_MB = {"tiny": 151, "base": 290, "small": 967, "medium": 3060, "large-v3": 3090, "large-v3-turbo": 1620}


def repo_for(model: str) -> str:
    return model if "/" in model else f"openai/whisper-{model}"


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    device = cfg.get("device", "cuda")
    precision = cfg.get("precision", "auto")
    if precision == "auto":
        precision = "fp16" if device == "cuda" else "fp32"
    model = cfg.get("model", "large-v3-turbo")
    return {"backend": cfg.get("backend", "transformers"), "model": model, "repo_id": repo_for(model),
            "device": device, "precision": precision, "revision": cfg.get("revision"),
            "model_dir": cfg.get("model_dir"), "num_beams": int(cfg.get("num_beams", 1))}


class NotCached(RuntimeError):
    def __init__(self, items: list[dict[str, Any]]):
        self.items = items
        super().__init__("not in local cache: " + ", ".join(i["name"] for i in items))


class WhisperASR:
    """Whisper through ``transformers`` (works with 4.4x and 5.x)."""

    def __init__(self, cfg: dict[str, Any]):
        self.s = settings(cfg)
        self.model = self.processor = None
        self.folder: str | None = None

    # -- cache -----------------------------------------------------------------------
    def cache_status(self) -> list[dict[str, Any]]:
        s = self.s
        short = s["model"].split("whisper-")[-1]
        items = []
        for fname in (MODEL_DIR_FILES if s["model_dir"] else WHISPER_FILES):
            size = APPROX_MB.get(short) if fname == "model.safetensors" else 0.1
            if s["model_dir"]:
                p = Path(s["model_dir"]) / fname
                ok, path, name = p.is_file(), str(p.resolve()), str(p)
            else:
                from huggingface_hub import try_to_load_from_cache

                path = try_to_load_from_cache(repo_id=s["repo_id"], filename=fname, revision=s["revision"])
                ok, name = isinstance(path, str), f"{s['repo_id']}/{fname}"
            items.append({"name": name, "file": fname, "cached": ok, "path": path if ok else None, "size_mb": size})
        return items

    def prefetch(self, allow_download: bool = False) -> None:
        items = self.cache_status()
        missing = [i for i in items if not i["cached"]]
        if missing and not allow_download:
            raise NotCached(missing)
        if missing:
            from huggingface_hub import snapshot_download

            s = self.s
            mb = sum(i["size_mb"] or 0 for i in missing)
            print(f"asr: downloading {s['repo_id']} (~{mb:,.0f} MB)")
            snapshot_download(repo_id=s["repo_id"], revision=s["revision"], allow_patterns=DOWNLOAD_PATTERNS,
                              local_dir=s["model_dir"])
            items = self.cache_status()
        # all files of one snapshot live in one folder: load from there, never from the hub
        self.folder = str(Path(items[0]["path"]).parent)

    # -- model -----------------------------------------------------------------------
    def load(self) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        s = self.s
        if s["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("ASR device 'cuda' requested but torch.cuda.is_available() is False "
                               "(set evaluation.asr.device to 'cpu' or use --asr-device cpu)")
        if self.folder is None:
            self.prefetch(allow_download=False)
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[s["precision"]]
        self.processor = WhisperProcessor.from_pretrained(self.folder, local_files_only=True)
        try:
            model = WhisperForConditionalGeneration.from_pretrained(self.folder, dtype=dtype, local_files_only=True)
        except TypeError:  # transformers < 4.56 calls it torch_dtype
            model = WhisperForConditionalGeneration.from_pretrained(self.folder, torch_dtype=dtype,
                                                                    local_files_only=True)
        self.model = model.to(s["device"]).eval()
        self.dtype = dtype

    def transcribe(self, samples: Any, sample_rate: int, language: str | None) -> str:
        import torch

        from ..audio import resample

        audio = resample(samples, sample_rate, SAMPLE_RATE)
        p = self.processor
        # > 30 s: Whisper's sequential long-form decoding needs the full, unpadded features
        long = audio.size > 30 * SAMPLE_RATE
        if long:
            inputs = p(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", truncation=False,
                       padding="longest", return_attention_mask=True)
        else:
            inputs = p(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        inputs = {k: (v.to(self.s["device"], self.dtype) if v.is_floating_point() else v.to(self.s["device"]))
                  for k, v in inputs.items()}
        kw: dict[str, Any] = {"task": "transcribe", "num_beams": self.s["num_beams"], "do_sample": False}
        if language:
            kw["language"] = language
        if long:
            kw.update(return_timestamps=True, condition_on_prev_tokens=False, temperature=0.0)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, **kw)
        if not torch.is_tensor(ids):  # some versions return a dict for long-form
            ids = ids["sequences"]
        return p.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def normalize(self, text: str, language: str | None) -> str:
        if language == "ja":  # compare pronunciations: kanji, kana and digits spell the same speech
            from ..japanese import reading

            return reading(text)
        tok = self.processor.tokenizer
        if (language or "en") == "en":
            out = tok.normalize(text)  # EnglishTextNormalizer (+ the model's spelling map)
        else:
            out = tok.basic_normalize(text, remove_diacritics=False)
        return re.sub(r"\s+", " ", out).strip()

    def info(self) -> dict[str, Any]:
        d = dict(self.s)
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", self.folder or "")
        d["model_revision"] = m.group(1) if m else None
        d["folder"] = self.folder
        d["normalizer"] = "whisper EnglishTextNormalizer (en) / katakana readings, OpenJTalk (ja) / BasicTextNormalizer"
        if "torch" in sys.modules:
            import torch

            d["torch"] = torch.__version__
            d["cuda_device"] = torch.cuda.get_device_name(0) if self.s["device"] == "cuda" else None
        try:
            import importlib.metadata as md

            d["transformers"] = md.version("transformers")
        except Exception:
            pass
        return d

    def unload(self) -> None:
        self.model = self.processor = None
        if self.s["device"] == "cuda" and "torch" in sys.modules:
            import torch

            torch.cuda.empty_cache()


class DummyASR:
    """Fixed transcript ("dummy transcript"); exercises the evaluation pipeline in tests."""

    def __init__(self, cfg: dict[str, Any]):
        self.s = settings(cfg)
        self.s["model"] = self.s["repo_id"] = "dummy"

    def cache_status(self) -> list[dict[str, Any]]:
        return []

    def prefetch(self, allow_download: bool = False) -> None:
        pass

    def load(self) -> None:
        pass

    def transcribe(self, samples: Any, sample_rate: int, language: str | None) -> str:
        return "Dummy transcript."

    def normalize(self, text: str, language: str | None) -> str:
        return simple_normalize(text)

    def info(self) -> dict[str, Any]:
        return dict(self.s, normalizer="simple")

    def unload(self) -> None:
        pass


BACKENDS = {"transformers": WhisperASR, "dummy": DummyASR}


def make_backend(cfg: dict[str, Any]):
    name = cfg.get("backend", "transformers")
    if name not in BACKENDS:
        raise ValueError(f"unknown ASR backend {name!r} (known: {list(BACKENDS)})")
    return BACKENDS[name](cfg)
