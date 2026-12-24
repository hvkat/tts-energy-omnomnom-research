"""Piper (OHF-Voice/piper1-gpl, VITS exported to ONNX) via the ``piper-tts`` package (>= 1.3).

Install in the worker environment: ``pip install -e ".[piper]"``. CPU by default;
``cuda`` needs ``onnxruntime-gpu`` *instead of* ``onnxruntime`` (both install into the
same folder, and piper-tts always pulls in the CPU one), so give it its own venv:
see README, "Piper on GPU". No PyTorch involved.

Params (all optional):
    voice          "en_US-ljspeech-medium"   <lang>_<REGION>-<name>-<quality>; LJSpeech is public domain
    repo_id        "rhasspy/piper-voices"
    revision       null                      pin a Hugging Face commit
    model_dir      null                      folder with <voice>.onnx and <voice>.onnx.json (no HF cache)
    speaker_id     null                      multi-speaker voices only
    length_scale   null                      voice default (< 1 faster speech, > 1 slower)
    noise_scale    null                      voice default
    noise_w_scale  null                      voice default
    cpu_threads    null                      onnxruntime intra-op threads (default: all cores)

Licensing: Piper's code is GPL-3.0; **each voice has its own licence** (see the
MODEL_CARD next to the voice in rhasspy/piper-voices). LJSpeech voices are public
domain; others (e.g. ryan: CC BY-NC-SA) are not.

What is measured: ``synthesize`` = espeak-ng phonemization (CPU, bundled with the
wheel) + the ONNX model, one chunk per sentence (``n_chunks``). On ``cuda`` only
the ONNX model moves to the GPU, and each call returns finished audio in RAM, so no
extra device sync is needed. ``peak_vram_mb`` is null (that number comes from PyTorch);
the NVML telemetry ``gpu0.vram_used_mb`` has the whole GPU's memory use. Piper voices
are not deterministic per se (VITS noise); the seed is set via numpy, which is
what onnxruntime's random ops do *not* use, so expect small run-to-run variation
in the audio, not in the cost.

Japanese voices need the ``ja`` extra (``pip install -e ".[ja]"``) and piper-tts >= 1.7.

Cache: like the other adapters, ``load`` only reads local files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ... import japanese
from .base import Audio, NotCachedError, TTSAdapter

VOICE_RE = re.compile(r"^(?P<lang>[a-z]{2,3})_(?P<region>[A-Za-z]+)-(?P<name>[^-]+)-(?P<quality>[^-]+)$")
#: approximate ONNX sizes per quality, for the "about to download" message
APPROX_MB = {"x_low": 21, "low": 63, "medium": 63, "high": 114}


def piper_module():
    """``piper_tts`` (>= 1.9; ``piper`` became a deprecated alias) or ``piper`` (older releases)."""
    try:
        import piper_tts as mod
    except ImportError:
        import piper as mod
    return mod


def cuda_missing_reason(providers: list[str]) -> str:
    """Why onnxruntime offers no CUDA, with the fix for the usual case (CPU package on top of the GPU one)."""
    import importlib.metadata as md

    have = []
    for pkg in ("onnxruntime", "onnxruntime-gpu"):
        try:
            md.version(pkg)
            have.append(pkg)
        except md.PackageNotFoundError:
            pass
    fix = ("both onnxruntime and onnxruntime-gpu are installed and overwrite each other: uninstall both, "
           "then install only onnxruntime-gpu" if len(have) == 2 else
           "replace onnxruntime with onnxruntime-gpu in a separate venv")
    return (f"device 'cuda' needs onnxruntime-gpu (CUDAExecutionProvider not available; providers: {providers}); "
            f"{fix} (README, \"Piper on GPU\")")


def voice_parts(voice: str) -> dict[str, str]:
    m = VOICE_RE.match(voice)
    if not m:
        raise ValueError(f"Piper voice {voice!r} does not look like <lang>_<REGION>-<name>-<quality>, "
                         "e.g. en_US-ljspeech-medium")
    return m.groupdict()


def repo_path(voice: str) -> str:
    """Folder of a voice inside rhasspy/piper-voices, e.g. en/en_US/ljspeech/medium."""
    p = voice_parts(voice)
    return f"{p['lang']}/{p['lang']}_{p['region']}/{p['name']}/{p['quality']}"


class PiperAdapter(TTSAdapter):
    name = "piper"
    supported_devices = ("cpu", "cuda")
    supported_precisions = ("fp32",)  # int8 (ONNX dynamic quantization) is phase 2
    supported_languages = ()  # any: checked against the voice in synthesize()

    def __init__(self) -> None:
        super().__init__()
        self._files: dict[str, str] = {}
        self.voice = None
        self.syn_config = None

    @staticmethod
    def _settings(params: dict[str, Any]) -> dict[str, Any]:
        s = {k: params.get(k) for k in ("revision", "model_dir", "speaker_id", "length_scale", "noise_scale",
                                         "noise_w_scale", "cpu_threads")}
        s["voice"] = params.get("voice", "en_US-ljspeech-medium")
        s["repo_id"] = params.get("repo_id", "rhasspy/piper-voices")
        s["language"] = voice_parts(s["voice"])["lang"]
        return s

    def check(self, device: str, precision: str, languages: list[str] | None = None) -> str | None:
        if device not in self.supported_devices or precision not in self.supported_precisions:
            return super().check(device, precision, languages)
        try:
            import onnxruntime

            piper_module()
        except ImportError as e:
            return f"piper-tts is not installed in the worker environment ({e}); pip install -e \".[piper]\""
        if device == "cuda" and "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            return cuda_missing_reason(onnxruntime.get_available_providers())
        return None

    def _local_files(self, s: dict[str, Any]) -> dict[str, str]:
        base = f"{s['voice']}.onnx"
        if s["model_dir"]:
            return {"model": base, "config": base + ".json"}
        folder = repo_path(s["voice"])
        return {"model": f"{folder}/{base}", "config": f"{folder}/{base}.json"}

    def cache_status(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        s = self._settings(params)
        size = APPROX_MB.get(voice_parts(s["voice"])["quality"])
        items = []
        for key, fname in self._local_files(s).items():
            if s["model_dir"]:
                p = Path(s["model_dir"]) / fname
                ok, path, name = p.is_file(), str(p.resolve()), str(p)
            else:
                from huggingface_hub import try_to_load_from_cache

                path = try_to_load_from_cache(repo_id=s["repo_id"], filename=fname, revision=s["revision"])
                ok, name = isinstance(path, str), f"{s['repo_id']}/{fname}"
            items.append({"name": name, "key": key, "file": fname, "cached": ok, "path": path if ok else None,
                          "size_mb": size if key == "model" else 0.01})
        if s["language"] == "ja":
            items.append(japanese.package_item(japanese.PIPER_MODULES))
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

            folder = repo_path(s["voice"])
            for i in missing:
                print(f"piper: downloading {i['name']} (~{i['size_mb']:g} MB)")
                if s["model_dir"]:  # flat folder: <model_dir>/<voice>.onnx(.json)
                    tmp = hf_hub_download(repo_id=s["repo_id"], filename=f"{folder}/{i['file']}",
                                          revision=s["revision"], local_dir=s["model_dir"])
                    dest = Path(s["model_dir"]) / i["file"]
                    Path(tmp).replace(dest)
                    files[i["key"]] = str(dest.resolve())
                else:
                    files[i["key"]] = hf_hub_download(repo_id=s["repo_id"], filename=i["file"],
                                                      revision=s["revision"])
        self._files = files

    def load(self, device: str, precision: str, params: dict[str, Any]) -> None:
        import importlib

        import onnxruntime

        mod = piper_module()
        PiperVoice, SynthesisConfig = mod.PiperVoice, mod.SynthesisConfig

        self.device, self.precision, self.params = device, precision, dict(params)
        s = self._s = self._settings(params)
        if not self._files:  # load() without prefetch(): local files only
            self.prefetch(params, allow_download=False)
        if s["cpu_threads"]:
            PiperConfig = importlib.import_module(f"{mod.__name__}.config").PiperConfig
            opts = onnxruntime.SessionOptions()
            opts.intra_op_num_threads = int(s["cpu_threads"])
            providers: list[Any] = ["CPUExecutionProvider"]
            if device == "cuda":  # same as PiperVoice.load(use_cuda=True), so cpu_threads changes nothing else
                if hasattr(onnxruntime, "preload_dlls"):
                    onnxruntime.preload_dlls()
                providers.insert(0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
            with open(self._files["config"], encoding="utf-8") as f:
                cfg = PiperConfig.from_dict(json.load(f))
            self.voice = PiperVoice(config=cfg, session=onnxruntime.InferenceSession(
                self._files["model"], sess_options=opts, providers=providers))
        else:
            self.voice = PiperVoice.load(self._files["model"], config_path=self._files["config"],
                                         use_cuda=device == "cuda")
        if device == "cuda" and "CUDAExecutionProvider" not in self.voice.session.get_providers():
            raise RuntimeError(f"onnxruntime did not enable CUDA (session providers: "
                               f"{self.voice.session.get_providers()}). Usual causes: NVIDIA driver too old for "
                               "this onnxruntime-gpu, or CUDA/cuDNN libraries missing; see the worker log")
        self.sample_rate = int(self.voice.config.sample_rate)
        self.syn_config = SynthesisConfig(speaker_id=s["speaker_id"], length_scale=s["length_scale"],
                                          noise_scale=s["noise_scale"], noise_w_scale=s["noise_w_scale"])

    def synthesize(self, text: str, language: str) -> Audio:
        import numpy as np

        if language != self._s["language"]:
            raise ValueError(f"Piper voice {self._s['voice']!r} speaks {self._s['language']!r}, not {language!r}")
        parts, n_phonemes = [], 0
        for chunk in self.voice.synthesize(text, syn_config=self.syn_config):
            parts.append(np.asarray(chunk.audio_float_array, dtype="float32").reshape(-1))
            n_phonemes += len(chunk.phonemes or [])
        samples = np.concatenate(parts) if parts else np.zeros(0, dtype="float32")
        return Audio(samples, self.sample_rate, {"n_chunks": len(parts), "n_phonemes": n_phonemes})

    def unload(self) -> None:
        self.voice = None

    def info(self) -> dict[str, Any]:
        d = super().info()
        s = self._settings(self.params) if self.params else {}
        d.update({k: s.get(k) for k in ("voice", "repo_id", "revision", "model_dir", "speaker_id",
                                        "length_scale", "noise_scale", "noise_w_scale", "cpu_threads")})
        m = re.search(r"snapshots[\\/]+([0-9a-f]{40})", self._files.get("model", ""))
        d["model_revision"] = m.group(1) if m else None
        d["files"] = dict(self._files)
        if self.voice is not None:
            d["providers"] = self.voice.session.get_providers()
            try:
                with open(self._files["config"], encoding="utf-8") as f:
                    vc = json.load(f)
                d["voice_dataset"] = vc.get("dataset")
                d["voice_quality"] = (vc.get("audio") or {}).get("quality")
                d["piper_version"] = vc.get("piper_version")
            except (OSError, ValueError):
                pass
        try:
            import importlib.metadata as md

            d["piper_tts_version"] = md.version("piper-tts")
            for pkg in ("onnxruntime", "onnxruntime-gpu"):
                try:
                    d[pkg] = md.version(pkg)
                except md.PackageNotFoundError:
                    pass
        except Exception:
            pass
        return d
