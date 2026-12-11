"""List models available locally: ``omnomnom models [PATH ...]``.

Two kinds of locations, detected automatically:

* a Hugging Face cache (``models--<org>--<name>/snapshots/<rev>/...``), by default
  ``$HF_HUB_CACHE``, ``$HF_HOME/hub`` or ``~/.cache/huggingface/hub``;
* any other folder: searched (a few levels deep) for model folders, i.e. folders
  holding weights (``*.pth``, ``*.pt``, ``*.safetensors``, ``*.onnx``, ``*.bin``,
  ``*.gguf``) and usually a ``config.json``. Such a folder can be used directly
  as ``"params": {"model_dir": ...}``.

Pure filesystem scan: no network, no extra dependencies.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

WEIGHT_EXT = (".pth", ".pt", ".safetensors", ".onnx", ".bin", ".gguf", ".ckpt")
#: repo ids an adapter in this package can load (for the "adapter" hint)
KNOWN_REPOS = {"hexgrad/Kokoro-82M": "kokoro", "hexgrad/Kokoro-82M-v1.1-zh": "kokoro",
               "rhasspy/piper-voices": "piper",
               "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice": "qwen3_tts", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": "qwen3_tts",
               "openai/whisper-large-v3-turbo": "asr (evaluation)", "openai/whisper-large-v3": "asr (evaluation)"}
SKIP_DIRS = {".git", "__pycache__", ".venv", ".venvs", "node_modules", "blobs", ".locks"}


def default_hf_cache() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _size(paths: list[Path]) -> int:
    total = 0
    for p in paths:
        try:
            total += p.stat().st_size  # follows symlinks into blobs/
        except OSError:
            pass
    return total


def _voices(folder: Path) -> list[str]:
    vdir = folder / "voices"
    return sorted(p.stem for p in vdir.glob("*.pt")) if vdir.is_dir() else []


def is_hf_cache(path: Path) -> bool:
    return path.is_dir() and any(p.name.startswith("models--") for p in path.iterdir())


def scan_hf_cache(path: Path) -> list[dict[str, Any]]:
    out = []
    for repo_dir in sorted(path.glob("models--*")):
        repo_id = repo_dir.name[len("models--"):].replace("--", "/")
        snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").is_dir() else []
        files = [f for s in snaps for f in s.rglob("*") if f.is_file()]
        blobs = [f for f in (repo_dir / "blobs").glob("*") if f.is_file()]
        latest = max(snaps, key=lambda s: s.stat().st_mtime) if snaps else None
        out.append({
            "repo_id": repo_id,
            "location": str(repo_dir),
            "size_mb": _size(blobs or files) / 2**20,
            "revisions": [s.name for s in snaps],
            "files": sorted({str(f.relative_to(s)) for s in snaps for f in s.rglob("*") if f.is_file()}),
            "weights": sorted({f.name for f in files if f.suffix in WEIGHT_EXT and f.parent.name != "voices"}),
            "voices": _voices(latest) if latest else [],
            "adapter": KNOWN_REPOS.get(repo_id),
        })
    return out


def _guess_adapter(d: Path, weights: list[str], filenames: list[str]) -> str | None:
    if any(w.startswith("kokoro") for w in weights) and "config.json" in filenames:
        return "kokoro"
    if any(w.endswith(".onnx") and f"{w}.json" in filenames for w in weights):
        return "piper"  # <voice>.onnx + <voice>.onnx.json; "voice" = the file name without .onnx
    if "config.json" in filenames and (d / "speech_tokenizer" / "config.json").is_file():
        return "qwen3_tts"
    return None


def scan_dir(path: Path, max_depth: int = 4) -> list[dict[str, Any]]:
    """Folders that look like a model: weight files directly inside (voice packs excluded)."""
    out = []
    root_depth = len(path.resolve().parts)
    for dirpath, dirnames, filenames in os.walk(path):
        d = Path(dirpath)
        dirnames[:] = [n for n in dirnames if n not in SKIP_DIRS and not n.startswith("models--")]
        if len(d.resolve().parts) - root_depth >= max_depth:
            dirnames[:] = []
        if d.name == "voices":
            continue
        weights = sorted(f for f in filenames if f.endswith(WEIGHT_EXT))
        if not weights:
            continue
        files = [d / f for f in filenames] + [p for p in (d / "voices").glob("*") if p.is_file()]
        adapter = _guess_adapter(d, weights, filenames)
        out.append({
            "location": str(d),
            "size_mb": _size(files) / 2**20,
            "weights": weights,
            "has_config": "config.json" in filenames,
            "voices": _voices(d),
            "adapter": adapter,
        })
    return out


def _voice_str(v: list[str]) -> str:
    if not v:
        return ""
    shown = ", ".join(v[:6]) + (", ..." if len(v) > 6 else "")
    return f"; {len(v)} voices ({shown})"


def list_models(paths: list[str] | None = None) -> int:
    targets = [Path(p) for p in paths] if paths else [default_hf_cache()]
    found = 0
    for t in targets:
        if not t.is_dir():
            print(f"{t}: not a folder" + (" (no Hugging Face cache yet)" if not paths else ""))
            continue
        if is_hf_cache(t):
            rows = scan_hf_cache(t)
            print(f"Hugging Face cache: {t}")
            for r in rows:
                hint = f"  [adapter: {r['adapter']}]" if r["adapter"] else ""
                revs = ", ".join(x[:8] for x in r["revisions"]) or "no snapshot"
                print(f"  {r['repo_id']:<36} {r['size_mb']:9.1f} MB  rev {revs}{hint}")
                if r["weights"]:
                    print(f"  {'':<36} weights: {', '.join(r['weights'])}{_voice_str(r['voices'])}")
        else:
            rows = scan_dir(t)
            print(f"Model folders under {t}:")
            for r in rows:
                hint = f"  [adapter: {r['adapter']}, use \"model_dir\": \"{r['location']}\"]" if r["adapter"] else ""
                print(f"  {r['location']}  {r['size_mb']:.1f} MB{hint}")
                cfg = ", config.json" if r["has_config"] else ""
                print(f"      weights: {', '.join(r['weights'])}{cfg}{_voice_str(r['voices'])}")
        if not rows:
            print("  (no models found)")
        found += len(rows)
    return 0 if found else 1
