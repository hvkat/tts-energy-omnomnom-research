"""Audio helpers without hard dependencies: 16-bit PCM WAV writing and basic stats.

Accepts a numpy array or any sequence of floats in [-1, 1] (mono).
"""

from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path
from typing import Any, Sequence


def _as_floats(samples: Any) -> Sequence[float]:
    if hasattr(samples, "detach"):  # torch tensor
        samples = samples.detach().cpu().numpy()
    if hasattr(samples, "reshape") and hasattr(samples, "astype"):
        return samples.reshape(-1).astype("float32")
    return samples


def to_pcm16(samples: Any) -> bytes:
    s = _as_floats(samples)
    if hasattr(s, "astype"):  # numpy fast path
        import numpy as np

        return (np.clip(s, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    a = array.array("h", (int(round(max(-1.0, min(1.0, float(x))) * 32767.0)) for x in s))
    if sys.byteorder == "big":  # pragma: no cover
        a.byteswap()
    return a.tobytes()


def write_wav(path: str | Path, samples: Any, sample_rate: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(to_pcm16(samples))


def read_wav(path: str | Path) -> tuple[list[float], int]:
    """Read a mono 16-bit WAV written by ``write_wav`` (used by tests and evaluators)."""
    with wave.open(str(path), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        a = array.array("h")
        a.frombytes(w.readframes(n))
    if sys.byteorder == "big":  # pragma: no cover
        a.byteswap()
    return [x / 32767.0 for x in a], sr


def stats(samples: Any) -> dict[str, float | int]:
    """Length, peak and RMS: enough to catch silent or clipped output."""
    s = _as_floats(samples)
    if hasattr(s, "astype"):
        import numpy as np

        n = int(s.size)
        if n == 0:
            return {"n_samples": 0, "peak": 0.0, "rms": 0.0}
        return {"n_samples": n, "peak": float(np.abs(s).max()), "rms": float(np.sqrt(np.mean(s.astype("float64") ** 2)))}
    vals = [float(x) for x in s]
    if not vals:
        return {"n_samples": 0, "peak": 0.0, "rms": 0.0}
    return {"n_samples": len(vals), "peak": max(abs(v) for v in vals),
            "rms": math.sqrt(sum(v * v for v in vals) / len(vals))}


def concat(parts: list[Any]) -> Any:
    parts = [_as_floats(p) for p in parts]
    if not parts:
        return []
    if all(hasattr(p, "astype") for p in parts):
        import numpy as np

        return np.concatenate(parts)
    out: list[float] = []
    for p in parts:
        out.extend(float(x) for x in p)
    return out


def resample(samples: Any, sr_in: int, sr_out: int) -> Any:
    """Band-limited (FFT) resampling of a mono signal; returns float32 numpy.

    Used to feed ASR models (Whisper wants 16 kHz). The FFT method is exact for a
    periodic signal; edge effects on speech clips are negligible for transcription.
    """
    import numpy as np

    x = np.asarray(_as_floats(samples), dtype="float64")
    if sr_in == sr_out or x.size == 0:
        return x.astype("float32")
    n_out = int(round(x.size * sr_out / sr_in))
    spec = np.fft.rfft(x)
    n_bins = n_out // 2 + 1
    if n_bins <= spec.size:
        spec = spec[:n_bins]
    else:
        spec = np.concatenate([spec, np.zeros(n_bins - spec.size, dtype=spec.dtype)])
    return (np.fft.irfft(spec, n=n_out) * (n_out / x.size)).astype("float32")
