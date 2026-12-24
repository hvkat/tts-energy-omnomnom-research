"""Japanese text helpers: package check, splitting for Kokoro, and readings for CER.

Everything here needs the ``ja`` extra (``pip install -e ".[ja]"``), except
``split_text``. Packages are imported lazily, so other languages do not need them.

``pyopenjtalk-plus`` and ``pyopenjtalk`` both provide the module ``pyopenjtalk``;
install only the former (it has Windows wheels and includes its dictionary, so it
never downloads anything during a measured call).
"""

from __future__ import annotations

import importlib.util
import re
import unicodedata
from typing import Any

#: modules Kokoro's Japanese front end (misaki) imports; one of the UniDic dictionaries is enough
KOKORO_MODULES = ("pyopenjtalk", "fugashi", "jaconv", "mojimoji", ("unidic_lite", "unidic"))
PIPER_MODULES = ("pyopenjtalk",)


def package_item(modules: tuple) -> dict[str, Any]:
    """A cache-status item (see ``TTSAdapter.cache_status``) for the Japanese pip packages."""
    missing = []
    for m in modules:
        names = (m,) if isinstance(m, str) else m
        if not any(importlib.util.find_spec(n) for n in names):
            missing.append(names[0])
    name = "Japanese text packages"
    if missing:
        name += f" ({', '.join(missing)} missing; install them yourself: pip install -e \".[ja]\")"
    return {"name": name, "key": "ja_packages", "cached": not missing, "path": None, "size_mb": None}


def split_text(text: str, max_chars: int = 130) -> list[str]:
    """Split at sentence ends into pieces of at most ``max_chars``, keeping every character.

    Sentences are grouped up to the limit. A longer sentence is split at commas, and as a
    last resort anywhere.
    """
    parts: list[str] = []
    for sentence in re.findall(r"[^。！？!?]*[。！？!?]+[」』）]*|[^。！？!?]+$", text):
        if len(sentence) <= max_chars:
            parts.append(sentence)
            continue
        for clause in re.findall(r"[^、，]*[、，]|[^、，]+$", sentence):
            parts += [clause[i:i + max_chars] for i in range(0, len(clause), max_chars)]
    out: list[str] = []
    for p in parts:
        if out and len(out[-1]) + len(p) <= max_chars:
            out[-1] += p
        else:
            out.append(p)
    return [p for p in out if p.strip()]


def reading(text: str) -> str:
    """Pronunciation in katakana, without punctuation or spaces.

    The same speech can be written in kanji, kana or digits ("三つ", "3つ", "みっつ").
    Whisper picks one of them, so CER compares readings. Punctuation inside a sentence is
    dropped *before* the analysis, so a missing comma in a transcript cannot change it.
    """
    try:
        import pyopenjtalk
    except ImportError as e:
        raise RuntimeError(f"Japanese CER needs pyopenjtalk-plus in the ASR environment ({e}); "
                           "pip install -e \".[ja]\", then: omnomnom eval <session>") from e

    def strip(s: str) -> str:
        return "".join(ch for ch in s if unicodedata.category(ch)[0] not in "PSZC")

    text = unicodedata.normalize("NFKC", text)
    segments = (strip(s) for s in re.split(r"[。.!?\s]+", text))
    return strip("".join(pyopenjtalk.g2p(s, kana=True) for s in segments if s))
