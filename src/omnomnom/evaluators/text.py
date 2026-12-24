"""Word / character error rates, dependency-free.

WER = (S + D + I) / N over words, CER the same over characters (spaces removed),
computed on *normalized* text. Normalization itself (Whisper's
``EnglishTextNormalizer`` for English, katakana readings for Japanese,
``BasicTextNormalizer`` otherwise) runs in
the ASR worker, which has ``transformers``; ``simple_normalize`` here is only a
fallback (and what the dummy ASR backend uses).

Counts are returned, not only rates, so results can be pooled correctly:
corpus WER = sum(errors) / sum(ref words), not the mean of per-utterance WERs.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence

#: languages written without spaces between words: CER is the metric, WER is not computed
CER_LANGUAGES = {"ja", "zh", "th", "lo", "my", "km", "yue"}


def edit_ops(ref: Sequence[Any], hyp: Sequence[Any]) -> dict[str, int]:
    """Levenshtein alignment counts: substitutions, deletions, insertions, hits."""
    n, m = len(ref), len(hyp)
    # dp rows of (cost, S, D, I); ties prefer fewer operations, then substitutions
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m  # type: ignore[list-item]
        for j in range(1, m + 1):
            c, s, d, ins = prev[j - 1]
            if ref[i - 1] == hyp[j - 1]:
                best = (c, s, d, ins)
            else:
                best = (c + 1, s + 1, d, ins)
            c, s, d, ins = prev[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, ins + 1)
            cur[j] = best
        prev = cur
    _, s, d, ins = prev[m]
    return {"sub": s, "del": d, "ins": ins, "hits": n - s - d, "n_ref": n, "n_hyp": m}


def _rate(ops: dict[str, int]) -> float | None:
    errors = ops["sub"] + ops["del"] + ops["ins"]
    if ops["n_ref"] == 0:
        return None if errors == 0 else float("inf")
    return errors / ops["n_ref"]


def error_rates(ref_norm: str, hyp_norm: str, words: bool = True) -> dict[str, Any]:
    """WER and CER of normalized strings, with the raw counts for pooling.

    ``words=False`` (languages in CER_LANGUAGES): no WER; a whole text would count as one word.
    """
    w = edit_ops(ref_norm.split(), hyp_norm.split()) if words else edit_ops([], [])
    c = edit_ops(list(ref_norm.replace(" ", "")), list(hyp_norm.replace(" ", "")))
    return {
        "wer": _rate(w), "cer": _rate(c),
        "word_errors": w["sub"] + w["del"] + w["ins"], "ref_words": w["n_ref"],
        "word_sub": w["sub"], "word_del": w["del"], "word_ins": w["ins"],
        "char_errors": c["sub"] + c["del"] + c["ins"], "ref_chars": c["n_ref"],
    }


def pooled(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Corpus-level WER / CER of several evaluated rows."""
    we = sum(r["word_errors"] for r in rows)
    wn = sum(r["ref_words"] for r in rows)
    ce = sum(r["char_errors"] for r in rows)
    cn = sum(r["ref_chars"] for r in rows)
    return {"wer": we / wn if wn else None, "cer": ce / cn if cn else None}


def simple_normalize(text: str) -> str:
    """Lowercase, drop punctuation and symbols, collapse whitespace (keeps letters of any script)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch if not unicodedata.category(ch).startswith(("P", "S")) else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()
