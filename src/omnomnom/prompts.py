"""Prompt corpus: ``prompts/*.jsonl`` with one prompt per line.

Fields: ``id, lang, bucket, text, chars, words, source``. ``chars``/``words`` are
stored for convenience and checked against ``text``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED = ("id", "lang", "bucket", "text", "source")
BUCKETS = ("xs", "s", "m", "l", "xl")
#: Intended size of each bucket in characters (EN reference). Outside = warning.
BUCKET_CHARS = {"xs": (1, 30), "s": (60, 120), "m": (400, 600), "l": (1800, 2200), "xl": (10_000, None)}
#: Same content, other length: ranges for translated corpora (languages not listed use the EN ones).
BUCKET_CHARS_LANG = {
    "ja": {"xs": (1, 15), "s": (20, 60), "m": (170, 300), "l": (750, 1150)},
}
#: written without spaces between sentences
NO_SPACE_LANGUAGES = {"ja", "zh"}


class CorpusError(ValueError):
    pass


def resolve_corpus_path(corpus: str | Path, config_path: str | Path | None = None) -> Path:
    """Relative paths: current directory first, then the config's directory and its parent."""
    p = Path(corpus)
    if p.is_absolute() or p.exists() or config_path is None:
        return p
    cdir = Path(config_path).resolve().parent
    for base in (cdir, cdir.parent):
        if (base / p).exists():
            return base / p
    return p


def load_corpus(path: str | Path) -> list[dict[str, Any]]:
    """Read and check a corpus. Raises CorpusError on structural problems."""
    p = Path(path)
    if not p.exists():
        raise CorpusError(f"prompt corpus not found: {p}")
    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[str] = set()
    for n, line in enumerate(p.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {n}: invalid JSON ({e})")
            continue
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            problems.append(f"line {n}: missing {missing}")
            continue
        if r["id"] in seen:
            problems.append(f"line {n}: duplicate id {r['id']!r}")
        seen.add(r["id"])
        if r["bucket"] not in BUCKETS:
            problems.append(f"line {n}: unknown bucket {r['bucket']!r}")
        if not r["text"].strip():
            problems.append(f"line {n}: empty text")
        r.setdefault("chars", len(r["text"]))
        r.setdefault("words", len(r["text"].split()))
        if r["chars"] != len(r["text"]) or r["words"] != len(r["text"].split()):
            problems.append(f"line {n}: chars/words do not match text ({r['id']})")
        rows.append(r)
    if problems:
        raise CorpusError(f"{p}: " + "; ".join(problems))
    return rows


def join_texts(texts: list[str], lang: str | None) -> str:
    """Several prompts as one text (``concat`` scenario, ASR reference)."""
    return ("" if lang in NO_SPACE_LANGUAGES else " ").join(texts)


def size_warnings(rows: list[dict[str, Any]]) -> list[str]:
    out = []
    for r in rows:
        lo, hi = BUCKET_CHARS_LANG.get(r["lang"], {}).get(r["bucket"], BUCKET_CHARS[r["bucket"]])
        if r["chars"] < lo or (hi is not None and r["chars"] > hi):
            out.append(f"{r['id']}: {r['chars']} chars is outside the {r['lang']} {r['bucket']} range {lo}-{hi}")
    return out


def select(rows: list[dict[str, Any]], languages: list[str] | None = None, buckets: list[str] | None = None,
           ids: list[str] | None = None, per_bucket: int | None = None) -> list[dict[str, Any]]:
    """Filter in corpus order; ``per_bucket`` keeps the first N of each (lang, bucket)."""
    out, count = [], {}
    for r in rows:
        if languages and r["lang"] not in languages:
            continue
        if buckets and r["bucket"] not in buckets:
            continue
        if ids and r["id"] not in ids:
            continue
        key = (r["lang"], r["bucket"])
        if per_bucket is not None and count.get(key, 0) >= per_bucket:
            continue
        count[key] = count.get(key, 0) + 1
        out.append(r)
    if ids:
        missing = set(ids) - {r["id"] for r in out} - {r["id"] for r in rows if languages and r["lang"] not in languages}
        if missing:
            raise CorpusError(f"prompt ids not in corpus: {sorted(missing)}")
    return out


def summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{lang: {bucket: {"n": .., "chars": [min, max]}}}"""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        b = out.setdefault(r["lang"], {}).setdefault(r["bucket"], {"n": 0, "chars": [r["chars"], r["chars"]]})
        b["n"] += 1
        b["chars"] = [min(b["chars"][0], r["chars"]), max(b["chars"][1], r["chars"])]
    return out
