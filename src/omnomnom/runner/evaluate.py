"""Intelligibility evaluation of a session: ``omnomnom eval <session>``.

Runs automatically at the end of ``omnomnom run`` when ``evaluation.asr.enabled``
is set (after all measurements and the end idle baseline, so ASR never overlaps
a measured run), and on demand with ``omnomnom eval``.

For every ok run with saved audio: transcribe the WAV with Whisper in an ASR
worker process, normalize reference and transcript the same way, and compute
WER/CER. The reference is rebuilt from the prompt corpus (``prompt_ids``), and
checked against the run's recorded character count, so a corpus edited after
the run is detected rather than silently compared against the wrong text.

Output: ``asr.jsonl`` (one row per evaluated run; re-evaluation appends, the
latest row per run and ASR model wins), ``workers/asr.json`` (ASR environment),
``logs/asr.log``. ``summary.json`` gains pooled ``wer`` / ``cer`` columns.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .. import SCHEMA_VERSION
from ..evaluators.asr import settings as asr_settings
from ..evaluators.text import CER_LANGUAGES, error_rates
from ..prompts import join_texts
from ..results import append_jsonl, write_json
from .client import WorkerClient, WorkerError, venv_python

ASR_WORKER = "omnomnom.evaluators.asr_worker"
BATCH = 8


def asr_cache_entry(asr_cfg: dict[str, Any]) -> dict[str, Any]:
    """Pseudo model entry so the cache preflight (``runner.cache``) also covers the ASR model."""
    s = asr_settings(asr_cfg)
    return {"id": f"asr:{s['repo_id'] if s['backend'] != 'dummy' else 'dummy'}", "venv": asr_cfg.get("venv"),
            "worker": ASR_WORKER, "request": {"asr": asr_cfg}}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn last line after a crash
    return out


def load_asr(session: Path, asr_model: str | None = None) -> dict[str, dict[str, Any]]:
    """Latest ok ASR row per run_id (optionally only of one ASR model)."""
    out: dict[str, dict[str, Any]] = {}
    for r in read_jsonl(session / "asr.jsonl"):
        if r.get("status") == "ok" and (asr_model is None or r.get("asr_model") == asr_model):
            out[r["run_id"]] = r
    return out


def reference_for(row: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    """The text the run spoke. Raises ValueError if the corpus no longer matches the run."""
    try:
        texts = [by_id[i]["text"] for i in row["prompt_ids"]]
    except KeyError as e:
        raise ValueError(f"prompt {e} not in corpus") from None
    joined = join_texts(texts, row.get("language"))
    if row["scenario"] == "concat":
        expect = len(joined)
    else:
        expect = sum(len(t) for t in texts)
    if row.get("chars") is not None and row["chars"] != expect:
        raise ValueError(f"corpus text differs from the run ({expect} vs {row['chars']} chars): corpus edited?")
    return joined


def evaluate_session(session: str | Path, asr_cfg: dict[str, Any], corpus: list[dict[str, Any]], *,
                     force: bool = False, limit: int | None = None, download: str = "never",
                     ask=None) -> int:
    """Transcribe and score the session's audio. Returns the number of failures (0 = all fine)."""
    from .cache import ensure_cached

    session = Path(session)
    s = asr_settings(asr_cfg)
    asr_model = "dummy" if s["backend"] == "dummy" else s["repo_id"]
    rows = [r for r in read_jsonl(session / "runs.jsonl") if r.get("status") == "ok"]
    latest: dict[str, dict[str, Any]] = {}
    for r in rows:  # a resumed session can hold a run twice: use its latest row
        latest[r["run_id"]] = r
    with_audio = [r for r in latest.values() if r.get("audio_path") and (session / r["audio_path"]).exists()]
    done = set() if force else set(load_asr(session, asr_model))
    todo = [r for r in with_audio if r["run_id"] not in done]
    n_done = len(with_audio) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    print(f"ASR evaluation ({asr_model}, {s['device']}, {s['precision']}): {len(latest)} ok run(s), "
          f"{len(with_audio)} with audio, {n_done} already evaluated, {len(todo)} to transcribe")
    if not todo:
        return 0
    if not ensure_cached([asr_cache_entry(asr_cfg)], download, ask=ask):
        return 1

    by_id = {p["id"]: p for p in corpus}
    items, n_err = [], 0
    for r in todo:
        try:
            ref = reference_for(r, by_id)
        except ValueError as e:
            append_jsonl(session / "asr.jsonl", _row(r, asr_model, status="error", error=str(e)))
            print(f"  {r['label']}: ERROR {e}")
            n_err += 1
            continue
        items.append({"key": r["run_id"], "audio_path": str((session / r["audio_path"]).resolve()),
                      "reference": ref, "language": r["language"], "_row": r})

    (session / "logs").mkdir(exist_ok=True)
    (session / "workers").mkdir(exist_ok=True)
    log_path = session / "logs" / "asr.log"
    try:
        python = venv_python(asr_cfg.get("venv"))
    except WorkerError as e:
        print(f"  ASR FAILED: {e}")
        return n_err + len(items)
    with WorkerClient(python, log_path, module=ASR_WORKER) as w:
        try:
            hello = w.call("hello")
            print(f"  loading ASR model ({python}, log {log_path})...")
            resp = w.call("load", asr=asr_cfg, allow_download=False)
            if not resp.get("ok"):
                raise WorkerError(resp.get("error", "unknown error"))
        except WorkerError as e:
            print(f"  ASR FAILED: {str(e).splitlines()[0]} (details: {log_path})")
            return n_err + len(items)
        write_json(session / "workers" / "asr.json", {"worker": hello.get("env"), "asr": resp["info"],
                                                      "load_s": resp["load_s"]})
        print(f"  ASR model loaded in {resp['load_s']:.1f} s")
        t0 = time.perf_counter()
        for b in range(0, len(items), BATCH):
            batch = items[b:b + BATCH]
            try:
                out = w.call("transcribe", items=[{k: v for k, v in it.items() if k != "_row"} for it in batch])
            except WorkerError as e:
                print(f"  ASR worker died: {str(e).splitlines()[0]}; rerun `omnomnom eval {session}` to continue")
                return n_err + len(items) - b
            if not out.get("ok"):
                print(f"  ASR batch failed: {out.get('error')}")
                n_err += len(batch)
                continue
            res = {x["key"]: x for x in out["results"]}
            for it in batch:
                x, r = res.get(it["key"], {"error": "no result"}), it["_row"]
                if "error" in x:
                    row = _row(r, asr_model, status="error", error=x["error"])
                    n_err += 1
                else:
                    row = _row(r, asr_model, status="ok", reference=it["reference"], hypothesis=x["hypothesis"],
                               ref_norm=x["ref_norm"], hyp_norm=x["hyp_norm"], asr_s=x["asr_s"],
                               **error_rates(x["ref_norm"], x["hyp_norm"],
                                             words=r.get("language") not in CER_LANGUAGES))
                append_jsonl(session / "asr.jsonl", row)
                print(_progress(row))
        print(f"  transcribed {len(items)} file(s) in {time.perf_counter() - t0:.0f} s")
    return n_err


def _row(r: dict[str, Any], asr_model: str, **kw: Any) -> dict[str, Any]:
    keys = ("run_id", "label", "model_id", "device", "precision", "language", "scenario", "bucket", "rep",
            "prompt_ids", "audio_path")
    return {"schema_version": SCHEMA_VERSION, **{k: r.get(k) for k in keys}, "asr_model": asr_model,
            "primary": "cer" if r.get("language") in CER_LANGUAGES else "wer", "t_unix": time.time(), **kw}


def _progress(row: dict[str, Any]) -> str:
    if row["status"] != "ok":
        return f"  {row['label']}: ERROR {row['error']}"
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    return (f"  {row['label']}: WER {pct(row['wer'])} ({row['word_errors']}/{row['ref_words']}), "
            f"CER {pct(row['cer'])}")
