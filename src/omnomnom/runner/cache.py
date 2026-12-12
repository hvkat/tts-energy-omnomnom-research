"""Model cache preflight: check every model's files *before* an experiment starts.

Nothing is downloaded without consent. Policies (``omnomnom run --download``):

    ask     (default) list what is missing with sizes and ask once, before any
            measurement; without a terminal (scripts, CI) this behaves like ``never``
    never   fail fast if anything is missing (demos, offline machines)
    always  download what is missing without asking

``omnomnom cache <config>`` shows the status; ``--download`` fetches what is missing.
Measured model loads always read local files only.
"""

from __future__ import annotations

import re
import sys
from typing import Any, Callable

from .client import WorkerClient, WorkerError, venv_python

POLICIES = ("ask", "never", "always")


def _query(model: dict[str, Any], cmd: str, **kw: Any) -> dict[str, Any]:
    """Run one cache command in a short-lived worker in the model's own environment.

    TTS models use ``omnomnom.worker`` with their adapter and params; other entries
    (the ASR model) name their own ``worker`` module and ``request`` fields.
    """
    module = model.get("worker", "omnomnom.worker")
    req = model.get("request") or {"adapter": model["adapter"], "params": model.get("params") or {}}
    with WorkerClient(venv_python(model.get("venv")), module=module) as w:  # stderr -> terminal (progress)
        return w.call(cmd, **req, **kw)


def check(models: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """{model_id: {"items": [...], "error": str | None}}"""
    out: dict[str, dict[str, Any]] = {}
    for m in models:
        try:
            r = _query(m, "cache_status")
            out[m["id"]] = {"items": r.get("items", []), "error": None if r.get("ok") else r.get("error")}
        except WorkerError as e:
            out[m["id"]] = {"items": [], "error": str(e).splitlines()[0]}
    return out


def missing_items(status: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in status["items"] if not i["cached"]]


def _mb(items: list[dict[str, Any]]) -> str:
    sizes = [i.get("size_mb") for i in items]
    known = sum(s for s in sizes if s)
    return f"~{known:,.0f} MB" if known >= 1 else ("<1 MB" if any(sizes) else "size unknown")


def snapshot_revisions(items: list[dict[str, Any]]) -> list[str]:
    """Hugging Face commit hashes of cached files (from ``.../snapshots/<hash>/...`` paths)."""
    revs = {m.group(1) for i in items if i.get("path")
            for m in [re.search(r"snapshots[\\/]+([0-9a-f]{40})", str(i["path"]))] if m}
    return sorted(revs)


def print_status(status: dict[str, dict[str, Any]]) -> None:
    print("Model cache:")
    for mid, st in status.items():
        if st["error"]:
            print(f"  [??]  {mid}: could not check ({st['error']})")
            continue
        miss = missing_items(st)
        if not st["items"]:
            print(f"  [ok]  {mid}: nothing to download")
        elif not miss:
            print(f"  [ok]  {mid}: all {len(st['items'])} item(s) cached, loads offline")
            revs = snapshot_revisions(st["items"])
            if len(revs) == 1:
                print(f'          cached commit: {revs[0]}  (pin it: "revision": "{revs[0]}" in params)')
        else:
            print(f"  [--]  {mid}: {len(miss)} of {len(st['items'])} item(s) NOT cached, {_mb(miss)} to download:")
            for i in miss:
                size = f" (~{i['size_mb']:g} MB)" if i.get("size_mb") else ""
                print(f"          - {i['name']}{size}")


def download(models: list[dict[str, Any]], status: dict[str, dict[str, Any]]) -> bool:
    ok = True
    for m in models:
        if not missing_items(status[m["id"]]):
            continue
        print(f"Downloading for {m['id']}...")
        try:
            r = _query(m, "prefetch", allow_download=True)
        except WorkerError as e:
            r = {"ok": False, "error": str(e).splitlines()[0]}
        if r.get("ok") and all(i["cached"] for i in r["items"]):
            print(f"  done in {r['seconds']:.0f} s")
            status[m["id"]]["items"] = r["items"]
        else:
            print(f"  FAILED: {r.get('error') or 'still not cached'}")
            ok = False
    return ok


def ensure_cached(models: list[dict[str, Any]], policy: str = "ask", config_path: str | None = None,
                  ask: Callable[[str], str] | None = None) -> bool:
    """Check, report and (by policy) download. True = every model can load from local files.

    Models whose status cannot be checked (e.g. adapter package missing in its venv)
    are reported but not blocked here; their load then fails with the real reason.
    """
    if policy not in POLICIES:
        raise ValueError(f"download policy must be one of {POLICIES}")
    status = check(models)
    print_status(status)
    need = [m for m in models if missing_items(status[m["id"]])]
    if not need:
        return True
    total = _mb([i for m in need for i in missing_items(status[m["id"]])])
    hint = (f"Download explicitly with: omnomnom cache {config_path or '<config>'} --download"
            "   (or: omnomnom run ... --download always)")
    if policy == "never":
        print(f"Not downloading (--download never). {hint}")
        return False
    if policy == "ask":
        if ask is None:
            if not sys.stdin.isatty():
                print(f"Models need downloading ({total}) and there is no terminal to ask. {hint}")
                return False
            ask = input
        answer = ask(f"Download {total} now (before any measurement starts)? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print(f"Not downloading. {hint}")
            return False
    return download(need, status)
