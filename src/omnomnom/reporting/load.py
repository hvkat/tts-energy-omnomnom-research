"""Read finished sessions (``results/<experiment>/<session>/``) for reporting.

Only the light files are read: manifest, runs/asr/loads/skipped JSONL, idle
baselines, worker info. Audio and traces are never needed, so a curated copy
without them (``omnomnom report --export-data``) reports the same.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..runner.evaluate import load_asr, read_jsonl


@dataclass
class Session:
    path: Path
    manifest: dict[str, Any]
    runs: list[dict[str, Any]]  # latest row per run_id (ok and error)
    asr: dict[str, dict[str, Any]]  # run_id -> latest ok ASR row
    loads: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    idle_start: dict[str, Any] | None
    idle_end: dict[str, Any] | None
    workers: dict[str, dict[str, Any]] = field(default_factory=dict)  # group -> worker info

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def ok_runs(self) -> list[dict[str, Any]]:
        return [r for r in self.runs if r.get("status") == "ok"]

    @property
    def error_runs(self) -> list[dict[str, Any]]:
        return [r for r in self.runs if r.get("status") != "ok"]

    @property
    def config(self) -> dict[str, Any]:
        return self.manifest.get("config") or {}

    @property
    def domain_kinds(self) -> dict[str, str]:
        """Energy domain name -> kind (gpu, cpu, dram, sub, sys), as recorded in the measurements."""
        out: dict[str, str] = {}
        for r in self.ok_runs:
            for d, v in ((r.get("measurement") or {}).get("domains") or {}).items():
                out.setdefault(d, v.get("kind"))
        return out


def gpu_name(manifest: dict[str, Any]) -> str | None:
    nvml = ((manifest.get("meters") or {}).get("active") or {}).get("nvml") or {}
    for d in (nvml.get("devices") or {}).values():
        if d.get("name"):
            return d["name"]
    return (manifest.get("torch") or {}).get("device_name")


def machine_label(manifest: dict[str, Any]) -> str:
    """Short hardware + OS label, used to keep results of different machines apart."""
    h = manifest.get("host") or {}
    parts = [h.get("os") or "?", h.get("cpu_name") or "?"]
    g = gpu_name(manifest)
    if g:
        parts.append(g)
    return " | ".join(parts)


def _json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _first(session: Path, stem: str) -> dict[str, Any] | None:
    """``stem.json`` (written first); resumed sessions add ``stem.<timestamp>.json`` next to it."""
    plain = session / f"{stem}.json"
    if plain.exists():
        return _json(plain)
    found = sorted(session.glob(f"{stem}.*.json"))
    return _json(found[0]) if found else None


def _latest(session: Path, stem: str) -> dict[str, Any] | None:
    found = list(session.glob(f"{stem}.json")) + list(session.glob(f"{stem}.*.json"))
    if not found:
        return None
    return _json(max(found, key=lambda p: (p.stat().st_mtime, p.name)))


def load_session(path: str | Path) -> Session:
    path = Path(path)
    if not (path / "runs.jsonl").exists():
        raise FileNotFoundError(f"{path}: no runs.jsonl (not a session folder?)")
    latest: dict[str, dict[str, Any]] = {}
    for r in read_jsonl(path / "runs.jsonl"):
        if "run_id" in r:
            latest[r["run_id"]] = r  # a resumed session can hold a run twice: keep its latest row
    workers: dict[str, dict[str, Any]] = {}
    wdir = path / "workers"
    if wdir.is_dir():
        for p in sorted(wdir.glob("*.json")):
            info = _json(p)
            if info and info.get("group") and info["group"] not in workers:
                workers[info["group"]] = info
    return Session(
        path=path,
        manifest=_first(path, "manifest") or {},
        runs=list(latest.values()),
        asr=load_asr(path),
        loads=read_jsonl(path / "loads.jsonl"),
        skipped=read_jsonl(path / "skipped.jsonl"),
        idle_start=_first(path, "idle_start"),
        idle_end=_latest(path, "idle_end"),
        workers=workers,
    )


def find_sessions(paths: list[str | Path]) -> list[Path]:
    """Session folders given directly, or found below the given folders (any depth)."""
    out: list[Path] = []
    for p in map(Path, paths):
        if (p / "runs.jsonl").exists():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(f.parent for f in p.rglob("runs.jsonl")))
        else:
            raise FileNotFoundError(f"{p}: not a folder")
    seen: set[Path] = set()
    uniq = []
    for p in out:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def load_sessions(paths: list[str | Path]) -> list[Session]:
    found = find_sessions(paths)
    if not found:
        raise FileNotFoundError(f"no session (folder with runs.jsonl) in {', '.join(map(str, paths))}")
    return [load_session(p) for p in found]
