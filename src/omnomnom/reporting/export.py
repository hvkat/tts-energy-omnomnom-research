"""Curated, shareable copy of a session: ``omnomnom report <session> --export-data reports/data``.

Copies only the light files the report needs (no audio, traces or logs) and
scrubs personal details: the host name is removed and absolute paths (which
usually contain the user name) are cut down to their last component.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

FILES = ("manifest*.json", "runs.jsonl", "asr.jsonl", "loads.jsonl", "skipped.jsonl", "summary.json",
         "idle_start*.json", "idle_end*.json", "workers/*.json")
REDACT_KEYS = {"hostname", "username", "user", "home"}
_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")


def _basename(p: str) -> str:
    return re.split(r"[\\/]", p.rstrip("\\/"))[-1] or p


def scrub(obj: Any) -> Any:
    """Remove host/user names and shorten absolute paths, recursively."""
    if isinstance(obj, dict):
        return {k: ("<redacted>" if k.lower() in REDACT_KEYS and isinstance(v, str) else scrub(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str) and _ABS.match(obj) and "\n" not in obj and len(obj) < 1024:
        return f"…/{_basename(obj)}"
    return obj


def export_session(session: str | Path, dest_root: str | Path) -> Path:
    session, dest = Path(session), Path(dest_root) / Path(session).name
    for pattern in FILES:
        for src in sorted(session.glob(pattern)):
            out = dest / src.relative_to(session)
            out.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".jsonl":
                lines = []
                for line in src.read_text("utf-8").splitlines():
                    try:
                        lines.append(json.dumps(scrub(json.loads(line)), default=str))
                    except json.JSONDecodeError:
                        continue  # torn last line after a crash
                out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            else:
                out.write_text(json.dumps(scrub(json.loads(src.read_text("utf-8"))), indent=2, default=str),
                               encoding="utf-8")
    return dest
