"""Session output directory: manifest.json, runs.jsonl, traces/."""

from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Any

from .profiler import Measurement, traces_to_dict


def new_session_dir(base: str | Path) -> Path:
    sid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    d = Path(base) / sid
    (d / "traces").mkdir(parents=True, exist_ok=False)
    return d


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def append_jsonl(path: Path, obj: Any) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n")


def save_measurement(session: Path, m: Measurement, run_id: str, extra: dict[str, Any] | None = None) -> None:
    row = {"run_id": run_id, **(extra or {}), **m.to_dict()}
    append_jsonl(session / "runs.jsonl", row)
    if m.traces:
        write_json(session / "traces" / f"{run_id}.json", traces_to_dict(m.traces))
