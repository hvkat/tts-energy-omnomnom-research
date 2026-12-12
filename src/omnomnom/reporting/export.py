"""Curated, shareable copy of a session: ``omnomnom report <session> --export-data``.

Copies only the light files the report needs (no audio, traces or logs) and
scrubs personal details:

* values under keys like ``hostname`` / ``user`` are replaced by ``<redacted>``;
* absolute paths (which usually contain the user name) are cut down to their
  last component, also where they sit *inside* a longer text, such as an error
  message or a traceback (``venv 'C:\\Users\\me\\x': ...`` -> ``venv '…/x': ...``);
* the home folder, the user name and the host name of this machine (and the
  host names recorded in the sessions' manifests) are removed wherever they
  still appear.

The same scrubbing is applied to the Markdown report and CSVs written by
``omnomnom report``, so they can be committed or shared as they are.
"""

from __future__ import annotations

import getpass
import json
import re
import socket
from pathlib import Path
from typing import Any, Iterable

FILES = ("manifest*.json", "runs.jsonl", "asr.jsonl", "loads.jsonl", "skipped.jsonl", "summary.json",
         "idle_start*.json", "idle_end*.json", "workers/*.json")
REDACT_KEYS = {"hostname", "username", "user", "home"}

#: whole value is an absolute path: C:\..., C:/..., \\server\..., /...
_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
#: absolute path inside quotes ('...' or "..."): may contain spaces
_QUOTED_ABS = re.compile(r"""(?P<q>['"])(?P<p>(?:[A-Za-z]:[\\/]|\\\\|/)[^'"\n]*)(?P=q)""")
#: unquoted absolute path inside text: Windows drive / UNC, or a POSIX path with at least two parts.
#: Must start the text or follow a space / bracket / '=' / ':' + space, so "J/s" or URLs are left alone.
_INLINE_ABS = re.compile(r"""(?:^|(?<=[\s(\[=,]))(?P<p>(?:[A-Za-z]:[\\/]|\\\\)[^\s'"<>|,;)\]]+"""
                         r"""|/[\w.~-][^\s'"<>|,;:)\]]*/[^\s'"<>|,;:)\]]*)""")


def _basename(p: str) -> str:
    return re.split(r"[\\/]+", p.rstrip("\\/"))[-1] or p


def _short(p: str) -> str:
    return f"…/{_basename(p)}"


def local_identity(extra_hostnames: Iterable[str] = ()) -> dict[str, list[str]]:
    """Home folder, user name and host names to remove from shared files."""
    homes, names = set(), set(extra_hostnames)
    try:
        homes.add(str(Path.home()))
    except Exception:
        pass
    for fn in (getpass.getuser, socket.gethostname):
        try:
            names.add(fn())
        except Exception:
            pass
    # also as written in a repr() (doubled backslashes) and with forward slashes
    home_forms = {f for h in homes if len(h) > 3 for f in (h, h.replace("\\", "\\\\"), h.replace("\\", "/"))}
    return {"homes": sorted(home_forms, key=len, reverse=True),
            "names": sorted((n for n in names if n and len(n) >= 3), key=len, reverse=True)}


def scrub_text(s: str, ident: dict[str, list[str]] | None = None) -> str:
    """Remove absolute paths, the home folder, user and host names from free text."""
    ident = local_identity() if ident is None else ident
    for h in ident["homes"]:  # first, so a bare home folder never shortens to "…/<user name>"
        s = s.replace(h, "~")
    s = _QUOTED_ABS.sub(lambda m: f"{m['q']}{_short(m['p'])}{m['q']}", s)
    s = _INLINE_ABS.sub(lambda m: _short(m["p"]), s)
    for n in ident["names"]:
        s = re.sub(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", "<redacted>", s, flags=re.IGNORECASE)
    return s


def scrub(obj: Any, ident: dict[str, list[str]] | None = None) -> Any:
    """Remove host/user names and shorten absolute paths, recursively."""
    ident = local_identity() if ident is None else ident
    if isinstance(obj, dict):
        return {k: ("<redacted>" if k.lower() in REDACT_KEYS and isinstance(v, str) else scrub(v, ident))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, ident) for v in obj]
    if isinstance(obj, str):
        if _ABS.match(obj) and "\n" not in obj and len(obj) < 1024 and not any(
                obj.rstrip("\\/") == h.rstrip("\\/") for h in ident["homes"]):
            return _short(obj)
        return scrub_text(obj, ident)
    return obj


def session_hostnames(sessions: Iterable[str | Path]) -> list[str]:
    """Host names recorded in the sessions' manifests (they may come from another machine)."""
    out = []
    for s in sessions:
        for man in Path(s).glob("manifest*.json"):
            try:
                h = json.loads(man.read_text("utf-8")).get("host", {}).get("hostname")
            except (OSError, ValueError, AttributeError):
                continue
            if isinstance(h, str) and h and h != "<redacted>":
                out.append(h)
    return out


def export_session(session: str | Path, dest_root: str | Path) -> Path:
    session, dest = Path(session), Path(dest_root) / Path(session).name
    ident = local_identity(session_hostnames([session]))
    for pattern in FILES:
        for src in sorted(session.glob(pattern)):
            out = dest / src.relative_to(session)
            out.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".jsonl":
                lines = []
                for line in src.read_text("utf-8").splitlines():
                    try:
                        lines.append(json.dumps(scrub(json.loads(line), ident), default=str))
                    except json.JSONDecodeError:
                        continue  # torn last line after a crash
                out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            else:
                out.write_text(json.dumps(scrub(json.loads(src.read_text("utf-8")), ident), indent=2, default=str),
                               encoding="utf-8")
    return dest
