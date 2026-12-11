"""Runner side of the worker protocol (see ``omnomnom.worker``)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, IO


class WorkerError(RuntimeError):
    pass


def venv_python(venv: str | None) -> str:
    """Python executable of a venv directory; ``None`` = the current interpreter."""
    if not venv:
        return sys.executable
    p = Path(venv)
    if p.is_file():  # already an interpreter path
        return str(p)
    for cand in (p / "Scripts" / "python.exe", p / "bin" / "python", p / "bin" / "python3"):
        if cand.exists():
            return str(cand)
    raise WorkerError(f"venv {venv!r}: no Python interpreter found (expected bin/python or Scripts/python.exe)")


class WorkerClient:
    def __init__(self, python: str, log_path: Path | None = None, module: str = "omnomnom.worker"):
        self.log_path = log_path
        self._log: IO | None = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(log_path, "ab")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(
            [python, "-m", module],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._log if self._log is not None else None,
            env=env, text=True, encoding="utf-8", bufsize=1,
        )

    def call(self, cmd: str, **kw: Any) -> dict[str, Any]:
        """Send one request and wait for its response. Raises WorkerError if the worker died."""
        if self.proc.poll() is not None:
            raise WorkerError(f"worker exited with code {self.proc.returncode}{self._log_hint()}")
        try:
            self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except (BrokenPipeError, OSError) as e:
            raise WorkerError(f"worker pipe broken during {cmd!r}: {e}{self._log_hint()}") from e
        if not line:
            self.proc.wait(timeout=10)
            raise WorkerError(f"worker exited (code {self.proc.returncode}) during {cmd!r}{self._log_hint()}")
        return json.loads(line)

    def tail_log(self, n: int = 15) -> str:
        if self.log_path is None or not self.log_path.exists():
            return ""
        if self._log is not None:
            self._log.flush()
        lines = self.log_path.read_text("utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])

    def _log_hint(self) -> str:
        tail = self.tail_log()
        return f"\n--- worker log ({self.log_path}) ---\n{tail}" if tail else ""

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self.call("shutdown")
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        finally:
            for f in (self.proc.stdin, self.proc.stdout):
                try:
                    f.close()
                except Exception:
                    pass
            if self._log is not None:
                self._log.close()

    def __enter__(self) -> "WorkerClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
