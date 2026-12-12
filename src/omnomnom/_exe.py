"""Resolve external programs to full paths before starting them.

On Windows, starting a program by bare name (``subprocess.run(["git", ...])``)
also looks in the *current folder* first, so a ``git.exe`` or ``powershell.exe``
lying in the folder you run omnomnom from would run instead of the real one.
These helpers return a full path (Windows system tools from ``%SystemRoot%``,
everything else from ``PATH`` only, never the current folder). On other systems
the bare name is returned unchanged (``PATH`` lookup there skips the current folder).
"""

from __future__ import annotations

import os
import sys

#: Windows system tools: path below %SystemRoot%
_WIN_SYSTEM = {
    "powershell": ("System32", "WindowsPowerShell", "v1.0", "powershell.exe"),
    "powercfg": ("System32", "powercfg.exe"),
}


def exe(name: str) -> str:
    """Full path of program ``name`` on Windows (bare ``name`` elsewhere or if not found)."""
    if sys.platform != "win32":
        return name
    if name in _WIN_SYSTEM:
        root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
        return os.path.join(root, *_WIN_SYSTEM[name])
    exts = [e for e in os.environ.get("PATHEXT", ".EXE;.CMD;.BAT").split(";") if e] or [".EXE"]
    for d in os.environ.get("PATH", "").split(os.pathsep):
        d = d.strip('"')
        if not d or not os.path.isabs(d):  # skip "", "." and other relative entries
            continue
        for e in exts:
            p = os.path.join(d, name + e.lower())
            if os.path.isfile(p):
                return p
    return name
