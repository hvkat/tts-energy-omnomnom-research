"""CPU energy via Linux powercap (Intel RAPL; AMD also exposes it here).

Reads ``/sys/class/powercap/intel-rapl:N[:M]/energy_uj``. Counters wrap at
``max_energy_range_uj``; we keep a running total and add the range on wrap, so
any run is fine as long as the counter is read at least once per wrap period
(hours at laptop power levels; the sampler reads it far more often).

Since Linux 5.10 ``energy_uj`` is readable by root only. Grant read access with
``sudo chmod o+r /sys/class/powercap/intel-rapl:*/energy_uj /sys/class/powercap/intel-rapl:*:*/energy_uj``
(resets on reboot) or run as root.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .base import Availability, Meter

DEFAULT_ROOT = "/sys/class/powercap"
_ZONE_RE = re.compile(r"^intel-rapl:\d+(:\d+)?$")


def _kind(name: str) -> str:
    if name.startswith("package"):
        return "cpu"
    if name == "dram":
        return "dram"
    if name == "psys":
        return "platform"  # whole SoC/platform; overlaps package, not summed
    return "sub"  # core, uncore: parts of the package


class _Zone:
    def __init__(self, path: Path, domain: str, max_range_uj: int):
        self.path = path
        self.domain = domain
        self.max_range_uj = max_range_uj
        self.last_raw: int | None = None
        self.total_uj = 0
        # for power computation between samples
        self.prev_t: float | None = None
        self.prev_total: int | None = None

    def read_raw(self) -> int:
        return int((self.path / "energy_uj").read_text().strip())


class RaplMeter(Meter):
    name = "rapl"
    max_hz = 50.0

    def __init__(self, root: str = DEFAULT_ROOT):
        self.root = Path(root)
        self._zones: list[_Zone] = []
        self._lock = threading.Lock()

    def _zone_dirs(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(p for p in self.root.iterdir() if _ZONE_RE.match(p.name))

    def available(self) -> Availability:
        if sys.platform != "linux" and self.root == Path(DEFAULT_ROOT):
            return Availability(
                False,
                "RAPL is read via Linux sysfs; on Windows CPU energy needs a third-party "
                "driver (planned: LibreHardwareMonitor meter)",
            )
        dirs = self._zone_dirs()
        if not dirs:
            return Availability(False, f"no RAPL zones under {self.root}")
        try:
            int((dirs[0] / "energy_uj").read_text())
        except PermissionError:
            return Availability(
                False,
                "permission denied reading energy_uj; run: sudo chmod o+r "
                f"{self.root}/intel-rapl:*/energy_uj {self.root}/intel-rapl:*:*/energy_uj",
            )
        except OSError as e:
            return Availability(False, f"cannot read energy_uj: {e}")
        return Availability(True, f"{len(dirs)} zone(s)")

    def open(self) -> None:
        seen: dict[str, int] = {}
        for d in self._zone_dirs():
            name = (d / "name").read_text().strip()
            base = f"rapl.{name}"
            # disambiguate duplicates (e.g. 'core' under two packages)
            n = seen.get(base, 0)
            seen[base] = n + 1
            domain = base if n == 0 else f"{base}.{d.name.split(':', 1)[1]}"
            try:
                max_range = int((d / "max_energy_range_uj").read_text().strip())
            except OSError:
                max_range = 0
            z = _Zone(d, domain, max_range)
            try:
                z.last_raw = z.read_raw()
            except OSError:
                continue
            self._zones.append(z)
        self._kinds = {z.domain: _kind(z.domain.split(".")[1]) for z in self._zones}

    def _update(self) -> None:
        with self._lock:
            for z in self._zones:
                try:
                    raw = z.read_raw()
                except OSError:
                    continue
                delta = raw - z.last_raw
                if delta < 0:  # wrapped
                    delta += z.max_range_uj
                z.total_uj += delta
                z.last_raw = raw

    def energy_domains(self) -> dict[str, str]:
        return dict(self._kinds)

    def power_keys(self) -> dict[str, str]:
        return {z.domain: f"{z.domain}.power_w" for z in self._zones}

    def read_energy(self) -> dict[str, float | None]:
        self._update()
        return {z.domain: z.total_uj / 1e6 for z in self._zones}

    def sample(self) -> dict[str, Any]:
        self._update()
        now = time.perf_counter()
        s: dict[str, Any] = {}
        with self._lock:
            for z in self._zones:
                p = None
                if z.prev_t is not None and now > z.prev_t:
                    p = (z.total_uj - z.prev_total) / 1e6 / (now - z.prev_t)
                z.prev_t, z.prev_total = now, z.total_uj
                s[f"{z.domain}.power_w"] = p
        return s

    def info(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "zones": {
                z.domain: {"path": z.path.name, "kind": self._kinds[z.domain], "max_range_uj": z.max_range_uj}
                for z in self._zones
            },
        }
