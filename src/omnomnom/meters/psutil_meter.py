"""Host telemetry via psutil: CPU utilization/frequency/temperature, RAM, process RSS.

No energy domains. Process RSS covers this process and its children (the TTS
worker processes added later), so peak RSS reflects the whole workload.
"""

from __future__ import annotations

import sys
from typing import Any

from .base import Availability, Meter

_TEMP_SENSORS = ("coretemp", "k10temp", "zenpower", "acpitz", "cpu_thermal")


class PsutilMeter(Meter):
    name = "psutil"
    max_hz = 10.0

    def __init__(self) -> None:
        self._proc = None
        self._psutil = None

    def available(self) -> Availability:
        try:
            import psutil  # noqa: F401
        except ImportError:
            return Availability(False, "psutil not installed")
        return Availability(True)

    def open(self) -> None:
        import psutil

        self._psutil = psutil
        self._proc = psutil.Process()
        psutil.cpu_percent(None)  # prime: first call always returns 0.0

    def _rss_tree_mb(self) -> float | None:
        try:
            rss = self._proc.memory_info().rss
            for c in self._proc.children(recursive=True):
                try:
                    rss += c.memory_info().rss
                except Exception:
                    pass
            return rss / 2**20
        except Exception:
            return None

    def _cpu_temp(self) -> float | None:
        fn = getattr(self._psutil, "sensors_temperatures", None)
        if fn is None:  # not available on Windows
            return None
        try:
            temps = fn()
        except Exception:
            return None
        for name in _TEMP_SENSORS:
            entries = temps.get(name)
            if entries:
                pkg = [e for e in entries if e.label.lower().startswith(("package", "tctl", "tdie"))]
                return (pkg or entries)[0].current
        return None

    def sample(self) -> dict[str, Any]:
        ps = self._psutil
        freq = None
        try:
            f = ps.cpu_freq()
            freq = f.current if f else None
        except Exception:
            pass
        vm = ps.virtual_memory()
        return {
            "cpu.util_pct": ps.cpu_percent(None),
            "cpu.freq_mhz": freq,
            "cpu.temp_c": self._cpu_temp(),
            "ram.used_mb": vm.used / 2**20,
            "proc.rss_mb": self._rss_tree_mb(),
        }

    def info(self) -> dict[str, Any]:
        ps = self._psutil
        f = None
        try:
            f = ps.cpu_freq()
        except Exception:
            pass
        return {
            "cpu_count_logical": ps.cpu_count(True),
            "cpu_count_physical": ps.cpu_count(False),
            "cpu_freq_max_mhz": f.max if f else None,
            "ram_total_mb": ps.virtual_memory().total / 2**20,
            "cpu_temp_supported": self._cpu_temp() is not None,
            "platform": sys.platform,
        }
