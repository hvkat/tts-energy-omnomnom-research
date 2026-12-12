"""Whole-system power from the laptop battery discharge rate.

Only meaningful while **unplugged**: on AC the battery reports charging (or
nothing), so power is ``None`` and the profiler reports no battery energy.

* Linux: ``/sys/class/power_supply/BAT*/`` (``power_now`` in µW, or
  ``current_now`` × ``voltage_now``; ``energy_now`` in µWh or ``charge_now`` × voltage).
* Windows: WMI ``root/wmi:BatteryStatus`` (``DischargeRate`` mW,
  ``RemainingCapacity`` mWh) via PowerShell. Spawning PowerShell is slow
  (~0.3–1 s), so this meter samples at most every 2 s on Windows.

Battery firmware typically refreshes these values only every few seconds, so
battery energy is for long runs (minutes), not single short calls.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .._exe import exe
from .base import Availability, Meter

DEFAULT_ROOT = "/sys/class/power_supply"

_PS_CMD = (
    "Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus | "
    "Select-Object DischargeRate,RemainingCapacity,Discharging,PowerOnline,Voltage | "
    "ConvertTo-Json -Compress"
)


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


class BatteryMeter(Meter):
    name = "battery"
    DOMAIN = "battery"

    def __init__(self, root: str = DEFAULT_ROOT, platform: str | None = None):
        self.root = Path(root)
        self.platform = platform or sys.platform
        self.max_hz = 0.5 if self.platform == "win32" else 5.0
        self._bats: list[Path] = []

    # -- linux ---------------------------------------------------------------------
    def _linux_bats(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        out = []
        for p in sorted(self.root.iterdir()):
            t = (p / "type")
            if t.exists() and t.read_text().strip() == "Battery":
                out.append(p)
        return out

    def _linux_sample(self) -> dict[str, Any]:
        power_w = 0.0
        energy_wh = 0.0
        have_power = have_energy = False
        discharging = False
        for b in self._bats:
            status = (b / "status").read_text().strip() if (b / "status").exists() else ""
            discharging = discharging or status == "Discharging"
            volt = _read_int(b / "voltage_now")  # µV
            pw = _read_int(b / "power_now")  # µW
            if pw is None:
                cur = _read_int(b / "current_now")  # µA
                if cur is not None and volt is not None:
                    pw = cur * volt / 1e6
            if pw is not None:
                power_w += abs(pw) / 1e6
                have_power = True
            en = _read_int(b / "energy_now")  # µWh
            if en is None:
                ch = _read_int(b / "charge_now")  # µAh
                if ch is not None and volt is not None:
                    en = ch * volt / 1e6
            if en is not None:
                energy_wh += en / 1e6
                have_energy = True
        pct = None
        caps = [_read_int(b / "capacity") for b in self._bats]
        caps = [c for c in caps if c is not None]
        if caps:
            pct = sum(caps) / len(caps)
        return {
            "battery.discharging": int(discharging),
            "battery.power_w": power_w if (have_power and discharging) else None,
            "battery.energy_wh": energy_wh if have_energy else None,
            "battery.percent": pct,
        }

    # -- windows -------------------------------------------------------------------
    def _windows_query(self) -> list[dict[str, Any]]:
        r = subprocess.run(
            [exe("powershell"), "-NoProfile", "-NonInteractive", "-Command", _PS_CMD],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if r.returncode != 0 or not r.stdout.strip():
            raise RuntimeError(r.stderr.strip() or "no output from BatteryStatus")
        data = json.loads(r.stdout)
        return data if isinstance(data, list) else [data]

    def _windows_sample(self) -> dict[str, Any]:
        try:
            rows = self._windows_query()
        except Exception:
            return {"battery.discharging": None, "battery.power_w": None, "battery.energy_wh": None}
        discharging = any(bool(r.get("Discharging")) for r in rows)
        rate = sum((r.get("DischargeRate") or 0) for r in rows) / 1000.0
        cap = sum((r.get("RemainingCapacity") or 0) for r in rows) / 1000.0
        return {
            "battery.discharging": int(discharging),
            "battery.power_w": rate if discharging else None,
            "battery.energy_wh": cap or None,
        }

    # -- Meter API -----------------------------------------------------------------
    def available(self) -> Availability:
        if self.platform == "win32":
            try:
                rows = self._windows_query()
            except Exception as e:
                return Availability(False, f"WMI BatteryStatus unavailable: {e}")
            return Availability(True, f"{len(rows)} battery(ies) via WMI")
        if self.platform.startswith("linux"):
            bats = self._linux_bats()
            if not bats:
                return Availability(False, f"no battery under {self.root}")
            return Availability(True, ", ".join(b.name for b in bats))
        return Availability(False, f"battery meter not implemented for {self.platform}")

    def open(self) -> None:
        if self.platform.startswith("linux"):
            self._bats = self._linux_bats()

    def energy_domains(self) -> dict[str, str]:
        return {self.DOMAIN: "system"}

    def power_keys(self) -> dict[str, str]:
        return {self.DOMAIN: "battery.power_w"}

    def read_energy(self) -> dict[str, float | None]:
        # energy_now is too coarse for a counter; integrate discharge power instead.
        return {self.DOMAIN: None}

    def sample(self) -> dict[str, Any]:
        if self.platform == "win32":
            return self._windows_sample()
        return self._linux_sample()

    def info(self) -> dict[str, Any]:
        s = self.sample()
        return {"platform": self.platform, "discharging_now": bool(s.get("battery.discharging"))}
