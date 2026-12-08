"""Meter registry."""

from __future__ import annotations

from .base import SUMMED_KINDS, Availability, Meter
from .battery import BatteryMeter
from .nvml import NvmlMeter
from .psutil_meter import PsutilMeter
from .rapl import RaplMeter

REGISTRY: dict[str, type[Meter]] = {
    "nvml": NvmlMeter,
    "rapl": RaplMeter,
    "battery": BatteryMeter,
    "psutil": PsutilMeter,
}
DEFAULT_METERS = ["nvml", "rapl", "psutil"]


def check_meters(names: list[str]) -> dict[str, Availability]:
    """Availability of each named meter, without keeping it open."""
    out = {}
    for n in names:
        cls = REGISTRY.get(n)
        out[n] = Availability(False, "unknown meter") if cls is None else cls().available()
    return out


def open_meters(names: list[str], strict: bool = False) -> tuple[list[Meter], dict[str, str]]:
    """Open every available meter. Returns (meters, {skipped_name: reason}).

    With ``strict=True`` an unavailable meter raises instead of being skipped.
    """
    meters: list[Meter] = []
    skipped: dict[str, str] = {}
    for n in names:
        cls = REGISTRY.get(n)
        if cls is None:
            reason = f"unknown meter (known: {', '.join(REGISTRY)})"
        else:
            m = cls()
            a = m.available()
            if a.ok:
                try:
                    m.open()
                    meters.append(m)
                    continue
                except Exception as e:
                    reason = f"open failed: {e}"
            else:
                reason = a.reason
        if strict:
            raise RuntimeError(f"meter {n!r} unavailable: {reason}")
        skipped[n] = reason
    return meters, skipped


def close_meters(meters: list[Meter]) -> None:
    for m in meters:
        try:
            m.close()
        except Exception:
            pass


__all__ = [
    "Availability", "Meter", "SUMMED_KINDS", "REGISTRY", "DEFAULT_METERS",
    "NvmlMeter", "RaplMeter", "BatteryMeter", "PsutilMeter",
    "check_meters", "open_meters", "close_meters",
]
