"""Meter interface shared by all energy / telemetry backends.

A meter exposes:

* ``energy_domains()``: the energy domains it can report, e.g. ``{"gpu0": "gpu"}``.
  The value is the domain *kind*, used to decide what is summed into totals:
  ``gpu``, ``cpu``, ``dram`` are summed; ``sub`` (part of another domain, e.g.
  RAPL core inside package), ``platform`` and ``system`` (whole machine) are not.
* ``read_energy()``: cumulative energy counters in joules per domain, or ``None``
  for a domain without a hardware counter. The profiler takes the difference.
* ``power_keys()``: for each domain, the sample key holding power in watts. Used
  to integrate energy when there is no counter, and to cross-check when there is.
* ``sample()``: a flat dict of telemetry values (power, temperature, clocks, ...).
  Keys are prefixed with the domain or meter name, e.g. ``gpu0.temp_c``.

Meters must never raise from ``sample()`` / ``read_energy()`` during a
measurement; unsupported values are ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUMMED_KINDS = ("gpu", "cpu", "dram")


@dataclass
class Availability:
    ok: bool
    reason: str = ""

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.ok


class Meter:
    name: str = "base"
    #: Upper bound on how often this meter should be sampled (Hz).
    max_hz: float = 50.0

    def available(self) -> Availability:
        raise NotImplementedError

    def open(self) -> None:
        """Acquire handles. Called once before use."""

    def close(self) -> None:
        """Release handles."""

    def info(self) -> dict[str, Any]:
        """Static information for the environment manifest."""
        return {}

    def energy_domains(self) -> dict[str, str]:
        return {}

    def power_keys(self) -> dict[str, str]:
        return {}

    def read_energy(self) -> dict[str, float | None]:
        return {}

    def sample(self) -> dict[str, Any]:
        return {}
