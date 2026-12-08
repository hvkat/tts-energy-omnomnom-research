"""NVIDIA GPU meter via NVML (``nvidia-ml-py``). Works on Windows and Linux.

Energy: the driver's total-energy counter (mJ since driver load, Volta+) when
the GPU supports it, otherwise the profiler integrates sampled power.

Power: ``nvmlDeviceGetPowerUsage`` is a *1-second average* on Ampere and newer,
so it lags short calls. Where available we also sample the instantaneous power
field (``NVML_FI_DEV_POWER_INSTANT``) and integrate that instead.
"""

from __future__ import annotations

import threading
from typing import Any

from .base import Availability, Meter

# Clock event ("throttle") reason bits, from nvml.h. Kept here so decoding works
# even with older nvidia-ml-py versions that lack some constants.
CLOCK_EVENT_REASONS = {
    0x0000000000000001: "gpu_idle",
    0x0000000000000002: "applications_clocks_setting",
    0x0000000000000004: "sw_power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000010: "sync_boost",
    0x0000000000000020: "sw_thermal_slowdown",
    0x0000000000000040: "hw_thermal_slowdown",
    0x0000000000000080: "hw_power_brake_slowdown",
    0x0000000000000100: "display_clock_setting",
}
THERMAL_BITS = 0x20 | 0x40
POWER_BITS = 0x04 | 0x80
#: Bits that mean "clocks are being held back" (excludes idle and settings).
LIMITING_BITS = 0x04 | 0x08 | 0x20 | 0x40 | 0x80


def decode_reasons(mask: int | None) -> list[str]:
    if not mask:
        return []
    return [name for bit, name in CLOCK_EVENT_REASONS.items() if mask & bit]


def _s(v: Any) -> Any:
    return v.decode() if isinstance(v, bytes) else v


class NvmlMeter(Meter):
    name = "nvml"
    max_hz = 50.0

    def __init__(self, device_indices: list[int] | None = None, nvml_module: Any = None):
        self._indices = device_indices
        self._nv = nvml_module  # injectable for tests
        self._handles: dict[str, Any] = {}
        self._counter_ok: dict[str, bool] = {}
        self._instant_ok: dict[str, bool] = {}
        self._unsupported: set[str] = set()
        self._lock = threading.Lock()  # NVML is thread-safe, but keep reads ordered
        self._opened = False

    # -- lifecycle -----------------------------------------------------------------
    def _module(self):
        if self._nv is None:
            import pynvml  # provided by the nvidia-ml-py package

            self._nv = pynvml
        return self._nv

    def available(self) -> Availability:
        try:
            nv = self._module()
        except ImportError:
            return Availability(False, "nvidia-ml-py not installed (pip install nvidia-ml-py)")
        try:
            nv.nvmlInit()
        except Exception as e:  # NVMLError_LibraryNotFound, DriverNotLoaded, ...
            return Availability(False, f"NVML init failed: {e}")
        try:
            n = nv.nvmlDeviceGetCount()
        finally:
            if not self._opened:
                nv.nvmlShutdown()
        if n == 0:
            return Availability(False, "no NVIDIA GPU found")
        return Availability(True, f"{n} GPU(s)")

    def open(self) -> None:
        nv = self._module()
        nv.nvmlInit()
        self._opened = True
        indices = self._indices if self._indices is not None else range(nv.nvmlDeviceGetCount())
        for i in indices:
            dom = f"gpu{i}"
            h = nv.nvmlDeviceGetHandleByIndex(i)
            self._handles[dom] = h
            try:
                nv.nvmlDeviceGetTotalEnergyConsumption(h)
                self._counter_ok[dom] = True
            except Exception:
                self._counter_ok[dom] = False
            self._instant_ok[dom] = self._read_instant_power(h) is not None

    def close(self) -> None:
        if self._opened:
            try:
                self._module().nvmlShutdown()
            finally:
                self._opened = False

    # -- helpers -------------------------------------------------------------------
    def _try(self, key: str, fn, *args):
        """Call fn; remember keys that are unsupported so we stop retrying them."""
        if key in self._unsupported:
            return None
        try:
            return fn(*args)
        except Exception:
            self._unsupported.add(key)
            return None

    def _read_instant_power(self, h) -> float | None:
        nv = self._nv
        fid = getattr(nv, "NVML_FI_DEV_POWER_INSTANT", None)
        if fid is None or not hasattr(nv, "nvmlDeviceGetFieldValues"):
            return None
        try:
            (fv,) = nv.nvmlDeviceGetFieldValues(h, [fid])
            if getattr(fv, "nvmlReturn", 0) != 0:
                return None
            val = fv.value.uiVal  # milliwatts
            return val / 1000.0 if val else None
        except Exception:
            return None

    def _clock_reasons(self, h):
        nv = self._nv
        fn = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            nv, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        return fn(h) if fn else None

    # -- Meter API -----------------------------------------------------------------
    def energy_domains(self) -> dict[str, str]:
        return {d: "gpu" for d in self._handles}

    def power_keys(self) -> dict[str, str]:
        return {
            d: (f"{d}.power_instant_w" if self._instant_ok.get(d) else f"{d}.power_w")
            for d in self._handles
        }

    def read_energy(self) -> dict[str, float | None]:
        nv = self._nv
        out: dict[str, float | None] = {}
        with self._lock:
            for d, h in self._handles.items():
                if not self._counter_ok.get(d):
                    out[d] = None
                    continue
                try:
                    out[d] = nv.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0  # mJ -> J
                except Exception:
                    out[d] = None
        return out

    def sample(self) -> dict[str, Any]:
        nv = self._nv
        s: dict[str, Any] = {}
        with self._lock:
            for d, h in self._handles.items():
                p = self._try(f"{d}.power", nv.nvmlDeviceGetPowerUsage, h)
                s[f"{d}.power_w"] = p / 1000.0 if p is not None else None
                if self._instant_ok.get(d):
                    s[f"{d}.power_instant_w"] = self._read_instant_power(h)
                s[f"{d}.temp_c"] = self._try(
                    f"{d}.temp", nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU
                )
                s[f"{d}.sm_clock_mhz"] = self._try(
                    f"{d}.smclk", nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM
                )
                s[f"{d}.mem_clock_mhz"] = self._try(
                    f"{d}.memclk", nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM
                )
                util = self._try(f"{d}.util", nv.nvmlDeviceGetUtilizationRates, h)
                s[f"{d}.util_pct"] = util.gpu if util is not None else None
                s[f"{d}.mem_util_pct"] = util.memory if util is not None else None
                mem = self._try(f"{d}.mem", nv.nvmlDeviceGetMemoryInfo, h)
                s[f"{d}.vram_used_mb"] = mem.used / 2**20 if mem is not None else None
                s[f"{d}.clock_reasons"] = self._try(f"{d}.reasons", self._clock_reasons, h)
                s[f"{d}.fan_pct"] = self._try(f"{d}.fan", nv.nvmlDeviceGetFanSpeed, h)
                s[f"{d}.pstate"] = self._try(f"{d}.pstate", nv.nvmlDeviceGetPerformanceState, h)
        return s

    def info(self) -> dict[str, Any]:
        nv = self._nv
        out: dict[str, Any] = {}
        g = lambda fn, *a: self._try("info." + fn.__name__, fn, *a)  # noqa: E731
        out["driver_version"] = _s(g(nv.nvmlSystemGetDriverVersion))
        cuda = g(nv.nvmlSystemGetCudaDriverVersion)
        out["cuda_driver_version"] = f"{cuda // 1000}.{(cuda % 1000) // 10}" if cuda else None
        devices = {}
        for d, h in self._handles.items():
            mem = g(nv.nvmlDeviceGetMemoryInfo, h)
            mw = lambda v: v / 1000.0 if v is not None else None  # noqa: E731
            constraints = g(nv.nvmlDeviceGetPowerManagementLimitConstraints, h)
            devices[d] = {
                "name": _s(g(nv.nvmlDeviceGetName, h)),
                "vram_total_mb": mem.total / 2**20 if mem is not None else None,
                "power_limit_enforced_w": mw(g(nv.nvmlDeviceGetEnforcedPowerLimit, h)),
                "power_limit_default_w": mw(g(nv.nvmlDeviceGetPowerManagementDefaultLimit, h)),
                "power_limit_range_w": [mw(c) for c in constraints] if constraints else None,
                "energy_counter_supported": self._counter_ok.get(d, False),
                "instant_power_supported": self._instant_ok.get(d, False),
                "energy_method": "counter" if self._counter_ok.get(d) else "integrated_power",
                "power_sample_key": self.power_keys()[d],
            }
        out["devices"] = devices
        return out
