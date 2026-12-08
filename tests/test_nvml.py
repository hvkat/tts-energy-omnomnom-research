import time
from types import SimpleNamespace

import pytest

from omnomnom.meters.nvml import NvmlMeter, decode_reasons
from omnomnom.profiler import Profiler


class NVMLError(Exception):
    pass


class FakeNvml:
    """Minimal stand-in for the pynvml module (one GPU)."""

    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    NVML_FI_DEV_POWER_INSTANT = 186

    def __init__(self, energy_counter=True, instant=True, power_mw=50_000):
        self.energy_counter = energy_counter
        self.instant = instant
        self.power_mw = power_mw
        self.t0 = time.perf_counter()
        self.inits = 0

    def nvmlInit(self):
        self.inits += 1

    def nvmlShutdown(self):
        self.inits -= 1

    def nvmlDeviceGetCount(self):
        return 1

    def nvmlDeviceGetHandleByIndex(self, i):
        return f"h{i}"

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        if not self.energy_counter:
            raise NVMLError("Not Supported")
        return int((time.perf_counter() - self.t0) * self.power_mw)  # mJ

    def nvmlDeviceGetPowerUsage(self, h):
        return self.power_mw

    def nvmlDeviceGetFieldValues(self, h, ids):
        if not self.instant:
            return [SimpleNamespace(nvmlReturn=3, value=SimpleNamespace(uiVal=0))]
        return [SimpleNamespace(nvmlReturn=0, value=SimpleNamespace(uiVal=self.power_mw))]

    def nvmlDeviceGetTemperature(self, h, s):
        return 61

    def nvmlDeviceGetClockInfo(self, h, c):
        return 1500 if c == self.NVML_CLOCK_SM else 6000

    def nvmlDeviceGetUtilizationRates(self, h):
        return SimpleNamespace(gpu=97, memory=40)

    def nvmlDeviceGetMemoryInfo(self, h):
        return SimpleNamespace(used=2 * 2**30, total=6 * 2**30)

    def nvmlDeviceGetCurrentClocksEventReasons(self, h):
        return 0x20 | 0x4

    def nvmlDeviceGetFanSpeed(self, h):
        raise NVMLError("Not Supported")  # laptops often don't expose fans

    def nvmlDeviceGetPerformanceState(self, h):
        return 0

    def nvmlSystemGetDriverVersion(self):
        return b"560.94"

    def nvmlSystemGetCudaDriverVersion(self):
        return 12060

    def nvmlDeviceGetName(self, h):
        return "NVIDIA GeForce RTX 3060 Laptop GPU"

    def nvmlDeviceGetEnforcedPowerLimit(self, h):
        return 95_000

    def nvmlDeviceGetPowerManagementDefaultLimit(self, h):
        return 80_000

    def nvmlDeviceGetPowerManagementLimitConstraints(self, h):
        return [60_000, 115_000]


def test_decode():
    assert decode_reasons(0x60) == ["sw_thermal_slowdown", "hw_thermal_slowdown"]
    assert decode_reasons(None) == []


def test_info_and_sample():
    m = NvmlMeter(nvml_module=FakeNvml())
    assert m.available().ok
    m.open()
    info = m.info()
    d = info["devices"]["gpu0"]
    assert d["name"].startswith("NVIDIA GeForce RTX 3060")
    assert d["energy_counter_supported"] and d["instant_power_supported"]
    assert d["power_limit_enforced_w"] == 95.0 and d["power_limit_range_w"] == [60.0, 115.0]
    assert info["driver_version"] == "560.94" and info["cuda_driver_version"] == "12.6"
    s = m.sample()
    assert s["gpu0.power_w"] == 50.0 and s["gpu0.power_instant_w"] == 50.0
    assert s["gpu0.vram_used_mb"] == 2048 and s["gpu0.fan_pct"] is None
    assert m.power_keys() == {"gpu0": "gpu0.power_instant_w"}
    m.close()


@pytest.mark.parametrize("counter", [True, False])
def test_profiled_energy(counter):
    m = NvmlMeter(nvml_module=FakeNvml(energy_counter=counter, instant=False))
    m.open()
    assert m.power_keys() == {"gpu0": "gpu0.power_w"}
    prof = Profiler([m], sampling_hz=100)
    with prof.measure() as h:
        time.sleep(0.4)
    r = h.result.domains["gpu0"]
    assert r.method == ("counter" if counter else "integrated")
    assert r.avg_power_w == pytest.approx(50.0, rel=0.05)
    assert h.result.thermal["gpu0"]["thermal_throttled"]
