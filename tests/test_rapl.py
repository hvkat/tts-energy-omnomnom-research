import sys
from pathlib import Path

import pytest

from omnomnom.meters.rapl import RaplMeter

# The fake sysfs tree uses names like 'intel-rapl:0'; ':' is not allowed in Windows paths.
# RAPL is Linux-only anyway.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="RAPL sysfs layout needs ':' in paths (Linux only)")


def _zone(root: Path, name: str, dirname: str, energy: int, max_range: int = 1_000_000):
    d = root / dirname
    d.mkdir(parents=True)
    (d / "name").write_text(name + "\n")
    (d / "energy_uj").write_text(f"{energy}\n")
    (d / "max_energy_range_uj").write_text(f"{max_range}\n")
    return d


def _set(d: Path, v: int):
    (d / "energy_uj").write_text(f"{v}\n")


@pytest.fixture
def sysfs(tmp_path):
    pkg = _zone(tmp_path, "package-0", "intel-rapl:0", 100)
    core = _zone(tmp_path, "core", "intel-rapl:0:0", 50)
    dram = _zone(tmp_path, "dram", "intel-rapl:0:1", 10)
    _zone(tmp_path, "psys", "intel-rapl:1", 0)
    (tmp_path / "intel-rapl").mkdir()  # control-type dir, must be ignored
    return tmp_path, pkg, core, dram


def test_domains_and_kinds(sysfs):
    root, *_ = sysfs
    m = RaplMeter(str(root))
    assert m.available().ok
    m.open()
    assert m.energy_domains() == {
        "rapl.package-0": "cpu", "rapl.core": "sub", "rapl.dram": "dram", "rapl.psys": "platform"
    }


def test_energy_and_wraparound(sysfs):
    root, pkg, core, dram = sysfs
    m = RaplMeter(str(root))
    m.open()
    e0 = m.read_energy()
    _set(pkg, 600_100)  # +0.6 J
    e1 = m.read_energy()
    assert e1["rapl.package-0"] - e0["rapl.package-0"] == pytest.approx(0.6)
    _set(pkg, 100)  # wrapped: +0.4 J (1_000_000 - 600_100 + 100)
    e2 = m.read_energy()
    assert e2["rapl.package-0"] - e1["rapl.package-0"] == pytest.approx(0.4)


def test_sample_power(sysfs):
    root, pkg, *_ = sysfs
    m = RaplMeter(str(root))
    m.open()
    s0 = m.sample()
    assert s0["rapl.package-0.power_w"] is None
    _set(pkg, 100 + 1000)
    s1 = m.sample()
    assert s1["rapl.package-0.power_w"] > 0


def test_unavailable(tmp_path):
    a = RaplMeter(str(tmp_path / "nope")).available()
    assert not a.ok and "no RAPL zones" in a.reason
