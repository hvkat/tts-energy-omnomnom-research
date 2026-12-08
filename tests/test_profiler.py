import time

import pytest

from omnomnom.profiler import Profiler, integrate, profile_energy


def test_integrate_trapezoid():
    assert integrate([(0, 10.0), (1, 10.0), (2, 20.0)]) == pytest.approx(25.0)
    assert integrate([(0, None), (1, 5.0)]) is None
    assert integrate([(0, 2.0), (0.5, None), (1, 2.0)]) == pytest.approx(2.0)


def _busy_block(meter, seconds):
    meter.set_busy(True)
    time.sleep(seconds)
    meter.set_busy(False)


@pytest.mark.parametrize("counter", [True, False])
def test_constant_power_energy(fake_meter, counter):
    m = fake_meter(idle_w=10.0, counter=counter)
    prof = Profiler([m], sampling_hz=100)
    with prof.measure("x") as h:
        time.sleep(0.5)
    r = h.result.domains["gpu0"]
    assert r.method == ("counter" if counter else "integrated")
    assert r.energy_j == pytest.approx(10.0 * h.result.duration_s, rel=0.05)
    assert r.avg_power_w == pytest.approx(10.0, rel=0.05)
    assert r.energy_integrated_j == pytest.approx(r.energy_j, rel=0.05)


def test_idle_subtraction(fake_meter):
    m = fake_meter(idle_w=10.0, load_w=40.0)
    prof = Profiler([m], sampling_hz=100)
    idle = prof.measure_idle(0.3)
    assert idle.power_w["gpu0"] == pytest.approx(10.0, rel=0.05)
    with prof.measure("load", idle=idle) as h:
        _busy_block(m, 0.5)
    r = h.result.domains["gpu0"]
    # net = (40 - 10) W * 0.5 s
    assert r.net_energy_j == pytest.approx(15.0, rel=0.08)
    assert r.peak_power_w == 40.0
    assert h.result.total() == pytest.approx(r.energy_j)
    assert h.result.total(net=True) == pytest.approx(r.net_energy_j)


def test_thermal_flags_and_telemetry(fake_meter):
    m = fake_meter()
    prof = Profiler([m], sampling_hz=100)
    with prof.measure("load") as h:
        _busy_block(m, 0.2)
    th = h.result.thermal["gpu0"]
    assert th["power_capped"] and not th["thermal_throttled"]
    assert "sw_power_cap" in th["clock_reasons"] and "gpu_idle" in th["clock_reasons"]
    assert h.result.telemetry["gpu0.temp_c"]["max"] == 50.0
    d = h.result.to_dict(include_traces=True)
    assert d["traces"]["fake"]["t"][0] <= 0.05
    assert len(d["traces"]["fake"]["gpu0.power_w"]) == len(d["traces"]["fake"]["t"])


def test_short_call_has_two_samples(fake_meter):
    m = fake_meter(counter=False)
    prof = Profiler([m], sampling_hz=1)  # slower than the call
    with prof.measure("tiny") as h:
        time.sleep(0.01)
    assert len(h.result.traces["fake"]) >= 2
    assert h.result.domains["gpu0"].energy_j is not None


def test_sub_domains_not_summed(fake_meter):
    a = fake_meter(domain="rapl.package-0", kind="cpu")
    b = fake_meter(domain="rapl.core", kind="sub")
    b.name = "fake2"
    prof = Profiler([a, b], sampling_hz=50)
    with prof.measure() as h:
        time.sleep(0.1)
    assert h.result.total() == pytest.approx(h.result.domains["rapl.package-0"].energy_j)


def test_not_reentrant(fake_meter):
    prof = Profiler([fake_meter()], sampling_hz=10)
    with prof.measure():
        with pytest.raises(RuntimeError):
            with prof.measure():
                pass


def test_decorator(fake_meter):
    prof = Profiler([fake_meter()], sampling_hz=50)
    sink = []

    @profile_energy(prof, sink=sink)
    def work(x):
        time.sleep(0.05)
        return x * 2

    assert work(21) == 42
    assert len(sink) == 1 and sink[0].label == "work"


def test_failing_sampler_is_counted(fake_meter):
    m = fake_meter()

    def boom():
        raise OSError("sensor gone")

    m.sample = boom
    prof = Profiler([m], sampling_hz=100)
    with prof.measure() as h:
        time.sleep(0.1)
    assert h.result.meta["sampler_errors"]["fake"] > 0
    assert h.result.domains["gpu0"].method == "counter"
