import sys
import time

import pytest

from omnomnom.profiler import Profiler
from omnomnom.runner.client import WorkerClient, venv_python
from omnomnom.runner.plan import RunSpec
from omnomnom.runner.run import run_row
from omnomnom.worker import Worker
from omnomnom.workloads.tts import get_adapter_class
from omnomnom.workloads.tts.dummy import DummyAdapter


class BusyDummy(DummyAdapter):
    """Dummy whose synthesis switches a FakeMeter to load power."""

    meter = None

    def synthesize(self, text, language):
        self.meter.set_busy(True)
        try:
            time.sleep(0.05)
            return super().synthesize(text, language)
        finally:
            self.meter.set_busy(False)


@pytest.fixture
def worker(fake_meter):
    m = fake_meter(idle_w=10.0, load_w=50.0)
    w = Worker()
    w.meters, w.profiler = [m], Profiler([m], sampling_hz=200)
    BusyDummy.meter = m
    return w


def _load(w, monkeypatch, **params):
    monkeypatch.setitem(sys.modules["omnomnom.workloads.tts"].ADAPTERS, "busy", f"{__name__}:BusyDummy")
    r = w.handle({"cmd": "load", "adapter": "busy", "device": "cpu", "params": {"work_s_per_char": 0, **params}})
    assert r["ok"], r
    return r


def test_worker_measures_net_energy(worker, monkeypatch, tmp_path):
    r = _load(worker, monkeypatch)
    assert r["load"]["duration_s"] > 0 and r["adapter_info"]["adapter"] == "dummy"
    idle = worker.handle({"cmd": "idle", "seconds": 0.2})["idle"]
    assert idle["power_w"]["gpu0"] == pytest.approx(10.0, rel=0.05)
    resp = worker.handle({"cmd": "synth", "texts": ["Hello there.", "Done."], "language": "en",
                          "audio_path": str(tmp_path / "a.wav"), "trace_path": str(tmp_path / "t.json")})
    assert resp["ok"], resp
    assert resp["k"] == 1 and resp["n_calls"] == 2 and len(resp["call_times_s"]) == 2
    assert (tmp_path / "a.wav").exists() and (tmp_path / "t.json").exists()
    assert resp["t_audio_s"] == pytest.approx(len("Hello there.Done.") * 0.06, abs=0.01)
    m = resp["measurement"]
    # ~0.1 s at +40 W above idle
    assert m["energy_total_net_j"] == pytest.approx(40 * 0.1, rel=0.25)

    spec = RunSpec("abc", "lbl", "dummy", "busy", "cpu", "fp32", "en", "sequence", "xs",
                   ["a", "b"], ["Hello there.", "Done."], 0)
    row = run_row(spec, resp, "exp", "sess")
    assert row["j_per_audio_s"] == pytest.approx(row["energy_net_j"] / row["t_audio_s"])
    assert row["rtf"] == pytest.approx(row["t_gen_s"] / row["t_audio_s"])
    assert row["energy_net_by_kind_j"]["gpu"] == pytest.approx(row["energy_net_j"])
    assert row["chars"] == 17 and row["n_calls"] == 2


def test_worker_batches_short_calls(worker, monkeypatch):
    _load(worker, monkeypatch)
    worker.handle({"cmd": "idle", "seconds": 0.1})
    resp = worker.handle({"cmd": "synth", "texts": ["Hi."], "language": "en", "min_measured_s": 0.3})
    assert resp["k"] >= 5
    row = run_row(RunSpec("x", "l", "d", "a", "cpu", "fp32", "en", "single", "xs", ["p"], ["Hi."]),
                  resp, "e", "s")
    # per-call values are divided by k
    assert row["t_gen_s"] == pytest.approx(resp["measurement"]["duration_s"] / resp["k"])
    assert row["energy_net_j"] == pytest.approx(40 * 0.05, rel=0.3)


def test_worker_errors(worker, monkeypatch):
    assert not worker.handle({"cmd": "synth", "texts": ["x"], "language": "en"})["ok"]  # nothing loaded
    assert "unknown command" in worker.handle({"cmd": "nope"})["error"]
    r = worker.handle({"cmd": "load", "adapter": "dummy", "device": "cuda"})
    assert not r["ok"] and "not supported" in r["unsupported"]
    _load(worker, monkeypatch, fail_on="boom")
    r = worker.handle({"cmd": "synth", "texts": ["boom"], "language": "en"})
    assert not r["ok"] and "dummy failure" in r["error"]
    assert worker.handle({"cmd": "synth", "texts": ["fine"], "language": "en"})["ok"]  # keeps serving


def test_adapter_lookup():
    assert get_adapter_class("dummy") is DummyAdapter
    assert get_adapter_class("omnomnom.workloads.tts.dummy:DummyAdapter") is DummyAdapter
    with pytest.raises(KeyError):
        get_adapter_class("nope")


def test_subprocess_protocol_survives_stdout_noise(tmp_path):
    with WorkerClient(venv_python(None), tmp_path / "w.log") as w:
        assert w.call("hello")["ok"]
        assert w.call("init", meters=["psutil"])["meters"] == ["psutil"]
        r = w.call("load", adapter="dummy", device="cpu", params={})  # dummy prints to stdout
        assert r["ok"], r
        assert w.call("synth", texts=["Hello."], language="en")["ok"]
    assert "dummy: loaded" in (tmp_path / "w.log").read_text()
