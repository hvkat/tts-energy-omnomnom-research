import json
from pathlib import Path

import pytest

from omnomnom.cli import main
from omnomnom.config import ConfigError, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def test_mvp_config_valid_and_defaults():
    cfg = load_config(ROOT / "configs" / "mvp.json")
    assert cfg["models"][0]["precisions"] == ["fp32"]
    assert cfg["protocol"]["cooldown"]["timeout_s"] == 300


@pytest.mark.parametrize("cpu", ["piper-en", "holiday-piper-en"])
def test_piper_gpu_config_differs_only_in_device_and_venv(cpu):
    a = load_config(ROOT / "configs" / f"{cpu}.json")
    b = load_config(ROOT / "configs" / f"{cpu.replace('piper', 'piper-gpu')}.json")
    assert b["models"][0].pop("devices") == ["cuda"] and a["models"][0].pop("devices") == ["cpu"]
    assert b["models"][0].pop("venv") == ".venvs/piper-gpu" and a["models"][0].pop("venv") is None
    assert a["experiment"].pop("name") != b["experiment"].pop("name")
    for cfg in (a, b):
        cfg["experiment"].pop("description"), cfg["experiment"].pop("output_dir")
    assert a == b


@pytest.mark.parametrize("en,fr", [("mvp", "kokoro-fr"), ("piper-en", "piper-fr"),
                                   ("piper-gpu-en", "piper-gpu-fr"), ("qwen3-tts-en", "qwen3-tts-fr")])
def test_fr_config_same_protocol_as_en(en, fr):
    a, b = (load_config(ROOT / "configs" / f"{n}.json") for n in (en, fr))
    for key in ("protocol", "meters", "scenarios", "evaluation"):
        assert a[key] == b[key]
    assert b["experiment"]["name"] == fr and b["experiment"]["output_dir"] == f"results/{fr}"
    assert b["experiment"]["seed"] == a["experiment"]["seed"]
    ma, mb = a["models"][0], b["models"][0]
    assert all(ma[k] == mb[k] for k in ("adapter", "venv", "devices", "precisions"))
    voice = mb["params"].get("voice") or mb["params"]["speaker"].lower()
    assert mb["id"].endswith(voice) and mb["languages"] == ["fr"]
    assert b["prompts"] == {**a["prompts"], "corpus": "prompts/v0-fr.jsonl", "languages": ["fr"]}


def test_invalid_config(tmp_path):
    cfg = json.loads((ROOT / "configs" / "mvp.json").read_text())
    cfg["meters"] = ["nvml", "wattmeter"]
    cfg["models"][0]["devices"] = ["tpu"]
    cfg["models"].append(dict(cfg["models"][0]))
    probs = validate_config(cfg)
    assert any("meters/1" in p for p in probs)
    assert any("devices" in p for p in probs)
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ConfigError):
        load_config(p)


def test_duplicate_model_ids():
    cfg = json.loads((ROOT / "configs" / "mvp.json").read_text())
    cfg["models"].append(dict(cfg["models"][0]))
    assert any("duplicate" in p for p in validate_config(cfg))


def test_cli_info(capsys):
    assert main(["info"]) == 0
    assert "Meters:" in capsys.readouterr().out
    assert main(["info", "--json"]) == 0
    man = json.loads(capsys.readouterr().out)
    assert man["schema_version"] == "0.1" and man["host"]["cpu_name"]


def test_cli_selftest_smoke(tmp_path, capsys):
    rc = main(["selftest", "--meters", "psutil", "--loads", "sleep,cpu1", "--seconds", "0.3",
               "--reps", "1", "--idle", "0.2", "--idle-end", "0.1", "--cooldown", "0",
               "--out", str(tmp_path)])
    assert rc == 0
    (session,) = tmp_path.iterdir()
    rows = [json.loads(l) for l in (session / "runs.jsonl").read_text().splitlines()]
    assert [r["load"] for r in rows] == ["sleep", "cpu1"]
    assert (session / "manifest.json").exists() and (session / "checks.json").exists()
    assert len(list((session / "traces").iterdir())) == 2


def test_cli_selftest_with_energy(tmp_path, monkeypatch, capsys):
    """Full selftest pipeline with a simulated CPU energy meter: checks must PASS."""
    import time

    from conftest import FakeMeter
    from omnomnom import meters, synthetic

    fake = FakeMeter(idle_w=5.0, load_w=25.0, domain="rapl.package-0", kind="cpu")
    monkeypatch.setitem(meters.REGISTRY, "fake", lambda: fake)

    def burn(seconds, workers=None):
        fake.set_busy(True)
        time.sleep(seconds)
        fake.set_busy(False)

    monkeypatch.setattr(synthetic, "cpu_burn", burn)
    rc = main(["selftest", "--meters", "fake", "--loads", "sleep,cpu", "--seconds", "0.4",
               "--reps", "2", "--idle", "0.3", "--idle-end", "0.2", "--cooldown", "0",
               "--hz", "100", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
    (session,) = tmp_path.iterdir()
    checks = {c["check"]: c["status"] for c in json.loads((session / "checks.json").read_text())}
    assert checks["cpu/rapl.package-0"] == "PASS"
    assert checks["sleep/rapl.package-0"] == "PASS"
    assert checks["cpu/rapl.package-0 repeatability"] == "PASS"
