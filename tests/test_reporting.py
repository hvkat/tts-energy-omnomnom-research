import csv
import json
from pathlib import Path

import pytest

from omnomnom.cli import main
from omnomnom.reporting import aggregate as agg
from omnomnom.reporting import load_sessions, make_report
from omnomnom.reporting.export import export_session, scrub
from omnomnom.reporting.markdown import med_iqr, num, quality_checks

from report_fixtures import make_session
from test_run_e2e import _cfg


def test_stat_median_iqr():
    s = agg.stat([1, 2, 3, 4, 5, None])
    assert (s.n, s.median, s.q1, s.q3) == (5, 3, 2, 4)
    one = agg.stat([7.0])
    assert (one.n, one.median, one.q1, one.q3) == (1, 7.0, 7.0, 7.0)
    assert agg.stat([]).median is None


def test_formatting():
    assert num(None) == "–" and num(1234.5) == "1234" and num(12.34) == "12.3" and num(0.01234) == "0.012"
    assert med_iqr((2.0, 1.0, 3.0, 5)) == "2.00 <sub>[1.00–3.00]</sub>"
    assert med_iqr((2.0, 2.0, 2.0, 1)) == "2.00"


def test_summary_and_derived_views(tmp_path):
    make_session(tmp_path / "res", reps=3)
    (s,) = load_sessions([tmp_path / "res"])  # parent folder: sessions are found below it
    assert len(s.error_runs) == 1 and s.asr
    summary = agg.summarize([s])
    single = [d for d in summary if d["scenario"] == "single"]
    # 4 setups x 4 buckets, 3 prompts x 3 reps each (one piper xs run failed)
    assert len(single) == 16
    piper_xs = next(d for d in single if d["model_id"].startswith("piper") and d["bucket"] == "xs")
    assert (piper_xs["n"], piper_xs["n_error"]) == (8, 1)
    for d in single:
        assert d["j_per_audio_s_q1"] <= d["j_per_audio_s"] <= d["j_per_audio_s_q3"]
    # report order: buckets xs < s < m < l within a setup
    kok = [d["bucket"] for d in single if d["model_id"].startswith("kokoro") and d["device"] == "cpu"]
    assert kok == ["xs", "s", "m", "l"]

    buckets, rows = agg.pivot(summary, "j_per_audio_s")
    assert buckets == ["xs", "s", "m", "l"] and len(rows) == 4

    seq = agg.sequence_vs_concat(summary)
    assert len(seq) == 4 and all(r["energy_ratio"] > 0.9 for r in seq)

    asr = agg.asr_by_setup([s])
    assert {d["model_id"] for d in asr} == {"kokoro-82m-af_heart", "piper-en-ljspeech", "qwen3-tts-0.6b"}
    assert all(0 <= d["wer"] < 0.2 for d in asr)

    idle = agg.idle_table([s])
    assert idle[0]["idle_start_w"] == pytest.approx(10.0) and idle[0]["drift"] == pytest.approx(0.1)
    assert all(g["keep_loaded_w"] > 0 for g in idle[0]["groups"])

    loads = agg.model_loads([s])
    assert len(loads) == 4

    c = agg.derived_costs(2.0, {"derived": {"electricity_price_pln_per_kwh": 1.5, "grid_kgco2e_per_kwh": 0.7}})
    assert c == {"kwh_per_1000h_audio": 2.0, "pln_per_1000h_audio": 3.0, "kgco2e_per_1000h_audio": 1.4}


def test_quality_checks_flag_problems(tmp_path):
    s_path = make_session(tmp_path, quick=True, rapl=False, os_name="Windows")
    (s,) = load_sessions([s_path])
    summary = agg.summarize([s])
    msgs = " ".join(m for _, m in quality_checks([s], summary, agg.idle_table([s])))
    assert "--quick" in msgs and "rapl" in msgs and "GPU only" in msgs and "failed" in msgs


def test_report_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")
    make_session(tmp_path / "res", derived={"electricity_price_pln_per_kwh": 1.0, "grid_kgco2e_per_kwh": None})
    notes = tmp_path / "notes.md"
    notes.write_text("My reading of the numbers.")
    out = make_report([tmp_path / "res"], out_dir=tmp_path / "reports", name="mvp", notes=notes)
    md = out["report"].read_text("utf-8")
    for section in ("## Headline", "### Speed", "### Intelligibility", "## Observations", "## Interpretation",
                    "My reading of the numbers.", "### Many short calls", "### Model load", "### Idle baselines",
                    "### Cost and emissions", "## Setup", "## Data quality", "## Caveats"):
        assert section in md, section
    figs = [k for k in out if k.startswith("fig_")]
    assert set(figs) == {"fig_j_per_audio_s", "fig_rtf", "fig_energy_vs_audio", "fig_energy_split", "fig_wer",
                         "fig_thermal"}
    for k in figs:
        assert out[k].stat().st_size > 1000
        assert f"figures/{out[k].name}" in md  # linked relative to the report
    with out["summary_csv"].open() as f:
        rows = list(csv.DictReader(f))
    assert rows and "j_per_audio_s_q3" in rows[0]
    with out["runs_csv"].open() as f:
        runs = list(csv.DictReader(f))
    assert len(runs) == len(load_sessions([tmp_path / "res"])[0].runs)
    assert "measurement" not in runs[0]


def test_report_without_plots(tmp_path):
    make_session(tmp_path / "res")
    out = make_report([tmp_path / "res"], out_dir=tmp_path / "r", plots=False)
    assert not any(k.startswith("fig_") for k in out)
    assert "Figures not generated" in out["report"].read_text("utf-8")


def test_export_scrubs_personal_details(tmp_path):
    s = make_session(tmp_path / "res")
    (s / "audio").mkdir()
    (s / "audio" / "x.wav").write_bytes(b"RIFF")
    (s / "traces").mkdir()
    (s / "traces" / "x.json").write_text("{}")
    dest = export_session(s, tmp_path / "data")
    assert not (dest / "audio").exists() and not (dest / "traces").exists()
    assert (dest / "runs.jsonl").exists() and (dest / "workers").is_dir()
    text = "".join(p.read_text("utf-8") for p in dest.rglob("*") if p.is_file())
    assert "my-laptop" not in text and "/home/someone" not in text
    man = json.loads((dest / "manifest.json").read_text())
    assert man["host"]["hostname"] == "<redacted>" and man["python"]["executable"] == "…/python"
    assert scrub({"p": "C:\\Users\\me\\x.json", "rel": "audio/a.wav", "t": "plain text"}) == \
        {"p": "…/x.json", "rel": "audio/a.wav", "t": "plain text"}
    # paths and names inside longer texts (error messages, tracebacks) are scrubbed too
    ident = {"homes": ["C:\\Users\\Jane Doe", "C:\\\\Users\\\\Jane Doe"], "names": ["DESKTOP-K4T", "jdoe"]}
    msg = {"reason": "venv 'C:\\\\Users\\\\Jane Doe\\\\p\\\\.venvs\\\\q': no Python interpreter found",
           "error": 'Traceback:\n  File "/home/jdoe/.venv/lib/x.py", line 3\nOSError: /opt/m/k.pth missing',
           "note": "ran on DESKTOP-K4T; 2.1 J/s_audio, see https://huggingface.co/hexgrad/Kokoro-82M",
           "home": "C:\\Users\\Jane Doe"}
    out = json.dumps(scrub(msg, ident), ensure_ascii=False)
    assert "Jane" not in out and "jdoe" not in out and "DESKTOP-K4T" not in out and "/opt/m" not in out
    assert "J/s_audio" in out and "https://huggingface.co/hexgrad/Kokoro-82M" in out
    assert "…/x.py" in out and "…/k.pth" in out
    # the copy reports the same as the original
    a = agg.summarize(load_sessions([s]))
    b = agg.summarize(load_sessions([dest]))
    assert [d["j_per_audio_s"] for d in a] == [d["j_per_audio_s"] for d in b]


def test_cli_report_on_a_real_runner_session(tmp_path, capsys):
    """The report reads what `omnomnom run` really writes (dummy adapter, psutil meter, no energy)."""
    cfg = _cfg(tmp_path)
    assert main(["run", str(cfg)]) == 0
    (session,) = (tmp_path / "out").iterdir()
    rc = main(["report", str(tmp_path / "out"), "--out", str(tmp_path / "rep"), "--name", "e2e", "--no-plots",
               "--export-data"])
    assert rc == 0
    (run_dir,) = (tmp_path / "rep").iterdir()  # each report gets its own <name>-<timestamp>/ folder
    assert run_dir.name.startswith("e2e-")
    md = (run_dir / "e2e-results.md").read_text("utf-8")
    assert "dummy · CPU" in md and "## Data quality" in md
    assert (run_dir / "data" / session.name / "runs.jsonl").exists()
    assert "e2e-summary.csv" in capsys.readouterr().out
    # a second report never overwrites the first; --flat writes into --out itself
    assert main(["report", str(run_dir / "data"), "--out", str(tmp_path / "rep"), "--name", "e2e",
                 "--no-plots"]) == 0
    assert len(list((tmp_path / "rep").iterdir())) == 2
    assert main(["report", str(run_dir / "data"), "--out", str(tmp_path / "flat"), "--name", "e2e",
                 "--no-plots", "--flat", "--export-data", str(tmp_path / "flat" / "d")]) == 0
    assert (tmp_path / "flat" / "e2e-results.md").exists()
    assert (tmp_path / "flat" / "d" / session.name / "runs.jsonl").exists()


def test_cli_report_no_sessions(tmp_path):
    (tmp_path / "empty").mkdir()
    assert main(["report", str(tmp_path / "empty"), "--out", str(tmp_path / "r")]) == 1
    assert not Path(tmp_path / "r").exists()
