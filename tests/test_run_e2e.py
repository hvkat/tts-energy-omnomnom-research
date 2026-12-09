import json
from pathlib import Path

from omnomnom.audio import read_wav
from omnomnom.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp_path, **params):
    cfg = {
        "schema_version": "0.1",
        "experiment": {"name": "e2e", "seed": 7, "output_dir": str(tmp_path / "out")},
        "protocol": {"repetitions": 2, "warmup_runs": 1, "idle_baseline_s": 0.1, "group_idle_s": 0.1,
                     "cooldown": {"mode": "none"}, "sampling_hz": 20, "save_audio": "first"},
        "meters": ["psutil"],
        "models": [{"id": "dummy", "adapter": "dummy", "devices": ["cpu", "cuda"], "languages": ["en"],
                    "params": {"work_s_per_char": 0, "load_s": 0, **params}}],
        "prompts": {"corpus": str(ROOT / "prompts" / "v0.jsonl"), "buckets": ["xs", "s"], "per_bucket": 2},
        "scenarios": [{"type": "single"}, {"type": "sequence", "bucket": "s", "n": 3}],
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


def _rows(session):
    return [json.loads(l) for l in (session / "runs.jsonl").read_text().splitlines()]


def test_run_resume_and_skip(tmp_path, capsys):
    cfg = _cfg(tmp_path)
    assert main(["run", str(cfg), "--dry-run"]) == 0
    assert not (tmp_path / "out").exists()

    assert main(["run", str(cfg)]) == 0
    (session,) = (tmp_path / "out").iterdir()
    rows = _rows(session)
    assert len(rows) == (4 + 2) * 2 and all(r["status"] == "ok" for r in rows)  # cuda group skipped
    assert "cuda" in (session / "skipped.jsonl").read_text()
    for f in ("manifest.json", "idle_start.json", "idle_end.json", "loads.jsonl", "summary.json",
              "workers/dummy.cpu.fp32.json", "logs/dummy.cpu.fp32.log"):
        assert (session / f).exists(), f
    assert len(list((session / "audio").iterdir())) == 6  # save_audio=first: rep 0 only
    assert len(list((session / "traces").iterdir())) == 12
    seq = next(r for r in rows if r["scenario"] == "sequence" and r["rep"] == 0)
    samples, sr = read_wav(session / seq["audio_path"])
    assert len(samples) / sr == seq["t_audio_s"] > 0
    assert {r["scenario"] for r in rows} == {"single", "sequence", "concat"}
    summary = json.loads((session / "summary.json").read_text())
    assert {(d["scenario"], d["bucket"]) for d in summary} == {("single", "xs"), ("single", "s"),
                                                               ("sequence", "s"), ("concat", "s")}

    # resume: nothing left on cpu (skipped groups are retried on resume, so filter them out)
    capsys.readouterr()
    assert main(["run", str(cfg), "--resume", str(session), "--devices", "cpu"]) == 0
    assert "Nothing to do" in capsys.readouterr().out
    # drop two rows, resume reruns exactly those
    lines = (session / "runs.jsonl").read_text().splitlines()
    (session / "runs.jsonl").write_text("\n".join(lines[:-2]) + "\n")
    assert main(["run", str(cfg), "--resume", str(session), "--devices", "cpu"]) == 0
    rows2 = _rows(session)
    assert len(rows2) == 12 and {r["run_id"] for r in rows2} == {r["run_id"] for r in rows}


def test_run_errors_and_crash(tmp_path):
    cfg = _cfg(tmp_path, fail_on="Done.")  # en-xs-01 is "Done."
    assert main(["run", str(cfg), "--devices", "cpu", "--reps", "1"]) == 1
    (session,) = (tmp_path / "out").iterdir()
    rows = _rows(session)
    bad = [r for r in rows if r["status"] == "error"]
    assert len(bad) == 1 and bad[0]["prompt_ids"] == ["en-xs-01"] and len(rows) == 6

    cfg = _cfg(tmp_path / "c", crash_on="Done.")
    assert main(["run", str(cfg), "--devices", "cpu", "--reps", "1"]) == 1
    (session,) = (tmp_path / "c" / "out").iterdir()
    rows = _rows(session)
    assert rows[-1]["status"] == "error" and "exited" in rows[-1]["error"]
    assert len(rows) <= 6


def test_shard_and_limit(tmp_path):
    cfg = _cfg(tmp_path)
    assert main(["run", str(cfg), "--shard", "0/2", "--limit", "3", "--out", str(tmp_path / "s")]) == 0
    (session,) = (tmp_path / "s").iterdir()
    assert len(_rows(session)) == 3
    assert main(["run", str(cfg), "--shard", "2/2"]) == 1
