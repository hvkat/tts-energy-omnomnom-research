import json
import math
from pathlib import Path

import pytest

from omnomnom.cli import main
from omnomnom.evaluators.text import edit_ops, error_rates, pooled, simple_normalize
from omnomnom.runner.evaluate import reference_for

ROOT = Path(__file__).resolve().parents[1]


def test_edit_ops_counts():
    assert edit_ops("a b c".split(), "a b c".split()) == {"sub": 0, "del": 0, "ins": 0, "hits": 3,
                                                          "n_ref": 3, "n_hyp": 3}
    o = edit_ops("the cat sat".split(), "the bat sat down".split())
    assert (o["sub"], o["del"], o["ins"]) == (1, 0, 1)
    o = edit_ops("one two three four".split(), "one three".split())
    assert (o["sub"], o["del"], o["ins"]) == (0, 2, 0)
    assert edit_ops([], "x y".split())["ins"] == 2


def test_error_rates_and_pooling():
    r = error_rates("hello there world", "hello world")
    assert r["wer"] == pytest.approx(1 / 3) and r["word_del"] == 1 and r["ref_words"] == 3
    assert r["cer"] == pytest.approx(5 / 15)  # "there" deleted out of 15 non-space chars
    assert error_rates("", "")["wer"] is None
    assert math.isinf(error_rates("", "noise")["wer"])
    a, b = error_rates("a b", "a b"), error_rates("a b c d e f g h", "x b c d e f g h")
    assert pooled([a, b])["wer"] == pytest.approx(1 / 10)  # not the mean of 0 and 1/8


def test_simple_normalize():
    assert simple_normalize("Hello, World!  It's  fine…") == "hello world it s fine"


def test_resample_keeps_duration_and_pitch():
    np = pytest.importorskip("numpy")
    from omnomnom.audio import resample

    sr_in, sr_out, f = 24000, 16000, 440.0
    t = np.arange(sr_in) / sr_in
    y = resample(np.sin(2 * np.pi * f * t), sr_in, sr_out)
    assert y.dtype == np.float32 and y.size == sr_out
    peak = np.argmax(np.abs(np.fft.rfft(y))) * sr_out / y.size
    assert peak == pytest.approx(f, abs=1.0)
    assert np.sqrt(np.mean(y.astype("float64") ** 2)) == pytest.approx(1 / math.sqrt(2), rel=0.01)
    assert resample(np.zeros(22050), 22050, 16000).size == 16000


def test_reference_for_scenarios():
    corpus = {"a": {"text": "One."}, "b": {"text": "Two words."}}
    assert reference_for({"prompt_ids": ["a"], "scenario": "single", "chars": 4}, corpus) == "One."
    seq = {"prompt_ids": ["a", "b"], "scenario": "sequence", "chars": 14}
    assert reference_for(seq, corpus) == "One. Two words."
    cat = {"prompt_ids": ["a", "b"], "scenario": "concat", "chars": 15}
    assert reference_for(cat, corpus) == "One. Two words."
    with pytest.raises(ValueError, match="corpus edited"):
        reference_for({"prompt_ids": ["a"], "scenario": "single", "chars": 9}, corpus)
    with pytest.raises(ValueError, match="not in corpus"):
        reference_for({"prompt_ids": ["zz"], "scenario": "single"}, corpus)


def _cfg(tmp_path, asr):
    cfg = {
        "schema_version": "0.1",
        "experiment": {"name": "asr", "seed": 7, "output_dir": str(tmp_path / "out")},
        "protocol": {"repetitions": 2, "warmup_runs": 0, "idle_baseline_s": 0, "group_idle_s": 0,
                     "cooldown": {"mode": "none"}, "sampling_hz": 20, "save_audio": "first"},
        "meters": ["psutil"],
        "models": [{"id": "dummy", "adapter": "dummy", "devices": ["cpu"], "languages": ["en"],
                    "params": {"work_s_per_char": 0, "load_s": 0}}],
        "prompts": {"corpus": str(ROOT / "prompts" / "v0.jsonl"), "buckets": ["xs"], "per_bucket": 2},
        "scenarios": [{"type": "single"}, {"type": "sequence", "bucket": "s", "n": 2}],
        "evaluation": {"asr": asr},
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p


def _asr_rows(session):
    return [json.loads(l) for l in (session / "asr.jsonl").read_text().splitlines()]


def test_run_with_asr_then_eval(tmp_path, capsys):
    cfg = _cfg(tmp_path, {"enabled": True, "backend": "dummy", "device": "cpu"})
    assert main(["run", str(cfg)]) == 0
    (session,) = (tmp_path / "out").iterdir()
    rows = _asr_rows(session)
    # 2 xs singles + sequence + concat, rep 0 only (save_audio=first)
    assert len(rows) == 4 and all(r["status"] == "ok" for r in rows)
    done = next(r for r in rows if r["prompt_ids"] == ["en-xs-01"])
    assert done["reference"] == "Done." and done["hypothesis"] == "Dummy transcript."
    assert done["ref_norm"] == "done" and done["wer"] == 2.0  # 1 sub + 1 ins over 1 word
    assert (session / "workers" / "asr.json").exists()
    summ = json.loads((session / "summary.json").read_text())
    single_xs = next(d for d in summ if d["scenario"] == "single")
    assert single_xs["n"] == 4 and single_xs["n_asr"] == 2 and single_xs["wer"] is not None
    assert "WER %" in capsys.readouterr().out

    # eval again: nothing to do; --force redoes all; a lost row is redone alone
    assert main(["eval", str(session)]) == 0
    assert "0 to transcribe" in capsys.readouterr().out
    lines = (session / "asr.jsonl").read_text().splitlines()
    (session / "asr.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    assert main(["eval", str(session)]) == 0
    assert "1 to transcribe" in capsys.readouterr().out
    assert len(_asr_rows(session)) == 4
    assert main(["eval", str(session), "--force", "--limit", "1"]) == 0
    assert len(_asr_rows(session)) == 5


def test_eval_detects_changed_corpus(tmp_path, capsys):
    cfg = _cfg(tmp_path, {"enabled": False})
    assert main(["run", str(cfg)]) == 0
    (session,) = (tmp_path / "out").iterdir()
    assert not (session / "asr.jsonl").exists()
    corpus = [json.loads(l) for l in (ROOT / "prompts" / "v0.jsonl").read_text().splitlines()]
    for p in corpus:
        if p["id"] == "en-xs-01":
            p["text"], p["chars"], p["words"] = "Done and dusted.", 16, 3
    alt = tmp_path / "alt.jsonl"
    alt.write_text("\n".join(json.dumps(p) for p in corpus) + "\n")
    rc = main(["eval", str(session), "--corpus", str(alt), "--asr-backend", "dummy", "--asr-device", "cpu"])
    assert rc == 1
    bad = [r for r in _asr_rows(session) if r["status"] == "error"]
    assert len(bad) == 1 and "corpus edited" in bad[0]["error"]


def test_whisper_backend_real_transformers(tmp_path):
    """Real transformers code path with a tiny random Whisper (no download)."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from whisper_tiny import build

    from omnomnom.evaluators.asr import NotCached, make_backend

    with pytest.raises(NotCached):
        make_backend({"model_dir": str(tmp_path / "empty"), "device": "cpu"}).prefetch()
    folder = build(tmp_path / "tiny")
    b = make_backend({"model": "tiny-test", "model_dir": str(folder), "device": "cpu"})
    assert all(i["cached"] for i in b.cache_status())
    b.prefetch()
    b.load()
    rng = np.random.default_rng(0)
    for secs in (2, 35):  # short-form and long-form (> 30 s) decoding
        assert isinstance(b.transcribe(rng.standard_normal(24000 * secs).astype("float32") * 0.1, 24000, "en"), str)
    assert b.normalize("The Colour is RED, Mr. Smith!", "en") == "the color is red mister smith"
    assert b.normalize("Zażółć gęślą!", "pl") == "zażółć gęślą"
    assert b.info()["precision"] == "fp32"
