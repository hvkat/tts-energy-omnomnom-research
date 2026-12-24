import json
from pathlib import Path

import pytest

from omnomnom import audio
from omnomnom.prompts import CorpusError, join_texts, load_corpus, resolve_corpus_path, select, size_warnings, summary

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT / "prompts" / "v0.jsonl"


def test_corpus_v0():
    rows = load_corpus(V0)
    assert size_warnings(rows) == []
    s = summary(rows)["en"]
    assert {b: v["n"] for b, v in s.items()} == {"xs": 10, "s": 12, "m": 4, "l": 3}
    assert all(r["source"] for r in rows)
    # v0 avoids digits so that WER measures the TTS, not number normalisation
    assert not any(ch.isdigit() for r in rows for ch in r["text"])


def test_corpus_v0_ja_is_parallel_to_en():
    en, ja = load_corpus(V0), load_corpus(ROOT / "prompts" / "v0-ja.jsonl")
    assert size_warnings(ja) == []
    assert [r["id"].replace("ja-", "en-", 1) for r in ja] == [r["id"] for r in en]
    assert {r["lang"] for r in ja} == {"ja"}
    assert not any(ch.isdigit() or ch == " " for r in ja for ch in r["text"])


def test_join_texts():
    assert join_texts(["One.", "Two."], "en") == "One. Two."
    assert join_texts(["はい。", "いいえ。"], "ja") == "はい。いいえ。"


def test_select():
    rows = load_corpus(V0)
    assert [r["id"] for r in select(rows, ["en"], ["l"])] == ["en-l-01", "en-l-02", "en-l-03"]
    assert len(select(rows, ["en"], per_bucket=2)) == 8
    assert select(rows, ids=["en-s-03"])[0]["id"] == "en-s-03"
    assert select(rows, ["ja"]) == []
    with pytest.raises(CorpusError):
        select(rows, ids=["nope"])


def test_corpus_errors(tmp_path):
    p = tmp_path / "c.jsonl"
    good = {"id": "a", "lang": "en", "bucket": "xs", "text": "Hi.", "source": "x"}
    p.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n")
    with pytest.raises(CorpusError, match="duplicate"):
        load_corpus(p)
    p.write_text(json.dumps({**good, "chars": 99}) + "\n")
    with pytest.raises(CorpusError, match="chars"):
        load_corpus(p)
    p.write_text(json.dumps({**good, "bucket": "huge"}) + "\n")
    with pytest.raises(CorpusError, match="bucket"):
        load_corpus(p)


def test_resolve_corpus_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_corpus_path("prompts/v0.jsonl", ROOT / "configs" / "mvp.json") == ROOT / "prompts" / "v0.jsonl"


@pytest.mark.parametrize("use_numpy", [False, True])
def test_wav_roundtrip(tmp_path, use_numpy):
    samples = [0.0, 0.5, -0.5, 1.5, -2.0]  # out-of-range values are clipped
    if use_numpy:
        np = pytest.importorskip("numpy")
        samples = np.array(samples, dtype="float32")
    audio.write_wav(tmp_path / "a.wav", samples, 16000)
    back, sr = audio.read_wav(tmp_path / "a.wav")
    assert sr == 16000
    assert back == pytest.approx([0.0, 0.5, -0.5, 1.0, -1.0], abs=1e-4)
    st = audio.stats(samples)
    assert st["n_samples"] == 5 and st["peak"] == pytest.approx(2.0)


def test_concat_and_empty_stats():
    assert list(audio.concat([[0.1], [0.2, 0.3]])) == pytest.approx([0.1, 0.2, 0.3])
    assert audio.stats([]) == {"n_samples": 0, "peak": 0.0, "rms": 0.0}
