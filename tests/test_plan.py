import copy
from collections import Counter
from pathlib import Path

import pytest

from omnomnom.config import load_config
from omnomnom.prompts import CorpusError, load_corpus
from omnomnom.runner.plan import expand, order, parse_shard, shard, warmup_texts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs" / "mvp.json")


@pytest.fixture
def corpus():
    return load_corpus(ROOT / "prompts" / "v0.jsonl")


def test_mvp_matrix(cfg, corpus):
    runs = expand(cfg, corpus)
    reps = cfg["protocol"]["repetitions"]
    # per_bucket=5: xs 5 + s 5 + m 4 + l 3 = 17 single prompts, plus sequence + concat
    assert len(runs) == (17 + 2) * reps * 2
    c = Counter((r.device, r.scenario) for r in runs)
    assert c[("cuda", "single")] == 17 * reps and c[("cpu", "sequence")] == reps and c[("cpu", "concat")] == reps
    assert len({r.run_id for r in runs}) == len(runs)
    assert len({r.label for r in runs}) == len(runs)
    assert [r.run_id for r in expand(cfg, corpus)] == [r.run_id for r in runs]  # deterministic


def test_sequence_and_concat_same_text(cfg, corpus):
    runs = expand(cfg, corpus)
    seq = next(r for r in runs if r.scenario == "sequence")
    cat = next(r for r in runs if r.scenario == "concat")
    assert len(seq.texts) == 10 and len(cat.texts) == 1
    assert cat.texts[0] == " ".join(seq.texts)
    assert seq.prompt_ids == cat.prompt_ids


def test_burst_cycles(cfg, corpus):
    cfg["scenarios"] = [{"type": "burst", "bucket": "l", "n": 5}]
    (r, *_) = expand(cfg, corpus)
    assert r.prompt_ids == ["en-l-01", "en-l-02", "en-l-03", "en-l-01", "en-l-02"]


def test_sequence_needs_enough_prompts(cfg, corpus):
    cfg["scenarios"] = [{"type": "sequence", "bucket": "l", "n": 5}]
    with pytest.raises(CorpusError):
        expand(cfg, corpus)


def test_run_id_changes_with_params(cfg, corpus):
    a = expand(cfg, corpus)[0].run_id
    cfg2 = copy.deepcopy(cfg)
    cfg2["models"][0]["params"]["voice"] = "am_adam"
    assert expand(cfg2, corpus)[0].run_id != a


def test_order_groups_and_shuffles(cfg, corpus):
    runs = expand(cfg, corpus)
    o1, o2 = order(runs, 1, True), order(runs, 1, True)
    assert [r.run_id for r in o1] == [r.run_id for r in o2]
    groups = [r.group for r in o1]
    assert groups == sorted(groups, key=lambda g: g[1] != "cpu")  # all cpu, then all cuda
    assert [r.run_id for r in o1] != [r.run_id for r in runs]
    assert [r.run_id for r in order(runs, 1, False)] == [r.run_id for r in runs]


def test_shards_partition(cfg, corpus):
    runs = expand(cfg, corpus)
    parts = [shard(runs, (i, 3)) for i in range(3)]
    ids = [r.run_id for p in parts for r in p]
    assert sorted(ids) == sorted(r.run_id for r in runs)
    assert all(parts)
    assert parse_shard("1/3") == (1, 3) and parse_shard(None) is None
    for bad in ("3/3", "x", "1/0"):
        with pytest.raises(ValueError):
            parse_shard(bad)


def test_warmup_texts(corpus):
    t = warmup_texts(corpus, "en", 3)
    by_id = {p["text"]: p["bucket"] for p in corpus}
    assert [by_id[x] for x in t] == ["m", "s", "xs"]
    assert len(warmup_texts(corpus, "en", 40)) == 40
    assert warmup_texts(corpus, "en", 0) == []
