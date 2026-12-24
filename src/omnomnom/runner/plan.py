"""Expand a config into the experiment matrix.

Unit of work = one measured run. Runs that share (model, device, precision) form a
*group*: one worker process, one model load, one warm-up and idle baseline.
Within a group the order is shuffled (seeded) when ``randomize_order`` is set.

Scenarios:
    single                 every selected prompt on its own
    sequence {bucket, n}   n distinct prompts of a bucket as n calls in one measurement,
                           plus a matching ``concat`` run: the same text joined into one call (RQ5)
    burst {bucket, n}      n calls in one measurement, prompts of the bucket cycled to n
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from ..prompts import CorpusError, join_texts, select


@dataclass
class RunSpec:
    run_id: str
    label: str
    model_id: str
    adapter: str
    device: str
    precision: str
    language: str
    scenario: str  # single | sequence | concat | burst
    bucket: str
    prompt_ids: list[str]
    texts: list[str] = field(repr=False)
    rep: int = 0

    @property
    def group(self) -> tuple[str, str, str]:
        return (self.model_id, self.device, self.precision)

    @property
    def chars(self) -> int:
        return sum(len(t) for t in self.texts)

    @property
    def words(self) -> int:
        return sum(len(t.split()) for t in self.texts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("texts")
        d["n_calls"], d["chars"], d["words"] = len(self.texts), self.chars, self.words
        return d


def group_key(g: tuple[str, str, str]) -> str:
    return ".".join(g)


def run_id_for(**parts: Any) -> str:
    """Deterministic id from the parameters that define a run (stable across machines)."""
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def _units(cfg: dict[str, Any], corpus: list[dict[str, Any]], lang: str) -> list[tuple[str, str, list[dict]]]:
    """(scenario, bucket, prompts) for one language."""
    pc = cfg["prompts"]
    if pc.get("languages") and lang not in pc["languages"]:
        return []
    selected = select(corpus, [lang], pc.get("buckets"), pc.get("ids"), pc.get("per_bucket"))
    out: list[tuple[str, str, list[dict]]] = []
    for sc in cfg.get("scenarios", [{"type": "single"}]):
        if sc["type"] == "single":
            out.extend(("single", p["bucket"], [p]) for p in selected)
            continue
        pool = select(corpus, [lang], [sc["bucket"]])
        if not pool:
            raise CorpusError(f"scenario {sc}: no {lang!r} prompts in bucket {sc['bucket']!r}")
        n = sc["n"]
        if sc["type"] == "sequence":
            if len(pool) < n:
                raise CorpusError(f"scenario {sc}: needs {n} distinct {lang!r} prompts in bucket "
                                  f"{sc['bucket']!r}, corpus has {len(pool)}")
            ps = pool[:n]
            out.append(("sequence", sc["bucket"], ps))
            out.append(("concat", sc["bucket"], ps))
        else:  # burst
            out.append(("burst", sc["bucket"], [pool[i % len(pool)] for i in range(n)]))
    return out


def expand(cfg: dict[str, Any], corpus: list[dict[str, Any]]) -> list[RunSpec]:
    proto = cfg["protocol"]
    reps = proto["repetitions"]
    exp = cfg["experiment"]["name"]
    runs: list[RunSpec] = []
    for model in cfg["models"]:
        for device in model["devices"]:
            for precision in model.get("precisions", ["fp32"]):
                for lang in model["languages"]:
                    for scenario, bucket, ps in _units(cfg, corpus, lang):
                        ids = [p["id"] for p in ps]
                        if scenario == "concat":
                            texts = [join_texts([p["text"] for p in ps], lang)]
                        else:
                            texts = [p["text"] for p in ps]
                        unit = ids[0] if scenario == "single" else f"{bucket}x{len(ps)}"
                        for rep in range(reps):
                            rid = run_id_for(experiment=exp, model=model["id"], adapter=model["adapter"],
                                             params=model.get("params") or {}, device=device,
                                             precision=precision, language=lang, scenario=scenario,
                                             prompt_ids=ids, texts=texts, rep=rep)
                            label = f"{model['id']}.{device}.{precision}.{lang}.{scenario}.{unit}.r{rep}"
                            runs.append(RunSpec(rid, label, model["id"], model["adapter"], device, precision,
                                                lang, scenario, bucket, ids, texts, rep))
    return runs


def order(runs: list[RunSpec], seed: int, randomize: bool) -> list[RunSpec]:
    """Group runs (config order of groups is kept) and shuffle within each group."""
    groups: dict[tuple, list[RunSpec]] = {}
    for r in runs:
        groups.setdefault(r.group, []).append(r)
    out: list[RunSpec] = []
    for g, rs in groups.items():
        if randomize:
            rs = list(rs)
            random.Random(f"{seed}:{group_key(g)}").shuffle(rs)
        out.extend(rs)
    return out


def parse_shard(s: str | None) -> tuple[int, int] | None:
    """'i/n' with 0 <= i < n."""
    if not s:
        return None
    try:
        i, n = (int(x) for x in s.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like i/n, got {s!r}") from None
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--shard {s}: need 0 <= i < n")
    return i, n


def shard(runs: list[RunSpec], spec: tuple[int, int] | None) -> list[RunSpec]:
    if spec is None:
        return runs
    i, n = spec
    return [r for r in runs if int(r.run_id, 16) % n == i]


def warmup_texts(corpus: list[dict[str, Any]], lang: str, n: int) -> list[str]:
    """n throw-away texts, round-robin over buckets m, s, xs, so short and long code paths are warm."""
    if n <= 0:
        return []
    lists = [[p["text"] for p in corpus if p["lang"] == lang and p["bucket"] == b] for b in ("m", "s", "xs")]
    mixed = [lst[i] for i in range(max(map(len, lists))) for lst in lists if i < len(lst)]
    if not mixed:
        mixed = [p["text"] for p in corpus if p["lang"] == lang] or ["Hello."]
    return [mixed[i % len(mixed)] for i in range(n)]
