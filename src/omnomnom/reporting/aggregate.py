"""Aggregate sessions into tidy tables: medians + IQR per group, plus derived views.

Statistics follow PLAN §4: median and interquartile range over repetitions (and,
within a bucket, over prompts), raw values kept in ``runs.csv``. WER/CER are
pooled (sum of errors / sum of reference units), not averaged.

Units: J per audio second = W, so **1 J/s_audio = 1 Wh per hour of audio**.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Iterable

from ..evaluators.text import pooled
from .load import Session, machine_label

BUCKETS = ("xs", "s", "m", "l", "xl")
SCENARIOS = ("single", "sequence", "concat", "burst")
KINDS = ("gpu", "cpu", "dram")

KEY = ("machine", "model_id", "device", "precision", "language", "scenario", "bucket")
SETUP = ("machine", "model_id", "device", "precision", "language")

# per-run metrics summarised as median [q1, q3]
METRICS = (
    "j_per_audio_s", "j_per_audio_s_gross", "energy_net_j", "energy_j", "j_per_char",
    "t_gen_s", "t_audio_s", "rtf", "p_avg_w", "gpu_j_per_audio_s", "cpu_j_per_audio_s",
    "dram_j_per_audio_s", "peak_vram_mb", "peak_rss_mb", "gpu_temp_max_c", "cpu_temp_max_c",
)


@dataclass
class Stat:
    n: int
    median: float | None
    q1: float | None
    q3: float | None
    min: float | None
    max: float | None

    @property
    def iqr_rel(self) -> float | None:
        """IQR / median: a quick noise indicator."""
        if self.median in (None, 0) or self.q1 is None or self.q3 is None:
            return None
        return (self.q3 - self.q1) / abs(self.median)


def stat(values: Iterable[float | None]) -> Stat:
    v = sorted(x for x in values if x is not None)
    if not v:
        return Stat(0, None, None, None, None, None)
    if len(v) == 1:
        return Stat(1, v[0], v[0], v[0], v[0], v[0])
    q1, _, q3 = statistics.quantiles(v, n=4, method="inclusive")
    return Stat(len(v), statistics.median(v), q1, q3, v[0], v[-1])


def _sort_key(d: dict[str, Any]) -> tuple:
    b = {x: i for i, x in enumerate(BUCKETS)}
    s = {x: i for i, x in enumerate(SCENARIOS)}
    return (d.get("machine", ""), d.get("model_id", ""), d.get("device", ""), d.get("precision", ""),
            d.get("language", ""), s.get(d.get("scenario"), 9), b.get(d.get("bucket"), 9))


def tidy_runs(sessions: list[Session]) -> list[dict[str, Any]]:
    """One flat row per run (ok and error) with derived columns; no nested measurement blobs."""
    out = []
    for s in sessions:
        machine = machine_label(s.manifest)
        t0 = min((r.get("t_start_unix") or 0 for r in s.runs), default=0)
        for r in s.runs:
            row = {k: v for k, v in r.items() if k not in ("measurement", "call_times_s", "idle_power_w",
                                                         "cooldown", "energy_by_kind_j",
                                                         "energy_net_by_kind_j", "prompt_ids")}
            row["machine"] = machine
            row["session"] = s.name
            row["prompt_ids"] = " ".join(r.get("prompt_ids") or [])
            row["t_rel_s"] = (r["t_start_unix"] - t0) if r.get("t_start_unix") else None
            ta = r.get("t_audio_s")
            net = r.get("energy_net_by_kind_j") or {}
            for k in KINDS:
                row[f"{k}_j_per_audio_s"] = net[k] / ta if k in net and net[k] is not None and ta else None
            a = s.asr.get(r.get("run_id"))
            row["wer"] = a.get("wer") if a else None
            row["cer"] = a.get("cer") if a else None
            row["asr_model"] = a.get("asr_model") if a else None
            out.append(row)
    out.sort(key=lambda d: (*_sort_key(d), d.get("rep", 0), d.get("prompt_ids", "")))
    return out


def _asr_rows(sessions: list[Session]) -> dict[str, dict[str, Any]]:
    return {rid: a for s in sessions for rid, a in s.asr.items()}


def summarize(sessions: list[Session], keys: tuple[str, ...] = KEY) -> list[dict[str, Any]]:
    """One row per group of ``keys``: n, error count, and median/q1/q3 of every metric."""
    rows = tidy_runs(sessions)
    asr = _asr_rows(sessions)
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    out = []
    for key, rs in groups.items():
        ok = [r for r in rs if r.get("status") == "ok"]
        d: dict[str, Any] = dict(zip(keys, key))
        d["n"] = len(ok)
        d["n_error"] = len(rs) - len(ok)
        d["n_prompts"] = len({r.get("prompt_ids") for r in ok})
        d["n_throttled"] = sum(1 for r in ok if r.get("thermal_throttled"))
        d["n_power_capped"] = sum(1 for r in ok if r.get("power_capped"))
        for m in METRICS:
            st = stat(r.get(m) for r in ok)
            d[m] = st.median
            d[f"{m}_q1"] = st.q1
            d[f"{m}_q3"] = st.q3
        evaluated = [asr[r["run_id"]] for r in ok if r.get("run_id") in asr]
        d["n_asr"] = len(evaluated)
        p = pooled(evaluated) if evaluated else {"wer": None, "cer": None}
        d["wer"], d["cer"] = p["wer"], p["cer"]
        out.append(d)
    out.sort(key=_sort_key)
    return out


def setups(summary: list[dict[str, Any]]) -> list[tuple]:
    """Distinct (machine, model, device, precision, language), in report order."""
    return list(dict.fromkeys(tuple(d[k] for k in SETUP) for d in summary))


def pivot(summary: list[dict[str, Any]], metric: str, scenario: str = "single") -> tuple[list[str], list[dict]]:
    """Rows = setups, columns = buckets present, values = the metric's median [q1, q3]."""
    rel = [d for d in summary if d["scenario"] == scenario]
    buckets = [b for b in BUCKETS if any(d["bucket"] == b for d in rel)]
    rows = []
    for su in setups(rel):
        row: dict[str, Any] = dict(zip(SETUP, su))
        for d in rel:
            if tuple(d[k] for k in SETUP) == su:
                row[d["bucket"]] = (d[metric], d.get(f"{metric}_q1"), d.get(f"{metric}_q3"), d["n"])
        rows.append(row)
    return buckets, rows


def asr_by_setup(sessions: list[Session], scenario: str = "single") -> list[dict[str, Any]]:
    """Pooled WER/CER per setup over all evaluated runs of a scenario."""
    rows = [d for d in summarize(sessions, keys=SETUP + ("scenario",))
            if d["scenario"] == scenario and d["n_asr"]]
    return [{**{k: d[k] for k in SETUP}, "n": d["n"], "n_asr": d["n_asr"], "wer": d["wer"], "cer": d["cer"]}
            for d in rows]


def sequence_vs_concat(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """RQ5: the same text as n separate calls (sequence) vs one call (concat)."""
    out = []
    for su in setups(summary):
        rows = {d["scenario"]: d for d in summary if tuple(d[k] for k in SETUP) == su
                and d["scenario"] in ("sequence", "concat")}
        if "sequence" not in rows or "concat" not in rows:
            continue
        seq, cat = rows["sequence"], rows["concat"]

        def ratio(m: str) -> float | None:
            a, b = seq.get(m), cat.get(m)
            return a / b if a is not None and b else None

        out.append({**dict(zip(SETUP, su)), "bucket": seq["bucket"], "n_seq": seq["n"], "n_concat": cat["n"],
                    "energy_net_j_seq": seq["energy_net_j"], "energy_net_j_concat": cat["energy_net_j"],
                    "energy_ratio": ratio("energy_net_j"), "t_gen_s_seq": seq["t_gen_s"],
                    "t_gen_s_concat": cat["t_gen_s"], "time_ratio": ratio("t_gen_s"),
                    "j_per_audio_s_seq": seq["j_per_audio_s"], "j_per_audio_s_concat": cat["j_per_audio_s"]})
    return out


def model_loads(sessions: list[Session]) -> list[dict[str, Any]]:
    """Cold start (model load) per setup: medians over the loads recorded (usually one per session)."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for s in sessions:
        machine = machine_label(s.manifest)
        for r in s.loads:
            groups.setdefault((machine, r.get("model_id"), r.get("device"), r.get("precision")), []).append(r)
    out = []
    for (machine, model, device, prec), rs in groups.items():
        out.append({"machine": machine, "model_id": model, "device": device, "precision": prec, "n": len(rs),
                    "t_load_s": stat(r.get("t_load_s") for r in rs).median,
                    "energy_j": stat(r.get("energy_j") for r in rs).median,
                    "prefetch_s": stat(r.get("prefetch_s") for r in rs).median,
                    "peak_vram_mb": stat(r.get("peak_vram_mb") for r in rs).median})
    out.sort(key=_sort_key)
    return out


def _sum_kinds(power: dict[str, float | None] | None, kinds: dict[str, str]) -> float | None:
    if not power:
        return None
    vals = [v for d, v in power.items() if v is not None and kinds.get(d) in KINDS]
    return sum(vals) if vals else None


def idle_table(sessions: list[Session]) -> list[dict[str, Any]]:
    """Idle power per session: before, after (drift), and with each model loaded (cost of keeping it)."""
    out = []
    for s in sessions:
        kinds = s.domain_kinds
        start = _sum_kinds((s.idle_start or {}).get("power_w"), kinds)
        end = _sum_kinds((s.idle_end or {}).get("power_w"), kinds)
        row = {"session": s.name, "machine": machine_label(s.manifest),
               "idle_start_w": start, "idle_end_w": end,
               "drift": (end - start) / start if start and end is not None else None,
               "by_domain_start": (s.idle_start or {}).get("power_w") or {},
               "by_domain_end": (s.idle_end or {}).get("power_w") or {}, "groups": []}
        for g, info in s.workers.items():
            gi = _sum_kinds((info.get("group_idle") or {}).get("power_w"), kinds)
            row["groups"].append({"group": g, "idle_loaded_w": gi,
                                  "keep_loaded_w": gi - start if gi is not None and start is not None else None})
        out.append(row)
    return out


def derived_costs(j_per_audio_s: float | None, cfg: dict[str, Any]) -> dict[str, float | None]:
    """Optional money / CO2 per 1000 hours of audio from ``derived`` config values."""
    der = cfg.get("derived") or {}
    if j_per_audio_s is None:
        return {}
    kwh_per_1000h = j_per_audio_s  # J/s = W; 1000 h of audio -> W * 1000 h = Wh * 1000 = kWh
    out: dict[str, float | None] = {"kwh_per_1000h_audio": kwh_per_1000h}
    if der.get("electricity_price_pln_per_kwh") is not None:
        out["pln_per_1000h_audio"] = kwh_per_1000h * der["electricity_price_pln_per_kwh"]
    if der.get("grid_kgco2e_per_kwh") is not None:
        out["kgco2e_per_1000h_audio"] = kwh_per_1000h * der["grid_kgco2e_per_kwh"]
    return out
