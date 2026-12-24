"""Generate the Markdown report (``reports/<name>-results.md``) and CSV tables.

The report is regenerated from data every time: do not edit it by hand. Write
interpretation in a separate notes file and pass it with ``--notes``; it is
included verbatim under "Interpretation".
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any

from . import aggregate as agg
from .load import Session, gpu_name, machine_label

DEVICE = {"cpu": "CPU", "cuda": "GPU"}


# ----------------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------------
def num(v: float | None, nd: int | None = None) -> str:
    """Compact number: 3 significant digits unless ``nd`` decimals are asked for."""
    if v is None:
        return "–"
    if nd is not None:
        return f"{v:.{nd}f}"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}"
    if a >= 0.01:
        return f"{v:.3f}"
    return f"{v:.2e}"


def pct(v: float | None, nd: int = 1) -> str:
    return "–" if v is None else f"{100 * v:.{nd}f} %"


def med_iqr(cell: tuple | None) -> str:
    if not cell or cell[0] is None:
        return "–"
    m, q1, q3, _n = cell
    if q1 is None or q3 is None or q1 == q3:
        return num(m)
    return f"{num(m)} <sub>[{num(q1)}–{num(q3)}]</sub>"


def table(headers: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def setup_label(su: dict[str, Any] | tuple, multi_machine: bool, multi_lang: bool, multi_prec: bool) -> str:
    d = dict(zip(agg.SETUP, su)) if isinstance(su, tuple) else su
    s = f"{d['model_id']} · {DEVICE.get(d['device'], d['device'])}"
    if multi_prec or d["precision"] != "fp32":
        s += f" · {d['precision']}"
    if multi_lang:
        s += f" · {d['language']}"
    if multi_machine:
        s += f" · {d['machine']}"
    return s


# ----------------------------------------------------------------------------------
# CSV
# ----------------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items() if not isinstance(v, (dict, list))})
    return path


# ----------------------------------------------------------------------------------
# data quality and observations
# ----------------------------------------------------------------------------------
def quality_checks(sessions: list[Session], summary: list[dict[str, Any]],
                   idle: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(level, message) with level ``ok`` / ``warn``: what to keep in mind before trusting the numbers."""
    out: list[tuple[str, str]] = []
    for s in sessions:
        man, cli = s.manifest, s.manifest.get("cli") or {}
        if cli.get("quick"):
            out.append(("warn", f"`{s.name}` was run with `--quick` (smoke test: 1 rep, short baselines), not for results."))
        if cli.get("limit") is not None:
            out.append(("warn", f"`{s.name}` was run with `--limit {cli['limit']}`: the matrix is incomplete."))
        if (man.get("git") or {}).get("dirty"):
            out.append(("warn", f"`{s.name}`: the code had uncommitted changes (git dirty) when it ran."))
        for name, reason in ((man.get("meters") or {}).get("skipped") or {}).items():
            what = {"rapl": "CPU/DRAM energy is **not** included (GPU only)",
                    "nvml": "GPU energy is **not** included"}.get(name, "not used")
            out.append(("warn", f"`{s.name}`: meter `{name}` unavailable ({reason}); {what}."))
        power = man.get("power") or {}
        if power.get("ac_plugged") is False:
            out.append(("warn", f"`{s.name}` ran on battery: clocks and power limits may differ from AC."))
        if s.error_runs:
            out.append(("warn", f"`{s.name}`: {len(s.error_runs)} run(s) failed (see `runs.jsonl`, `logs/`)."))
        for sk in s.skipped:
            lvl = "warn" if sk.get("failed") else "ok"
            out.append((lvl, f"`{s.name}`: group `{sk.get('group')}` {'failed' if sk.get('failed') else 'skipped'}: "
                             f"{sk.get('reason')}"))
    reps = min(((s.config.get("protocol") or {}).get("repetitions") or 0 for s in sessions), default=0)
    if reps and len(sessions) == 1:  # several sessions can legitimately add up to more or fewer
        short = [d for d in summary if 0 < d["n"] < reps * (d.get("n_prompts") or 1)]
        if short:
            out.append(("warn", f"{len(short)} group(s) have fewer than {reps} repetitions per prompt "
                                "(failed or not yet run; `omnomnom run --resume` completes them)."))
    thr = sum(d["n_throttled"] for d in summary)
    cap = sum(d["n_power_capped"] for d in summary)
    if thr:
        out.append(("warn", f"{thr} run(s) were thermally throttled (GPU clock reasons)."))
    if cap:
        out.append(("ok", f"{cap} run(s) hit the GPU power cap (normal under full load on laptops; affects speed, not the method)."))
    no_e = [d for d in summary if d["n"] and d["j_per_audio_s"] is None]
    if no_e:
        out.append(("warn", f"{len(no_e)} group(s) have no energy values (no energy meter for that device)."))
    neg = [d for d in summary if d["j_per_audio_s"] is not None and d["j_per_audio_s"] <= 0]
    if neg:
        out.append(("warn", f"{len(neg)} group(s) have a median net energy ≤ 0: the call is too short to rise "
                            "above idle noise; use more repetitions or `min_measured_s`."))
    noisy = [d for d in summary if (agg.stat([d.get("j_per_audio_s_q1"), d.get("j_per_audio_s_q3")]).n == 2
                                    and d["j_per_audio_s"] and d["j_per_audio_s"] > 0
                                    and (d["j_per_audio_s_q3"] - d["j_per_audio_s_q1"]) / d["j_per_audio_s"] > 0.25)]
    if noisy:
        names = ", ".join(f"{d['model_id']}/{d['device']}/{d['scenario']}/{d['bucket']}" for d in noisy[:6])
        out.append(("warn", f"{len(noisy)} group(s) have an IQR above 25 % of the median J/s_audio "
                            f"(noisy): {names}{' …' if len(noisy) > 6 else ''}."))
    for row in idle:
        if row["drift"] is not None and abs(row["drift"]) > 0.20:
            out.append(("warn", f"`{row['session']}`: idle power drifted {row['drift']:+.0%} from start to end "
                                "(GPU idle is often higher after load)."))
    with_audio = [(s, r) for s in sessions for r in s.ok_runs if r.get("audio_path")]
    n_asr = sum(1 for s, r in with_audio if r["run_id"] in s.asr)
    asr_on = any(((s.config.get("evaluation") or {}).get("asr") or {}).get("enabled") for s in sessions)
    if with_audio and asr_on and n_asr < len(with_audio):
        out.append(("warn", f"WER/CER available for {n_asr} of {len(with_audio)} run(s) with saved audio "
                            "(`omnomnom eval <session>` fills gaps)."))
    if not [x for x in out if x[0] == "warn"]:
        out.append(("ok", "No data-quality warnings."))
    return out


def _ratio_text(a: float | None, b: float | None) -> str | None:
    if not a or not b or a <= 0 or b <= 0:
        return None
    r = a / b
    return f"{r:.1f}×" if r >= 1 else f"{1 / r:.1f}× less"


def observations(summary: list[dict[str, Any]], seq: list[dict[str, Any]]) -> list[str]:
    """Factual, mechanically derived statements. Check them before quoting."""
    out: list[str] = []
    single = [d for d in summary if d["scenario"] == "single" and d["j_per_audio_s"] is not None]
    if not single:
        return out
    largest = next((b for b in reversed(agg.BUCKETS) if any(d["bucket"] == b for d in single)), None)

    def get(model, device, bucket, machine, prec, lang):
        for d in single:
            if (d["model_id"], d["device"], d["bucket"], d["machine"], d["precision"], d["language"]) == \
                    (model, device, bucket, machine, prec, lang):
                return d
        return None

    # GPU vs CPU per model, at the largest bucket
    for machine, model, prec, lang in dict.fromkeys((d["machine"], d["model_id"], d["precision"], d["language"])
                                                     for d in single):
        c = get(model, "cpu", largest, machine, prec, lang)
        g = get(model, "cuda", largest, machine, prec, lang)
        if c and g and c["j_per_audio_s"] > 0 and g["j_per_audio_s"] > 0:
            e = c["j_per_audio_s"] / g["j_per_audio_s"]
            t = (c["rtf"] / g["rtf"]) if c["rtf"] and g["rtf"] else None
            out.append(f"**{model}**, {largest.upper()} prompts: GPU uses {num(g['j_per_audio_s'])} J/s_audio vs. "
                       f"CPU {num(c['j_per_audio_s'])} ({'GPU' if e >= 1 else 'CPU'} "
                       f"{e if e >= 1 else 1 / e:.1f}× more efficient)"
                       + (f"; GPU is {t:.1f}× faster (RTF {num(g['rtf'])} vs. {num(c['rtf'])})." if t else "."))

    # short-prompt overhead: smallest vs largest bucket
    smallest = next((b for b in agg.BUCKETS if any(d["bucket"] == b for d in single)), None)
    if smallest and largest and smallest != largest:
        for su in agg.setups(single):
            m = dict(zip(agg.SETUP, su))
            a = get(m["model_id"], m["device"], smallest, m["machine"], m["precision"], m["language"])
            b = get(m["model_id"], m["device"], largest, m["machine"], m["precision"], m["language"])
            if a and b and a["j_per_audio_s"] > 0 and b["j_per_audio_s"] > 0:
                r = a["j_per_audio_s"] / b["j_per_audio_s"]
                if r >= 1.5:
                    out.append(f"{m['model_id']} on {DEVICE.get(m['device'], m['device'])}: {smallest.upper()} prompts cost "
                               f"{r:.1f}× more energy per audio second than {largest.upper()} prompts "
                               "(fixed per-call overhead).")

    # cheapest setup at the largest bucket
    at_l = [d for d in single if d["bucket"] == largest and d["j_per_audio_s"] > 0]
    if len(at_l) > 1:
        best = min(at_l, key=lambda d: d["j_per_audio_s"])
        worst = max(at_l, key=lambda d: d["j_per_audio_s"])
        out.append(f"At {largest.upper()} length the most efficient setup is **{best['model_id']} on "
                   f"{DEVICE.get(best['device'], best['device'])}** ({num(best['j_per_audio_s'])} J/s_audio, i.e. "
                   f"{num(best['j_per_audio_s'])} Wh per hour of speech); the least efficient is {worst['model_id']} on "
                   f"{DEVICE.get(worst['device'], worst['device'])} ({num(worst['j_per_audio_s'])} J/s_audio, "
                   f"{worst['j_per_audio_s'] / best['j_per_audio_s']:.0f}× more).")

    for s in seq:
        if s["energy_ratio"]:
            out.append(f"{s['model_id']} on {DEVICE.get(s['device'], s['device'])}: the same text as separate "
                       f"{s['bucket'].upper()} calls (sequence) costs {s['energy_ratio']:.2f}× the energy of one "
                       f"concatenated call" + (f" and takes {s['time_ratio']:.2f}× the time." if s["time_ratio"] else "."))
    return out


# ----------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------
def _hardware(sessions: list[Session]) -> str:
    rows = []
    for s in sessions:
        m = s.manifest
        h, cfg = m.get("host") or {}, s.config
        proto = cfg.get("protocol") or {}
        psu = ((m.get("meters") or {}).get("active") or {}).get("psutil") or {}
        nvml = ((m.get("meters") or {}).get("active") or {}).get("nvml") or {}
        dev = next(iter((nvml.get("devices") or {}).values()), {})
        power = m.get("power") or {}
        pmode = power.get("platform_profile") or power.get("windows_power_scheme") or "–"
        rows.append([
            f"`{s.name}`", f"{h.get('os', '?')} {h.get('os_release', '')}".strip(), h.get("cpu_name") or "–",
            (gpu_name(m) or "–") + (f", limit {num(dev.get('power_limit_enforced_w'), 0)} W"
                                    if dev.get("power_limit_enforced_w") else ""),
            num(psu.get("ram_total_mb") / 1024, 0) + " GB" if psu.get("ram_total_mb") else "–",
            ", ".join((m.get("meters") or {}).get("active") or {}) or "–",
            {True: "AC", False: "battery"}.get(power.get("ac_plugged"), "–") + f"; {pmode}",
            f"{proto.get('repetitions', '–')} reps, {proto.get('warmup_runs', '–')} warm-up, "
            f"idle {proto.get('idle_baseline_s', '–')} s / group idle {proto.get('group_idle_s', '–')} s",
            ((m.get("git") or {}).get("commit") or "–")[:8] + (" (dirty)" if (m.get("git") or {}).get("dirty") else ""),
        ])
    return table(["session", "OS", "CPU", "GPU", "RAM", "meters", "power", "protocol", "commit"], rows,
                 "l" * 9)


def build_report(sessions: list[Session], *, title: str, figures: dict[str, Path], out_md: Path,
                 csv_paths: dict[str, Path], notes: str | None = None, plots_note: str | None = None) -> str:
    summary = agg.summarize(sessions)
    runs = agg.tidy_runs(sessions)
    seq = agg.sequence_vs_concat(summary)
    loads = agg.model_loads(sessions)
    idle = agg.idle_table(sessions)
    asr = agg.asr_by_setup(sessions)
    multi_machine = len({machine_label(s.manifest) for s in sessions}) > 1
    multi_lang = len({d["language"] for d in summary}) > 1
    multi_prec = len({d["precision"] for d in summary}) > 1
    lab = lambda su: setup_label(su, multi_machine, multi_lang, multi_prec)  # noqa: E731

    def rel(p: Path) -> str:
        return Path(os.path.relpath(p, out_md.parent)).as_posix()

    n_ok = sum(len(s.ok_runs) for s in sessions)
    n_err = sum(len(s.error_runs) for s in sessions)
    L: list[str] = [f"# {title}", ""]
    L.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M')} by `omnomnom report` from {len(sessions)} session(s), "
             f"{n_ok} measured run(s){f', {n_err} failed' if n_err else ''}. Do not edit by hand: regenerate it._")
    L.append("")
    L.append("> **Preliminary.** One machine, few repetitions, English only. Numbers describe this setup, "
             "not the models in general. See *Data quality* and *Caveats* below.")
    L.append("")

    # --- headline
    L += ["## Headline: energy per second of audio", ""]
    L.append("Median net energy (above the loaded-model idle baseline) per second of generated audio, single calls, "
             "with the interquartile range in brackets. **1 J/s_audio = 1 Wh per hour of speech.**")
    L.append("")
    buckets, prow = agg.pivot(summary, "j_per_audio_s")
    if prow:
        L.append(table(["setup"] + [f"{b.upper()} (J/s_audio)" for b in buckets],
                       [[lab(r)] + [med_iqr(r.get(b)) for b in buckets] for r in prow]))
        L.append("")
    if "j_per_audio_s" in figures:
        L += [f"![J per audio second]({rel(figures['j_per_audio_s'])})", ""]

    L += ["### Speed (real-time factor)", ""]
    L.append("Generation time / audio duration; below 1 is faster than real time.")
    L.append("")
    buckets, prow = agg.pivot(summary, "rtf")
    if prow:
        L.append(table(["setup"] + [f"{b.upper()} RTF" for b in buckets],
                       [[lab(r)] + [med_iqr(r.get(b)) for b in buckets] for r in prow]))
        L.append("")
    if "rtf" in figures:
        L += [f"![Real-time factor]({rel(figures['rtf'])})", ""]

    if asr:
        L += ["### Intelligibility (WER / CER)", ""]
        L.append("Whisper transcribes each saved WAV; WER and CER are pooled over all single-call runs "
                 "(sum of errors / sum of reference words or characters), after the same text normalization. Languages without word spaces (Japanese) have "
                 "no WER; Japanese CER compares readings (katakana), so it is not directly comparable with "
                 "the CER of other languages.")
        L.append("")
        L.append(table(["setup", "runs evaluated", "WER", "CER"],
                       [[lab(d), f"{d['n_asr']}/{d['n']}", pct(d["wer"]), pct(d["cer"])] for d in asr]))
        L.append("")
        if "wer" in figures:
            L += [f"![WER]({rel(figures['wer'])})", ""]

    obs = observations(summary, seq)
    if obs:
        L += ["## Observations (auto-generated)", ""]
        L.append("_Derived mechanically from the medians above. Check before quoting._")
        L.append("")
        L += [f"- {o}" for o in obs]
        L.append("")

    if notes:
        L += ["## Interpretation", "", notes.strip(), ""]

    # --- details
    L += ["## Details", "", "### All groups", ""]
    L.append("Medians with [q1–q3]. `n` = measured runs (prompts × repetitions). Energy columns are net of idle; "
             "`P` is the average total power during the call (gross).")
    L.append("")
    rows = []
    for d in summary:
        def c(m: str) -> str:
            return med_iqr((d[m], d.get(f"{m}_q1"), d.get(f"{m}_q3"), d["n"]))
        rows.append([lab(d), d["scenario"], d["bucket"].upper(), str(d["n"]) + (f" (+{d['n_error']} err)" if d["n_error"] else ""),
                     c("t_audio_s"), c("t_gen_s"), c("rtf"), c("energy_net_j"), c("j_per_audio_s"),
                     num(d["j_per_char"]), num(d["p_avg_w"]), num(d["peak_vram_mb"], 0) if d["peak_vram_mb"] else "–",
                     num(d["gpu_temp_max_c"], 0) if d["gpu_temp_max_c"] else "–",
                     "–" if not d["n_asr"] else pct(d["wer"]) if d["wer"] is not None else f"CER {pct(d['cer'])}"])
    L.append(table(["setup", "scenario", "bucket", "n", "audio s", "t_gen s", "RTF", "E_net J", "J/s_audio",
                    "J/char", "P W", "VRAM MB", "GPU °C", "WER"], rows, "lll" + "r" * 11))
    L.append("")
    if "energy_vs_audio" in figures:
        L += [f"![Energy vs audio length]({rel(figures['energy_vs_audio'])})", ""]
    if "energy_split" in figures:
        L += ["### Where the energy goes", ""]
        L.append("Net energy per audio second split by meter domain. On Windows there is no RAPL, so CPU energy "
                 "is missing there and GPU runs look cheaper than they are.")
        L += ["", f"![Energy split]({rel(figures['energy_split'])})", ""]

    if seq:
        L += ["### Many short calls vs. one long call (RQ5)", ""]
        L.append("`sequence`: n prompts as n separate calls in one measurement; `concat`: the same text joined into "
                 "one call. Ratio > 1 means per-call overhead costs energy.")
        L.append("")
        L.append(table(["setup", "bucket", "E_net seq J", "E_net concat J", "energy ratio", "t seq s",
                        "t concat s", "time ratio"],
                       [[lab(s), s["bucket"].upper(), num(s["energy_net_j_seq"]), num(s["energy_net_j_concat"]),
                         num(s["energy_ratio"], 2) if s["energy_ratio"] else "–", num(s["t_gen_s_seq"]),
                         num(s["t_gen_s_concat"]), num(s["time_ratio"], 2) if s["time_ratio"] else "–"]
                        for s in seq], "ll" + "r" * 6))
        L.append("")

    if loads:
        L += ["### Model load (cold start)", ""]
        L.append("Measured once per model and device in each session (gross energy; files already on disk).")
        L.append("")
        L.append(table(["setup", "loads", "t_load s", "E_load J", "peak VRAM MB"],
                       [[lab({**d, "language": ""}), str(d["n"]), num(d["t_load_s"]), num(d["energy_j"]),
                         num(d["peak_vram_mb"], 0) if d["peak_vram_mb"] else "–"] for d in loads]))
        L.append("")

    if idle:
        L += ["### Idle baselines", ""]
        L.append("Sum of the measured GPU + CPU + DRAM domains. *Keep loaded* = idle with the model resident "
                 "(after warm-up) minus session idle before any model: the cost of keeping a model ready.")
        L.append("")
        rows = []
        for r in idle:
            groups = "; ".join(f"`{g['group']}` {num(g['idle_loaded_w'])} W (+{num(g['keep_loaded_w'])} W)"
                               for g in r["groups"] if g["idle_loaded_w"] is not None) or "–"
            rows.append([f"`{r['session']}`", num(r["idle_start_w"]), num(r["idle_end_w"]),
                         f"{r['drift']:+.0%}" if r["drift"] is not None else "–", groups])
        L.append(table(["session", "idle start W", "idle end W", "drift", "loaded model idle (keep loaded)"],
                       rows, "lrrrl"))
        L.append("")

    if "thermal" in figures:
        L += ["### Thermal state", "", f"![Thermal]({rel(figures['thermal'])})", ""]

    costs = [s.config.get("derived") or {} for s in sessions]
    costs = [c for c in costs if any(v is not None for v in c.values())]
    if costs:
        der_cfg = {"derived": costs[0]}
        L += ["### Cost and emissions (derived)", ""]
        L.append("Per 1000 hours of generated speech, from the median J/s_audio of the largest bucket and the "
                 f"`derived` values of the config ({', '.join(f'{k} = {v}' for k, v in costs[0].items() if v is not None)}).")
        L.append("")
        largest = next((b for b in reversed(agg.BUCKETS) if any(d["bucket"] == b and d["scenario"] == "single"
                                                                for d in summary)), None)
        rows = []
        for d in summary:
            if d["scenario"] == "single" and d["bucket"] == largest:
                c = agg.derived_costs(d["j_per_audio_s"], der_cfg)
                rows.append([lab(d), num(c.get("kwh_per_1000h_audio")), num(c.get("pln_per_1000h_audio")),
                             num(c.get("kgco2e_per_1000h_audio"))])
        L.append(table(["setup", "kWh / 1000 h", "PLN / 1000 h", "kg CO2e / 1000 h"], rows))
        L.append("")

    L += ["## Setup", "", _hardware(sessions), ""]
    prompts = {(s.manifest.get("corpus") or {}).get("path") for s in sessions}
    asr_models = sorted({a.get("asr_model") for s in sessions for a in s.asr.values() if a.get("asr_model")})
    L.append(f"Prompt corpus: {', '.join(f'`{Path(p).name}`' for p in prompts if p) or '–'}. "
             f"ASR model: {', '.join(f'`{m}`' for m in asr_models) or '–'}.")
    L.append("")

    L += ["## Data quality", ""]
    for lvl, msg in quality_checks(sessions, summary, idle):
        L.append(f"- {'⚠️' if lvl == 'warn' else '✅'} {msg}")
    L.append("")

    L += ["## Caveats", ""]
    L += [
        "- **Net energy** is relative to the idle baseline measured with the model loaded and warmed up: it is "
        "the marginal cost of a call, not the cost of running the machine.",
        "- **Meters cover components, not the wall socket.** GPU via NVML, CPU package and DRAM via RAPL (Linux "
        "only). Display, SSD, fans, VRM and PSU losses are not included.",
        "- **NVML power on laptops is averaged** over a window; very short calls are measured as k repeated "
        "calls and divided (column `k` in the run data).",
        "- **One machine, one run order** (randomized, with cooldown). Thermal state and background tasks still "
        "add noise; repeat on another day before trusting differences under ~10 %.",
        "- **WER comes from a Whisper round-trip**: it measures intelligibility to an ASR model, not naturalness; "
        "it also includes Whisper's own errors.",
        "- J per character is not comparable across languages; J per audio second is the headline metric.",
    ]
    L.append("")

    if csv_paths:
        L += ["## Data", ""]
        L += [f"- [`{p.name}`]({rel(p)}): {what}" for what, p in csv_paths.items()]
        L += [f"- Sessions: {', '.join(f'`{s.name}`' for s in sessions)}"]
        L.append("")
    if plots_note:
        L += [f"_Figures not generated: {plots_note}._", ""]
    return "\n".join(L)
