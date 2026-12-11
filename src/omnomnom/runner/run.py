"""Execute an experiment: ``omnomnom run configs/mvp.json``.

Session layout (``<output_dir>/<session>/``)::

    manifest.json          runner environment, config + hash, CLI options
    idle_start.json        idle baseline before any model is loaded (runner process)
    idle_end.json          idle baseline at the end (drift check)
    workers/<group>.json   worker environment (its venv), adapter info, load, warm-up, group idle
    loads.jsonl            one row per model load (cold start: time + energy)
    runs.jsonl             one row per measured run (tidy; the main result)
    skipped.jsonl          groups that could not run (unsupported device/precision, crash)
    asr.jsonl              WER/CER per run (Whisper round-trip; see runner.evaluate)
    traces/<label>.json    raw power/thermal time series per run
    audio/<label>.wav      generated audio
    logs/<group>.log       worker stderr (library output, tracebacks)

Net energy (``energy_net_j``, ``j_per_audio_s``) is relative to the *group* idle
baseline: measured inside the worker after model load and warm-up, i.e. with the
model resident and the CUDA context alive. It is the marginal cost of a call.
The cost of keeping a model loaded is group idle minus session idle.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .. import SCHEMA_VERSION
from ..env import collect_manifest, config_hash
from ..meters import close_meters, open_meters
from ..profiler import Profiler, wait_for_cooldown
from ..prompts import load_corpus, resolve_corpus_path, size_warnings
from ..results import append_jsonl, new_session_dir, write_json
from .cache import check as check_cache
from .cache import ensure_cached, print_status
from .client import WorkerClient, WorkerError, venv_python
from .evaluate import asr_cache_entry, evaluate_session, load_asr
from .plan import RunSpec, expand, group_key, order, shard, warmup_texts

SUMMED = ("gpu", "cpu", "dram")


# ----------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------
def _div(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def run_row(spec: RunSpec, resp: dict[str, Any], experiment: str, session: str) -> dict[str, Any]:
    """Flatten a worker ``synth`` response into one tidy row (per-call values = measured / k)."""
    m = resp["measurement"]
    k = resp["k"]
    t_gen = m["duration_s"] / k
    t_audio = resp["t_audio_s"]
    e = _div(m["energy_total_j"], k)
    e_net = _div(m["energy_total_net_j"], k)

    by_kind: dict[str, float] = {}
    by_kind_net: dict[str, float] = {}
    for d in m["domains"].values():
        if d["kind"] in SUMMED:
            if d["energy_j"] is not None:
                by_kind[d["kind"]] = by_kind.get(d["kind"], 0.0) + d["energy_j"] / k
            if d["net_energy_j"] is not None:
                by_kind_net[d["kind"]] = by_kind_net.get(d["kind"], 0.0) + d["net_energy_j"] / k

    tel = m["telemetry"]
    gpu_temps = [v for key, v in tel.items() if key.startswith("gpu") and key.endswith(".temp_c")]
    rss = tel.get("proc.rss_mb")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": spec.run_id,
        "label": spec.label,
        "experiment": experiment,
        "session": session,
        "status": "ok",
        **spec.to_dict(),
        "k": k,
        "t_start_unix": m["t_start_unix"],
        "t_gen_s": t_gen,
        "t_audio_s": t_audio,
        "rtf": _div(t_gen, t_audio),
        "energy_j": e,
        "energy_net_j": e_net,
        "energy_by_kind_j": by_kind,
        "energy_net_by_kind_j": by_kind_net,
        "j_per_audio_s": _div(e_net, t_audio),
        "j_per_audio_s_gross": _div(e, t_audio),
        "j_per_char": _div(e_net, spec.chars),
        "p_avg_w": _div(m["energy_total_j"], m["duration_s"]),
        "gpu_temp_start_c": min((t["start"] for t in gpu_temps), default=None),
        "gpu_temp_max_c": max((t["max"] for t in gpu_temps), default=None),
        "cpu_temp_max_c": (tel.get("cpu.temp_c") or {}).get("max"),
        "thermal_throttled": any(v.get("thermal_throttled") for v in m["thermal"].values()),
        "power_capped": any(v.get("power_capped") for v in m["thermal"].values()),
        "peak_vram_mb": resp.get("peak_vram_mb"),
        "peak_rss_mb": rss["max"] if rss else None,
        "n_chunks": resp.get("n_chunks"),
        "sample_rate": resp.get("sample_rate"),
        "audio_peak": resp["audio"]["peak"],
        "audio_rms": resp["audio"]["rms"],
        "call_times_s": resp.get("call_times_s"),
        "measurement": m,
    }


def error_row(spec: RunSpec, experiment: str, session: str, error: str) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "run_id": spec.run_id, "label": spec.label,
            "experiment": experiment, "session": session, "status": "error", **spec.to_dict(),
            "error": error, "t_start_unix": time.time()}


def completed_run_ids(session: Path) -> set[str]:
    p = session / "runs.jsonl"
    if not p.exists():
        return set()
    done = set()
    for line in p.read_text("utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line after a crash
        if r.get("status") == "ok":
            done.add(r["run_id"])
    return done


# ----------------------------------------------------------------------------------
# printing
# ----------------------------------------------------------------------------------
def _f(v: Any, nd: int = 2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _powers(p: dict[str, float | None]) -> str:
    return ", ".join(f"{d}={_f(v)} W" for d, v in p.items()) or "(no energy meter)"


def _progress(i: int, n: int, spec: RunSpec, row: dict[str, Any]) -> str:
    unit = spec.prompt_ids[0] if spec.scenario == "single" else f"{spec.bucket}x{len(spec.prompt_ids)}"
    k = f" k={row['k']}" if row.get("k", 1) > 1 else ""
    if row["status"] != "ok":
        return f"[{i}/{n}] {spec.device} {spec.scenario:<8} {unit:<10} r{spec.rep}  ERROR {row['error']}"
    return (f"[{i}/{n}] {spec.device} {spec.scenario:<8} {unit:<10} r{spec.rep}{k}  "
            f"t={_f(row['t_gen_s'], 3)}s audio={_f(row['t_audio_s'], 1)}s RTF={_f(row['rtf'], 3)}  "
            f"E_net={_f(row['energy_net_j'])} J ({_f(row['j_per_audio_s'])} J/s_audio)  "
            f"P={_f(row['p_avg_w'], 1)} W")


def summarize(rows: list[dict[str, Any]], asr: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Medians per (model, device, precision, language, scenario, bucket).

    With ``asr`` ({run_id: asr row}), also pooled WER / CER of the group's runs
    (sum of errors / sum of reference words or characters).
    """
    from ..evaluators.text import pooled

    latest: dict[str, dict] = {}
    for r in rows:
        if r.get("status") == "ok":
            latest[r["run_id"]] = r  # a resumed session can hold a run twice: keep its latest row
    groups: dict[tuple, list[dict]] = {}
    for r in latest.values():
        key = (r["model_id"], r["device"], r["precision"], r["language"], r["scenario"], r["bucket"])
        groups.setdefault(key, []).append(r)

    def med(rs: list[dict], k: str) -> float | None:
        vals = [r[k] for r in rs if r.get(k) is not None]
        return statistics.median(vals) if vals else None

    out = []
    for key, rs in groups.items():
        d = dict(zip(("model_id", "device", "precision", "language", "scenario", "bucket"), key),
                 n=len(rs), t_gen_s=med(rs, "t_gen_s"), t_audio_s=med(rs, "t_audio_s"), rtf=med(rs, "rtf"),
                 energy_net_j=med(rs, "energy_net_j"), j_per_audio_s=med(rs, "j_per_audio_s"),
                 p_avg_w=med(rs, "p_avg_w"))
        evaluated = [asr[r["run_id"]] for r in rs if asr and r["run_id"] in asr]
        if asr is not None:
            d.update(n_asr=len(evaluated), **(pooled(evaluated) if evaluated else {"wer": None, "cer": None}))
        out.append(d)
    bucket_order = {b: i for i, b in enumerate(("xs", "s", "m", "l", "xl"))}
    sc_order = {s: i for i, s in enumerate(("single", "sequence", "concat", "burst"))}
    out.sort(key=lambda d: (d["model_id"], d["device"], d["precision"], d["language"],
                            sc_order.get(d["scenario"], 9), bucket_order.get(d["bucket"], 9)))
    return out


def print_summary(summary: list[dict[str, Any]]) -> None:
    if not summary:
        print("No successful runs.")
        return
    has_asr = any("wer" in d for d in summary)
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}"  # noqa: E731
    hdr = (f"{'model':<22} {'dev':<5} {'prec':<5} {'lang':<4} {'scenario':<9} {'bkt':<4} {'n':>3} "
           f"{'t_gen s':>8} {'audio s':>8} {'RTF':>7} {'E_net J':>9} {'J/s_aud':>8} {'P W':>6}"
           + (f" {'WER %':>6} {'CER %':>6}" if has_asr else ""))
    print(hdr)
    print("-" * len(hdr))
    for d in summary:
        print(f"{d['model_id'][:22]:<22} {d['device']:<5} {d['precision']:<5} {d['language']:<4} "
              f"{d['scenario']:<9} {d['bucket']:<4} {d['n']:>3} {_f(d['t_gen_s'], 3):>8} {_f(d['t_audio_s'], 1):>8} "
              f"{_f(d['rtf'], 3):>7} {_f(d['energy_net_j']):>9} {_f(d['j_per_audio_s']):>8} {_f(d['p_avg_w'], 1):>6}"
              + (f" {pct(d.get('wer')):>6} {pct(d.get('cer')):>6}" if has_asr else ""))
    print("(medians; E_net and J/s_audio are above the loaded-model idle baseline"
          + ("; WER/CER pooled over the group's runs, Whisper round-trip)" if has_asr else ")"))


def write_summary(session: Path, asr_enabled: bool) -> list[dict[str, Any]]:
    """(Re)build summary.json from runs.jsonl (+ asr.jsonl) and print it."""
    from .evaluate import read_jsonl

    asr = load_asr(session) if asr_enabled or (session / "asr.jsonl").exists() else None
    summ = summarize(read_jsonl(session / "runs.jsonl"), asr)
    write_json(session / "summary.json", summ)
    print()
    print_summary(summ)
    return summ


# ----------------------------------------------------------------------------------
# protocol helpers
# ----------------------------------------------------------------------------------
def cooldown(cd: dict[str, Any], meters: list) -> dict[str, Any]:
    mode = cd.get("mode", "none")
    if mode == "none":
        return {"mode": "none"}
    t = time.perf_counter()
    if cd.get("seconds"):
        time.sleep(cd["seconds"])
    out: dict[str, Any] = {"mode": mode}
    if mode == "temperature" and cd.get("max_gpu_temp_c") is not None:
        reached, _ = wait_for_cooldown(meters, cd["max_gpu_temp_c"], cd.get("timeout_s", 300))
        out["reached"] = reached
    out["waited_s"] = round(time.perf_counter() - t, 2)
    return out


def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    return path.with_name(f"{path.stem}.{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}")


def _check(resp: dict[str, Any], what: str) -> dict[str, Any]:
    if not resp.get("ok"):
        raise WorkerError(f"{what} failed: {resp.get('error')}")
    return resp


# ----------------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------------
def run_experiment(cfg: dict[str, Any], config_path: str | Path | None = None, *,
                   resume: str | Path | None = None, shard_spec: tuple[int, int] | None = None,
                   limit: int | None = None, dry_run: bool = False, models: list[str] | None = None,
                   devices: list[str] | None = None, out_dir: str | Path | None = None,
                   cli_options: dict[str, Any] | None = None, download: str = "ask",
                   ask=None) -> int:
    proto = cfg["protocol"]
    exp = cfg["experiment"]["name"]
    seed = cfg["experiment"]["seed"]
    corpus_path = resolve_corpus_path(cfg["prompts"]["corpus"], config_path)
    corpus = load_corpus(corpus_path)
    for w in size_warnings(corpus):
        print(f"corpus warning: {w}")

    runs = expand(cfg, corpus)
    if models:
        runs = [r for r in runs if r.model_id in models]
    if devices:
        runs = [r for r in runs if r.device in devices]
    runs = shard(order(runs, seed, proto["randomize_order"]), shard_spec)

    session = Path(resume) if resume else None
    done = completed_run_ids(session) if session else set()
    pending = [r for r in runs if r.run_id not in done]
    if limit is not None:
        pending = pending[:limit]
    model_cfg = {m["id"]: m for m in cfg["models"]}
    groups: dict[tuple, list[RunSpec]] = {}
    for r in pending:
        groups.setdefault(r.group, []).append(r)

    print(f"Experiment {exp!r}: {len(runs)} run(s) in matrix"
          + (f" (shard {shard_spec[0]}/{shard_spec[1]})" if shard_spec else "")
          + (f", {len(done & {r.run_id for r in runs})} already done" if done else "")
          + f", {len(pending)} to run, corpus {corpus_path}")
    for g, rs in groups.items():
        chars = sum(r.chars for r in rs)
        print(f"  {group_key(g)}: {len(rs)} runs, {chars} chars "
              f"(python: {model_cfg[g[0]].get('venv') or 'current interpreter'})")
    if not pending:
        print("Nothing to do.")
        return 0
    # Cache preflight: before any measurement, so a download question never appears mid-run.
    used_models = [model_cfg[mid] for mid in dict.fromkeys(g[0] for g in groups)]
    asr_cfg = (cfg.get("evaluation") or {}).get("asr") or {}
    if asr_cfg.get("enabled"):
        used_models.append(asr_cache_entry(asr_cfg))
    if dry_run:
        print_status(check_cache(used_models))
        return 0
    if not ensure_cached(used_models, download, str(config_path) if config_path else None, ask=ask):
        return 1

    if session is None:
        session = new_session_dir(out_dir or cfg["experiment"]["output_dir"])
    else:
        (session / "traces").mkdir(parents=True, exist_ok=True)
    for sub in ("audio", "workers", "logs"):
        (session / sub).mkdir(exist_ok=True)
    print(f"Session: {session}")

    meters, skipped_meters = open_meters(cfg["meters"])
    print(f"Meters: {', '.join(m.name for m in meters) or 'none'}"
          + (f"  | skipped: {skipped_meters}" if skipped_meters else ""))
    n_err = 0
    try:
        man = collect_manifest(meters, skipped_meters, config=cfg)
        man["config_path"] = str(config_path) if config_path else None
        man["corpus"] = {"path": str(corpus_path), "n_prompts": len(corpus)}
        man["cli"] = cli_options or {}
        man_path = session / "manifest.json"
        if man_path.exists():
            old = json.loads(man_path.read_text("utf-8"))
            if old.get("config_hash") != man["config_hash"]:
                print("WARNING: config differs from the one this session started with "
                      f"({old.get('config_hash')} -> {man['config_hash']})")
        write_json(_unique(man_path), man)

        prof = Profiler(meters, sampling_hz=proto["sampling_hz"], keep_traces=False)
        session_idle = None
        if proto["idle_baseline_s"] > 0:
            print(f"\nSession idle baseline ({proto['idle_baseline_s']:g} s, keep the machine quiet)...")
            session_idle = prof.measure_idle(proto["idle_baseline_s"])
            print("  idle power: " + _powers(session_idle.power_w))
            write_json(_unique(session / "idle_start.json"), session_idle.to_dict())

        i_run, n_runs = 0, len(pending)
        for g, specs in groups.items():
            n_err += _run_group(g, specs, model_cfg[g[0]], cfg, corpus, session, meters, session_idle,
                                seed, exp, i_run, n_runs)
            i_run += len(specs)

        if proto["idle_baseline_at_end"] and proto["idle_baseline_s"] > 0:
            print(f"\nSession idle baseline at end ({proto['idle_baseline_s']:g} s)...")
            idle_end = prof.measure_idle(proto["idle_baseline_s"])
            print("  idle power: " + _powers(idle_end.power_w))
            write_json(_unique(session / "idle_end.json"), idle_end.to_dict())
    finally:
        close_meters(meters)

    n_asr_err = 0
    if asr_cfg.get("enabled"):
        if proto["save_audio"] == "none":
            print("\nASR evaluation skipped: protocol.save_audio is 'none'.")
        else:
            print()
            n_asr_err = evaluate_session(session, asr_cfg, corpus, download="never")
            if n_asr_err:
                print(f"  {n_asr_err} ASR failure(s); retry with: omnomnom eval {session}")
    write_summary(session, bool(asr_cfg.get("enabled")))
    print(f"\nResults: {session}" + (f"  ({n_err} failure(s): see runs.jsonl, skipped.jsonl, logs/)" if n_err else ""))
    return 1 if n_err or n_asr_err else 0


def _run_group(g: tuple, specs: list[RunSpec], model: dict[str, Any], cfg: dict[str, Any],
               corpus: list[dict[str, Any]], session: Path, meters: list, session_idle, seed: int,
               exp: str, i0: int, n_total: int) -> int:
    proto = cfg["protocol"]
    gk = group_key(g)
    model_id, device, precision = g
    languages = sorted({s.language for s in specs})
    print(f"\n=== {gk} ({len(specs)} runs) ===")
    info: dict[str, Any] = {"group": gk, "model": model}

    def skip_all(reason: str, failed: bool = True) -> int:
        """Skip the group. ``failed`` (vs. merely unsupported here) makes the run exit non-zero."""
        print(f"  {'FAILED' if failed else 'SKIPPED'}: {reason}" + (f" (details: {log_path})" if failed else ""))
        append_jsonl(session / "skipped.jsonl", {"group": gk, "reason": reason, "failed": failed,
                                                 "n_runs": len(specs), "t_unix": time.time()})
        write_json(_unique(session / "workers" / f"{gk}.json"), {**info, "skipped": reason})
        return 1 if failed else 0

    log_path = session / "logs" / f"{gk}.log"
    try:
        python = venv_python(model.get("venv"))
    except WorkerError as e:
        return skip_all(str(e))

    n_err = 0
    with WorkerClient(python, log_path) as w:
        try:
            info["worker"] = _check(w.call("hello"), "hello")
            info["meters"] = _check(w.call("init", meters=cfg["meters"], sampling_hz=proto["sampling_hz"],
                                            keep_traces=proto["save_traces"]), "init")
            print(f"  worker: python {info['worker']['env']['python']} ({python}), "
                  f"meters {info['meters']['meters']}, log {log_path}")
            print("  loading model from local files...")
            resp = w.call("load", adapter=model["adapter"], device=device, precision=precision,
                          params=model.get("params") or {}, languages=languages, seed=seed,
                          allow_download=False)
            if not resp.get("ok"):
                if resp.get("unsupported"):
                    return skip_all(resp["unsupported"], failed=False)
                if resp.get("not_cached"):
                    return skip_all(f"{resp['error']} (run: omnomnom cache <config> --download)")
                return skip_all(f"load failed: {resp.get('error')}")
            load_m = resp["load"]
            info["adapter_info"] = resp["adapter_info"]
            info["load"] = {k: resp[k] for k in ("prefetch_s", "peak_vram_mb")}
            append_jsonl(session / "loads.jsonl", {
                "schema_version": SCHEMA_VERSION, "experiment": exp, "session": session.name, "group": gk,
                "model_id": model_id, "adapter": model["adapter"], "device": device, "precision": precision,
                "t_load_s": load_m["duration_s"], "energy_j": load_m["energy_total_j"],
                "prefetch_s": resp["prefetch_s"], "peak_vram_mb": resp["peak_vram_mb"], "measurement": load_m})
            print(f"  load: {load_m['duration_s']:.2f} s, {_f(load_m['energy_total_j'])} J")

            warm: dict[str, Any] = {}
            for lang in languages:
                texts = warmup_texts(corpus, lang, proto["warmup_runs"])
                if texts:
                    r = _check(w.call("warmup", texts=texts, language=lang), "warm-up")
                    warm[lang] = r["durations_s"]
                    print(f"  warm-up ({lang}): " + ", ".join(f"{t:.2f}s" for t in r["durations_s"]))
            info["warmup"] = warm

            gi = proto["group_idle_s"]
            if gi > 0:
                cooldown(proto["cooldown"], meters)  # let clocks settle after warm-up
                print(f"  idle baseline with model loaded ({gi:g} s)...")
                idle = _check(w.call("idle", seconds=gi), "idle")["idle"]
            elif session_idle is not None:
                idle = _check(w.call("idle", baseline=session_idle.to_dict()), "idle")["idle"]
            else:
                idle = None
            info["group_idle"] = idle
            if idle:
                print("  idle power: " + _powers(idle["power_w"]))
        except WorkerError as e:
            info["error"] = str(e)
            return skip_all(f"worker failed during setup: {str(e).splitlines()[0]}")
        write_json(_unique(session / "workers" / f"{gk}.json"), info)

        save_audio = proto["save_audio"]
        for j, spec in enumerate(specs):
            cd = cooldown(proto["cooldown"], meters)
            audio_path = session / "audio" / f"{spec.label}.wav"
            trace_path = session / "traces" / f"{spec.label}.json"
            want_audio = save_audio == "all" or (save_audio == "first" and spec.rep == 0)
            try:
                resp = w.call("synth", texts=spec.texts, language=spec.language, seed=seed,
                              label=spec.label, min_measured_s=proto["min_measured_s"],
                              audio_path=str(audio_path.resolve()) if want_audio else None,
                              trace_path=str(trace_path.resolve()) if proto["save_traces"] else None)
            except WorkerError as e:
                row = error_row(spec, exp, session.name, str(e).splitlines()[0])
                append_jsonl(session / "runs.jsonl", row)
                print(_progress(i0 + j + 1, n_total, spec, row))
                rest = len(specs) - j - 1
                print(f"  worker died; {rest} remaining run(s) in this group not attempted "
                      f"(rerun with --resume {session}). Worker log: {log_path}\n{w.tail_log(8)}")
                return n_err + 1
            if resp.get("ok"):
                row = run_row(spec, resp, exp, session.name)
                row["cooldown"] = cd
                row["audio_path"] = str(audio_path.relative_to(session)) if want_audio else None
                row["trace_path"] = str(trace_path.relative_to(session)) if proto["save_traces"] else None
                row["idle_power_w"] = idle["power_w"] if idle else None
            else:
                row = error_row(spec, exp, session.name, resp.get("error", "unknown error"))
                n_err += 1
            append_jsonl(session / "runs.jsonl", row)
            print(_progress(i0 + j + 1, n_total, spec, row))
    return n_err
