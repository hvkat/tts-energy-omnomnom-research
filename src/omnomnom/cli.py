"""Command line: ``omnomnom info | selftest | validate | models | cache | run | eval | report``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__, synthetic
from .config import ConfigError, load_config
from .env import collect_manifest
from .meters import DEFAULT_METERS, REGISTRY, close_meters, open_meters
from .profiler import IdleBaseline, Measurement, Profiler
from .prompts import CorpusError, load_corpus, resolve_corpus_path, size_warnings
from .prompts import summary as corpus_summary
from .results import new_session_dir, save_measurement, write_json
from .runner import cache, expand, parse_shard, run_experiment


def _fmt(v: Any, nd: int = 1) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


# ----------------------------------------------------------------------------------
# info
# ----------------------------------------------------------------------------------
def cmd_info(args: argparse.Namespace) -> int:
    names = args.meters or list(REGISTRY)
    meters, skipped = open_meters(names)
    try:
        man = collect_manifest(meters, skipped)
    finally:
        close_meters(meters)
    if args.json:
        print(json.dumps(man, indent=2, default=str))
        return 0
    h = man["host"]
    print(f"omnomnom {__version__}  |  Python {man['python']['version']}  |  {h['os']} {h['os_release']}")
    print(f"CPU: {h['cpu_name']}")
    t = man.get("torch")
    print("torch: " + (f"{t['version']} (CUDA available: {t['cuda_available']})" if t else "not installed"))
    print(f"Power: {man['power']}")
    print("\nMeters:")
    for name, info in man["meters"]["active"].items():
        print(f"  [ok]   {name}")
        if name == "nvml":
            print(f"         driver {info.get('driver_version')}, CUDA driver {info.get('cuda_driver_version')}")
            for dev, d in info.get("devices", {}).items():
                print(f"         {dev}: {d['name']}, {_fmt(d['vram_total_mb'], 0)} MB, "
                      f"power limit {_fmt(d['power_limit_enforced_w'])} W "
                      f"(default {_fmt(d['power_limit_default_w'])}, range {d['power_limit_range_w']})")
                print(f"         energy counter supported: {d['energy_counter_supported']}  "
                      f"-> energy method: {d['energy_method']}")
                print(f"         instantaneous power supported: {d['instant_power_supported']}  "
                      f"-> power sampled from {d['power_sample_key']}")
        elif name == "rapl":
            for dom, z in info.get("zones", {}).items():
                print(f"         {dom} ({z['kind']})")
        elif name == "psutil":
            print(f"         {info.get('cpu_count_physical')} cores / {info.get('cpu_count_logical')} threads, "
                  f"RAM {_fmt(info.get('ram_total_mb'), 0)} MB, CPU temp readable: {info.get('cpu_temp_supported')}")
        elif name == "battery":
            print(f"         discharging now: {info.get('discharging_now')}")
    for name, reason in man["meters"]["skipped"].items():
        print(f"  [--]   {name}: {reason}")
    return 0


# ----------------------------------------------------------------------------------
# selftest
# ----------------------------------------------------------------------------------
def _print_measurement(m: Measurement) -> None:
    print(f"  {m.label:<12} {m.duration_s:6.2f}s", end="")
    first = True
    for dom, r in m.domains.items():
        if r.kind == "sub":
            continue
        pad = "" if first else " " * 22
        xcheck = ""
        if r.method == "counter" and r.energy_integrated_j:
            xcheck = f"  (integrated {r.energy_integrated_j:.1f} J, {_pct(r.energy_j, r.energy_integrated_j)})"
        print(f"{pad}  {dom:<16} E={_fmt(r.energy_j):>8} J [{r.method or 'n/a'}]  "
              f"net={_fmt(r.net_energy_j):>8} J  avg={_fmt(r.avg_power_w):>6} W  "
              f"peak={_fmt(r.peak_power_w):>6} W{xcheck}")
        first = False
    if first:
        print("  (no energy domains)")
    temps = {k: v["max"] for k, v in m.telemetry.items() if k.endswith(".temp_c")}
    utils = {k: v["mean"] for k, v in m.telemetry.items() if k.endswith("util_pct") and "mem" not in k}
    extra = [f"max {k}={v:.0f}" for k, v in temps.items()] + [f"mean {k}={v:.0f}" for k, v in utils.items()]
    for dev, th in m.thermal.items():
        if th["clock_reasons"]:
            extra.append(f"{dev} clock reasons: {','.join(th['clock_reasons'])}")
    if extra:
        print(" " * 24 + "  ".join(extra))


def _pct(a: float | None, b: float | None) -> str:
    if not a or not b:
        return "n/a"
    return f"{(b - a) / a * 100:+.1f}%"


def _check(results: list[tuple[str, str, str]], name: str, status: str, msg: str) -> None:
    results.append((name, status, msg))


def cmd_selftest(args: argparse.Namespace) -> int:
    names = args.meters or (DEFAULT_METERS + (["battery"] if args.battery else []))
    meters, skipped = open_meters(names)
    gpu_ok, gpu_msg = synthetic.gpu_available()
    loads = [x.strip() for x in args.loads.split(",") if x.strip()]
    if "gpu" in loads and not gpu_ok:
        loads.remove("gpu")
        skipped["gpu-load"] = gpu_msg

    session = new_session_dir(args.out)
    print(f"Session: {session}")
    print(f"Meters: {', '.join(m.name for m in meters) or 'none'}"
          + (f"  | skipped: {skipped}" if skipped else ""))
    try:
        write_json(session / "manifest.json", collect_manifest(
            meters, skipped, config={"selftest": {k: v for k, v in vars(args).items() if k != "func"}}))
        prof = Profiler(meters, sampling_hz=args.hz)
        if "gpu" in loads:
            synthetic.gpu_warmup()  # CUDA context creation must not land inside a measurement

        print(f"\nIdle baseline ({args.idle:.0f} s, keep the machine quiet)...")
        idle = prof.measure_idle(args.idle)
        print("  idle power: " + ", ".join(f"{d}={_fmt(p, 2)} W" for d, p in idle.power_w.items()))
        write_json(session / "idle_start.json", idle.to_dict())

        fns = {
            "sleep": lambda: time.sleep(args.seconds),
            "cpu": lambda: synthetic.cpu_burn(args.seconds),
            "cpu1": lambda: synthetic.cpu_burn(args.seconds, workers=1),
            "gpu": lambda: synthetic.gpu_burn(args.seconds),
        }
        by_load: dict[str, list[Measurement]] = {}
        print(f"\nLoads: {loads} x {args.reps} rep(s), {args.seconds:.0f} s each, {args.cooldown:.0f} s cooldown")
        for rep in range(args.reps):
            for load in loads:
                if load not in fns:
                    print(f"  unknown load {load!r}, skipping")
                    continue
                time.sleep(args.cooldown)
                with prof.measure(load, idle=idle, rep=rep) as h:
                    fns[load]()
                m = h.result
                by_load.setdefault(load, []).append(m)
                save_measurement(session, m, f"{load}-r{rep}", {"load": load, "rep": rep})
                _print_measurement(m)

        idle_end = None
        if args.idle_end > 0:
            print(f"\nIdle baseline at end ({args.idle_end:.0f} s)...")
            idle_end = prof.measure_idle(args.idle_end)
            write_json(session / "idle_end.json", idle_end.to_dict())
            print("  idle power: " + ", ".join(f"{d}={_fmt(p, 2)} W" for d, p in idle_end.power_w.items()))

        checks = _evaluate(by_load, idle, idle_end, meters)
    finally:
        close_meters(meters)

    print("\nChecks:")
    for name, status, msg in checks:
        print(f"  [{status:<4}] {name}: {msg}")
    write_json(session / "checks.json", [dict(zip(("check", "status", "message"), c)) for c in checks])
    print(f"\nRaw results: {session}")
    return 1 if any(s == "FAIL" for _, s, _ in checks) else 0


def _evaluate(by_load: dict[str, list[Measurement]], idle: IdleBaseline, idle_end: IdleBaseline | None,
              meters) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    domains = {d: k for m in meters for d, k in m.energy_domains().items()}

    if not domains:
        _check(out, "energy meters", "WARN", "no energy meter available; only telemetry was recorded")

    # sleep: net energy should be ~0 (idle subtraction works)
    for m in by_load.get("sleep", []):
        for d, r in m.domains.items():
            if r.kind == "sub" or r.net_energy_j is None or r.energy_j is None:
                continue
            rel = abs(r.net_energy_j) / r.energy_j if r.energy_j else 0
            ok = abs(r.net_energy_j) < 1.0 or rel < 0.15
            _check(out, f"sleep/{d}", "PASS" if ok else "WARN",
                   f"net {r.net_energy_j:+.2f} J of {r.energy_j:.2f} J ({rel:.0%}); "
                   "should be near 0 on a quiet machine")

    def load_check(load: str, kinds: tuple[str, ...]):
        for m in by_load.get(load, []):
            for d, r in m.domains.items():
                if r.kind not in kinds:
                    continue
                if r.net_energy_j is None:
                    _check(out, f"{load}/{d}", "SKIP", "no energy value")
                    continue
                ok = r.net_energy_j > 0 and (r.avg_power_w or 0) > (r.idle_power_w or 0) * 1.05
                _check(out, f"{load}/{d}", "PASS" if ok else "FAIL",
                       f"avg {r.avg_power_w:.1f} W vs idle {r.idle_power_w:.1f} W, net {r.net_energy_j:.1f} J")

    load_check("cpu", ("cpu",))
    load_check("cpu1", ("cpu",))
    load_check("gpu", ("gpu",))
    if "cpu" in by_load and not any(k == "cpu" for k in domains.values()):
        _check(out, "cpu energy", "SKIP", "no CPU energy meter (RAPL) available on this system")

    # counter vs integrated power agreement
    for load, ms in by_load.items():
        if load == "sleep":
            continue
        for m in ms:
            for d, r in m.domains.items():
                if r.kind != "gpu" or r.method != "counter" or not r.energy_integrated_j or not r.energy_j:
                    continue
                diff = (r.energy_integrated_j - r.energy_j) / r.energy_j
                _check(out, f"{load}/{d} counter-vs-power", "PASS" if abs(diff) < 0.10 else "WARN",
                       f"counter {r.energy_j:.1f} J, integrated power {r.energy_integrated_j:.1f} J ({diff:+.1%})")

    # repeatability across reps
    for load, ms in by_load.items():
        if load == "sleep" or len(ms) < 2:
            continue
        for d in ms[0].domains:
            vals = [m.domains[d].avg_power_w for m in ms if m.domains[d].avg_power_w]
            if len(vals) >= 2 and ms[0].domains[d].kind in ("gpu", "cpu"):
                spread = (max(vals) - min(vals)) / (sum(vals) / len(vals))
                _check(out, f"{load}/{d} repeatability", "PASS" if spread < 0.10 else "WARN",
                       f"avg power spread {spread:.1%} over {len(vals)} reps")

    # idle drift
    if idle_end is not None:
        for d, p0 in idle.power_w.items():
            p1 = idle_end.power_w.get(d)
            if p0 and p1 and domains.get(d) in ("gpu", "cpu", "dram"):
                drift = (p1 - p0) / p0
                _check(out, f"idle drift/{d}", "PASS" if abs(drift) < 0.20 else "WARN",
                       f"{p0:.2f} W -> {p1:.2f} W ({drift:+.0%}); GPU idle is often higher after load")
    return out


# ----------------------------------------------------------------------------------
# validate / run
# ----------------------------------------------------------------------------------
def cmd_validate(args: argparse.Namespace) -> int:
    rc = 0
    for p in args.configs:
        try:
            cfg = load_config(p)
            path = resolve_corpus_path(cfg["prompts"]["corpus"], p)
            corpus = load_corpus(path)
            n_runs = len(expand(cfg, corpus))
        except (ConfigError, CorpusError, OSError) as e:
            print(f"[FAIL] {e}")
            rc = 1
            continue
        n_models = len(cfg["models"])
        print(f"[ok]   {p}: experiment {cfg['experiment']['name']!r}, {n_models} model(s), "
              f"meters {cfg['meters']}, output {cfg['experiment']['output_dir']}")
        sizes = "; ".join(f"{lang}: " + ", ".join(f"{b}={v['n']}" for b, v in bs.items())
                          for lang, bs in corpus_summary(corpus).items())
        print(f"       corpus {path} ({sizes}); {n_runs} measured run(s)")
        for w in size_warnings(corpus):
            print(f"       corpus warning: {w}")
    return rc


QUICK = {"repetitions": 1, "warmup_runs": 1, "idle_baseline_s": 5, "group_idle_s": 5}


def cmd_run(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
        shard_spec = parse_shard(args.shard)
    except (ConfigError, OSError, ValueError) as e:
        print(e)
        return 1
    if args.quick:
        cfg["protocol"].update(QUICK)
        cfg["protocol"]["cooldown"]["seconds"] = min(cfg["protocol"]["cooldown"]["seconds"], 1)
        print(f"--quick: protocol overridden with {QUICK} (smoke test, not for results)")
    if args.reps is not None:
        cfg["protocol"]["repetitions"] = args.reps
    try:
        return run_experiment(
            cfg, args.config, resume=args.resume, shard_spec=shard_spec, limit=args.limit,
            dry_run=args.dry_run, models=args.models, devices=args.devices, out_dir=args.out,
            cli_options={k: v for k, v in vars(args).items() if k != "func"}, download=args.download,
        )
    except (CorpusError, ValueError) as e:
        print(f"error: {e}")
        return 1


def cmd_cache(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except (ConfigError, OSError) as e:
        print(e)
        return 1
    models = [m for m in cfg["models"] if not args.models or m["id"] in args.models]
    status = cache.check(models)
    cache.print_status(status)
    need = [m for m in models if cache.missing_items(status[m["id"]])]
    if need and args.download:
        if not cache.download(need, status):
            return 1
        print("All models are available locally; runs will not need the internet.")
        return 0
    if need:
        print(f"Download with: omnomnom cache {args.config} --download")
    return 1 if need or any(st["error"] for st in status.values()) else 0


def cmd_eval(args: argparse.Namespace) -> int:
    """WER/CER of a finished session's audio (also runs automatically at the end of ``run``)."""
    from pathlib import Path

    from .runner.evaluate import evaluate_session
    from .runner.run import write_summary

    session = Path(args.session)
    man_path = session / "manifest.json"
    if not (session / "runs.jsonl").exists():
        print(f"{session}: no runs.jsonl (not a session folder?)")
        return 1
    man = json.loads(man_path.read_text("utf-8")) if man_path.exists() else {}
    if args.config:
        try:
            cfg = load_config(args.config)
        except (ConfigError, OSError) as e:
            print(e)
            return 1
    else:
        cfg = man.get("config") or {}
    asr_cfg = dict((cfg.get("evaluation") or {}).get("asr") or {})
    for key in ("model", "device", "venv", "backend", "precision"):
        v = getattr(args, f"asr_{key}")
        if v is not None:
            asr_cfg[key] = v
    corpus_path = args.corpus or (man.get("corpus") or {}).get("path")
    if not corpus_path and cfg.get("prompts"):
        corpus_path = str(resolve_corpus_path(cfg["prompts"]["corpus"], args.config))
    if not corpus_path:
        print("Cannot tell which prompt corpus the session used; pass --corpus")
        return 1
    try:
        corpus = load_corpus(corpus_path)
    except CorpusError as e:
        print(f"error: {e}")
        return 1
    n_err = evaluate_session(session, asr_cfg, corpus, force=args.force, limit=args.limit,
                             download=args.download)
    write_summary(session, True)
    return 1 if n_err else 0


def _new_report_dir(base: Path, name: str) -> Path:
    """``<base>/<name>-<YYYYMMDD-HHMMSS>``, made unique if run twice in the same second."""
    stem = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    out, i = base / stem, 2
    while out.exists():
        out, i = base / f"{stem}-{i}", i + 1
    return out


def cmd_report(args: argparse.Namespace) -> int:
    """Aggregate session(s) into CSV tables, figures and a Markdown report."""
    from .reporting import export_session, make_report
    from .reporting.load import find_sessions

    try:
        found = find_sessions(args.sessions)
    except FileNotFoundError as e:
        print(e)
        return 1
    if not found:
        print(f"No session (folder with runs.jsonl) in {', '.join(args.sessions)}")
        return 1
    print(f"{len(found)} session(s): " + ", ".join(str(p) for p in found))
    out_dir = Path(args.out) if args.flat else _new_report_dir(Path(args.out), args.name)
    print(f"Report folder: {out_dir}")
    sources: list = list(found)
    if args.export_data is not None:
        data_dir = Path(args.export_data) if args.export_data else out_dir / "data"
        sources = [export_session(p, data_dir) for p in found]
        print(f"Exported light, scrubbed copies (no audio/traces/logs) to {data_dir}: "
              + ", ".join(p.name for p in sources))
    written = make_report(sources, out_dir=out_dir, name=args.name, title=args.title, notes=args.notes,
                          plots=not args.no_plots)
    for k, p in written.items():
        print(f"  {k:<22} {p}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from .models_list import list_models

    return list_models(args.paths)


# ----------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="omnomnom", description="Energy profiler for local ML workloads")
    p.add_argument("--version", action="version", version=f"omnomnom {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="show environment, CPU/GPU and which meters work here")
    s.add_argument("--meters", nargs="*", help=f"meters to check (default: all of {list(REGISTRY)})")
    s.add_argument("--json", action="store_true", help="print the full manifest as JSON")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("selftest", help="validate meters with synthetic idle / CPU / GPU loads")
    s.add_argument("--meters", nargs="*", help=f"meters to use (default: {DEFAULT_METERS})")
    s.add_argument("--battery", action="store_true", help="also use the battery meter (run unplugged)")
    s.add_argument("--loads", default="sleep,cpu,gpu", help="comma list of: sleep,cpu,cpu1,gpu")
    s.add_argument("--seconds", type=float, default=10.0, help="duration of each load")
    s.add_argument("--reps", type=int, default=2)
    s.add_argument("--idle", type=float, default=20.0, help="idle baseline at start (s)")
    s.add_argument("--idle-end", type=float, default=10.0, help="idle baseline at end (s), 0 = skip")
    s.add_argument("--cooldown", type=float, default=5.0, help="pause before each load (s)")
    s.add_argument("--hz", type=float, default=20.0, help="sampling rate")
    s.add_argument("--out", default="results/selftest", help="output base directory")
    s.set_defaults(func=cmd_selftest)

    s = sub.add_parser("validate", help="validate experiment config file(s)")
    s.add_argument("configs", nargs="+")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("models", help="list models available locally (Hugging Face cache or a folder)")
    s.add_argument("paths", nargs="*", help="HF cache or folder(s) to scan (default: the Hugging Face cache)")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("cache", help="check which models are available locally; --download fetches the rest")
    s.add_argument("config")
    s.add_argument("--download", action="store_true", help="download what is missing")
    s.add_argument("--models", nargs="+", help="only these model ids")
    s.set_defaults(func=cmd_cache)

    s = sub.add_parser("run", help="run an experiment from a config")
    s.add_argument("config")
    s.add_argument("--dry-run", action="store_true", help="show the run matrix and exit")
    s.add_argument("--resume", metavar="SESSION_DIR", help="continue a session; runs already ok are skipped")
    s.add_argument("--shard", metavar="I/N", help="run only shard I of N (0-based), e.g. 0/2 and 1/2")
    s.add_argument("--limit", type=int, help="run at most this many runs")
    s.add_argument("--models", nargs="+", help="only these model ids")
    s.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], help="only these devices")
    s.add_argument("--reps", type=int, help="override protocol.repetitions")
    s.add_argument("--quick", action="store_true",
                   help="smoke test: 1 rep, 1 warm-up, 5 s idle baselines (not for results)")
    s.add_argument("--out", help="output base directory (default: experiment.output_dir)")
    s.add_argument("--download", choices=cache.POLICIES, default="ask",
                   help="models missing locally: ask once before starting (default; 'never' without a "
                        "terminal), never (fail fast, e.g. demos/offline), always")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("eval", help="WER/CER of a session's audio via Whisper (resumable; not measured)")
    s.add_argument("session", help="results/<experiment>/<session> folder")
    s.add_argument("--config", help="take evaluation.asr from this config instead of the session's manifest")
    s.add_argument("--corpus", help="prompt corpus (default: the one recorded in the manifest)")
    s.add_argument("--asr-model", help="e.g. large-v3-turbo, small, or a repo id")
    s.add_argument("--asr-device", choices=["cpu", "cuda"])
    s.add_argument("--asr-precision", choices=["auto", "fp32", "fp16", "bf16"])
    s.add_argument("--asr-venv", help="Python environment with torch + transformers for the ASR worker")
    s.add_argument("--asr-backend", choices=["transformers", "dummy"], help=argparse.SUPPRESS)
    s.add_argument("--force", action="store_true", help="re-evaluate runs that already have a result")
    s.add_argument("--limit", type=int, help="evaluate at most this many runs")
    s.add_argument("--download", choices=cache.POLICIES, default="ask",
                   help="ASR model missing locally: ask (default), never, always")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("report", help="aggregate session(s) into CSV tables, figures and a Markdown report")
    s.add_argument("sessions", nargs="+",
                   help="session folder(s), or folders to search for sessions (e.g. results/mvp-kokoro-en)")
    s.add_argument("--out", default="reports",
                   help="base folder; each report goes to <out>/<name>-<YYYYMMDD-HHMMSS>/ (default: reports)")
    s.add_argument("--flat", action="store_true",
                   help="write straight into --out instead of a new timestamped subfolder")
    s.add_argument("--name", default="mvp", help="file prefix: <name>-results.md, <name>-summary.csv, ...")
    s.add_argument("--title", help="report title (default: '<NAME> results')")
    s.add_argument("--notes", help="Markdown file with your interpretation, included verbatim")
    s.add_argument("--no-plots", action="store_true", help="skip figures")
    s.add_argument("--export-data", metavar="DIR", nargs="?", const="",
                   help="first copy the sessions' light files (scrubbed: no host name, no absolute paths, "
                        "no audio/traces/logs) to DIR/<session> (default DIR: data/ in the report folder), "
                        "and report from that copy")
    s.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
