"""Synthetic sessions in the exact on-disk format of ``omnomnom run``, for reporting tests.

Numbers are invented (plausible orders of magnitude only). Never use them as results.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# model -> device -> (fixed overhead s, s of compute per audio s, net GPU W, net CPU W, VRAM MB, WER)
MODELS = {
    "kokoro-82m-af_heart": {"cuda": (0.04, 0.025, 38.0, 9.0, 620, 0.02), "cpu": (0.08, 0.35, 0.0, 30.0, None, 0.02)},
    "piper-en-ljspeech": {"cpu": (0.02, 0.06, 0.0, 22.0, None, 0.04)},
    "qwen3-tts-0.6b": {"cuda": (0.35, 0.9, 55.0, 14.0, 3900, 0.03)},
}
CHARS_PER_AUDIO_S = 15.0


def _corpus():
    rows = [json.loads(l) for l in (ROOT / "prompts" / "v0.jsonl").read_text("utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows}


def _measurement(label, t0, dur, gpu_j, cpu_j, gpu_idle, cpu_idle, temp, throttled=False):
    doms = {}
    if gpu_j is not None:
        doms["gpu0"] = {"kind": "gpu", "energy_j": gpu_j + gpu_idle * dur, "method": "counter",
                        "energy_integrated_j": None, "avg_power_w": None, "peak_power_w": None,
                        "idle_power_w": gpu_idle, "net_energy_j": gpu_j}
    doms["rapl.package-0"] = {"kind": "cpu", "energy_j": cpu_j + cpu_idle * dur, "method": "counter",
                              "energy_integrated_j": None, "avg_power_w": None, "peak_power_w": None,
                              "idle_power_w": cpu_idle, "net_energy_j": cpu_j}
    tot = sum(d["energy_j"] for d in doms.values())
    net = sum(d["net_energy_j"] for d in doms.values())
    return {"label": label, "t_start_unix": t0, "duration_s": dur, "energy_total_j": tot,
            "energy_total_net_j": net, "domains": doms,
            "telemetry": {"gpu0.temp_c": {"start": temp - 2, "max": temp, "mean": temp - 1}} if gpu_j is not None else {},
            "thermal": {"gpu0": {"thermal_throttled": throttled, "power_capped": False, "clock_reasons": []}},
            "meta": {}}


def make_session(base: Path, *, name: str = "20261211-120000-abcd", models=None, reps: int = 3,
                 seed: int = 1, with_asr: bool = True, with_errors: bool = True, quick: bool = False,
                 os_name: str = "Linux", rapl: bool = True, derived: dict | None = None) -> Path:
    rnd = random.Random(seed)
    corpus = _corpus()
    models = models or MODELS
    s = Path(base) / name
    (s / "workers").mkdir(parents=True, exist_ok=True)
    gpu_idle, cpu_idle = 6.0, (4.0 if rapl else 0.0)
    man = {
        "schema_version": "0.1", "created_iso": "2026-12-11T12:00:00+0100",
        "host": {"hostname": "my-laptop", "os": os_name, "os_release": "6.8", "machine": "x86_64",
                 "cpu_name": "Intel(R) Core(TM) i7-11800H"},
        "python": {"version": "3.12.3", "executable": "/home/someone/.venv/bin/python"},
        "torch": {"version": "2.5", "cuda_available": True, "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU"},
        "power": {"ac_plugged": True, "platform_profile": "performance"},
        "git": {"commit": "0123456789abcdef", "dirty": False},
        "meters": {"active": {"nvml": {"devices": {"gpu0": {"name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                                                              "power_limit_enforced_w": 80.0}}},
                              **({"rapl": {}} if rapl else {}), "psutil": {"ram_total_mb": 32768}},
                   "skipped": {} if rapl else {"rapl": "Windows: no RAPL access"}},
        "config": {"experiment": {"name": "mvp-kokoro-en"},
                   "protocol": {"repetitions": reps, "warmup_runs": 3, "idle_baseline_s": 60, "group_idle_s": 30},
                   "evaluation": {"asr": {"enabled": with_asr}},
                   "derived": derived or {"electricity_price_pln_per_kwh": None, "grid_kgco2e_per_kwh": None}},
        "config_hash": "abc", "corpus": {"path": str(ROOT / "prompts" / "v0.jsonl"), "n_prompts": len(corpus)},
        "cli": {"quick": quick, "limit": None},
    }
    (s / "manifest.json").write_text(json.dumps(man), "utf-8")
    pw = {"gpu0": gpu_idle, **({"rapl.package-0": cpu_idle} if rapl else {})}
    (s / "idle_start.json").write_text(json.dumps({"duration_s": 60, "power_w": pw}), "utf-8")
    (s / "idle_end.json").write_text(json.dumps({"duration_s": 60, "power_w": {k: v * 1.1 for k, v in pw.items()}}), "utf-8")

    by_bucket: dict[str, list[str]] = {}
    for pid, p in corpus.items():
        by_bucket.setdefault(p["bucket"], []).append(pid)
    t = 1_765_450_000.0
    temp = 50.0
    runs, asr, loads = [], [], []
    for model, devs in models.items():
        for dev, (oh, cps, pg, pc, vram, wer) in devs.items():
            group = f"{model}.{dev}.fp32"
            (s / "workers" / f"{group}.json").write_text(json.dumps(
                {"group": group, "group_idle": {"power_w": {"gpu0": gpu_idle + (3 if dev == "cuda" else 0.3),
                                                            **({"rapl.package-0": cpu_idle + 0.5} if rapl else {})}}}),
                "utf-8")
            loads.append({"model_id": model, "device": dev, "precision": "fp32", "t_load_s": 2 + 10 * oh,
                          "energy_j": 40 + 200 * oh, "prefetch_s": 0.5, "peak_vram_mb": vram})
            specs = []
            for b in ("xs", "s", "m", "l"):
                for pid in by_bucket[b][:3]:
                    specs.append(("single", b, [pid]))
            seq = by_bucket["s"][:10]
            specs += [("sequence", "s", seq), ("concat", "s", seq)]
            for rep in range(reps):
                for scen, b, pids in specs:
                    texts = [corpus[p]["text"] for p in pids]
                    chars = sum(len(x) for x in texts)
                    calls = len(pids) if scen == "sequence" else 1
                    t_audio = chars / CHARS_PER_AUDIO_S * rnd.uniform(0.95, 1.05)
                    t_gen = (oh * calls + cps * t_audio) * rnd.uniform(0.93, 1.07)
                    gpu_j = pg * t_gen * rnd.uniform(0.95, 1.05) if dev == "cuda" else (0.4 * t_gen)
                    cpu_j = pc * t_gen * rnd.uniform(0.95, 1.05) if rapl else 0.0
                    temp = min(74.0, temp + (0.05 if dev == "cuda" else 0.01) * t_gen) - 0.02
                    label = f"{model}.{dev}.{scen}.{'-'.join(pids)[:24]}.r{rep}"
                    rid = hashlib.sha1(label.encode()).hexdigest()[:12]
                    common = {"run_id": rid, "label": label, "experiment": "mvp-kokoro-en", "session": name,
                              "model_id": model, "adapter": model.split("-")[0], "device": dev, "precision": "fp32",
                              "language": "en", "scenario": scen, "bucket": b, "prompt_ids": pids, "rep": rep,
                              "n_calls": calls, "chars": chars, "words": sum(len(x.split()) for x in texts)}
                    t += t_gen + 3
                    if with_errors and rep == 0 and scen == "single" and pids[0] == by_bucket["xs"][0] and dev == "cpu" \
                            and model.startswith("piper"):
                        runs.append({**common, "status": "error", "error": "synthetic failure", "t_start_unix": t})
                        continue
                    m = _measurement(label, t, t_gen, gpu_j, cpu_j, gpu_idle, cpu_idle, temp,
                                     throttled=temp > 79)
                    e, en = m["energy_total_j"], m["energy_total_net_j"]
                    runs.append({**common, "status": "ok", "k": 1, "t_start_unix": t, "t_gen_s": t_gen,
                                 "t_audio_s": t_audio, "rtf": t_gen / t_audio, "energy_j": e, "energy_net_j": en,
                                 "energy_by_kind_j": {"gpu": gpu_j + gpu_idle * t_gen, "cpu": cpu_j + cpu_idle * t_gen},
                                 "energy_net_by_kind_j": {"gpu": gpu_j, **({"cpu": cpu_j} if rapl else {})},
                                 "j_per_audio_s": en / t_audio, "j_per_audio_s_gross": e / t_audio,
                                 "j_per_char": en / chars, "p_avg_w": e / t_gen,
                                 "gpu_temp_start_c": temp - 2, "gpu_temp_max_c": temp, "cpu_temp_max_c": 60 + pc / 3,
                                 "thermal_throttled": temp > 79, "power_capped": False, "peak_vram_mb": vram,
                                 "peak_rss_mb": 900.0, "n_chunks": 1, "sample_rate": 24000,
                                 "audio_path": f"audio/{label}.wav" if rep == 0 else None, "measurement": m})
                    if with_asr and rep == 0:
                        words = common["words"]
                        errs = round(words * wer * rnd.uniform(0.5, 1.5))
                        asr.append({"run_id": rid, "label": label, "status": "ok", "asr_model": "openai/whisper-large-v3-turbo",
                                    "wer": errs / words, "cer": errs / words / 3, "word_errors": errs,
                                    "ref_words": words, "char_errors": round(errs * 1.5), "ref_chars": chars})
    rnd.shuffle(runs)
    runs.sort(key=lambda r: r["t_start_unix"])
    (s / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in runs) + "\n", "utf-8")
    if asr:
        (s / "asr.jsonl").write_text("\n".join(json.dumps(r) for r in asr) + "\n", "utf-8")
    (s / "loads.jsonl").write_text("\n".join(json.dumps(r) for r in loads) + "\n", "utf-8")
    (s / "skipped.jsonl").write_text(json.dumps({"group": "piper-en-ljspeech.cuda.fp32", "failed": False,
                                                 "reason": "onnxruntime-gpu not installed", "n_runs": 0}) + "\n", "utf-8")
    return s
