> [!NOTE]
> Architected and researched by Me, implemented by Claude, inspired by Life.

# tts-energy-omnomnom-research

Research on the energy consumption of local open-source / open-weight TTS models.

See [PLAN.md](PLAN.md) for the research plan, metrics and MVP scope.

## Status

- **Done:** PLAN.md days 2-5 code.
- **Next:** MVP run on the laptop, then `omnomnom report` on it.

## Install

Python 3.10–3.12 required; 3.12 recommended. Kokoro (Day 3) does not support Python 3.13+: kokoro ≥ 0.8.1 declares `Requires-Python <3.13`, and on 3.13 pip falls back to an old kokoro or fails building spaCy.

**PyTorch 2.6 or newer** (`pyproject.toml` requires it). Older PyTorch can run code hidden in a model file even when it is loaded with `weights_only=True` ([CVE-2025-32434](https://nvd.nist.gov/vuln/detail/CVE-2025-32434)). Check with `python -c "import torch; print(torch.__version__)"`. Tested with 2.14.1.

**Pinned versions.** `constraints/main.txt` (main venv) and `constraints/qwen3.txt` (Qwen3 venv) list exact versions of every package, tested together (Python 3.12, torch 2.14.1). Pass them with `-c` as below, so a new release upstream (or a hijacked one) does not change what you run. Leave `-c` out only to try newer versions; how to regenerate the files is written at their top.

**Windows (PowerShell):**

```powershell
git clone https://github.com/hvkat/tts-energy-omnomnom-research.git
cd tts-energy-omnomnom-research
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -c constraints/main.txt -e ".[nvidia,dev]"
# GPU load for the selftest and Kokoro on CUDA. Pick the CUDA 12.x command from pytorch.org, e.g.:
pip install -c constraints/main.txt torch --index-url https://download.pytorch.org/whl/cu126
pip install -c constraints/main.txt -e ".[kokoro]"      # after torch, so pip keeps the CUDA build
pip install -c constraints/main.txt -e ".[asr,piper]"   # Whisper WER/CER evaluation; Piper (shares this venv)
pip install -c constraints/main.txt -e ".[report]"      # figures for omnomnom report (matplotlib)
```

Qwen3-TTS gets **its own venv** (`qwen-tts` pins `transformers`), which `configs/qwen3-tts-en.json` points to as `.venvs/qwen3`:

```powershell
py -3.12 -m venv .venvs\qwen3
.venvs\qwen3\Scripts\python -m pip install -c constraints/qwen3.txt torch --index-url https://download.pytorch.org/whl/cu126
.venvs\qwen3\Scripts\python -m pip install -c constraints/qwen3.txt -e ".[qwen3,nvidia]"
```

**Linux:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -c constraints/main.txt -e ".[nvidia,dev]"
pip install -c constraints/main.txt torch --index-url https://download.pytorch.org/whl/cu126
pip install -c constraints/main.txt -e ".[kokoro]"
pip install -c constraints/main.txt -e ".[asr,piper,report]"
python3 -m venv .venvs/qwen3           # Qwen3-TTS: own venv
.venvs/qwen3/bin/pip install -c constraints/qwen3.txt torch --index-url https://download.pytorch.org/whl/cu126
.venvs/qwen3/bin/pip install -c constraints/qwen3.txt -e ".[qwen3,nvidia]"
# CPU energy (RAPL) is root-only since kernel 5.10. Read the warning below first, then, only for the measurement:
sudo chmod o+r /sys/class/powercap/intel-rapl:*/energy_uj /sys/class/powercap/intel-rapl:*:*/energy_uj
# ...measure..., then close it again (a reboot also does):
sudo chmod o-r /sys/class/powercap/intel-rapl:*/energy_uj /sys/class/powercap/intel-rapl:*:*/energy_uj
```

> [!WARNING]
> **RAPL and security (Linux).** Linux made the CPU energy counters root-only on purpose: any program that can read them often enough can work out secrets the CPU is processing, such as encryption keys ("PLATYPUS", [CVE-2020-8694](https://nvd.nist.gov/vuln/detail/CVE-2020-8694)). `chmod o+r` gives that ability to **every program and user on the machine** until you undo it or reboot. On your own single-user laptop, for the length of a measurement session, the risk is small. Do not do it on a shared machine or a server, and do not make it permanent (udev rule, startup script). Without it, omnomnom still runs; it only skips the RAPL meter and says why (`omnomnom info`).

> [!IMPORTANT]
> **Only run configs you trust.** A config is code: `"venv"` names the Python program each worker starts (any executable path works), and `output_dir`, `model_dir` and the prompt corpus are file paths that are written to or read. Read a config from someone else before you run it, as you would a script.

### Piper on GPU (optional)

Piper on CUDA needs its own venv: `piper-tts` always installs the CPU package `onnxruntime`, which shares a folder with `onnxruntime-gpu`, so the CPU one has to be removed *before* the GPU one goes in. Python 3.11 or 3.12, more than 1 GB of downloads. The pinned `onnxruntime-gpu` 1.32 uses CUDA 13 (NVIDIA driver 580 or newer; `omnomnom info` shows yours). The CUDA libraries come from pip, so neither the CUDA toolkit nor PyTorch is needed. `pip` may warn that `piper-tts` requires `onnxruntime`; that is expected.

```powershell
# Windows
py -3.12 -m venv .venvs\piper-gpu
.venvs\piper-gpu\Scripts\python -m pip install -c constraints/piper-gpu.txt -e ".[piper,nvidia]"
.venvs\piper-gpu\Scripts\python -m pip uninstall -y onnxruntime
.venvs\piper-gpu\Scripts\python -m pip install -c constraints/piper-gpu.txt "onnxruntime-gpu[cuda,cudnn]"
```

```bash
# Linux
python3.12 -m venv .venvs/piper-gpu
.venvs/piper-gpu/bin/python -m pip install -c constraints/piper-gpu.txt -e ".[piper,nvidia]"
.venvs/piper-gpu/bin/python -m pip uninstall -y onnxruntime
.venvs/piper-gpu/bin/python -m pip install -c constraints/piper-gpu.txt "onnxruntime-gpu[cuda,cudnn]"
```

Run it from the main venv, like the others: `omnomnom run configs/piper-gpu-en.json` (or `configs/holiday-piper-gpu-en.json`). If CUDA cannot start, the group is skipped or fails with the reason; it never falls back to the CPU silently.

## Use

```bash
omnomnom info                       # CPU/GPU, driver, power limit, which meters work and why not
omnomnom selftest                   # idle baseline + sleep / CPU / GPU synthetic loads, ~2.5 min
omnomnom selftest --battery         # same, plus whole-system power from the battery (run unplugged)
omnomnom validate configs/mvp.json  # check config + prompt corpus, count runs
omnomnom models                     # models available locally (HF cache or a folder)
omnomnom cache configs/mvp.json     # are this config's models local? --download fetches the rest
omnomnom run configs/mvp.json       # the experiment (see below)
omnomnom eval results/mvp-kokoro-en/<session>   # WER/CER of a session's audio (re-run / resume)
pytest                              # unit tests (no GPU needed)
```

`selftest` writes `results/selftest/<session>/` (`manifest.json`, `runs.jsonl`, `traces/`, `checks.json`) and prints PASS/WARN/FAIL checks:

| Check | Meaning |
|-------|---------|
| `sleep/<domain>` | idle-corrected energy of a sleep is ≈ 0 → idle subtraction works |
| `cpu/…`, `gpu/…` | synthetic load raises power above idle → meter sees the work |
| `gpu/gpu0 counter-vs-power` | NVML energy counter agrees with integrated power samples (< 10 %) |
| `… repeatability` | average power varies < 10 % between repetitions |
| `idle drift/…` | idle power at the end vs. start of the session |

Close other apps, use AC power, and keep the OEM performance mode fixed while measuring.

## Running an experiment

```bash
omnomnom run configs/mvp.json --dry-run                 # matrix: groups, number of runs
omnomnom run configs/mvp.json --quick --limit 10        # smoke test: 1 rep, short baselines, 10 runs
omnomnom run configs/mvp.json                           # MVP: Kokoro, CPU + CUDA, 190 runs
omnomnom run configs/mvp.json --devices cuda            # only one device
omnomnom run configs/mvp.json --resume results/mvp-kokoro-en/<session>   # continue after a crash / Ctrl+C
omnomnom run configs/mvp.json --shard 0/2               # half the runs (other machine: --shard 1/2)
```

### Models: cache, local folders, offline

Nothing is downloaded silently, and measured model loads only read local files (no network at all, so a prepared laptop works offline, e.g. for demos).

```bash
omnomnom models                              # what is in the Hugging Face cache (~/.cache/huggingface/hub)
omnomnom models D:\models                    # model folders under a path (usable as "model_dir")
omnomnom cache configs/mvp.json              # are the config's models available locally? (exit 1 if not)
omnomnom cache configs/mvp.json --download   # download what is missing (Kokoro: ~341 MB incl. spaCy model)
```

`omnomnom run` checks every model *before* the first measurement and, if something is missing, lists it with sizes. `--download ask` (default) asks once; without a terminal it stops instead. `--download never` fails fast (demos, offline); `--download always` downloads without asking.

Weights from a folder instead of the cache: set `"params": {"model_dir": "D:/models/kokoro", ...}` with `config.json`, `kokoro-v1_0.pth` and `voices/<voice>.pt` inside. `omnomnom cache ... --download` fills that folder if it is empty. For Kokoro English the spaCy package `en_core_web_sm` must also be installed; offline, install it from its wheel.

**Pin the model version** with `"revision": "<commit>"` in the model's `params` (and in `evaluation.asr` for Whisper). Without it, a later `--download` takes whatever the model's Hugging Face repository holds that day. Once a model is cached, `omnomnom cache <config>` prints its exact commit (`cached commit: …  (pin it: "revision": "…")`), and `omnomnom models` lists the cached commits of every model, including Whisper.

What happens per **group** (model × device × precision): a worker process starts (`python -m omnomnom.worker`, in the model's `venv` if set), the model is loaded (measured: cold-start time and energy), `warmup_runs` throw-away generations run, then an **idle baseline with the model loaded** (`group_idle_s`). Then all runs of the group in seeded random order, each after a cooldown. Before and after everything there is a session idle baseline with no model loaded (`idle_baseline_s`).

Scenarios: `single` (one prompt per call), `sequence` (N prompts as N calls in one measurement) plus its twin `concat` (the same text in one call), `burst` (N calls of one bucket). Calls shorter than `min_measured_s` are repeated *k* times inside one measurement and divided by *k* (column `k`).

Output, `results/<experiment>/<session>/`:

| File | Content |
|------|---------|
| `runs.jsonl` | **one row per measured run**: ids (model, device, precision, language, scenario, bucket, prompt ids, rep), `t_gen_s`, `t_audio_s`, `rtf`, `energy_j`, `energy_net_j`, `energy_net_by_kind_j` (gpu/cpu/dram), **`j_per_audio_s`**, `j_per_char`, `p_avg_w`, temperatures, throttle flags, peak VRAM/RSS, `n_chunks`, audio peak/RMS, full measurement |
| `loads.jsonl` | model load time and energy per group |
| `summary.json` | medians per model/device/scenario/bucket, plus pooled `wer` / `cer` (also printed at the end) |
| `manifest.json`, `workers/*.json` | runner and worker environments, adapter info (model revision, voice), warm-up times, idle baselines |
| `idle_start.json`, `idle_end.json` | session idle baselines (drift check) |
| `audio/`, `traces/`, `logs/` | WAVs, power/thermal time series, worker stderr |
| `skipped.jsonl` | groups that could not run (e.g. CUDA unavailable) |
| `asr.jsonl` | one row per evaluated run: reference, Whisper transcript, both normalized, `wer`, `cer` and the error counts (see below) |

Net energy is relative to the *loaded-model* idle baseline, so it is the marginal cost of a call; the cost of keeping a model resident is group idle − session idle. Run ids are hashes of the run parameters, which is what makes `--resume` and `--shard` work.

### Intelligibility: WER / CER (Whisper round-trip)

With `"evaluation": {"asr": {"enabled": true, ...}}` (all configs), `omnomnom run` transcribes every saved WAV with Whisper **after** all measurements and the end idle baseline, so ASR never overlaps a measured run and its energy is never counted. The ASR runs in its own worker process (`evaluation.asr.venv`, default: the current interpreter, which needs `torch` + `transformers`: `pip install -e ".[asr]"`).

- Model `large-v3-turbo` → `openai/whisper-large-v3-turbo` (~1.6 GB), fp16 on CUDA, greedy decoding (deterministic). It is part of the cache preflight: `omnomnom cache` / `run` list it with the TTS models, nothing is downloaded mid-run.
- Reference = the prompt text(s) the run spoke (`sequence`/`burst`: all prompts joined), rebuilt from the corpus and checked against the run's character count, so an edited corpus is detected instead of scored.
- Both texts go through **Whisper's `EnglishTextNormalizer`** (Japanese: katakana readings; other languages: `BasicTextNormalizer`), then WER = (S + D + I) / reference words, CER the same over characters. Raw transcripts are kept.
- `summary.json` WER/CER are **pooled** per group (sum of errors / sum of reference words), not means of per-run rates.

```bash
omnomnom eval results/mvp-kokoro-en/<session>                  # evaluate what is missing (resumable)
omnomnom eval <session> --asr-device cpu --asr-model small    # other settings than the config's
omnomnom eval <session> --force                               # redo all (new rows are appended; latest wins)
```

Audio of tiny prompts (XS, ~1 s) is hard for any ASR, so expect noisy WER there; S/M/L are the meaningful buckets.

### Models

| Adapter | Config | Notes |
|---------|--------|-------|
| `kokoro` | `configs/mvp.json` | Kokoro-82M, voice `af_heart`, CPU + CUDA, fp32 |
| `piper` | `configs/piper-en.json` | Piper, voice `en_US-ljspeech-medium` (LJSpeech: public domain; other voices have their own licences), CPU. CUDA: `configs/piper-gpu-en.json` in its own venv (see *Piper on GPU*); `peak_vram_mb` stays empty there. Params: `voice`, `model_dir` (folder with `<voice>.onnx` + `.onnx.json`), `speaker_id`, `length_scale`, `noise_scale`, `noise_w_scale`, `cpu_threads` |
| `qwen3_tts` | `configs/qwen3-tts-en.json` | Qwen3-TTS-12Hz-0.6B-**CustomVoice**, speaker `Ryan`, bf16 on CUDA (fp32 also possible; fp16 CUDA only). Own venv. Sampling is seeded. Params: `repo_id`, `speaker`, `model_dir`, `attn_implementation`, `do_sample`, `max_new_tokens`, `generate_kwargs`. Base (voice cloning) checkpoints are phase 2 |

```bash
omnomnom cache configs/piper-en.json --download        # ~63 MB voice + Whisper
omnomnom run configs/piper-en.json
omnomnom run configs/piper-gpu-en.json                  # same on CUDA, own venv
omnomnom cache configs/qwen3-tts-en.json --download    # ~2.5 GB + Whisper
omnomnom run configs/qwen3-tts-en.json
```

### Languages

| Language | Prompts | Configs |
|----------|---------|---------|
| English | `prompts/v0.jsonl` | `mvp`, `piper-en`, `piper-gpu-en`, `qwen3-tts-en` |
| Japanese | `prompts/v0-ja.jsonl` (parallel to v0) | `kokoro-ja`, `piper-ja`, `piper-gpu-ja`, `qwen3-tts-ja` |

Compare languages by J per audio second, not per character. Why these languages: PLAN.md §7.1.

**Japanese** needs extra packages in the main venv (Kokoro, Piper and the CER evaluation), and in `.venvs/piper-gpu` for Piper on GPU. The Qwen3 venv needs nothing.

```bash
pip install -c constraints/main.txt -e ".[ja]"                       # main venv
<piper-gpu python> -m pip install -c constraints/piper-gpu.txt pyopenjtalk-plus   # only for piper-gpu-ja
```

- Do not install `misaki[ja]` or `pyopenjtalk`: they overwrite `pyopenjtalk-plus` (same module) and need a C++ compiler on Windows.
- There is no WER, because Japanese has no spaces between words. CER compares *readings* in katakana, so "三つ" and "3つ" count as equal. It is not directly comparable with English CER.
- Kokoro would silently cut off long Japanese text; the adapter splits it at sentence ends first (`n_chunks`), and any remaining cut is an error.

**Adding a model:** write `src/omnomnom/workloads/tts/<name>.py` with a `TTSAdapter` subclass (`check`, `prefetch`, `load`, `synthesize` → `Audio`) and register it in `workloads/tts/__init__.py` (or use `"adapter": "package.module:Class"` in the config). Models with conflicting dependencies get their own `venv` in the config; install `omnomnom` there too (`pip install -e .`).

## Reporting

```bash
omnomnom report results/mvp-kokoro-en                       # every session below the folder -> reports/mvp-<timestamp>/
omnomnom report results/mvp-kokoro-en/<session> results/piper-en/<session> --name mvp   # combine sessions
omnomnom report results/mvp-kokoro-en --name mvp --export-data   # also copy scrubbed light files into <report>/data/
omnomnom report reports/mvp-<timestamp>/data --notes reports/mvp-notes.md   # regenerate from the committed copy + your text
```

Each call writes a new folder `reports/<name>-<YYYYMMDD-HHMMSS>/`, so earlier reports are never overwritten (`--flat` writes straight into `--out` instead). Put `--export-data` last, or give it a folder (`--export-data DIR`), so it does not take a session path as its value.

| Output | Content |
|--------|---------|
| `<report>/<name>-results.md` | the report: headline J/s_audio and RTF per setup × bucket (median [q1–q3]), WER/CER, auto-generated observations, all groups, sequence vs. concat, cold start, idle and keep-loaded power, thermal, cost/CO2 (if `derived` is set in the config), hardware, **data quality** warnings, caveats |
| `<report>/<name>-summary.csv` | one row per group (machine, model, device, precision, language, scenario, bucket): `n`, errors, median / q1 / q3 of every metric, pooled WER/CER |
| `<report>/<name>-runs.csv` | one row per run, raw values (no nested measurement) |
| `<report>/figures/<name>-*.png` | J/s_audio and RTF by bucket (log scale, one panel per device, one colour per model), energy vs. audio length, energy split GPU/CPU/DRAM, WER, temperature over the session |

The report is regenerated from data, so do not edit it; put your interpretation in a Markdown file and pass `--notes` (included under *Interpretation*). **1 J/s_audio = 1 Wh per hour of speech** (J/s = W). Sessions from different machines are kept apart (a `machine` key from OS, CPU and GPU in the manifest). `--export-data` copies only `manifest`, `runs`, `asr`, `loads`, `skipped`, idle and worker files into `<report>/data/<session>/` (or `DIR/<session>/`), removes the host name, the user name and the home folder, and shortens absolute paths (which contain the user name) to their file name, also inside error messages and tracebacks; audio, traces and logs stay local. The same scrubbing is applied to `<name>-results.md` and the CSVs. Still skim the exported files once before you publish them. See [reports/README.md](reports/README.md).

## Using the profiler in Python

```python
from omnomnom.meters import open_meters
from omnomnom.profiler import Profiler

meters, skipped = open_meters(["nvml", "rapl", "psutil"])  # unavailable meters are skipped, with a reason
prof = Profiler(meters, sampling_hz=20)
idle = prof.measure_idle(60)
with prof.measure("my-call", idle=idle) as h:
    do_work()
m = h.result
print(m.total(net=True), m.domains["gpu0"].energy_j, m.thermal)
```

## Layout

```
src/omnomnom/
  meters/      nvml.py rapl.py battery.py psutil_meter.py   (energy + telemetry backends)
  profiler/    core.py   (sampling threads, counter/integration, idle correction, thermal flags)
  workloads/tts/  base.py (adapter interface) kokoro_adapter.py piper_adapter.py qwen3_tts_adapter.py dummy.py
  evaluators/  asr.py (Whisper backend)  asr_worker.py (ASR worker process)  text.py (WER/CER)
  runner/      plan.py (matrix, run ids, order, shards)  client.py (worker pipe)  run.py (protocol, rows, summary)
  runner/cache.py  (pre-run check of local model files, download policy)
  runner/evaluate.py  (WER/CER of a session: omnomnom eval)
  reporting/   load.py aggregate.py (medians, IQR, views) plots.py markdown.py export.py  (omnomnom report)
  japanese.py  (text splitting, readings for CER, package check)
  worker.py    (JSON-lines worker process: loads one adapter, measures each call)
  models_list.py   (omnomnom models: scan HF cache / folders)
  schemas/     config.schema.json
  config.py env.py results.py prompts.py audio.py synthetic.py cli.py _exe.py
configs/mvp.json  configs/piper-en.json  configs/piper-gpu-en.json  configs/qwen3-tts-en.json  configs/holiday-*.json  configs/*-ja.json
constraints/main.txt  constraints/qwen3.txt  constraints/piper-gpu.txt   (pinned package versions, pip install -c)
prompts/v0.jsonl  prompts/v0-ja.jsonl   (EN and JA corpus, see prompts/README.md)
reports/   (generated reports, figures, curated data; see reports/README.md)
tests/
```

## License and citation

Code: [MIT](LICENSE). Prompt corpora: CC0-1.0 (see `prompts/README.md`). Reports and data in `reports/`: CC-BY-4.0 (see `reports/README.md`). Model weights and voices keep their own licences (see PLAN.md §5.2).

Optional dependencies under other licences: `piper-tts` (Piper) and the espeak-ng phonemizer used by Kokoro's G2P (`phonemizer-fork`, `espeakng-loader`) are **GPL-3.0**. This repository does not include or distribute them, so its own code stays MIT; whoever *distributes* a bundle that contains them (an installer, a Docker image, a packaged app) must follow the GPL for that bundle. Qwen3-TTS (`qwen-tts`) and Kokoro (`kokoro`, `misaki`) are Apache-2.0.

To cite this work, use [CITATION.cff](CITATION.cff) ("Cite this repository" on GitHub).
