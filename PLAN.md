# Research Plan: Energy Consumption of Local Open TTS Models

> Status: **draft v0.2** (2026-12-07).
> This week's goal (by Fri 2026-12-11): a working **measurement tool** + **preliminary results summarized in Markdown in this repo**. Minimum: **1 model × 1 language**, measured properly. Everything else is incremental.

## 1. Goal

Measure and compare the **energy, power, time and thermal cost of running open-source / open-weight text-to-speech (TTS) models locally**, and relate it to **output quality**. Compare across:

- models (architecture families: autoregressive/LLM-based, non-autoregressive (VITS-like), diffusion / flow-matching; sizes),
- hardware (GPU vs CPU; later NPU, rented GPUs, HPC),
- numeric precision (fp32, fp16/bf16, int8, int4),
- prompt length and structure (one long text vs. many short ones),
- languages (EN, PL, JA, ZH, more later).

Long-term, the measurement part should become a **standalone, reusable Python energy profiler** (see §8), with TTS as the first workload.

### Research questions

| # | Question | Phase |
|---|----------|-------|
| RQ1 | How much energy does a model use per second of generated audio (J/s_audio)? | MVP |
| RQ2 | How do energy and latency scale with input length? Is there a fixed per-call overhead? | MVP |
| RQ3 | GPU vs CPU: which is more energy-efficient, and is there a break-even point? | MVP (if time) |
| RQ4 | Does language affect energy and quality? | MVP: 1–2 langs; later all |
| RQ5 | Many short prompts vs. one concatenated prompt: how big is the overhead? | MVP (if time) |
| RQ6 | Energy vs. quality trade-off (intelligibility via ASR, naturalness) | WER/CER in MVP |
| RQ7 | Precision (fp32 → int4): energy saved vs. quality lost | phase 2 |
| RQ8 | Diffusion / flow models: energy vs. number of sampling steps vs. quality | phase 2 |
| RQ9 | Thermal behaviour: does sustained generation on a laptop throttle and change J/s_audio over time? | phase 2 |
| RQ10 | Cost of keeping a model loaded ("warm") vs. load-on-demand | phase 2 |
| RQ11 | Streaming: time-to-first-audio and its energy | phase 3 |
| RQ12 | Same workload on other hardware (rented GPUs, NPU, HPC) | phase 3 |

## 2. Hardware and OS

| Device | Role | Energy source |
|--------|------|---------------|
| **NVIDIA RTX 3060 Laptop GPU** (Ampere, 6 GB VRAM) | main GPU target | NVML (energy counter + power sampling); works on Windows and Linux |
| **Intel Core i5 11th gen** (laptop; exact model TBD, check with `wmic cpu get name` or Settings → System → About) | CPU-only target + host CPU during GPU runs | Intel RAPL (Linux); limited on Windows (see below) |
| **Laptop battery** | whole-system estimate (no wall meter available) | discharge rate while unplugged (Linux `/sys/class/power_supply/BAT*/power_now` or `energy_now`; Windows WMI `BatteryStatus.DischargeRate`) |

Out of scope: GeForce 840M and Core i7 4th gen.

### Laptop-specific notes

- The laptop RTX 3060 TGP varies by OEM (roughly 60–130 W) and by power mode. **Record the power limit** (NVML `nvmlDeviceGetEnforcedPowerLimit`) and the OEM performance mode in every run.
- On hybrid graphics (Optimus) the dGPU can sleep when idle. The first call may include a wake-up, so idle baseline and warm-up handling matter.
- Use **AC power, battery fully charged** for the main experiments, so that charging does not interfere and the GPU is not limited by battery policy.
- The **battery mode** (unplugged) experiment is a separate scenario. It is both a whole-system measurement and a real use case ("how much speech per % of battery").
- Use a fixed OS power plan / performance mode and log it.

### OS strategy

| | Windows Home | Linux (dual boot) |
|---|---|---|
| GPU energy (NVML) | ✅ | ✅ |
| CPU energy (RAPL) | ⚠️ only via third-party driver (e.g. LibreHardwareMonitor); fragile | ✅ `/sys/class/powercap/intel-rapl` (needs read permission) |
| Battery discharge | ✅ WMI | ✅ sysfs |
| Clock locking, power limits | partial | ✅ |
| HPC / rented-GPU parity | ❌ | ✅ same as clusters |

**Decision:** the tool must run on **both**. Meters report whether they are available, and missing ones are skipped and logged. Development and first results can start on **Windows (GPU-only + battery)**. The **reference measurements** should come from **Linux** (recommend Ubuntu 24.04 LTS dual boot; watch out for Secure Boot + NVIDIA driver signing). *Windows vs. Linux on identical hardware* is a small extra finding in itself.

## 3. Metrics

### 3.1 Energy and performance (primary)

| Metric | Unit | Definition / how |
|--------|------|------------------|
| **E_gpu** | J | NVML total-energy counter difference (mJ) around the call. Fallback: integrate sampled power if the counter is unsupported (to verify on the laptop GPU) |
| **E_cpu** | J | RAPL package (+ DRAM if exposed) counter difference; handle wrap-around |
| **E_sys** | J | battery discharge integration (battery scenario only) |
| **E_net** | J | E_measured − P_idle × t, i.e. energy above idle baseline, the energy *caused* by TTS |
| **t_gen** | s | wall-clock synthesis time, model already loaded, with `cuda.synchronize()` |
| **t_audio** | s | duration of generated audio |
| **RTF** | – | t_gen / t_audio (< 1 means faster than real time) |
| **J per audio second** | J/s | E_net / t_audio: **headline metric**, comparable across languages and models |
| J per character | J/char | secondary; characters are not comparable across PL/JA/ZH |
| P_avg, P_peak | W | from power sampled at ~10–20 Hz |
| Model load time and energy | s, J | cold start, measured separately |
| TTFA | s | time to first audio chunk, for streaming models (phase 3) |

### 3.2 Resources

Peak VRAM (`torch.cuda.max_memory_allocated` + NVML), peak RAM (RSS, `psutil`), GPU/CPU utilization (sampled).

### 3.3 Thermal state: yes, it makes sense (especially on a laptop)

Thermal state is primarily a **covariate / validity check**, and secondarily an experiment.

| Signal | Source |
|--------|--------|
| GPU temperature | NVML |
| GPU SM / memory clocks | NVML |
| **GPU throttle reasons** (bitmask: thermal, power cap, …) | NVML `nvmlDeviceGetCurrentClocksEventReasons` (formerly `...ThrottleReasons`) |
| GPU power limit (enforced) | NVML |
| CPU package temperature, frequency | Linux `hwmon`/`coretemp` + `/proc/cpuinfo` or `psutil`; Windows limited |
| Fan speed | NVML (if exposed on laptop), otherwise skip |

Why it matters:
- A laptop that heats up **throttles**, so the same job gets slower and its energy profile changes. Silicon leakage power also rises with temperature. Without logging this, repetitions can drift and we would not know why.
- Each run is tagged with start/end temperatures and whether throttling occurred. Optionally runs only start when the GPU is below a threshold temperature (configurable cool-down).
- **Experiment (phase 2, RQ9):** a sustained "audiobook" job of 20–30 min. Plot J/s_audio, RTF, clocks and temperature over time, comparing cold and heat-soaked states.

### 3.4 Output quality

| Metric | How | Phase |
|--------|-----|-------|
| **WER / CER** | ASR round-trip with Whisper (large-v3 / turbo): transcribe the output and compare with input text after text normalization. CER for JA/ZH. ASR energy is **not** counted. | MVP |
| Naturalness (predicted MOS) | UTMOS or similar (mainly reliable for EN) | phase 2 |
| Speaker similarity | voice-cloning models only | phase 3 |

### 3.5 Derived, human-readable

Wh per hour of audio · cost (configurable electricity price, PLN/kWh) · CO₂e (configurable grid emission factor for Poland; look up a current source) · **efficiency frontier** plot (WER vs. J/s_audio, showing Pareto-optimal setups).

## 4. Measurement protocol

1. **Environment manifest** saved with every session: OS, driver, CUDA, Python, library and model versions, git commit, config hash, power mode, power limit, CPU/GPU names.
2. **Idle baseline:** 60 s idle (all available meters) at session start and end, to detect drift.
3. **Model load** measured separately.
4. **Warm-up:** 3 throw-away generations.
5. **Measured runs:** N = 5 repetitions (MVP), 10 later. Report median + IQR, and keep raw values.
6. **Randomized order**, cool-down between runs (time-based or temperature-based).
7. **Fixed seeds**, fixed voice/speaker per model × language.
8. **Save all audio** + raw power/thermal traces.
9. For tiny prompts (< ~100 ms), also measure a batch of K calls and divide, because NVML power readings are window-averaged.

Known pitfalls: RAPL measures the whole package (so keep the system quiet and subtract idle); character count ≠ speech amount (normalize by audio seconds); some models chunk long text internally (log chunk counts); background Windows tasks (updates, indexing, antivirus) add noise.

## 5. Models

### 5.1 Candidates (licenses checked 2026-12-07)

All licenses below allow **non-commercial research**. This is a summary, not legal advice, so re-check before publishing.

| Model | Family | Size | Languages | License | Research OK? | Phase |
|-------|--------|------|-----------|---------|--------------|-------|
| **Piper** (OHF-Voice/piper1-gpl) | VITS, ONNX | ~15–60 M | many incl. **PL**, EN, ZH | code **GPL-3.0** (moved from MIT when rhasspy/piper was archived in Oct 2025); **each voice has its own license**, depending on its dataset | ✅ (check each voice) | **MVP** |
| **Chatterbox Multilingual** (Resemble AI) | LLM-based (AR), cloning | ~0.5 B | 23 incl. **PL**, EN, JA, ZH | **MIT**; outputs carry a PerTh watermark | ✅ | MVP stretch |
| **Kokoro-82M** | StyleTTS2-like | 82 M | EN (US/UK), FR, HI, ES, IT, PT-BR; JA, ZH listed in v1.0 (re-check); **no PL** | **Apache-2.0** (espeak-ng phonemizer is GPL) | ✅ | MVP stretch |
| **XTTS-v2** (Coqui; maintained fork idiap/coqui-ai-TTS) | AR (GPT) + vocoder, cloning | ~0.5 B | 17 incl. PL, EN, JA, ZH | **Coqui Public Model License 1.0** (non-commercial). Explicitly allows "personal research, experiment, and testing for the benefit of public knowledge". ⚠️ Excludes revenue-generating use, **including projects directly funded by government grants**. Coqui (the company) is shut down, so the license is in limbo but unchanged. | ✅ (⚠️ if grant-funded later) | phase 2 |
| **Grad-TTS** (huawei-noah/Speech-Backbones) | **diffusion** | ~15 M | **EN only** (checkpoints: LJSpeech, LibriTTS) | **MIT** (verified LICENSE file) | ✅ | phase 2 (diffusion steps) |
| **Matcha-TTS** | **flow matching** (OT-CFM), successor-style to Grad-TTS | ~18 M | EN (LJSpeech, VCTK checkpoints) | MIT (per mirrors; re-check official LICENSE) | ✅ | phase 2 (diffusion steps) |
| **F5-TTS** | **flow matching** (DiT), cloning | ~0.3 B | EN, ZH (+ community fine-tunes incl. PL) | code MIT, **weights CC-BY-NC-4.0** (Emilia dataset) | ✅ | phase 2 |
| MMS-TTS (Meta) | VITS, 1 model/language | small | 1000+ incl. PL | **CC-BY-NC-4.0** | ✅ | phase 2 (long-tail languages) |
| MeloTTS | VITS-based | small | EN, ES, FR, ZH, JA, KO | MIT (re-check) | ✅ | candidate |
| CosyVoice 2, Fish Speech/OpenAudio, Parler-TTS, Bark, Orpheus, Sesame CSM, Dia, Spark-TTS, Zonos, Higgs Audio, IndexTTS, VibeVoice, Qwen-TTS… | mostly LLM-based | 0.5–3 B+ | various | various (several NC) | check individually | phase 3: pick 1–2 big ones; mind 6 GB VRAM |

Note on VRAM: the laptop GPU has **6 GB**, so larger LLM-based TTS models may only fit with fp16/int8, which ties in naturally with RQ7.

### 5.2 MVP selection

- **MVP minimum: Piper, Polish voice**, on **CPU and GPU** (onnxruntime / onnxruntime-gpu). Tiny, easy to install on Windows and Linux, supports PL. Add an EN voice as a second language almost for free.
- **Stretch 1: Chatterbox Multilingual** (PL + EN, GPU). A big LLM-based model, giving the "small vs. big" contrast.
- **Stretch 2: Kokoro-82M** (EN + JA/ZH).

### 5.3 Diffusion / flow-matching models: worth adding (phase 2)

Diffusion models have an explicit **knob: number of sampling steps (NFE)**. Energy should scale roughly linearly with steps while quality saturates, which makes it a clean, publishable **energy–quality curve** (RQ8).
- **Grad-TTS:** the classic diffusion TTS, MIT-licensed, tiny, but EN only and from 2021. Good as a historical reference.
- **Matcha-TTS:** the same idea with flow matching, fewer steps needed. Grad-TTS vs. Matcha at equal quality is a nice comparison.
- **F5-TTS:** a modern, larger flow-matching model with an NFE parameter.
- Sweep e.g. steps ∈ {2, 4, 8, 16, 32, 64(, 100)}, then plot J/s_audio and WER/MOS against steps.

## 6. Precision / quantization (phase 2, RQ7)

Precision is a **first-class experiment dimension** in the config.

| Precision | GPU (Ampere) | CPU (11th gen: AVX-512 + VNNI) | Typical tooling |
|-----------|--------------|-------------------------------|-----------------|
| fp32 | ✅ baseline | ✅ baseline | – |
| fp16 / bf16 | ✅ tensor cores (both) | ❌ no native bf16 → not meaningful | `model.half()`, `torch.autocast` |
| int8 | ✅ | ✅ VNNI accelerates int8 | ONNX Runtime dynamic quantization (Piper, Kokoro ONNX), bitsandbytes / torchao (PyTorch) |
| int4 | ✅ weight-only | limited | bitsandbytes NF4, torchao, GGUF-style runtimes for LLM-based TTS |

Expectations to test:
- For **tiny models** (Piper, Kokoro) quantization may save little, because overhead dominates.
- For **LLM-based TTS** (Chatterbox, XTTS, Orpheus…) int8/int4 should reduce memory and possibly energy.
- **Weight-only int4 can cost *more* energy per output** due to dequantization overhead, which would be an interesting finding if it happens.
- Quality is always checked via WER (and MOS in phase 2). Precision that breaks intelligibility is not a saving.

Not every model supports every precision. The adapter declares what it supports, and the runner skips and logs unsupported combinations.

## 7. Prompt corpus

| Bucket | Size (EN reference) | Represents |
|--------|--------------------|------------|
| XS | 1–3 words | notification, UI feedback |
| S | one sentence (~60–120 chars) | assistant reply |
| M | paragraph (~400–600 chars) | message / snippet |
| L | ~2 000 chars | article section |
| XL (phase 2) | ~10 000+ chars | audiobook chapter, also used for the thermal experiment |

**Structure scenarios:** `single` (one prompt), `sequence` (N short prompts with the same total text as a long one), `burst` (many XS, e.g. 50 notifications).

**Languages:** MVP: PL (+ EN). Then JA, ZH, then e.g. DE/ES/FR and a lower-resource language (UK, CS).
**Source:** parallel text (FLORES-200, CC-BY-SA) for equivalent content across languages; public-domain books (Wolne Lektury for PL, Project Gutenberg) for L/XL.
**Format:** `prompts/*.jsonl` with `id, lang, bucket, text, chars, words, source`, versioned in git.

## 8. Tool architecture (designed to grow into a profiler)

### 8.1 Principles

- **Everything parameterized through a config file (JSON**, validated against a schema). No hard-coded models, paths or settings.
- **Workload-agnostic core:** the energy-measurement layer knows nothing about TTS. TTS is just the first "workload" plugin; later ASR, LLMs, anything.
- **Pluggable backends** for meters (hardware) and adapters (models).
- **Headless, reproducible, resumable** so the same tool runs on a laptop, a rented GPU or an HPC cluster.

### 8.2 Layers

```
omnomnom (python package)
├── meters/        # energy & telemetry backends. Interface: available(), start(), stop() -> Reading, sample()
│                  #   MVP: nvml, rapl (linux), battery (linux/windows), psutil
│                  #   later: libre_hw_monitor (windows), dcgm, amdsmi/rocm-smi, intel npu/xpu, apple powermetrics,
│                  #          jetson tegrastats, slurm/IPMI/Redfish node energy
├── profiler/      # generic core: `with Profiler(meters) as p: ...` or @profile_energy decorator
│                  #   → Measurement(energy per domain, duration, power/thermal traces, idle-corrected values)
│                  #   ← this is the part that can become a standalone "python energy profiler"
├── workloads/
│   └── tts/       # adapters: one small file per model. Interface: load(cfg), synthesize(text, lang) -> Audio,
│                  #   supported_languages, supported_devices, supported_precisions, sample_rate
├── runner/        # reads config, expands the experiment matrix, randomizes, runs, resumes, shards
├── evaluators/    # whisper WER/CER, MOS predictor
└── reporting/     # aggregation, plots, auto-generated Markdown summary
```

### 8.3 Process isolation

TTS models often have **conflicting dependencies**, so each model gets its own virtual environment. The runner starts a **worker process** in that venv (`python -m omnomnom.worker --adapter piper`) and talks to it over JSON lines on stdin/stdout. The worker wraps each `synthesize` call with the profiler. The core package stays lightweight, so it can be installed in every venv. The same mechanism later maps onto containers (Docker / Apptainer for HPC).

### 8.4 Output data (built for aggregation across machines)

- `results/<experiment>/<session>/manifest.json`: environment, hardware fingerprint, config copy + hash, git commit, schema version.
- `runs.jsonl` (→ Parquet): **one row per measured run** (tidy format): ids for model, device, precision, language, prompt, scenario, repetition, plus all metrics.
- `traces/`: raw power/thermal time series. `audio/`: generated WAVs (git-ignored).
- Each run has a deterministic **run-id** (hash of its parameters), which lets the runner skip completed runs after a crash (**resume**) and split the matrix across machines (`--shard i/n`), as needed for HPC/cloud.

### 8.5 Example config (draft)

```json
{
  "schema_version": "0.1",
  "experiment": { "name": "mvp-piper-pl", "output_dir": "results/mvp-piper-pl", "seed": 1234 },
  "protocol": {
    "repetitions": 5, "warmup_runs": 3, "idle_baseline_s": 60,
    "cooldown": { "mode": "time", "seconds": 3, "max_gpu_temp_c": null },
    "randomize_order": true, "sampling_hz": 20
  },
  "meters": ["nvml", "rapl", "psutil"],
  "models": [
    {
      "id": "piper-pl-gosia",
      "adapter": "piper",
      "venv": ".venvs/piper",
      "params": { "voice": "pl_PL-gosia-medium" },
      "devices": ["cpu", "cuda"],
      "precisions": ["fp32"],
      "languages": ["pl"]
    }
  ],
  "prompts": { "corpus": "prompts/v0.jsonl", "languages": ["pl"], "buckets": ["xs", "s", "m", "l"] },
  "scenarios": [
    { "type": "single" },
    { "type": "sequence", "bucket": "s", "n": 10 }
  ],
  "evaluation": { "asr": { "enabled": true, "model": "large-v3-turbo", "device": "cuda" } },
  "derived": { "electricity_price_pln_per_kwh": null, "grid_kgco2e_per_kwh": null }
}
```

(Voice name is an example; pick an actual Piper PL voice and check its license.)

## 9. Schedule this week

| Day | Deliverable |
|-----|-------------|
| **Mon 12-07** | Plan (this doc); decisions on scope |
| **Tue 12-08** | Repo skeleton, config schema, `meters` (NVML + psutil first; RAPL + battery next) + `profiler`, **validated with a synthetic GPU/CPU load**. Works on Windows. |
| **Wed 12-09** | Piper adapter + worker + runner; prompt corpus v0 (PL, EN); first `runs.jsonl` |
| **Thu 12-10** | MVP run on the laptop; Whisper WER/CER; (stretch: Chatterbox) |
| **Fri 12-11** | Aggregation + plots + **`reports/mvp-results.md`** with preliminary findings and caveats |

**MVP done =** one command (`omnomnom run configs/mvp.json`) produces raw results + a Markdown summary for ≥ 1 model × ≥ 1 language × 4 length buckets, with idle-corrected energy, RTF, thermal log and WER/CER.

## 10. Practical use cases (framing for conclusions)

1. **Audiobook / long-form narration:** Wh and PLN per hour of audio; time and cost for a 10-hour book; thermal throttling on a laptop.
2. **Voice assistant / smart home** (e.g. Home Assistant): short replies, latency matters; is a small CPU model enough?
3. **Accessibility / screen reader:** bursts of tiny prompts, where per-call overhead dominates.
4. **Laptop on battery:** minutes of speech per 1 % of battery.
5. **Always-on local server:** cost of keeping a model in VRAM 24/7 vs. loading on demand.
6. **Non-English users:** do PL/JA/ZH speakers pay more energy or get worse quality? A fairness angle.
7. **Games / NPC dialogue:** many short lines, pre-generation vs. real-time.
8. **"Green settings" guide:** precision, diffusion steps, GPU power limit (`nvidia-smi -pl`, Linux): how much can be saved at equal quality.
9. **Hardware buying advice (phase 3):** same benchmark on rented GPUs / NPU / HPC gives J/s_audio per device.
10. *(optional)* **Local vs. cloud:** comparison with published cloud estimates, clearly labeled as an estimate.

## 11. Open items

- [ ] Exact i5 model (likely an H-series in an RTX 3060 laptop, but check).
- [ ] Does the laptop GPU expose the NVML total-energy counter? (Check on day 1; fallback = integrate power samples.)
- [ ] Linux dual boot: when? (Windows is fine for first development and GPU-only measurements.)
- [ ] Pick concrete Piper PL voice(s) and check their dataset licenses.
- [ ] Electricity price and grid CO₂ factor sources for the derived metrics.

## Appendix: license sources (checked 2026-12-07)

- XTTS-v2 / CPML: [model card](https://huggingface.co/coqui/XTTS-v2/raw/v2.0.3/README.md), [license text](https://huggingface.co/coqui/XTTS-v1/raw/main/LICENSE), [status discussion](https://github.com/coqui-ai/TTS/discussions/4145)
- Grad-TTS: [LICENSE](https://raw.githubusercontent.com/huawei-noah/Speech-Backbones/main/Grad-TTS/LICENSE), [README](https://github.com/huawei-noah/Speech-Backbones/tree/main/Grad-TTS)
- Piper: [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl/releases), [voice licensing discussion](https://github.com/rhasspy/piper/discussions/271)
- Chatterbox: [HF model card](https://huggingface.co/ResembleAI/chatterbox), [multilingual announcement](https://resemble.ai/introducing-chatterbox-multilingual-open-source-tts-for-23-languages)
- Matcha-TTS: [paper](https://arxiv.org/abs/2309.03199) (license per mirrors; re-check official repo)
- F5-TTS: [GitHub](https://github.com/SWivid/F5-TTS), [HF model card](https://huggingface.co/SWivid/F5-TTS/blob/d0ac03c2b5ded76f302ada887ae0da5675e88a5d/README.md)
- Kokoro-82M: [HF model card](https://huggingface.co/hexgrad/Kokoro-82M)
- MMS-TTS: [facebook/mms-tts](https://huggingface.co/facebook/mms-tts/tree/main), [mms-tts-pol](https://huggingface.co/facebook/mms-tts-pol/tree/da65875aa1a28503bc190f0ec9f2c3c08f1b4fa1)
