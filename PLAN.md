# Research Plan: Energy Consumption of Local Open TTS Models

> Status: **draft v0.1** (2026-12-07). Scope for this week: **MVP / demo by Friday 2026-12-11**. Everything marked *(post-MVP)* comes later.

## 1. Goal

Measure and compare the **energy, power and time cost of running open-source / open-weight text-to-speech (TTS) models locally** on consumer hardware. Compare across:

- models (architectures, sizes),
- hardware (GPU vs CPU),
- prompt length and structure (one long text vs. many short ones),
- languages (EN, PL, JA, ZH, possibly others),

and draw practical conclusions, e.g. *"what does one hour of synthesized speech cost in Wh, and which model and setup gives the best quality per joule?"*

### Research questions

| # | Question | MVP? |
|---|----------|------|
| RQ1 | How much energy does each model use per second of generated audio (J/s_audio)? | yes |
| RQ2 | How do energy and latency scale with input length? Is there a fixed per-call overhead? | yes |
| RQ3 | GPU vs CPU: which is more energy-efficient, and where is the break-even point (if any)? | yes |
| RQ4 | Does language affect energy per second of audio / per character? | yes (EN, PL + one of JA/ZH) |
| RQ5 | Many short prompts vs. one concatenated prompt: how big is the overhead? | yes |
| RQ6 | What is the energy/quality trade-off (intelligibility, naturalness)? | partial (WER/CER only) |
| RQ7 | What does keeping a model loaded "warm" cost (idle VRAM/power), compared with loading per request? | post-MVP |
| RQ8 | GPU power limit / precision (fp32/fp16/int8): where is the efficiency sweet spot? | post-MVP |
| RQ9 | Streaming vs. non-streaming: time-to-first-audio and energy | post-MVP |

## 2. Hardware

| Device | Role | Energy source |
|--------|------|---------------|
| NVIDIA RTX 3060 (Ampere) | main GPU target | NVML (`nvmlDeviceGetTotalEnergyConsumption` + power sampling) |
| Intel Core i5 11th gen (Tiger Lake / Rocket Lake) | CPU-only target + host CPU during GPU runs | Intel RAPL (package + DRAM if available) |
| Whole system (optional) | ground truth / sanity check | wall-plug power meter (smart plug with power metering, e.g. Shelly / Tasmota, or a simple plug-in meter) |

Out of scope: GeForce 840M and Core i7 4th gen (too old, little practical value).

**To confirm:** OS (Linux strongly preferred, see §4), RTX 3060 variant (desktop 12 GB or laptop 6 GB), exact i5 model (desktop or laptop), whether a wall meter is available.

## 3. Metrics

### 3.1 Primary (energy and performance)

| Metric | Unit | Definition / how |
|--------|------|------------------|
| **E_gpu** | J | GPU energy during inference: difference of the NVML total-energy counter (mJ) taken before and after the call |
| **E_cpu** | J | CPU package energy from RAPL counter difference (+ DRAM domain if exposed) |
| **E_total** | J | E_gpu + E_cpu (+ wall meter if available) |
| **E_net** | J | E_total − P_idle × t, i.e. energy above idle baseline (the energy *caused* by the TTS job) |
| **t_gen** | s | wall-clock synthesis time (model already loaded) |
| **t_audio** | s | duration of the generated audio |
| **RTF** (real-time factor) | – | t_gen / t_audio (< 1 means faster than real time) |
| **Energy per audio second** | J/s_audio | E_net / t_audio: **headline metric**, comparable across languages and models |
| **Energy per character** | J/char | E_net / len(text): secondary; characters are not comparable across PL/JA/ZH, so interpret with care |
| **P_avg, P_peak** | W | average and peak power (GPU, CPU) from sampled power (~10–20 Hz) |
| **TTFA** (time to first audio) | s | for streaming-capable models *(post-MVP)* |

### 3.2 Resources

| Metric | How |
|--------|-----|
| Peak VRAM | `torch.cuda.max_memory_allocated()` + NVML used memory |
| Peak RAM (RSS) | `psutil` |
| GPU / CPU utilization | NVML / `psutil` (sampled) |
| GPU temperature and clocks | NVML (to detect thermal throttling) |
| Model load time and energy (cold start) | measured separately from inference |

### 3.3 Output quality (so that "cheap" ≠ "garbage")

| Metric | How | MVP? |
|--------|-----|------|
| **WER / CER** (intelligibility) | ASR round-trip: transcribe output with Whisper (large-v3 or turbo), compare with input text. CER for JA/ZH. The ASR energy is **not** counted. | yes |
| Naturalness (predicted MOS) | UTMOS / similar MOS predictor (mostly reliable for EN) | post-MVP |
| Speaker similarity | for voice-cloning models only | post-MVP |

### 3.4 Derived / human-readable

- **Wh per hour of audio** (e.g. "an audiobook costs X Wh").
- **Cost** in PLN using a configurable electricity price.
- **CO₂e** using a configurable grid emission factor (Poland roughly 0.6–0.7 kg CO₂/kWh; confirm the current value).
- **Efficiency frontier**: quality (WER) vs. J/s_audio scatter plot, showing which models are Pareto-optimal.

## 4. Measurement method

### 4.1 Tooling

- **Python harness** (single repo, see §8).
- **GPU:** `pynvml` (nvidia-ml-py). Ampere supports the total-energy counter, so it is accurate for integration. Also sample power in a background thread for power profiles.
- **CPU:** RAPL via `/sys/class/powercap/intel-rapl*` on Linux. Needs read permission (root or `chmod`/udev rule). Watch for counter wrap-around.
- **Alternative/cross-check:** [Zeus](https://ml.energy/zeus) (`ZeusMonitor` covers GPU + CPU RAPL), CodeCarbon. Using Zeus as the backend could save time in the MVP; our own thin wrapper keeps control. **Decision:** thin wrapper of our own with an interface that could plug in Zeus later.
- **Windows caveat:** no straightforward RAPL access on Windows (Intel Power Gadget is discontinued). If the machine runs Windows, use WSL2 for GPU only (NVML works) and accept no CPU energy, or use a wall meter. **Linux is strongly recommended.**

### 4.2 Protocol (per run)

1. **Fixed environment:** close other apps, no browser, screen off/locked if possible, fixed power profile (performance), log driver/CUDA/torch versions.
2. **Idle baseline:** measure 60 s idle power (GPU + CPU) before each session; repeat at the end to detect drift.
3. **Load model** with load time and energy measured separately.
4. **Warm-up:** 3 throw-away generations (CUDA kernels, caches, JIT).
5. **Measured runs:** each (model × device × language × prompt) is repeated **N = 5** times (MVP; 10 post-MVP). Report median + IQR.
6. **Randomize order** of prompts within a session to avoid thermal / ordering bias; short cool-down pause (e.g. 2–5 s) between runs; log GPU temperature.
7. **Fixed seeds** and fixed voice/speaker per model/language.
8. Save **all audio outputs** (for quality evaluation and the demo) plus raw power traces.
9. Make sure GPU work is finished before reading counters (`torch.cuda.synchronize()`).

### 4.3 Known pitfalls

- NVML power readings are averaged over a window, so very short calls (< 100 ms) are noisy. Use the energy counter, and for tiny prompts also measure batches of K calls and divide.
- RAPL measures the **whole CPU package**, not just our process, which makes idle-baseline subtraction and a quiet system essential.
- GPU boost clocks and temperature change over time. Log them, and optionally lock clocks (`nvidia-smi -lgc`) in a controlled experiment.
- Some models chunk long text internally. Record the number of chunks if exposed.
- Character count ≠ amount of speech across languages, so normalize primarily by **audio seconds**.

## 5. Models (candidates)

Selection criteria: open-source or open-weight, runs locally on RTX 3060, actively used, and ideally multilingual. **Language support and licenses below must be verified** against the current model cards before use, because the TTS landscape changes fast.

| Model | Approx. size | Type | Languages (to verify) | CPU-viable | License note | MVP? |
|-------|-------------|------|-----------------------|-----------|--------------|------|
| **Piper** | ~15–60 M (VITS) | lightweight, ONNX | many incl. PL, EN, ZH; JA? | yes (designed for it) | MIT (check voice licenses) | **yes**: CPU baseline |
| **Kokoro-82M** | 82 M | StyleTTS2-like | EN, JA, ZH, ES, FR, HI, IT, PT (no PL?) | yes | Apache-2.0 | **yes** |
| **XTTS-v2** (Coqui) | ~470 M | GPT + vocoder, cloning | 17 incl. PL, EN, JA, ZH | slow | Coqui Public Model License (non-commercial) | **yes**: multilingual incl. PL |
| **Chatterbox (multilingual)** | ~0.5 B | LLM-based, cloning | ~20+ incl. PL, JA, ZH? | slow | MIT | **yes** (if PL confirmed) |
| MeloTTS | small | VITS-based | EN, ES, FR, ZH, JA, KO | yes | MIT | candidate |
| F5-TTS | ~330 M | flow matching | EN, ZH (+ community) | slow | code MIT, weights CC-BY-NC | post-MVP |
| Fish Speech / OpenAudio S1-mini | ~0.5 B | LLM-based | multilingual incl. JA, ZH | slow | check | post-MVP |
| CosyVoice 2 | ~0.5 B | LLM + flow | ZH, EN, JA, KO | slow | Apache-2.0 | post-MVP |
| Parler-TTS (mini/large) | 0.9–2.3 B | prompt-described voice | EN (+ multilingual variant) | slow | Apache-2.0 | post-MVP |
| MMS-TTS (Meta) | small (VITS) | one model per language | 1000+ incl. PL | yes | CC-BY-NC | post-MVP: long-tail languages |
| Bark (Suno) | ~1 B | GPT-style | multilingual | very slow | MIT | post-MVP: "heavy" reference |
| Orpheus / Sesame CSM / Dia / Zonos / Spark-TTS / Higgs Audio / IndexTTS / VibeVoice | 0.5–3 B+ | LLM-based | mostly EN/ZH | no | various | post-MVP, pick 1–2 |

**MVP set (proposal):** Piper, Kokoro-82M, XTTS-v2, Chatterbox multilingual. This covers tiny→medium sizes, CPU-friendly→GPU-only, and at least one model per target language.

## 6. Prompt corpus

### 6.1 Length buckets

| Bucket | Size (EN reference) | Use case it represents |
|--------|--------------------|------------------------|
| XS | 1–3 words (~10–20 chars) | notification, UI feedback ("Done.", "Turn left.") |
| S | one sentence (~60–120 chars) | voice assistant reply |
| M | short paragraph (~400–600 chars) | message / article snippet read aloud |
| L | ~2 000 chars | article section |
| XL *(post-MVP)* | ~10 000+ chars | audiobook chapter |

### 6.2 Structure variants

- **Single long prompt** vs. **sequence of short prompts** with the same total text (e.g. 20 × S vs. 1 × M/L). This measures per-call overhead (RQ5).
- **Burst of XS prompts** (e.g. 50 notifications), the screen-reader / assistant pattern.

### 6.3 Languages

- **MVP:** EN, PL, plus JA or ZH (whichever more MVP models support).
- **Later:** both JA and ZH, plus e.g. DE/ES/FR (well supported) and a low-resource language (e.g. UK, CS) to see quality/energy degradation.
- **Parallel text across languages** so content is equivalent. Candidate source: **FLORES-200** (professionally translated sentences, CC-BY-SA) for S/M buckets. L/XL can be built by concatenating FLORES sentences, or from public-domain books (e.g. Project Gutenberg / Wolne Lektury for PL).
- Store the corpus as versioned files in `prompts/` (`id, lang, bucket, text, chars, words`).

## 7. Experiment matrix (MVP)

```
models (4) × devices (GPU, CPU where viable) × languages (3, where supported)
          × buckets (XS, S, M, L) × repetitions (5)
+ structure experiment (1×L vs N×S) on a subset
+ idle baselines and model-load measurements
```

Rough size: ~4 × 1.5 × 2.5 × 4 × 5 ≈ 300 measured generations + warm-ups. That is feasible in a few hours of machine time, with CPU runs of big models as the slow part (we can skip those or limit them to XS/S).

## 8. Repository structure (proposal)

```
tts-energy-omnomnom-research/
├── PLAN.md                  # this document
├── README.md
├── pyproject.toml           # deps; per-model extras (some models conflict → separate venvs)
├── configs/
│   └── mvp.yaml             # models, devices, languages, buckets, repetitions
├── prompts/                 # corpus (jsonl/csv), per language
├── src/omnomnom/
│   ├── energy/              # NVML + RAPL meters, sampler thread, idle baseline
│   ├── models/              # one adapter per TTS: load(), synthesize(text, lang) -> audio
│   ├── runner.py            # experiment loop, randomization, logging
│   ├── quality.py           # Whisper round-trip WER/CER
│   └── analysis/            # aggregation + plots
├── results/                 # raw runs (parquet/csv), power traces, env info (large files git-ignored)
├── audio/                   # generated samples (git-ignored, selected ones kept for demo)
└── notebooks/ or reports/   # analysis + demo report
```

Key design point: **a common adapter interface** (`load`, `synthesize`, `sample_rate`, `supported_languages`) so adding a model is one small file. Models with conflicting dependencies run in separate virtual environments and the runner calls them via subprocess or CLI, writing results in the same format.

## 9. Schedule for this week

| Day | Deliverable |
|-----|-------------|
| **Mon 12-07** | This plan; agree on scope, models, OS; hardware details |
| **Tue 12-08** | Energy measurement module (NVML + RAPL + idle baseline) **validated** with a synthetic GPU/CPU load; repo skeleton; prompt corpus v0 |
| **Wed 12-09** | Adapters for 2 models (Piper + Kokoro) end-to-end; first results CSV; then XTTS-v2 / Chatterbox |
| **Thu 12-10** | Full MVP matrix run; Whisper WER/CER pass |
| **Fri 12-11** | Analysis + plots + **demo** (short report/dashboard + audio samples + headline numbers) |

**MVP "done" criteria:** ≥ 3 models, GPU + CPU, ≥ 2 languages, 4 length buckets, reproducible single command to rerun, plots answering RQ1–RQ5, WER/CER per model and language.

## 10. Practical use cases (framing for conclusions / demo)

These turn the numbers into answers people care about:

1. **Audiobook / long-form narration:** Wh and PLN per hour of audio; how long does a 10-hour book take and cost?
2. **Voice assistant / smart home** (e.g. Home Assistant): short replies, latency (TTFA/RTF) matters more than energy; is a small model on CPU "good enough"?
3. **Accessibility / screen reader:** bursts of tiny prompts; per-call overhead dominates.
4. **Laptop on battery (CPU-only):** minutes of speech per % battery; is it viable?
5. **Always-on server:** cost of keeping a model loaded 24/7 (idle VRAM power) vs. load-on-demand (RQ7).
6. **Language learners / non-English users:** does PL/JA/ZH cost more or sound worse? Fairness angle.
7. **Game / NPC dialogue generation:** many short lines, batch pre-generation vs. real-time.
8. **"Green settings" recommendation:** GPU power limit (`nvidia-smi -pl`) and fp16 vs. fp32, i.e. how much energy can be saved for the same output (RQ8).
9. *(Optional)* **Local vs. cloud:** rough comparison with published estimates for cloud TTS, clearly labeled as an estimate.

## 11. Open questions (for the user)

1. OS on the test machine: Linux, Windows, or dual-boot?
2. RTX 3060 variant (desktop 12 GB / laptop 6 GB) and exact i5 model?
3. Is a wall-plug power meter available (or worth buying a cheap smart plug)?
4. Licenses: is non-commercial-only (XTTS-v2, F5, MMS) acceptable for a research project? (Probably yes.)
5. Demo format: notebook, static HTML report, or small interactive dashboard?
6. Will the results be published (blog/paper)? This affects how rigorous the repetitions and statistics need to be.
