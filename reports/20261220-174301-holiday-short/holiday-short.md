# Holiday voices: Kokoro vs. Piper on one laptop

_Checked by a human (although it was evening)._

How fast two small text-to-speech models turn Christmas and New Year lines into audio, and what that costs the GPU.

**Setup:** Intel i5-11400H, NVIDIA RTX 3060 Laptop GPU, 16 GB RAM, Windows 11, on AC power. Voices: Kokoro-82M `af_heart` and Piper `en_US-ljspeech-medium`. 10 short greetings (XS) and 10 sentences (S), 5 repetitions, 2 sessions per model.

## Speed

![Times faster than playback](figures/speed.png)

10× means that 10 seconds of speech take 1 second to generate.

| Median per line | Kokoro · GPU | Kokoro · CPU | Piper · CPU |
| :--- | ---: | ---: | ---: |
| Greeting (XS): generation time | 0.10 s | 0.54 s | 0.04 s |
| Sentence (S): generation time | 0.17 s | 1.81 s | 0.19 s |
| Peak RAM of the process | about 1.7 GB | about 1.6 GB | about 0.5 GB |

- On CPU, Piper is about 9 times faster than Kokoro.
- Piper on CPU is close to Kokoro on GPU for sentences, and faster for greetings.

## GPU energy (Kokoro only)

![Net GPU energy per call against audio length](figures/gpu_energy.png)

Each dot is one call. *Net* means above the GPU's idle draw with the model loaded.

| Median [quartiles] | Greeting (XS) | Sentence (S) |
| :--- | ---: | ---: |
| Net energy per line, J | 2.4 [2.2–2.7] | 6.5 [5.9–7.4] |
| Net energy per second of audio, J | 1.42 [1.25–1.62] | 1.18 [1.02–1.36] |

**No CPU energy is reported.** The CPU meter used here (RAPL) works only on Linux, so on Windows only the GPU was measured. For CPU runs that reading is just an idle graphics card, not the cost of generating speech. This report therefore does not say which setup uses less energy.

## Intelligibility

Whisper (`large-v3-turbo`) transcribed every file. Word error rate (lower is better):

| | Kokoro (CPU and GPU alike) | Piper |
| :--- | ---: | ---: |
| Greetings (XS) | 0.0 % | 6.9 % |
| Sentences (S) | 0.6 % | 1.2 % |

This measures what a speech recognizer understands, not how natural a voice sounds. A single wrong word weighs a lot in a two-word greeting.

## Bonus: GPU temperature (meaningful only for Kokoro on GPU lol)

![GPU temperature over all four sessions](figures/temperature.png)

The GPU peaked at 72 °C while running Kokoro, and no run was thermally throttled. During CPU runs the GPU is not doing the work, so those points show its background temperature, not the CPU's.

## Limits

- One laptop, one evening, English only.
- Small differences between sessions, especially in energy, are noise.
- Energy covers the GPU chip as reported by the driver (NVML), not the whole laptop.

