# tts-energy-omnomnom-research

Research on the energy consumption of local open-source / open-weight TTS models (laptop RTX 3060, Intel i5 11th gen).

See [PLAN.md](PLAN.md) for the research plan, metrics and MVP scope.

## Status

- **Day 2 (code done, waiting for the laptop selftest):** `omnomnom` package: meters (NVML, RAPL, battery, psutil), workload-agnostic profiler, config schema, `info` / `selftest` / `validate` commands, tests.
- **Day 3 (next):** Kokoro adapter, worker process, experiment runner, prompt corpus v0.

## Install

Python 3.10–3.12 required; 3.12 recommended. Kokoro (Day 3) does not support Python 3.13+: kokoro ≥ 0.8.1 declares `Requires-Python <3.13`, and on 3.13 pip falls back to an old kokoro or fails building spaCy.

**Windows (PowerShell):**

```powershell
git clone https://github.com/hvkat/tts-energy-omnomnom-research.git
cd tts-energy-omnomnom-research
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -e ".[nvidia,dev]"
# GPU load for the selftest (also needed for Kokoro on Day 3). Pick the CUDA 12.x command from pytorch.org, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

**Linux:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[nvidia,dev]"
pip install torch --index-url https://download.pytorch.org/whl/cu126
# CPU energy (RAPL) is root-only since kernel 5.10; allow reading until next reboot:
sudo chmod o+r /sys/class/powercap/intel-rapl:*/energy_uj /sys/class/powercap/intel-rapl:*:*/energy_uj
```

## Use

```bash
omnomnom info                       # CPU/GPU, driver, power limit, which meters work and why not
omnomnom selftest                   # idle baseline + sleep / CPU / GPU synthetic loads, ~2.5 min
omnomnom selftest --battery         # same, plus whole-system power from the battery (run unplugged)
omnomnom validate configs/mvp.json  # check an experiment config against the schema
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
  schemas/     config.schema.json
  config.py env.py results.py synthetic.py cli.py
configs/mvp.json
tests/
```
