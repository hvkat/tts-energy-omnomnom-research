"""Workload-agnostic energy profiler.

    meters, skipped = open_meters(["nvml", "rapl", "psutil"])
    prof = Profiler(meters, sampling_hz=20)
    idle = prof.measure_idle(60)               # optional idle baseline
    with prof.measure("my-call", idle=idle) as m:
        do_work()
    print(m.result.to_dict())

Each meter is sampled on its own thread (so a slow meter, e.g. battery via
PowerShell, cannot delay the others). Energy per domain comes from the hardware
counter when there is one; otherwise sampled power is integrated (trapezoid).
When both exist, the integrated value is kept as a cross-check.
"""

from __future__ import annotations

import contextlib
import functools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from ..meters.base import SUMMED_KINDS, Meter
from ..meters.nvml import LIMITING_BITS, POWER_BITS, THERMAL_BITS, decode_reasons

Trace = list[tuple[float, dict[str, Any]]]  # (t relative to start [s], sample)


# ----------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------
@dataclass
class IdleBaseline:
    duration_s: float
    power_w: dict[str, float | None]  # domain -> average idle power

    def to_dict(self) -> dict[str, Any]:
        return {"duration_s": self.duration_s, "power_w": self.power_w}


@dataclass
class DomainResult:
    kind: str
    energy_j: float | None
    method: str | None  # "counter" | "integrated" | None
    energy_integrated_j: float | None
    avg_power_w: float | None
    peak_power_w: float | None
    idle_power_w: float | None = None
    net_energy_j: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class Measurement:
    label: str
    t_start_unix: float
    duration_s: float
    domains: dict[str, DomainResult]
    telemetry: dict[str, dict[str, float | None]]
    thermal: dict[str, Any]
    traces: dict[str, Trace] = field(default_factory=dict, repr=False)
    meta: dict[str, Any] = field(default_factory=dict)

    def total(self, net: bool = False) -> float | None:
        """Sum over gpu/cpu/dram domains (sub-domains and system meters excluded)."""
        vals = [
            (d.net_energy_j if net else d.energy_j)
            for d in self.domains.values()
            if d.kind in SUMMED_KINDS
        ]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None

    def to_dict(self, include_traces: bool = False) -> dict[str, Any]:
        d = {
            "label": self.label,
            "t_start_unix": self.t_start_unix,
            "duration_s": self.duration_s,
            "energy_total_j": self.total(),
            "energy_total_net_j": self.total(net=True),
            "domains": {k: v.to_dict() for k, v in self.domains.items()},
            "telemetry": self.telemetry,
            "thermal": self.thermal,
            "meta": self.meta,
        }
        if include_traces:
            d["traces"] = traces_to_dict(self.traces)
        return d


def traces_to_dict(traces: dict[str, Trace]) -> dict[str, Any]:
    """Column-oriented traces: {meter: {"t": [...], key: [...]}} (compact JSON)."""
    out: dict[str, Any] = {}
    for meter, rows in traces.items():
        keys: list[str] = []
        for _, s in rows:
            for k in s:
                if k not in keys:
                    keys.append(k)
        cols: dict[str, list] = {"t": [round(t, 4) for t, _ in rows]}
        for k in keys:
            cols[k] = [s.get(k) for _, s in rows]
        out[meter] = cols
    return out


# ----------------------------------------------------------------------------------
# math helpers
# ----------------------------------------------------------------------------------
def integrate(points: list[tuple[float, float | None]]) -> float | None:
    """Trapezoidal integral of (t, value) points, skipping None values."""
    pts = [(t, v) for t, v in points if v is not None]
    if len(pts) < 2:
        return None
    pts.sort()
    return sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in zip(pts, pts[1:]))


def _summary(values: list) -> dict[str, float | None] | None:
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return None
    return {
        "start": nums[0], "end": nums[-1], "min": min(nums), "max": max(nums),
        "mean": sum(nums) / len(nums),
    }


# ----------------------------------------------------------------------------------
# sampling
# ----------------------------------------------------------------------------------
class _Sampler:
    def __init__(self, meter: Meter, hz: float, t0: float):
        self.meter = meter
        self.interval = 1.0 / max(1e-3, min(hz, meter.max_hz))
        self.t0 = t0
        self.trace: Trace = []
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"sampler-{meter.name}", daemon=True)

    def _take(self) -> None:
        t = time.perf_counter()
        try:
            s = self.meter.sample()
        except Exception:
            self.errors += 1
            return
        # timestamp at the midpoint of a (possibly slow) read
        self.trace.append(((t + time.perf_counter()) / 2 - self.t0, s))

    def _run(self) -> None:
        nxt = time.perf_counter() + self.interval
        while not self._stop.wait(max(0.0, nxt - time.perf_counter())):
            self._take()
            nxt += self.interval
            if nxt < time.perf_counter():  # fell behind (slow meter): don't burst
                nxt = time.perf_counter() + self.interval

    def start(self) -> None:
        self._take()  # sample at t≈0 so short calls still get two points
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        self._take()  # final sample at t≈end


# ----------------------------------------------------------------------------------
# profiler
# ----------------------------------------------------------------------------------
class _Handle:
    """Returned by ``Profiler.measure``; ``.result`` is set when the block exits."""

    result: Measurement | None = None


class Profiler:
    def __init__(self, meters: list[Meter], sampling_hz: float = 20.0, keep_traces: bool = True):
        self.meters = meters
        self.sampling_hz = sampling_hz
        self.keep_traces = keep_traces
        self._busy = threading.Lock()

    # -- core ----------------------------------------------------------------------
    @contextlib.contextmanager
    def measure(self, label: str = "", idle: IdleBaseline | None = None, **meta: Any) -> Iterator[_Handle]:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Profiler.measure() is not re-entrant")
        handle = _Handle()
        try:
            t_unix = time.time()
            t0 = time.perf_counter()
            samplers = [_Sampler(m, self.sampling_hz, t0) for m in self.meters]
            for s in samplers:
                s.start()
            e0 = [m.read_energy() for m in self.meters]
            t_start = time.perf_counter()
            try:
                yield handle
            finally:
                t_end = time.perf_counter()
                e1 = [m.read_energy() for m in self.meters]
                for s in samplers:
                    s.stop()
            handle.result = self._build(
                label, t_unix, t_start - t0, t_end - t0, samplers, e0, e1, idle, meta
            )
        finally:
            self._busy.release()

    def run(self, fn: Callable[..., Any], *args: Any, label: str = "", idle: IdleBaseline | None = None,
            **kwargs: Any) -> tuple[Any, Measurement]:
        with self.measure(label or getattr(fn, "__name__", ""), idle=idle) as h:
            out = fn(*args, **kwargs)
        return out, h.result

    def measure_idle(self, seconds: float) -> IdleBaseline:
        with self.measure("idle-baseline") as h:
            time.sleep(seconds)
        m = h.result
        power = {
            d: (r.energy_j / m.duration_s if r.energy_j is not None and m.duration_s > 0 else None)
            for d, r in m.domains.items()
        }
        return IdleBaseline(duration_s=m.duration_s, power_w=power)

    # -- result assembly -----------------------------------------------------------
    def _build(self, label, t_unix, ts, te, samplers, e0, e1, idle, meta) -> Measurement:
        duration = te - ts
        domains: dict[str, DomainResult] = {}
        traces: dict[str, Trace] = {}
        telemetry: dict[str, dict] = {}
        all_rows: list[dict[str, Any]] = []

        for m, smp, a, b in zip(self.meters, samplers, e0, e1):
            trace = smp.trace
            traces[m.name] = trace
            all_rows.extend(s for _, s in trace)
            pkeys = m.power_keys()
            for dom, kind in m.energy_domains().items():
                key = pkeys.get(dom)
                pts = [(t, s.get(key)) for t, s in trace] if key else []
                inside = [(t, v) for t, v in pts if v is not None and ts <= t <= te]
                # integration over [ts, te]: clamp the outermost samples to the window
                window = [(min(max(t, ts), te), v) for t, v in pts if v is not None]
                e_int = integrate(window)
                powers = [v for _, v in inside] or [v for _, v in pts if v is not None]
                if a.get(dom) is not None and b.get(dom) is not None:
                    energy, method = b[dom] - a[dom], "counter"
                elif e_int is not None:
                    energy, method = e_int, "integrated"
                else:
                    energy, method = None, None
                r = DomainResult(
                    kind=kind,
                    energy_j=energy,
                    method=method,
                    energy_integrated_j=e_int,
                    avg_power_w=(energy / duration if energy is not None and duration > 0 else None),
                    peak_power_w=max(powers) if powers else None,
                )
                if idle is not None and energy is not None and idle.power_w.get(dom) is not None:
                    r.idle_power_w = idle.power_w[dom]
                    r.net_energy_j = energy - r.idle_power_w * duration
                domains[dom] = r

            keys: list[str] = []
            for _, s in trace:
                keys.extend(k for k in s if k not in keys)
            for k in keys:
                if k.endswith(".clock_reasons"):
                    continue
                summ = _summary([s.get(k) for _, s in trace])
                if summ is not None:
                    telemetry[k] = summ

        return Measurement(
            label=label,
            t_start_unix=t_unix,
            duration_s=duration,
            domains=domains,
            telemetry=telemetry,
            thermal=_thermal(all_rows),
            traces=traces if self.keep_traces else {},
            meta={**meta, "sampler_errors": {s.meter.name: s.errors for s in samplers if s.errors}},
        )


def _thermal(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """OR together GPU clock-event reasons and flag thermal / power limiting."""
    masks: dict[str, int] = {}
    for s in rows:
        for k, v in s.items():
            if k.endswith(".clock_reasons") and isinstance(v, int):
                dev = k.rsplit(".", 1)[0]
                masks[dev] = masks.get(dev, 0) | v
    out: dict[str, Any] = {}
    for dev, mask in masks.items():
        out[dev] = {
            "clock_reasons_mask": mask,
            "clock_reasons": decode_reasons(mask),
            "thermal_throttled": bool(mask & THERMAL_BITS),
            "power_capped": bool(mask & POWER_BITS),
            "clocks_limited": bool(mask & LIMITING_BITS),
        }
    return out


def profile_energy(profiler: Profiler, label: str | None = None, sink: list | None = None):
    """Decorator: measure every call; append each Measurement to ``sink``."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            out, m = profiler.run(fn, *a, label=label or fn.__name__, **kw)
            if sink is not None:
                sink.append(m)
            return out

        return wrapper

    return deco


def wait_for_cooldown(meters: list[Meter], max_gpu_temp_c: float, timeout_s: float = 300,
                      poll_s: float = 2.0) -> tuple[bool, float]:
    """Block until every GPU temperature <= threshold. Returns (reached, waited_s)."""
    start = time.perf_counter()
    while True:
        temps = [
            v for m in meters for k, v in m.sample().items()
            if k.startswith("gpu") and k.endswith(".temp_c") and v is not None
        ]
        waited = time.perf_counter() - start
        if not temps or max(temps) <= max_gpu_temp_c:
            return True, waited
        if waited >= timeout_s:
            return False, waited
        time.sleep(poll_s)
