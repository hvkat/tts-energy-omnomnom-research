"""Worker process: loads one TTS adapter and measures calls to it.

Started by the runner as ``<venv python> -m omnomnom.worker``, so each model can
live in its own virtual environment. Protocol: one JSON object per line on
stdin (request) and stdout (response). Everything else that libraries print is
redirected to stderr, which the runner saves as the worker log.

Requests (``cmd``) and responses (always ``{"ok": true, ...}`` or
``{"ok": false, "error": ..., "traceback": ...}``):

    hello                              -> {pid, env}
    init     {meters, sampling_hz, keep_traces}            -> {meters, skipped}
    cache_status {adapter, params}     -> {items, cached}        (local check, no network)
    prefetch {adapter, params, allow_download}  -> {items, seconds}  (download what is missing)
    load     {adapter, device, precision, params, languages, seed, allow_download}
                                       -> {load: Measurement, prefetch_s, adapter_info}
                                          or {ok: false, unsupported: reason}
                                          or {ok: false, not_cached: [items]}
    warmup   {texts, language}         -> {durations_s}
    idle     {seconds} | {baseline}    -> {idle: IdleBaseline}   (stored for net energy)
    synth    {texts, language, seed, min_measured_s, audio_path, trace_path}
                                       -> {measurement, k, t_audio_s, ...}
    shutdown                           -> {} and exit
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from typing import Any, Callable

from . import audio as audio_mod
from .env import package_versions, torch_info
from .meters import close_meters, open_meters
from .profiler import IdleBaseline, Profiler, traces_to_dict

MAX_K = 1000


class Worker:
    def __init__(self) -> None:
        self.meters: list = []
        self.profiler: Profiler | None = None
        self.adapter = None
        self.idle: IdleBaseline | None = None
        self._t_est: dict[tuple, float] = {}  # payload -> single-call duration estimate

    # -- commands --------------------------------------------------------------------
    def hello(self, req: dict[str, Any]) -> dict[str, Any]:
        import platform

        return {"pid": os.getpid(), "env": {
            "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
            "packages": package_versions(names=(
                "omnomnom", "torch", "numpy", "kokoro", "misaki", "spacy", "huggingface-hub",
                "onnxruntime", "onnxruntime-gpu", "piper-tts", "qwen-tts", "transformers", "accelerate",
                "nvidia-ml-py", "psutil")),
        }}

    def init(self, req: dict[str, Any]) -> dict[str, Any]:
        close_meters(self.meters)
        self.meters, skipped = open_meters(req.get("meters", []))
        self.profiler = Profiler(self.meters, sampling_hz=req.get("sampling_hz", 20.0),
                                 keep_traces=req.get("keep_traces", True))
        return {"meters": [m.name for m in self.meters], "skipped": skipped}

    @staticmethod
    def _new_adapter(req: dict[str, Any]):
        from .workloads.tts import get_adapter_class

        return get_adapter_class(req["adapter"])()

    def cache_status(self, req: dict[str, Any]) -> dict[str, Any]:
        items = self._new_adapter(req).cache_status(req.get("params") or {})
        return {"items": items, "cached": all(i["cached"] for i in items)}

    def prefetch(self, req: dict[str, Any]) -> dict[str, Any]:
        a = self._new_adapter(req)
        params = req.get("params") or {}
        t = time.perf_counter()
        a.prefetch(params, allow_download=bool(req.get("allow_download")))
        return {"items": a.cache_status(params), "seconds": time.perf_counter() - t}

    def load(self, req: dict[str, Any]) -> dict[str, Any]:
        from .workloads.tts import NotCachedError

        a = self._new_adapter(req)
        device, precision = req["device"], req.get("precision", "fp32")
        params = req.get("params") or {}
        reason = a.check(device, precision, req.get("languages"))
        if reason:
            return {"ok": False, "unsupported": reason, "error": reason}
        t = time.perf_counter()
        try:
            a.prefetch(params, allow_download=bool(req.get("allow_download")))
        except NotCachedError as e:
            return {"ok": False, "not_cached": e.items, "error": str(e)}
        prefetch_s = time.perf_counter() - t
        a.set_seed(int(req.get("seed", 0)))
        a.device = device  # so reset/peak memory helpers work during load
        a.reset_peak_memory()
        with self._prof().measure("load", idle=self.idle) as h:
            a.load(device, precision, params)
            a.sync()
        self.adapter = a
        info = a.info()
        info["torch"] = torch_info() if "torch" in sys.modules else None
        return {"load": h.result.to_dict(), "prefetch_s": prefetch_s, "peak_vram_mb": a.peak_memory_mb(),
                "adapter_info": info}

    def warmup(self, req: dict[str, Any]) -> dict[str, Any]:
        a = self._adapter()
        out = []
        for text in req.get("texts", []):
            t = time.perf_counter()
            a.synthesize(text, req["language"])
            a.sync()
            out.append(time.perf_counter() - t)
        return {"durations_s": out}

    def idle_cmd(self, req: dict[str, Any]) -> dict[str, Any]:
        if req.get("baseline") is not None:
            b = req["baseline"]
            self.idle = IdleBaseline(duration_s=b["duration_s"], power_w=b["power_w"])
        else:
            self.idle = self._prof().measure_idle(float(req["seconds"]))
        return {"idle": self.idle.to_dict()}

    def synth(self, req: dict[str, Any]) -> dict[str, Any]:
        a = self._adapter()
        texts: list[str] = req["texts"]
        lang = req["language"]
        min_s = float(req.get("min_measured_s") or 0)
        seed = int(req.get("seed", 0))

        def measure(k: int):
            a.set_seed(seed)
            a.reset_peak_memory()
            outputs, call_times = [], []
            with self._prof().measure(req.get("label", "synth"), idle=self.idle) as h:
                for i in range(k):
                    for text in texts:
                        t = time.perf_counter()
                        out = a.synthesize(text, lang)
                        if i == 0:
                            outputs.append(out)
                            call_times.append(time.perf_counter() - t)
                a.sync()
            return h.result, outputs, call_times

        # Short calls are repeated k times inside one measurement (energy readings are
        # window-averaged). k comes from a cached duration estimate for this payload;
        # without one, measure once and redo with k > 1 only if that was too short.
        key = (lang, *texts)
        est = self._t_est.get(key)
        k = 1 if not min_s or est is None else max(1, min(MAX_K, math.ceil(min_s / max(est, 1e-6))))
        m, outputs, call_times = measure(k)
        if min_s and est is None:
            self._t_est[key] = m.duration_s
            if m.duration_s < min_s:
                k = max(1, min(MAX_K, math.ceil(min_s / max(m.duration_s, 1e-6))))
                m, outputs, call_times = measure(k)

        sr = outputs[0].sample_rate if outputs else 0
        samples = audio_mod.concat([o.samples for o in outputs])
        st = audio_mod.stats(samples)
        n_chunks = sum(int(o.meta.get("n_chunks", 0) or 0) for o in outputs)
        if req.get("audio_path"):
            audio_mod.write_wav(req["audio_path"], samples, sr)
        if req.get("trace_path") and m.traces:
            os.makedirs(os.path.dirname(req["trace_path"]), exist_ok=True)
            with open(req["trace_path"], "w", encoding="utf-8") as f:
                json.dump(traces_to_dict(m.traces), f)
        return {
            "measurement": m.to_dict(),
            "k": k,
            "n_calls": len(texts),
            "t_audio_s": st["n_samples"] / sr if sr else 0.0,
            "sample_rate": sr,
            "audio": st,
            "n_chunks": n_chunks,
            "call_times_s": call_times if k == 1 else None,  # per-text times (approx.; unsynchronised)
            "peak_vram_mb": a.peak_memory_mb(),
            "adapter_meta": [o.meta for o in outputs][:50],
        }

    def shutdown(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.adapter is not None:
            try:
                self.adapter.unload()
            except Exception:
                pass
        close_meters(self.meters)
        return {}

    # -- helpers ---------------------------------------------------------------------
    def _prof(self) -> Profiler:
        if self.profiler is None:
            self.init({"meters": []})
        return self.profiler

    def _adapter(self):
        if self.adapter is None:
            raise RuntimeError("no model loaded (send 'load' first)")
        return self.adapter

    def handlers(self) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
        return {"hello": self.hello, "init": self.init, "cache_status": self.cache_status,
                "prefetch": self.prefetch, "load": self.load, "warmup": self.warmup,
                "idle": self.idle_cmd, "synth": self.synth, "shutdown": self.shutdown}

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        fn = self.handlers().get(req.get("cmd"))
        if fn is None:
            return {"ok": False, "error": f"unknown command {req.get('cmd')!r}"}
        try:
            resp = fn(req)
        except Exception as e:  # report and keep serving
            traceback.print_exc()
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        resp.setdefault("ok", True)
        return resp


def serve(w: Any) -> int:
    """JSON-lines request loop for any object with ``handle(req) -> resp`` (also used by the ASR worker)."""
    # Keep the protocol channel clean: duplicate the real stdout for responses, then
    # point fd 1 (and sys.stdout) at stderr so library prints/C-level output go to the log.
    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            resp = {"ok": False, "error": f"bad request: {e}"}
            req = {}
        else:
            resp = w.handle(req)
        proto.write(json.dumps(resp, default=str) + "\n")
        proto.flush()
        if req.get("cmd") == "shutdown":
            break
    return 0


def main() -> int:
    return serve(Worker())


if __name__ == "__main__":
    sys.exit(main())
