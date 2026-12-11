"""ASR worker process: ``python -m omnomnom.evaluators.asr_worker``.

Same JSON-lines protocol as ``omnomnom.worker`` (and the same environment rules:
it can run in its own venv, ``evaluation.asr.venv``). Nothing here is measured.

    hello                                   -> {pid, env}
    cache_status {asr}                      -> {items, cached}
    prefetch     {asr, allow_download}      -> {items, seconds}
    load         {asr, allow_download}      -> {info, load_s} | {ok: false, not_cached: [items]}
    transcribe   {items: [{key, audio_path, reference, language}]}
                                            -> {results: [{key, hypothesis, hyp_norm, ref_norm, asr_s}
                                                          | {key, error}]}
    shutdown
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from typing import Any, Callable

from ..audio import read_wav
from .asr import NotCached, make_backend


class ASRWorker:
    def __init__(self) -> None:
        self.backend = None

    def hello(self, req: dict[str, Any]) -> dict[str, Any]:
        import platform

        from ..env import package_versions

        return {"pid": os.getpid(), "env": {
            "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
            "packages": package_versions(names=("omnomnom", "torch", "numpy", "transformers", "huggingface-hub")),
        }}

    def cache_status(self, req: dict[str, Any]) -> dict[str, Any]:
        items = make_backend(req.get("asr") or {}).cache_status()
        return {"items": items, "cached": all(i["cached"] for i in items)}

    def prefetch(self, req: dict[str, Any]) -> dict[str, Any]:
        b = make_backend(req.get("asr") or {})
        t = time.perf_counter()
        b.prefetch(allow_download=bool(req.get("allow_download")))
        return {"items": b.cache_status(), "seconds": time.perf_counter() - t}

    def load(self, req: dict[str, Any]) -> dict[str, Any]:
        b = make_backend(req.get("asr") or {})
        t = time.perf_counter()
        try:
            b.prefetch(allow_download=bool(req.get("allow_download")))
        except NotCached as e:
            return {"ok": False, "not_cached": e.items, "error": str(e)}
        b.load()
        self.backend = b
        return {"info": b.info(), "load_s": time.perf_counter() - t}

    def transcribe(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.backend is None:
            raise RuntimeError("no ASR model loaded (send 'load' first)")
        b = self.backend
        out = []
        for it in req.get("items", []):
            lang = it.get("language")
            try:
                t = time.perf_counter()
                samples, sr = read_wav(it["audio_path"])
                hyp = b.transcribe(samples, sr, lang)
                out.append({"key": it["key"], "hypothesis": hyp, "hyp_norm": b.normalize(hyp, lang),
                            "ref_norm": b.normalize(it["reference"], lang), "asr_s": time.perf_counter() - t})
            except Exception as e:  # one bad file must not stop the batch
                traceback.print_exc()
                out.append({"key": it["key"], "error": f"{type(e).__name__}: {e}"})
        return {"results": out}

    def shutdown(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.backend is not None:
            self.backend.unload()
        return {}

    def handlers(self) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
        return {"hello": self.hello, "cache_status": self.cache_status, "prefetch": self.prefetch,
                "load": self.load, "transcribe": self.transcribe, "shutdown": self.shutdown}

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        fn = self.handlers().get(req.get("cmd"))
        if fn is None:
            return {"ok": False, "error": f"unknown command {req.get('cmd')!r}"}
        try:
            resp = fn(req)
        except Exception as e:
            traceback.print_exc()
            return {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        resp.setdefault("ok", True)
        return resp


def main() -> int:
    from ..worker import serve

    return serve(ASRWorker())


if __name__ == "__main__":
    sys.exit(main())
