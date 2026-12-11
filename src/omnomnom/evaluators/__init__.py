"""Output-quality evaluators (run after the measurements, never measured themselves).

``text``: WER / CER (no dependencies). ``asr``: Whisper backend, used by the ASR
worker process (``asr_worker``), which needs torch + transformers.
"""
