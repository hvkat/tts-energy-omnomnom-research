"""Qwen3-TTS adapter against a stub ``qwen_tts`` package (no weights / network needed)."""

import sys
import types

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


class FakeInner:
    tts_model_type, tts_model_size, tokenizer_type = "custom_voice", "0b6", "qwen3_tts_tokenizer_12hz"


class FakeQwen:
    loaded = []

    def __init__(self, path, kw):
        self.path, self.kw, self.calls = path, kw, []
        self.model = FakeInner()
        self.generate_defaults = {"do_sample": True}

    @classmethod
    def from_pretrained(cls, path, **kw):
        m = cls(path, kw)
        cls.loaded.append(m)
        return m

    def get_supported_speakers(self):
        return ["aiden", "ryan", "vivian"]

    def generate_custom_voice(self, text, speaker, language=None, instruct=None, **kw):
        self.calls.append(dict(text=text, speaker=speaker, language=language, instruct=instruct, **kw))
        return [np.full(len(text) * 100, 0.1, dtype="float32")], 24000


def _checkpoint(folder, speech_tokenizer=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_text("x")
    if speech_tokenizer:
        (folder / "speech_tokenizer").mkdir()
        (folder / "speech_tokenizer" / "config.json").write_text("{}")
        (folder / "speech_tokenizer" / "model.safetensors").write_text("x")
    return folder


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    q = types.ModuleType("qwen_tts")
    q.Qwen3TTSModel = FakeQwen
    hub = types.ModuleType("huggingface_hub")
    snap = tmp_path / "hf" / "models--Qwen--x" / "snapshots" / ("c" * 40)
    downloads = []

    def try_to_load_from_cache(repo_id, filename, revision=None):
        p = snap / filename
        return str(p) if p.exists() else None

    def snapshot_download(repo_id, revision=None, local_dir=None):
        downloads.append(repo_id)
        _checkpoint(snap)
        return str(snap)

    hub.try_to_load_from_cache, hub.snapshot_download = try_to_load_from_cache, snapshot_download
    monkeypatch.setitem(sys.modules, "qwen_tts", q)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    from omnomnom.workloads.tts import get_adapter_class

    a = get_adapter_class("qwen3_tts")()
    a.downloads = downloads
    return a


def test_qwen3_flow(adapter):
    from omnomnom.workloads.tts import NotCachedError

    assert adapter.check("cpu", "fp32", ["en"]) is None
    assert "fp16" in adapter.check("cpu", "fp16", ["en"])
    assert "language" in adapter.check("cpu", "fp32", ["pl"])
    params = {"speaker": "Ryan", "do_sample": False, "generate_kwargs": {"top_k": 20}}
    st = adapter.cache_status(params)
    assert [i["cached"] for i in st] == [False, False, False]
    assert st[0]["name"] == "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/config.json"
    with pytest.raises(NotCachedError):
        adapter.prefetch(params)
    assert adapter.downloads == []
    adapter.prefetch(params, allow_download=True)
    assert adapter.downloads == ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"]
    adapter.load("cpu", "fp32", params)
    m = FakeQwen.loaded[-1]
    assert m.path.endswith("c" * 40) and m.kw["local_files_only"] and m.kw["device_map"] == "cpu"
    assert m.kw["dtype"] == torch.float32
    out = adapter.synthesize("Hello there.", "en")
    assert out.sample_rate == 24000 and out.duration_s == pytest.approx(1200 / 24000)
    assert m.calls[-1] == {"text": "Hello there.", "speaker": "Ryan", "language": "English", "instruct": None,
                           "do_sample": False, "top_k": 20}
    info = adapter.info()
    assert info["model_revision"] == "c" * 40 and info["tts_model_type"] == "custom_voice"
    with pytest.raises(ValueError):
        adapter.synthesize("Hola.", "pl")


def test_qwen3_model_dir_and_errors(adapter, tmp_path):
    from omnomnom.workloads.tts import NotCachedError

    part = _checkpoint(tmp_path / "partial", speech_tokenizer=False)
    st = adapter.cache_status({"model_dir": str(part)})
    assert [i["cached"] for i in st] == [True, True, False]
    with pytest.raises(NotCachedError, match="speech_tokenizer"):
        adapter.load("cpu", "fp32", {"model_dir": str(part)})

    full = _checkpoint(tmp_path / "full")
    with pytest.raises(ValueError, match="speaker 'Nobody'"):
        adapter.load("cpu", "fp32", {"model_dir": str(full), "speaker": "Nobody"})
    assert adapter.downloads == []

    FakeInner.tts_model_type = "base"
    try:
        a2 = type(adapter)()
        with pytest.raises(ValueError, match="CustomVoice"):
            a2.load("cpu", "fp32", {"model_dir": str(full)})
    finally:
        FakeInner.tts_model_type = "custom_voice"
