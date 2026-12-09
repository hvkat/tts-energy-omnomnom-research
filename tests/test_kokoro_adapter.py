"""Kokoro adapter against a stub ``kokoro`` package (no weights / network needed)."""

import sys
import types

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


class _Result:
    def __init__(self, gs, n):
        self.graphemes, self.phonemes = gs, "p" * len(gs)
        self.audio = torch.full((n,), 0.1)


class FakeKModel:
    created = []

    def __init__(self, repo_id=None, config=None, model=None):
        self.args = dict(repo_id=repo_id, config=config, model=model)
        FakeKModel.created.append(self)

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


class FakeKPipeline:
    def __init__(self, lang_code, repo_id=None, model=True, **kw):
        self.lang_code, self.model = lang_code, model
        self.voices = []

    def load_voice(self, voice):
        self.voices.append(voice)

    def __call__(self, text, voice=None, speed=1, split_pattern=None):
        assert voice.endswith(".pt") and self.voices == [voice]
        for chunk in [c for c in text.split(". ") if c]:  # one "chunk" per sentence
            yield _Result(chunk, 2400)


@pytest.fixture
def adapter(monkeypatch):
    kok = types.ModuleType("kokoro")
    kok.KModel, kok.KPipeline = FakeKModel, FakeKPipeline
    hub = types.ModuleType("huggingface_hub")
    downloads = []

    def hf_hub_download(repo_id, filename):
        downloads.append(filename)
        return f"/cache/models--x/snapshots/{'a' * 40}/{filename}"

    hub.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "kokoro", kok)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    from omnomnom.workloads.tts.kokoro_adapter import KokoroAdapter

    a = KokoroAdapter()
    a.downloads = downloads
    return a


def test_kokoro_adapter_flow(adapter):
    assert adapter.check("cpu", "fp32", ["en"]) is None
    assert "precision" in adapter.check("cpu", "int8", ["en"])
    assert "language" in adapter.check("cpu", "fp32", ["pl"])
    params = {"voice": "bf_emma", "speed": 1.1}
    adapter.prefetch(params)
    assert adapter.downloads == ["config.json", "kokoro-v1_0.pth", "voices/bf_emma.pt"]
    adapter.load("cpu", "fp32", params)
    m = FakeKModel.created[-1]
    assert m.device == "cpu" and m.args["model"].endswith("kokoro-v1_0.pth")  # local files, no download in load
    assert adapter.pipeline.lang_code == "b"
    out = adapter.synthesize("One. Two. Three.", "en")
    assert out.sample_rate == 24000 and out.meta["n_chunks"] == 3
    assert out.duration_s == pytest.approx(0.3) and out.samples.dtype == np.float32
    info = adapter.info()
    assert info["voice"] == "bf_emma" and info["model_revision"] == "a" * 40
    with pytest.raises(ValueError):
        adapter.synthesize("Hola.", "es")  # British voice cannot speak Spanish
