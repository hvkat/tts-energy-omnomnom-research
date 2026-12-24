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
    cache: dict[str, str] = {}
    downloads = []

    def hf_hub_download(repo_id, filename, revision=None, local_dir=None):
        downloads.append(filename)
        path = f"{local_dir}/{filename}" if local_dir else f"/cache/models--x/snapshots/{'a' * 40}/{filename}"
        cache[filename] = path
        return path

    hub.hf_hub_download = hf_hub_download
    hub.try_to_load_from_cache = lambda repo_id, filename, revision=None: cache.get(filename)
    monkeypatch.setitem(sys.modules, "kokoro", kok)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    from omnomnom.workloads.tts import kokoro_adapter

    monkeypatch.setattr(kokoro_adapter, "spacy_model_installed", lambda name="x": True)
    a = kokoro_adapter.KokoroAdapter()
    a.downloads = downloads
    return a


def test_kokoro_adapter_flow(adapter):
    from omnomnom.workloads.tts import NotCachedError

    assert adapter.check("cpu", "fp32", ["en"]) is None
    assert "precision" in adapter.check("cpu", "int8", ["en"])
    assert "language" in adapter.check("cpu", "fp32", ["pl"])
    params = {"voice": "bf_emma", "speed": 1.1}
    status = adapter.cache_status(params)
    assert [i["cached"] for i in status] == [False, False, False, True]  # spaCy (stubbed) installed
    with pytest.raises(NotCachedError):  # never downloads unless allowed
        adapter.prefetch(params)
    assert adapter.downloads == []
    adapter.prefetch(params, allow_download=True)
    assert adapter.downloads == ["config.json", "kokoro-v1_0.pth", "voices/bf_emma.pt"]
    assert all(i["cached"] for i in adapter.cache_status(params))
    adapter.prefetch(params)  # now fully cached: no download, no error
    assert len(adapter.downloads) == 3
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


def test_kokoro_model_dir_offline(adapter, tmp_path):
    for f in ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    params = {"model_dir": str(tmp_path)}
    assert all(i["cached"] for i in adapter.cache_status(params))
    adapter.load("cpu", "fp32", params)  # load() without prefetch: local files only
    assert adapter.downloads == []
    assert FakeKModel.created[-1].args["config"] == str((tmp_path / "config.json").resolve())
    assert adapter.info()["model_dir"] == str(tmp_path)


def test_kokoro_model_dir_missing_file(adapter, tmp_path):
    from omnomnom.workloads.tts import NotCachedError

    with pytest.raises(NotCachedError, match="kokoro-v1_0.pth"):
        adapter.load("cpu", "fp32", {"model_dir": str(tmp_path)})


def test_kokoro_japanese_is_split_and_truncation_is_an_error(adapter, monkeypatch, tmp_path):
    from omnomnom.workloads.tts import NotCachedError, kokoro_adapter

    for f in ("config.json", "kokoro-v1_0.pth", "voices/jf_alpha.pt"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    params = {"voice": "jf_alpha", "model_dir": str(tmp_path)}
    item = {"name": "Japanese text packages", "key": "ja_packages", "cached": False, "path": None, "size_mb": None}
    monkeypatch.setattr(kokoro_adapter.japanese, "package_item", lambda mods: dict(item))
    with pytest.raises(NotCachedError, match="Japanese text packages"):
        adapter.prefetch(params, allow_download=True)  # pip packages are not installed for the user
    monkeypatch.setattr(kokoro_adapter.japanese, "package_item", lambda mods: dict(item, cached=True))
    adapter.load("cpu", "fp32", params)

    seen, phonemes = [], 100

    def pipeline(text, voice=None, speed=1, split_pattern=None):
        seen.append(text)
        for t in text:
            r = _Result(t, 2400)
            r.phonemes = "p" * phonemes
            yield r

    adapter.pipeline = pipeline
    text = "これは長い文章です。" * 40
    out = adapter.synthesize(text, "ja")
    assert "".join(seen[0]) == text and max(map(len, seen[0])) <= 130
    assert out.meta["n_chunks"] == len(seen[0]) > 1
    phonemes = 510
    with pytest.raises(ValueError, match="cut a chunk"):
        adapter.synthesize(text, "ja")
