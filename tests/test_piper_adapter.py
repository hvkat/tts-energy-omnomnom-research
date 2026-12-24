"""Piper adapter against the real ``piper-tts`` + onnxruntime, with a tiny fake voice.

The fake voice is a 3-node ONNX graph (phoneme ids -> 256 samples per id), so
phonemization (espeak-ng, bundled) and the session plumbing are real; no download.
"""

import json
import sys
import types

import pytest

from omnomnom.workloads.tts import NotCachedError, get_adapter_class
from omnomnom.workloads.tts.piper_adapter import repo_path, voice_parts

VOICE = "en_US-tiny-medium"
SR = 22050


def test_voice_names():
    assert voice_parts("en_US-ljspeech-medium") == {"lang": "en", "region": "US", "name": "ljspeech",
                                                    "quality": "medium"}
    assert repo_path("en_GB-alba-x_low") == "en/en_GB/alba/x_low"
    with pytest.raises(ValueError):
        voice_parts("ljspeech")


def _tiny_voice(folder):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    from omnomnom.workloads.tts.piper_adapter import piper_module

    id_map = piper_module().phoneme_ids.DEFAULT_PHONEME_ID_MAP
    graph = helper.make_graph(
        [helper.make_node("Cast", ["input"], ["f"], to=TensorProto.FLOAT),
         helper.make_node("Constant", [], ["k"], value=helper.make_tensor("k", TensorProto.FLOAT, [1], [1e-3])),
         helper.make_node("Constant", [], ["rep"], value=helper.make_tensor("rep", TensorProto.INT64, [2], [1, 256])),
         helper.make_node("Mul", ["f", "k"], ["s"]),
         helper.make_node("Tile", ["s", "rep"], ["output"])],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.INT64, [1, None]),
         helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
         helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, None])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    folder.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(folder / f"{VOICE}.onnx"))
    (folder / f"{VOICE}.onnx.json").write_text(json.dumps({
        "audio": {"sample_rate": SR, "quality": "medium"}, "espeak": {"voice": "en-us"},
        "inference": {"noise_scale": 0.667, "length_scale": 1, "noise_w": 0.8},
        "num_symbols": 256, "num_speakers": 1, "phoneme_id_map": id_map, "dataset": "tiny"}))
    return folder


@pytest.fixture
def real_piper():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("numpy")
    try:
        from omnomnom.workloads.tts.piper_adapter import piper_module

        piper_module()
    except ImportError:
        pytest.skip("piper-tts not installed")


@pytest.mark.parametrize("threads", [None, 1])
def test_piper_model_dir_offline(real_piper, tmp_path, threads):
    folder = _tiny_voice(tmp_path / "voices")
    a = get_adapter_class("piper")()
    params = {"voice": VOICE, "model_dir": str(folder), "cpu_threads": threads}
    assert a.check("cpu", "fp32", ["en"]) is None
    assert "precision" in a.check("cpu", "int8", ["en"])
    assert all(i["cached"] for i in a.cache_status(params))
    a.load("cpu", "fp32", params)  # load() without prefetch: local files only
    out = a.synthesize("Hello there. This is a second sentence.", "en")
    assert out.sample_rate == SR and out.meta["n_chunks"] == 2 and out.meta["n_phonemes"] > 10
    assert out.samples.dtype.name == "float32" and out.duration_s > 0
    assert out.samples.size % 256 == 0  # 256 samples per phoneme id in the fake model
    info = a.info()
    assert info["voice"] == VOICE and info["voice_dataset"] == "tiny" and info["providers"][0] == "CPUExecutionProvider"
    with pytest.raises(ValueError, match="speaks 'en'"):
        a.synthesize("Dzień dobry.", "pl")


def test_piper_cuda_unavailable_names_the_fix(monkeypatch):
    """CPU onnxruntime: unsupported with a reason; both packages installed: say that they clash."""
    import importlib.metadata as md

    from omnomnom.workloads.tts import piper_adapter

    ort = types.ModuleType("onnxruntime")
    ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(piper_adapter, "piper_module", lambda: None)
    installed = {"onnxruntime"}

    def version(name):
        if name not in installed:
            raise md.PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(md, "version", version)
    a = get_adapter_class("piper")()
    assert "separate venv" in a.check("cuda", "fp32", ["en"])
    installed.add("onnxruntime-gpu")
    assert "overwrite each other" in a.check("cuda", "fp32", ["en"])
    ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert a.check("cuda", "fp32", ["en"]) is None


@pytest.mark.parametrize("cuda_works", [True, False])
def test_piper_cuda_with_cpu_threads(real_piper, monkeypatch, tmp_path, cuda_works):
    """cpu_threads must not change the CUDA setup, and a silent CPU fallback is an error."""
    import onnxruntime

    seen = {}

    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            seen.update(providers=providers, threads=sess_options.intra_op_num_threads)

        def get_providers(self):
            return (["CUDAExecutionProvider"] if cuda_works else []) + ["CPUExecutionProvider"]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    monkeypatch.setattr(onnxruntime, "preload_dlls", lambda: seen.update(preloaded=True), raising=False)
    params = {"voice": VOICE, "model_dir": str(_tiny_voice(tmp_path)), "cpu_threads": 2}
    a = get_adapter_class("piper")()
    if cuda_works:
        a.load("cuda", "fp32", params)
    else:
        with pytest.raises(RuntimeError, match="did not enable CUDA"):
            a.load("cuda", "fp32", params)
    assert seen["preloaded"] and seen["threads"] == 2
    assert seen["providers"] == [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                                 "CPUExecutionProvider"]


def test_piper_missing_and_download(monkeypatch, tmp_path):
    """HF cache path and the never-download-unless-allowed rule (hub stubbed)."""
    hub = types.ModuleType("huggingface_hub")
    cache, downloads = {}, []

    def hf_hub_download(repo_id, filename, revision=None, local_dir=None):
        downloads.append(filename)
        cache[filename] = f"/hf/models--rhasspy--piper-voices/snapshots/{'b' * 40}/{filename}"
        return cache[filename]

    hub.hf_hub_download = hf_hub_download
    hub.try_to_load_from_cache = lambda repo_id, filename, revision=None: cache.get(filename)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    a = get_adapter_class("piper")()
    params = {}  # default voice
    st = a.cache_status(params)
    assert [i["name"] for i in st] == ["rhasspy/piper-voices/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx",
                                       "rhasspy/piper-voices/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json"]
    with pytest.raises(NotCachedError):
        a.prefetch(params)
    assert downloads == []
    a.prefetch(params, allow_download=True)
    assert len(downloads) == 2 and all(i["cached"] for i in a.cache_status(params))
    assert a.info()["model_revision"] == "b" * 40
