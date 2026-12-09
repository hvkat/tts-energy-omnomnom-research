from omnomnom.cli import main
from omnomnom.models_list import scan_dir, scan_hf_cache


def _touch(p, data=b"x" * 1024):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_scan_hf_cache(tmp_path, capsys, monkeypatch):
    snap = tmp_path / "models--hexgrad--Kokoro-82M" / "snapshots" / ("a" * 40)
    for f in ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt", "voices/bf_emma.pt"):
        _touch(snap / f)
    _touch(tmp_path / "models--other--thing" / "snapshots" / "b" / "model.safetensors")
    (r, other) = scan_hf_cache(tmp_path)
    assert r["repo_id"] == "hexgrad/Kokoro-82M" and r["adapter"] == "kokoro"
    assert r["weights"] == ["kokoro-v1_0.pth"] and r["voices"] == ["af_heart", "bf_emma"]
    assert other["adapter"] is None
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert main(["models"]) == 0  # default location = HF_HUB_CACHE
    out = capsys.readouterr().out
    assert "hexgrad/Kokoro-82M" in out and "adapter: kokoro" in out and "2 voices" in out


def test_scan_plain_dir(tmp_path, capsys):
    k = tmp_path / "tts" / "kokoro"
    for f in ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt"):
        _touch(k / f)
    _touch(tmp_path / "piper" / "en_US-amy.onnx")
    _touch(tmp_path / "notes" / "readme.txt")
    rows = {r["location"]: r for r in scan_dir(tmp_path)}
    assert set(rows) == {str(k), str(tmp_path / "piper")}
    assert rows[str(k)]["adapter"] == "kokoro" and rows[str(k)]["voices"] == ["af_heart"]
    assert main(["models", str(tmp_path)]) == 0
    assert '"model_dir"' in capsys.readouterr().out
    assert main(["models", str(tmp_path / "notes")]) == 1  # nothing found
