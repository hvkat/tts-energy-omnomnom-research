"""Model cache preflight with the dummy adapter's fake weights file."""

import json
from pathlib import Path

from omnomnom.cli import main
from omnomnom.runner import cache

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp_path):
    weights = tmp_path / "weights.bin"
    cfg = {
        "schema_version": "0.1",
        "experiment": {"name": "c", "output_dir": str(tmp_path / "out")},
        "protocol": {"repetitions": 1, "warmup_runs": 0, "idle_baseline_s": 0, "group_idle_s": 0,
                     "cooldown": {"mode": "none"}},
        "meters": ["psutil"],
        "models": [{"id": "dummy", "adapter": "dummy", "devices": ["cpu"], "languages": ["en"],
                    "params": {"cache_file": str(weights), "load_s": 0, "work_s_per_char": 0}}],
        "prompts": {"corpus": str(ROOT / "prompts" / "v0.jsonl"), "ids": ["en-xs-01"]},
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    return p, weights, cfg["models"]


def test_never_download_fails_before_measuring(tmp_path, capsys):
    p, weights, _ = _cfg(tmp_path)
    assert main(["run", str(p), "--download", "never"]) == 1
    out = capsys.readouterr().out
    assert "NOT cached" in out and "omnomnom cache" in out
    assert not weights.exists() and not (tmp_path / "out").exists()  # no session, nothing measured


def test_cache_command_downloads_then_run_offline(tmp_path, capsys):
    p, weights, _ = _cfg(tmp_path)
    assert main(["cache", str(p)]) == 1 and not weights.exists()  # status only
    assert main(["cache", str(p), "--download"]) == 0 and weights.exists()
    assert main(["cache", str(p)]) == 0
    assert main(["run", str(p), "--download", "never"]) == 0
    assert "all 1 item(s) cached" in capsys.readouterr().out


def test_ask_policy(tmp_path):
    _, weights, models = _cfg(tmp_path)
    asked = []
    assert not cache.ensure_cached(models, "ask", ask=lambda q: asked.append(q) or "n")
    assert len(asked) == 1 and "~1 MB" in asked[0] and not weights.exists()
    assert cache.ensure_cached(models, "ask", ask=lambda q: "y") and weights.exists()
    assert cache.ensure_cached(models, "ask", ask=lambda q: 1 / 0)  # cached: never asks again


def test_always_policy_and_no_tty(tmp_path, monkeypatch):
    _, weights, models = _cfg(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert not cache.ensure_cached(models, "ask")  # no terminal -> do not download silently
    assert cache.ensure_cached(models, "always") and weights.exists()


def test_print_status_shows_cached_commit_to_pin(capsys):
    h = "0123456789abcdef0123456789abcdef01234567"
    items = [{"name": "a", "cached": True, "path": f"/hf/models--x--y/snapshots/{h}/config.json"},
             {"name": "b", "cached": True, "path": f"C:\\hf\\models--x--y\\snapshots\\{h}"},
             {"name": "spacy", "cached": True, "path": None}]
    assert cache.snapshot_revisions(items) == [h]
    cache.print_status({"m": {"items": items, "error": None}})
    assert f'"revision": "{h}"' in capsys.readouterr().out
