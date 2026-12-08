"""Load and validate experiment configs (JSON, checked against the bundled schema)."""

from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema


class ConfigError(ValueError):
    pass


def load_schema() -> dict[str, Any]:
    return json.loads(resources.files("omnomnom").joinpath("schemas/config.schema.json").read_text("utf-8"))


def _fill_defaults(instance: Any, schema: dict[str, Any]) -> None:
    """Fill "default" values for missing object properties (recursively)."""
    if not isinstance(instance, dict):
        return
    for key, sub in schema.get("properties", {}).items():
        if key not in instance and "default" in sub:
            instance[key] = copy.deepcopy(sub["default"])
        if key in instance:
            if sub.get("type") == "object" or "properties" in sub:
                _fill_defaults(instance[key], sub)
            elif sub.get("type") == "array" and isinstance(instance[key], list) and "properties" in sub.get("items", {}):
                for item in instance[key]:
                    _fill_defaults(item, sub["items"])


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Return a list of human-readable problems (empty = valid)."""
    v = jsonschema.Draft202012Validator(load_schema())
    errors = []
    for e in sorted(v.iter_errors(cfg), key=lambda e: list(e.absolute_path)):
        where = "/".join(str(p) for p in e.absolute_path) or "<root>"
        errors.append(f"{where}: {e.message}")
    if not errors:
        ids = [m["id"] for m in cfg["models"]]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            errors.append(f"models: duplicate id(s) {dup}")
        cd = cfg.get("protocol", {}).get("cooldown", {})
        if cd.get("mode") == "temperature" and cd.get("max_gpu_temp_c") is None:
            errors.append("protocol/cooldown: mode 'temperature' needs max_gpu_temp_c")
    return errors


def load_config(path: str | Path) -> dict[str, Any]:
    """Read, validate and return the config with schema defaults filled in."""
    p = Path(path)
    try:
        cfg = json.loads(p.read_text("utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"{p}: invalid JSON: {e}") from e
    problems = validate_config(cfg)
    if problems:
        raise ConfigError(f"{p}: invalid config:\n  " + "\n  ".join(problems))
    _fill_defaults(cfg, load_schema())
    cfg["experiment"].setdefault("output_dir", f"results/{cfg['experiment']['name']}")
    return cfg
