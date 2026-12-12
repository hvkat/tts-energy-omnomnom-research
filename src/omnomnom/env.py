"""Environment manifest: everything needed to interpret / reproduce a session."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION, __version__
from ._exe import exe
from .meters.base import Meter


def cpu_name() -> str | None:
    """Marketing CPU name, e.g. '11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz'."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            ).stdout.strip() or None
    except Exception:
        pass
    return platform.processor() or None


def _run(cmd: list[str], cwd: str | None = None) -> str | None:
    try:
        r = subprocess.run([exe(cmd[0]), *cmd[1:]], capture_output=True, text=True, timeout=10, cwd=cwd)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def power_mode() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import psutil

        b = psutil.sensors_battery()
        if b is not None:
            out["ac_plugged"] = b.power_plugged
            out["battery_percent"] = b.percent
    except Exception:
        pass
    if sys.platform == "win32":
        out["windows_power_scheme"] = _run(["powercfg", "/getactivescheme"])
    elif sys.platform.startswith("linux"):
        for key, p in {
            "platform_profile": "/sys/firmware/acpi/platform_profile",
            "cpufreq_governor": "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
            "energy_perf_preference": "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
        }.items():
            try:
                out[key] = Path(p).read_text().strip()
            except OSError:
                pass
    out["note"] = "record the OEM performance mode manually if it is not visible here"
    return out


def package_versions(names=("omnomnom", "psutil", "nvidia-ml-py", "jsonschema", "numpy", "torch",
                            "onnxruntime", "onnxruntime-gpu", "kokoro")) -> dict[str, str]:
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            pass
    return out


def git_info() -> dict[str, Any]:
    cwd = str(Path.cwd())
    commit = _run(["git", "rev-parse", "HEAD"], cwd)
    if commit is None:
        return {}
    dirty = _run(["git", "status", "--porcelain"], cwd)
    return {"commit": commit, "dirty": bool(dirty)}


def torch_info() -> dict[str, Any] | None:
    try:
        import torch
    except Exception:
        return None
    d: dict[str, Any] = {"version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        d["cuda_version"] = torch.version.cuda
        d["cudnn_version"] = torch.backends.cudnn.version()
        d["device_name"] = torch.cuda.get_device_name(0)
    return d


def config_hash(cfg: Any) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def collect_manifest(meters: list[Meter], skipped: dict[str, str] | None = None,
                     config: Any = None) -> dict[str, Any]:
    m: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "omnomnom_version": __version__,
        "created_unix": time.time(),
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {
            "hostname": socket.gethostname(),
            "os": platform.system(),
            "os_release": platform.release(),
            "os_version": platform.version(),
            "machine": platform.machine(),
            "cpu_name": cpu_name(),
        },
        "python": {"version": sys.version.split()[0], "executable": sys.executable},
        "packages": package_versions(),
        "torch": torch_info(),
        "power": power_mode(),
        "git": git_info(),
        "meters": {
            "active": {mt.name: _safe_info(mt) for mt in meters},
            "skipped": skipped or {},
        },
    }
    if config is not None:
        m["config"] = config
        m["config_hash"] = config_hash(config)
    return m


def _safe_info(m: Meter) -> dict[str, Any]:
    try:
        return m.info()
    except Exception as e:
        return {"error": str(e)}
