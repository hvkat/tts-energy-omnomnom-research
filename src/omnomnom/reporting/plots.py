"""Static figures (PNG, matplotlib) for the Markdown report.

Conventions: one colour per *model* (fixed slot order, never cycled, same in
every figure); devices are small multiples (one panel each), so no figure needs
more than a few colours. Medians are dots, the IQR a line through them. Energy
and RTF axes are logarithmic: CPU and GPU differ by orders of magnitude.

matplotlib is optional (``pip install -e ".[report]"``); without it the report
is written without figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .aggregate import BUCKETS, KINDS

# Validated categorical palette (light surface), in fixed order.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#8c8c8c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
KIND_COLORS = {"gpu": "#6a4ce2", "cpu": "#008a17", "dram": "#ee7fac"}
DEVICE_TITLE = {"cpu": "CPU", "cuda": "GPU (CUDA)"}


def available() -> tuple[bool, str]:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False, 'matplotlib is not installed (pip install -e ".[report]")'
    return True, ""


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.axisbelow": True,
    })
    return plt


def entity(d: dict[str, Any], multi_machine: bool) -> str:
    return f"{d['model_id']} @ {d['machine']}" if multi_machine else d["model_id"]


def color_map(entities: list[str]) -> dict[str, str]:
    return {e: (SLOTS[i] if i < len(SLOTS) else OTHER) for i, e in enumerate(entities)}


def _devices(rows: list[dict[str, Any]]) -> list[str]:
    order = {"cpu": 0, "cuda": 1}
    return sorted({r["device"] for r in rows}, key=lambda d: (order.get(d, 9), d))


def _panels(plt, n: int, sharey: bool = True, width: float = 4.2, height: float = 3.4):
    fig, axes = plt.subplots(1, n, figsize=(width * n + 0.6, height), sharey=sharey, squeeze=False)
    return fig, list(axes[0])


def _legend(fig, colors: dict[str, str], used: list[str], marker: str = "o") -> None:
    from matplotlib.lines import Line2D

    if len(used) < 2:
        return
    handles = [Line2D([], [], color=colors[e], marker=marker, linestyle="", markersize=7) for e in used]
    fig.legend(handles, used, loc="lower center", ncol=min(len(used), 4), bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.24)


def _plain_log(ax, axis: str = "y") -> None:
    """Log axis with plain tick labels (0.1, 1, 10) instead of powers of ten."""
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def dot_interval(summary: list[dict[str, Any]], metric: str, ylabel: str, title: str, path: Path,
                 colors: dict[str, str], multi_machine: bool, log: bool = True,
                 ref_line: tuple[float, str] | None = None, scenario: str = "single") -> Path | None:
    """Median (dot) and IQR (line) per bucket; one panel per device, one colour per model."""
    rows = [d for d in summary if d["scenario"] == scenario and d.get(metric) is not None]
    if not rows:
        return None
    plt = _plt()
    devices = _devices(rows)
    fig, axes = _panels(plt, len(devices))
    buckets = [b for b in BUCKETS if any(d["bucket"] == b for d in rows)]
    used: list[str] = []
    for ax, dev in zip(axes, devices):
        drows = [d for d in rows if d["device"] == dev]
        ents = [e for e in colors if any(entity(d, multi_machine) == e for d in drows)]
        w = 0.6 / max(len(ents), 1)
        for j, e in enumerate(ents):
            if e not in used:
                used.append(e)
            xs, ys, lo, hi = [], [], [], []
            for i, b in enumerate(buckets):
                for d in drows:
                    if d["bucket"] == b and entity(d, multi_machine) == e:
                        x = i + (j - (len(ents) - 1) / 2) * w
                        xs.append(x)
                        ys.append(d[metric])
                        lo.append(d.get(f"{metric}_q1", d[metric]))
                        hi.append(d.get(f"{metric}_q3", d[metric]))
            for x, a, b in zip(xs, lo, hi):
                ax.plot([x, x], [a, b], color=colors[e], linewidth=2, solid_capstyle="round")
            ax.plot(xs, ys, linestyle="", marker="o", markersize=7, color=colors[e],
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        if ref_line:
            ax.axhline(ref_line[0], color=TEXT_2, linewidth=1, linestyle="--", zorder=1)
            ax.annotate(ref_line[1], xy=(1, ref_line[0]), xycoords=("axes fraction", "data"),
                        xytext=(-2, 3), textcoords="offset points", ha="right", va="bottom",
                        color=TEXT_2, fontsize=8)
        ax.set_xticks(range(len(buckets)), [b.upper() for b in buckets])
        ax.set_xlim(-0.6, len(buckets) - 0.4)
        ax.set_xlabel("prompt length bucket")
        ax.set_title(DEVICE_TITLE.get(dev, dev), loc="left")
        ax.grid(axis="x", visible=False)
        if log:
            ax.set_yscale("log")
            _plain_log(ax)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, y=1.0, ha="left", va="bottom", fontsize=11)
    _legend(fig, colors, used)
    return _save(fig, path)


def energy_vs_audio(runs: list[dict[str, Any]], path: Path, colors: dict[str, str],
                    multi_machine: bool) -> Path | None:
    """Every single-call run: net energy against audio length (log-log)."""
    rows = [r for r in runs if r.get("status") == "ok" and r.get("scenario") == "single"
            and r.get("energy_net_j") and r.get("energy_net_j") > 0 and r.get("t_audio_s")]
    if not rows:
        return None
    plt = _plt()
    devices = _devices(rows)
    fig, axes = _panels(plt, len(devices))
    used: list[str] = []
    for ax, dev in zip(axes, devices):
        for e in colors:
            pts = [r for r in rows if r["device"] == dev and entity(r, multi_machine) == e]
            if not pts:
                continue
            if e not in used:
                used.append(e)
            ax.scatter([r["t_audio_s"] for r in pts], [r["energy_net_j"] for r in pts], s=28,
                       color=colors[e], edgecolors="white", linewidths=1, alpha=0.9, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log(ax, "x")
        _plain_log(ax, "y")
        ax.set_xlabel("audio length (s)")
        ax.set_title(DEVICE_TITLE.get(dev, dev), loc="left")
    axes[0].set_ylabel("net energy per call (J)")
    fig.suptitle("Net energy per call vs. audio length, single calls (each dot = one run)",
                 x=0.01, y=1.0, ha="left", va="bottom", fontsize=11)
    _legend(fig, colors, used)
    return _save(fig, path)


def energy_split(summary: list[dict[str, Any]], path: Path, multi_machine: bool,
                 scenario: str = "single") -> Path | None:
    """Where the energy goes: median net J per audio second split into GPU / CPU / DRAM, per bucket."""
    rows = [d for d in summary if d["scenario"] == scenario
            and any(d.get(f"{k}_j_per_audio_s") is not None for k in KINDS)]
    if not rows:
        return None
    plt = _plt()
    labels = [f"{entity(d, multi_machine)} · {DEVICE_TITLE.get(d['device'], d['device'])} · {d['bucket'].upper()}"
              for d in rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(rows) + 1.4))
    y = list(range(len(rows)))[::-1]
    left = [0.0] * len(rows)
    kinds = [k for k in KINDS if any(d.get(f"{k}_j_per_audio_s") for d in rows)]
    for k in kinds:
        vals = [max(d.get(f"{k}_j_per_audio_s") or 0.0, 0.0) for d in rows]
        ax.barh(y, vals, left=left, height=0.62, color=KIND_COLORS[k], edgecolor="white", linewidth=2,
                label=k.upper())
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(y, labels)
    ax.set_xlabel("net energy per audio second (J/s = Wh per audio hour), medians")
    ax.grid(axis="y", visible=False)
    ax.set_title("Energy split by component (negative medians, i.e. below idle, shown as 0)",
                 loc="left", fontsize=10)
    if len(kinds) > 1:
        ax.legend(loc="lower right")
    return _save(fig, path)


def asr_bars(asr: list[dict[str, Any]], path: Path, colors: dict[str, str], multi_machine: bool) -> Path | None:
    rows = [d for d in asr if d.get("wer") is not None]
    if not rows:
        return None
    plt = _plt()
    devices = _devices(rows)
    fig, axes = _panels(plt, len(devices), width=3.4)
    used: list[str] = []
    for ax, dev in zip(axes, devices):
        drows = [d for d in rows if d["device"] == dev]
        names = [entity(d, multi_machine) for d in drows]
        for e in names:
            if e not in used:
                used.append(e)
        vals = [100 * d["wer"] for d in drows]
        ax.bar(range(len(drows)), vals, width=0.55, color=[colors.get(e, OTHER) for e in names],
               edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.1f}", xy=(i, v), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(drows)), names, rotation=20, ha="right")
        ax.set_title(DEVICE_TITLE.get(dev, dev), loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("WER (%), pooled, Whisper round-trip")
    fig.suptitle("Intelligibility: word error rate of the synthesized audio", x=0.01, y=1.0, ha="left", va="bottom", fontsize=11)
    return _save(fig, path)


def thermal(runs: list[dict[str, Any]], path: Path, colors: dict[str, str], multi_machine: bool) -> Path | None:
    """Max temperature of each run against time since the session's first run."""
    series = [("gpu_temp_max_c", "GPU"), ("cpu_temp_max_c", "CPU")]
    series = [(k, n) for k, n in series if any(r.get(k) is not None for r in runs)]
    rows = [r for r in runs if r.get("status") == "ok" and r.get("t_rel_s") is not None]
    if not series or not rows:
        return None
    plt = _plt()
    fig, axes = _panels(plt, len(series), sharey=True, width=4.6)
    used: list[str] = []
    for ax, (key, name) in zip(axes, series):
        for e in colors:
            for dev, marker in (("cpu", "s"), ("cuda", "o")):
                pts = [r for r in rows if entity(r, multi_machine) == e and r["device"] == dev
                       and r.get(key) is not None]
                if not pts:
                    continue
                if e not in used:
                    used.append(e)
                ax.scatter([r["t_rel_s"] / 60 for r in pts], [r[key] for r in pts], s=22, marker=marker,
                           color=colors[e], edgecolors="white", linewidths=0.8, zorder=3)
        ax.set_xlabel("minutes since first run (session)")
        ax.set_title(f"{name} temperature (max during run)", loc="left")
    axes[0].set_ylabel("°C")
    fig.suptitle("Thermal state over the session (square = CPU run, circle = GPU run)",
                 x=0.01, y=1.0, ha="left", va="bottom", fontsize=11)
    _legend(fig, colors, used)
    return _save(fig, path)


def make_all(summary: list[dict[str, Any]], runs: list[dict[str, Any]], asr: list[dict[str, Any]],
             out_dir: Path, prefix: str) -> dict[str, Path]:
    """Write every figure that has data. Returns {figure id: path}."""
    multi = len({d["machine"] for d in summary}) > 1
    ents = list(dict.fromkeys(sorted(entity(d, multi) for d in summary)))
    colors = color_map(ents)
    out_dir = Path(out_dir)
    figs = {
        "j_per_audio_s": dot_interval(summary, "j_per_audio_s", "net J / audio s  (= Wh / audio h)",
                                      "Energy per second of audio (median, IQR), single calls",
                                      out_dir / f"{prefix}-j_per_audio_s.png", colors, multi),
        "rtf": dot_interval(summary, "rtf", "real-time factor (t_gen / t_audio)",
                            "Speed: real-time factor (median, IQR), single calls; below the line = faster than real time",
                            out_dir / f"{prefix}-rtf.png", colors, multi, ref_line=(1.0, "real time")),
        "energy_vs_audio": energy_vs_audio(runs, out_dir / f"{prefix}-energy_vs_audio.png", colors, multi),
        "energy_split": energy_split(summary, out_dir / f"{prefix}-energy_split.png", multi),
        "wer": asr_bars(asr, out_dir / f"{prefix}-wer.png", colors, multi),
        "thermal": thermal(runs, out_dir / f"{prefix}-thermal.png", colors, multi),
    }
    return {k: v for k, v in figs.items() if v is not None}
