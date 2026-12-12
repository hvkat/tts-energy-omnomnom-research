"""Aggregation, figures and the Markdown report: ``omnomnom report <session>...``.

Outputs in ``out_dir`` (the CLI uses ``reports/<name>-<YYYYMMDD-HHMMSS>/``)::

    reports/mvp-results.md          the report (regenerated, do not edit by hand)
    reports/mvp-summary.csv         one row per group: median, q1, q3 of every metric
    reports/mvp-runs.csv            one row per measured run (tidy, raw values)
    reports/figures/mvp-*.png       figures (needs matplotlib: pip install -e ".[report]")
"""

from __future__ import annotations

from pathlib import Path

from .aggregate import asr_by_setup, summarize, tidy_runs
from .export import export_session, local_identity, scrub, scrub_text, session_hostnames
from .load import Session, load_session, load_sessions
from .markdown import build_report, write_csv

__all__ = ["Session", "load_session", "load_sessions", "summarize", "tidy_runs", "build_report",
           "export_session", "make_report"]


def make_report(paths: list[str | Path], out_dir: str | Path = "reports", name: str = "mvp",
                title: str | None = None, notes: str | Path | None = None, plots: bool = True) -> dict[str, Path]:
    """Load sessions, write CSVs, figures and the Markdown report. Returns the written paths.

    The CSVs and the report are meant to be shared, so absolute paths, the home folder,
    user and host names are scrubbed from them (see ``export.scrub``).
    """
    from . import plots as plotmod

    sessions = load_sessions(list(paths))
    ident = local_identity(session_hostnames(s.path for s in sessions))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(sessions)
    runs = tidy_runs(sessions)
    written: dict[str, Path] = {
        "summary_csv": write_csv(out_dir / f"{name}-summary.csv", scrub(summary, ident)),
        "runs_csv": write_csv(out_dir / f"{name}-runs.csv", scrub(runs, ident)),
    }
    figures: dict[str, Path] = {}
    plots_note = None
    if plots:
        ok, why = plotmod.available()
        if ok:
            figures = plotmod.make_all(summary, runs, asr_by_setup(sessions), out_dir / "figures", name)
        else:
            plots_note = why
    else:
        plots_note = "--no-plots"
    notes_text = Path(notes).read_text("utf-8") if notes else None
    md_path = out_dir / f"{name}-results.md"
    text = build_report(
        sessions, title=title or f"{name.upper()} results", figures=figures, out_md=md_path,
        csv_paths={"medians and IQR per group": written["summary_csv"],
                   "one row per measured run": written["runs_csv"]},
        notes=notes_text, plots_note=plots_note)
    md_path.write_text(scrub_text(text, ident) + "\n", encoding="utf-8")
    written["report"] = md_path
    written.update({f"fig_{k}": v for k, v in figures.items()})
    return written
