"""Run tracking utilities for reproducible experiments."""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional


def _safe_run_name(name: str) -> str:
    """Return a filesystem-friendly run name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip())
    cleaned = cleaned.strip("-.")
    return cleaned or "run"


def default_run_name(script_path: str) -> str:
    """Generate a default run name from a script path and timestamp."""
    stem = os.path.splitext(os.path.basename(script_path))[0]
    ts = _dt.datetime.now().strftime("%H%M%S")
    return _safe_run_name(f"{stem}_{ts}")


def create_run_dir(run_root: str, run_name: str) -> str:
    """Create a dated run directory and return its path."""
    date_str = _dt.date.today().strftime("%Y-%m-%d")
    run_dir = os.path.join(run_root, date_str, _safe_run_name(run_name))
    os.makedirs(run_dir, exist_ok=True)
    for sub in ["plots", "tables"]:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    return run_dir


def write_text(path: str, text: str) -> None:
    """Write text to a path, ensuring parent directory exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def snapshot_config(config_path: Optional[str], config: Dict[str, Any], run_dir: str) -> str:
    """Persist a config snapshot (file copy preferred, JSON fallback)."""
    if config_path and os.path.exists(config_path):
        dst = os.path.join(run_dir, "config_snapshot.yaml")
        shutil.copyfile(config_path, dst)
        return dst
    dst = os.path.join(run_dir, "config_snapshot.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    return dst


def write_command(run_dir: str, argv: Iterable[str]) -> str:
    """Persist the command line used for the run."""
    cmd = " ".join(argv)
    path = os.path.join(run_dir, "command.txt")
    write_text(path, cmd + "\n")
    return path


def write_git_commit(run_dir: str, repo_root: str) -> str:
    """Persist the current git commit hash if available."""
    path = os.path.join(run_dir, "git_commit.txt")
    commit = "unknown"
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except Exception:
        commit = "unknown"
    write_text(path, commit + "\n")
    return path


def write_metrics_json(run_dir: str, metrics: Dict[str, Any]) -> str:
    """Write metrics JSON to the run directory."""
    path = os.path.join(run_dir, "metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
    return path


def update_results_summary(
    docs_dir: str,
    latest_summary: Dict[str, Any],
    history_entry: Optional[str] = None,
) -> str:
    """Update docs/RESULTS_SUMMARY.md with a latest summary and history."""
    os.makedirs(docs_dir, exist_ok=True)
    path = os.path.join(docs_dir, "RESULTS_SUMMARY.md")
    prev_history = ""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        marker = "## Run History"
        if marker in content:
            prev_history = content.split(marker, 1)[1].lstrip()

    timestamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Results Summary",
        "",
        "## Latest Run",
        f"- updated_at: {timestamp}",
    ]
    for key, value in latest_summary.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Run History")
    if history_entry:
        lines.append(history_entry)
    if prev_history:
        lines.append(prev_history.rstrip())
    lines.append("")
    write_text(path, "\n".join(lines))
    return path


def update_figure_catalog(
    docs_dir: str,
    entries: List[Dict[str, str]],
) -> str:
    """Append figure entries to docs/FIGURE_CATALOG.md."""
    os.makedirs(docs_dir, exist_ok=True)
    path = os.path.join(docs_dir, "FIGURE_CATALOG.md")
    if not os.path.exists(path):
        write_text(path, "# Figure Catalog\n\n")
    with open(path, "a", encoding="utf-8") as f:
        for entry in entries:
            f.write(f"- {entry['path']}: {entry['caption']}\n")
    return path


def resolve_repo_root(script_dir: str) -> str:
    """Resolve repository root based on script location."""
    return os.path.abspath(os.path.join(script_dir, os.pardir))


def build_run_context(
    script_path: str,
    run_root: str,
    run_name: Optional[str],
) -> Dict[str, str]:
    """Create run directory and return core paths for run tracking."""
    if not run_name:
        run_name = default_run_name(script_path)
    run_dir = create_run_dir(run_root, run_name)
    return {"run_dir": run_dir, "run_name": run_name}
