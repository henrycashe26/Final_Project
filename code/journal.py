"""Run logger. Appends one JSON line per invocation to results/runlog.jsonl."""
from __future__ import annotations

import json
import socket
import subprocess
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = REPO_ROOT / "results" / "runlog.jsonl"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return ""


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()
        return out[0] if out else "cpu"
    except Exception:
        return "cpu"


def log_run(stage, args=None, metrics=None, wall_seconds=None, notes=""):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "host": socket.gethostname(),
        "gpu": _gpu_name(),
        "sha": _git_sha(),
        "wall_s": wall_seconds,
        "args": args or {},
        "metrics": metrics or {},
        "notes": notes,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(row) + "\n")
