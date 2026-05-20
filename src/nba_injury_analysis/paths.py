from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

RUNS_DIR = REPO_ROOT / "runs"
LOGS_DIR = RUNS_DIR / "logs"
MANIFESTS_DIR = RUNS_DIR / "manifests"
