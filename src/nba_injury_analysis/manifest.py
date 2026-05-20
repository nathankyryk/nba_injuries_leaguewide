from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, UTC
from pathlib import Path

from .paths import MANIFESTS_DIR


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def current_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()
    except Exception:
        return "unknown"


@dataclass
class RunManifest:
    run_id: str
    command: str
    started_at_utc: str
    completed_at_utc: str
    success: bool
    git_sha: str = field(default_factory=current_git_sha)
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def write_manifest(manifest: RunManifest) -> Path:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MANIFESTS_DIR / f"{manifest.run_id}.json"
    output_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return output_path
