from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_render_readme_charts_smoke(tmp_path: Path) -> None:
    snap = REPO / "data" / "eval_snapshot.json"
    assert snap.is_file()
    subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "render_readme_charts.py"),
            "--json",
            str(snap),
            "--out-dir",
            str(tmp_path),
            "--png",
        ],
        check=True,
    )
    svg = tmp_path / "confusion_matrices.svg"
    assert svg.is_file() and svg.stat().st_size > 200
    png = tmp_path / "confusion_matrices.png"
    assert png.is_file() and png.stat().st_size > 500
