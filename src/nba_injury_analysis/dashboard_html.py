"""Write dashboard payload to `nba_dashboard_data.js` (split from HTML to avoid huge single-line HTML)."""
from __future__ import annotations

import json
import re
from pathlib import Path


def write_dashboard_data_js(repo_root: Path, payload: object) -> Path:
    """Write globals consumed by `nba_dashboard_app.js`."""
    path = repo_root / "nba_dashboard_data.js"
    payload_json = json.dumps(payload, separators=(",", ":"))
    path.write_text(
        '"use strict";\n'
        f"const DATA = {payload_json};\n"
        "let currentTeamIdx = 0;\n"
        "let currentPlayer = DATA.teams[0]?.players[0]?.player || null;\n",
        encoding="utf-8",
    )
    return path


def inject_dashboard_payload(html_text: str, payload: object) -> str:
    """Replace inline `const DATA = ...` block (legacy single-file HTML). Prefer `write_dashboard_data_js`."""
    payload_json = json.dumps(payload, separators=(",", ":"))
    block = (
        "const DATA = "
        + payload_json
        + ";\n"
        "    let currentTeamIdx = 0;\n"
        "    let currentPlayer = DATA.teams[0]?.players[0]?.player || null;"
    )
    if re.search(r"let currentTeamIdx", html_text):
        pattern = r"const DATA = [\s\S]*?\n    let currentTeamIdx = \d+;\n    let currentPlayer = [^;]+;"
    else:
        pattern = r"const DATA = [\s\S]*?\n    let currentPlayer = [^;]+;"
    m = re.search(pattern, html_text)
    if not m:
        raise ValueError("Could not find dashboard DATA block to replace in HTML")
    return html_text[: m.start()] + block + html_text[m.end() :]


def write_dashboard_bundle(repo_root: Path, payload: object) -> None:
    """Update `nba_dashboard_data.js` next to the static shell `nba_minutes_dashboard.html`."""
    write_dashboard_data_js(repo_root, payload)
