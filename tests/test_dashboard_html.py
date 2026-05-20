from __future__ import annotations

import json
from pathlib import Path

from nba_injury_analysis.dashboard_html import inject_dashboard_payload, write_dashboard_data_js


def test_inject_legacy_then_new_shape() -> None:
    legacy = """<script>
const DATA = {"season":"x","team":"T","players":[]};
    let currentPlayer = DATA.players[0]?.player || null;
    let metric = 1;
</script>"""
    payload = {
        "season": "2023-24",
        "teams": [{"id": "1", "abbr": "IND", "name": "Pacers", "nickname": "Pacers", "accent_color": "#000", "players": []}],
    }
    once = inject_dashboard_payload(legacy, payload)
    assert "DATA.teams[0]" in once
    assert "currentTeamIdx" in once
    twice = inject_dashboard_payload(once, payload)
    assert twice.count('"teams"') == 1


def test_write_dashboard_data_js_roundtrip(tmp_path: Path) -> None:
    payload = {
        "season": "2023-24",
        "teams": [
            {
                "id": "1",
                "abbr": "IND",
                "name": "Indiana Pacers",
                "nickname": "Pacers",
                "accent_color": "#002D62",
                "players": [],
            }
        ],
    }
    path = write_dashboard_data_js(tmp_path, payload)
    text = path.read_text(encoding="utf-8")
    assert "const DATA" in text
    assert "currentTeamIdx" in text
    start = text.index("const DATA = ") + len("const DATA = ")
    blob = text[start:].split(";", 1)[0]
    assert json.loads(blob) == payload
