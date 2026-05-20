"""Spot-check tool: print (abbr, nickname, name) for each team in nba_dashboard_data.js."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    js_path = REPO / "nba_dashboard_data.js"
    text = js_path.read_text(encoding="utf-8")
    blob = text.split("const DATA = ", 1)[1].split(";", 1)[0]
    payload = json.loads(blob)
    teams = payload.get("teams", [])
    print(f"teams in payload: {len(teams)}")
    for t in teams:
        print(f"  {t.get('abbr','?'):>3}  {t.get('nickname','?'):<14}  {t.get('name','?')}")
    abbrs_with_short_names = [t for t in teams if len(str(t.get("name", ""))) <= 5]
    if abbrs_with_short_names:
        print("WARNING: these teams still have abbreviation-style names:")
        for t in abbrs_with_short_names:
            print(f"  abbr={t.get('abbr')!r} name={t.get('name')!r}")
        return 1
    print("OK: every team has a full franchise name.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
