"""Stable filesystem slug for each NBA franchise (matches `data/teams/{slug}_{season}.csv`)."""
from __future__ import annotations

import re
from typing import Any

_CANONICAL_CSV_RE = re.compile(r"^(.+)_(\d{4}-\d{2})\.csv$")


def parse_team_canonical_filename(filename: str) -> tuple[str, str] | None:
    """
    Parse `data/teams/{slug}_{season}.csv` basename into (slug, season_token).

    Slug may contain underscores (e.g. `trail_blazers_2023-24.csv`).
    """
    m = _CANONICAL_CSV_RE.match(filename)
    if not m:
        return None
    return m.group(1), m.group(2)


def canonical_slug_for_nba_team_row(row: dict[str, Any]) -> str:
    """Lowercase slug from `nba_api.stats.static.teams.get_teams()` row."""
    nick = str(row.get("nickname") or "").strip()
    if nick:
        return nick.lower().replace(" ", "_")
    full = str(row.get("full_name") or "").strip()
    if full:
        return full.lower().replace(" ", "_")
    return str(row.get("abbreviation") or "unknown").lower()


def nba_api_team_rows() -> list[dict[str, Any]]:
    from nba_api.stats.static import teams

    rows = teams.get_teams()
    if len(rows) != 30:
        raise RuntimeError(f"Expected 30 NBA teams from nba_api.stats.static.teams, got {len(rows)}")
    return rows
