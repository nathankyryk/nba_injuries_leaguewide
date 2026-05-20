"""Canonical per-team CSV filenames under data/teams/ (see docs/DATA_LAYOUT.md)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .team_paths import SEASON_SLUG, TEAMS_DIR
from .team_slug import canonical_slug_for_nba_team_row

# Legacy slug map (filename is `{slug}_{season_slug}.csv`; season comes from the API rebuild/ingest).
TEAM_RISK_LEGACY_SLUG_BY_ABBR: dict[str, str] = {
    "IND": "pacers",
    "CHI": "bulls",
    "CLE": "cavaliers",
}


def _canonical_path_for_abbr(team_abbr: str, *, season_slug: str | None = None) -> Path | None:
    token = (season_slug or SEASON_SLUG).strip()
    abbr = team_abbr.upper()
    if abbr in TEAM_RISK_LEGACY_SLUG_BY_ABBR:
        slug = TEAM_RISK_LEGACY_SLUG_BY_ABBR[abbr]
        p = TEAMS_DIR / f"{slug}_{token}.csv"
        if p.exists():
            return p
        if abbr == "CLE":
            legacy = TEAMS_DIR / f"cavs_{token}.csv"
            if legacy.exists():
                return legacy
    try:
        from nba_api.stats.static import teams as nba_teams

        row = next((t for t in nba_teams.get_teams() if t["abbreviation"] == abbr), None)
    except Exception:
        row = None
    if not row:
        return None
    slug = canonical_slug_for_nba_team_row(row)
    if not slug:
        return None
    p = TEAMS_DIR / f"{slug}_{token}.csv"
    return p if p.exists() else None


def load_canonical_team_risk_df(team_abbr: str, *, season_slug: str | None = None) -> pd.DataFrame | None:
    """Load `data/teams/{slug}_{season}.csv` when present (extras for listing + optional true_injury_flag)."""
    path = _canonical_path_for_abbr(team_abbr, season_slug=season_slug)
    if path is None:
        return None
    return pd.read_csv(path, parse_dates=["GAME_DATE"])
