"""Canonical on-disk layout: one model-ready CSV per team under `data/teams/`."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
TEAMS_DIR = DATA_DIR / "teams"

# Season slug used in filenames (filesystem-friendly)
SEASON_SLUG = "2023-24"


def team_canonical_csv(team_slug: str, *, season_slug: str | None = None) -> Path:
    token = season_slug if season_slug is not None else SEASON_SLUG
    return TEAMS_DIR / f"{team_slug}_{token}.csv"
