"""Load multiple team canonical tables for pooled training / evaluation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from .team_paths import TEAMS_DIR
from .team_slug import parse_team_canonical_filename


def iter_team_canonicals(
    teams_dir: Path | None = None,
    *,
    season_slug: str | list[str] | None = None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """
    Yield `(slug, df)` for each `data/teams/{slug}_{season}.csv` file.

    `season_slug`:
    - `None` (default): load **every** season file matching `*_{YYYY-YY}.csv`.
    - a string (e.g. `"2023-24"`): only that season token.
    - a list of strings: union of those seasons.
    """
    root = teams_dir or TEAMS_DIR
    if not root.exists():
        return
    if season_slug is None:
        allowed: set[str] | None = None
    elif isinstance(season_slug, str):
        allowed = {season_slug}
    else:
        allowed = set(season_slug)

    for path in sorted(root.glob("*.csv")):
        parsed = parse_team_canonical_filename(path.name)
        if not parsed:
            continue
        slug, season_token = parsed
        if allowed is not None and season_token not in allowed:
            continue
        # Legacy Cleveland slug: skip if ingest produced `cavaliers_{season}.csv` (same franchise twice in pool).
        if slug == "cavs" and (root / f"cavaliers_{season_token}.csv").exists():
            continue
        df = pd.read_csv(path, parse_dates=["GAME_DATE"])
        if "canonical_season" not in df.columns:
            df = df.copy()
            df["canonical_season"] = season_token
        yield slug, df


def load_pooled_teams(
    team_slugs: list[str] | None = None,
    *,
    teams_dir: Path | None = None,
    season_slug: str | list[str] | None = None,
) -> pd.DataFrame:
    """
    Concatenate canonical team CSVs.

    If `team_slugs` is None, loads every file discovered by `iter_team_canonicals`.

    `season_slug` defaults to **all** seasons on disk (multi-season pool). Pass
    `season_slug` from `team_paths.SEASON_SLUG` to restrict to a single season token (e.g. `"2023-24"`).
    """
    frames: list[pd.DataFrame] = []
    for slug, df in iter_team_canonicals(teams_dir=teams_dir, season_slug=season_slug):
        if team_slugs is not None and slug not in team_slugs:
            continue
        if "source_team" not in df.columns:
            df = df.copy()
            df["source_team"] = slug
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No team CSVs found under {teams_dir or TEAMS_DIR}")
    return pd.concat(frames, ignore_index=True)
