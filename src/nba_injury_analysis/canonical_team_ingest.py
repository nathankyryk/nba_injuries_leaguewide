"""Fetch all franchises via nba_api and write canonical `data/teams/{slug}_{season}.csv` tables."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .dashboard_risk_model import RISK_MODEL_PATH, score_injury_risk_column
from .labels import add_injury_labels
from .league_gamelogs import build_team_gamelogs, fetch_league_player_and_team_logs, merge_canonical_injury_extras
from .team_paths import TEAMS_DIR
from .team_risk_csv import load_canonical_team_risk_df
from .team_slug import canonical_slug_for_nba_team_row, nba_api_team_rows


def _prepare_gamelogs_for_canonical(gl: pd.DataFrame) -> pd.DataFrame:
    out = gl.copy()
    if "Current Status" not in out.columns:
        out["Current Status"] = np.nan
    if "Reason" not in out.columns:
        out["Reason"] = ""
    out = add_injury_labels(out, player_col="player_name")
    return out


def _maybe_score(df: pd.DataFrame, *, do_score: bool) -> pd.DataFrame:
    if not do_score:
        return df
    if not RISK_MODEL_PATH.exists():
        return df
    try:
        return score_injury_risk_column(df)
    except Exception:
        return df


def build_canonical_frame_for_team(
    *,
    season: str,
    team_row: dict,
    player_games: pd.DataFrame,
    team_games: pd.DataFrame,
    api_sleep_s: float,
    nba_timeout_s: float,
) -> pd.DataFrame:
    tid = str(team_row["id"])
    abbr = team_row["abbreviation"]
    slug = canonical_slug_for_nba_team_row(team_row)
    gl = build_team_gamelogs(
        season=season,
        team_id=tid,
        team_abbr=abbr,
        player_games=player_games,
        team_games=team_games,
        api_sleep_s=api_sleep_s,
        nba_timeout_s=nba_timeout_s,
    )
    risk_df = load_canonical_team_risk_df(abbr, season_slug=season_slug_from_api_season(season))
    gl = merge_canonical_injury_extras(gl, risk_df)
    gl = _prepare_gamelogs_for_canonical(gl)
    gl["source_team"] = slug
    return gl


def season_slug_from_api_season(season: str) -> str:
    """nba_api season string matches filename token (e.g. `2023-24`)."""
    return season.strip()


def ingest_season_to_teams_dir(
    season: str,
    *,
    teams_dir: Path | None = None,
    api_sleep_s: float = 0.85,
    nba_timeout_s: float = 120.0,
    skip_existing: bool = True,
    force: bool = False,
    score: bool = True,
) -> list[tuple[str, Path, int, str]]:
    """
    Write one CSV per franchise for `season`.

    Returns list of (slug, path, n_rows, status) where status is `written`, `skipped`, or `failed:...`.
    """
    root = teams_dir or TEAMS_DIR
    root.mkdir(parents=True, exist_ok=True)
    token = season_slug_from_api_season(season)
    player_games, team_games = fetch_league_player_and_team_logs(season, nba_timeout_s=nba_timeout_s)
    results: list[tuple[str, Path, int, str]] = []

    for team_row in nba_api_team_rows():
        slug = canonical_slug_for_nba_team_row(team_row)
        path = root / f"{slug}_{token}.csv"
        if skip_existing and not force and path.exists():
            try:
                n = len(pd.read_csv(path))
            except Exception:
                n = -1
            results.append((slug, path, n, "skipped"))
            continue
        try:
            gl: pd.DataFrame | None = None
            last_err: Exception | None = None
            for attempt in range(6):
                try:
                    gl = build_canonical_frame_for_team(
                        season=season,
                        team_row=team_row,
                        player_games=player_games,
                        team_games=team_games,
                        api_sleep_s=api_sleep_s,
                        nba_timeout_s=nba_timeout_s,
                    )
                    break
                except Exception as e:
                    last_err = e
                    if attempt < 5:
                        time.sleep(min(45.0, 3.0 * (2**attempt)))
            if gl is None:
                assert last_err is not None
                raise last_err
            gl = _maybe_score(gl, do_score=score)
            gl.to_csv(path, index=False)
            results.append((slug, path, len(gl), "written"))
        except Exception as e:
            results.append((slug, path, 0, f"failed:{e}"))

    return results


def run_multi_season_ingest(
    seasons: list[str],
    *,
    teams_dir: Path | None = None,
    api_sleep_s: float = 0.85,
    nba_timeout_s: float = 120.0,
    skip_existing: bool = True,
    force: bool = False,
    score: bool = True,
) -> int:
    """Run ingest for each season in order. Prints a short summary per season."""
    all_ok = True
    for season in seasons:
        print(f"--- season={season} ---", flush=True)
        rows = ingest_season_to_teams_dir(
            season,
            teams_dir=teams_dir,
            api_sleep_s=api_sleep_s,
            nba_timeout_s=nba_timeout_s,
            skip_existing=skip_existing,
            force=force,
            score=score,
        )
        n_written = sum(1 for _, _, _, st in rows if st == "written")
        n_skip = sum(1 for _, _, _, st in rows if st == "skipped")
        n_fail = sum(1 for _, _, _, st in rows if st.startswith("failed"))
        for slug, path, n, st in rows:
            if st != "written":
                print(f"  {slug}: {st} ({path.name})", flush=True)
        print(f"  summary: written={n_written} skipped={n_skip} failed={n_fail}", flush=True)
        if n_fail:
            all_ok = False
    if not all_ok:
        print(
            "Some teams failed (timeouts or API errors). Re-run with the same command; "
            "use --force to overwrite partial files.",
            file=sys.stderr,
        )
        return 1
    print(
        f"Done. Canonical CSVs under {teams_dir or TEAMS_DIR}. "
        "Re-train the artifact if the pool changed: delete artifacts/dashboard_risk_xgb.joblib "
        "then python -m nba_injury_analysis.cli train-risk-artifact",
        flush=True,
    )
    return 0


def default_multi_seasons() -> list[str]:
    """
    Default seasons for ingest.

    Only 2023-24 ships by default — the project's injury label source
    (`nbainjuries.injury.get_reportdata`) provides reliable daily NBA injury
    reports for that season. Older seasons can still be added with
    `--season YYYY-YY` but will have empty `Current Status`/`Reason` unless a
    parallel label source is wired in for them.
    """
    return ["2023-24"]
