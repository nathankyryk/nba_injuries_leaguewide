"""
Inject NBA pregame injury-report context (`Current Status`, `Reason`) into
canonical team gamelogs, using the `nbainjuries` package.

This is the league-wide analog of the original Pacers-only methodology from
`nba_injury_analysis_pre_day1/initialization.ipynb`. The same column semantics
(`Current Status`, `Reason`) and the same `labels.add_injury_labels` regexes
are reused so the trained model stays compatible with the existing feature
pipeline.

Pipeline:

1. Read every canonical team CSV under `data/teams/` (optionally filtered by
   season and team slug).
2. Collect the **union of all GAME_DATE values** across teams — each date is
   fetched **once** from `nbainjuries.injury.get_reportdata`, cached to
   `data/injury_reports/{YYYY-MM-DD}.csv`. Subsequent runs reuse the cache.
3. For each team, filter the cached reports by the team's full name (e.g.
   `"Indiana Pacers"`), convert `Player Name` from `"Last, First"` to
   `"First Last"`, merge on `(GAME_DATE, player_name)` using a left join.
4. Fill missing labels — players who do not appear on the daily report are
   `Current Status = "Available"`, `Reason = "N/A"` (matches the notebook).
5. Re-run `labels.add_injury_labels` so `true_injury_flag` /
   `next_game_injury` reflect the newly populated injury-report context.
6. Write the enriched frame back to the canonical CSV in place.

Pure side-effect-free helpers are exposed for unit testing; the orchestrator
returns a per-team summary dict.
"""
from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .labels import add_injury_labels
from .team_paths import TEAMS_DIR
from .team_slug import canonical_slug_for_nba_team_row, parse_team_canonical_filename


# nbainjuries publishes a 5 PM ET report each game day; this is the same
# fetch time used in the original notebook (`hour=17, minute=30`).
DEFAULT_REPORT_HOUR = 17
DEFAULT_REPORT_MINUTE = 30


@dataclass
class TeamIngestSummary:
    slug: str
    season: str
    full_name: str
    rows_total: int
    rows_with_injury_status: int
    true_injury_flag_sum: int
    next_game_injury_sum: int


def format_nba_name(nba_name: object) -> str:
    """`"Haliburton, Tyrese"` → `"Tyrese Haliburton"`. Pass-through if no comma."""
    if not isinstance(nba_name, str):
        return str(nba_name)
    txt = nba_name.strip()
    if "," in txt:
        parts = [p.strip() for p in txt.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return txt


def _cache_path_for_date(cache_dir: Path, date_str: str) -> Path:
    return cache_dir / f"{date_str}.csv"


def _missing_marker_path(cache_dir: Path, date_str: str) -> Path:
    """Sentinel file written when nbainjuries returns no report for a date."""
    return cache_dir / f"{date_str}.missing"


def fetch_single_day_report(
    date_str: str,
    *,
    cache_dir: Path,
    report_hour: int = DEFAULT_REPORT_HOUR,
    report_minute: int = DEFAULT_REPORT_MINUTE,
    max_attempts: int = 3,
    sleep_between_attempts_s: float = 2.0,
) -> pd.DataFrame | None:
    """
    Fetch the injury report for `date_str` (YYYY-MM-DD), caching to disk.

    Returns:
        DataFrame with at minimum `Team`, `Player Name`, `Current Status`, `Reason`
        columns (and `GAME_DATE` injected as `date_str`), or `None` if the report
        is unavailable for that date (cached as a sentinel `.missing` file so
        subsequent runs skip the network round trip).
    """
    cache_path = _cache_path_for_date(cache_dir, date_str)
    missing_path = _missing_marker_path(cache_dir, date_str)
    if cache_path.exists():
        return pd.read_csv(cache_path, dtype={"GAME_DATE": str})
    if missing_path.exists():
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        from nbainjuries import injury
    except ImportError as exc:
        raise ImportError(
            'nbainjuries is required. Install with: pip install nbainjuries  '
            '(or pip install -e ".[dashboard]")'
        ) from exc

    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(
        hour=report_hour, minute=report_minute
    )

    report: pd.DataFrame | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            report = injury.get_reportdata(dt, return_df=True)
            break
        except Exception:
            if attempt == max_attempts:
                break
            time.sleep(sleep_between_attempts_s)

    if report is None or (hasattr(report, "empty") and report.empty):
        missing_path.write_text(date_str, encoding="utf-8")
        return None

    needed = ["Team", "Player Name", "Current Status", "Reason"]
    for col in needed:
        if col not in report.columns:
            report[col] = pd.NA
    report = report[needed].copy()
    report["GAME_DATE"] = date_str
    report.to_csv(cache_path, index=False)
    return report


def fetch_reports_for_dates(
    dates: Iterable[str],
    *,
    cache_dir: Path,
    api_sleep_s: float = 0.4,
    progress: bool = True,
) -> dict[str, pd.DataFrame | None]:
    """
    Fetch every date in `dates` once, returning `{date_str: DataFrame|None}`.
    Cached dates incur no network call (and no sleep).
    """
    out: dict[str, pd.DataFrame | None] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    dates_sorted = sorted(set(str(d) for d in dates))
    total = len(dates_sorted)
    for i, ds in enumerate(dates_sorted, start=1):
        cached = _cache_path_for_date(cache_dir, ds).exists() or _missing_marker_path(
            cache_dir, ds
        ).exists()
        df = fetch_single_day_report(ds, cache_dir=cache_dir)
        out[ds] = df
        if progress:
            status = "cached" if cached else ("fetched" if df is not None else "missing")
            print(f"  [{i}/{total}] {ds} {status}", flush=True)
        if not cached and api_sleep_s > 0:
            time.sleep(api_sleep_s)
    return out


def merge_team_injury_reports(
    gamelogs: pd.DataFrame,
    reports_by_date: dict[str, pd.DataFrame | None],
    *,
    team_full_name: str,
) -> pd.DataFrame:
    """
    Pure function: merge the cached daily reports into a single team's
    gamelogs and return the enriched frame. The label step is intentionally
    separated so this function stays trivially testable.
    """
    gl = gamelogs.copy()
    gl["GAME_DATE"] = pd.to_datetime(gl["GAME_DATE"])
    gl["__date_str"] = gl["GAME_DATE"].dt.strftime("%Y-%m-%d")

    team_rows: list[pd.DataFrame] = []
    for date_str, report in reports_by_date.items():
        if report is None or len(report) == 0:
            continue
        sub = report.loc[report["Team"].astype(str) == team_full_name].copy()
        if sub.empty:
            continue
        sub["player_name"] = sub["Player Name"].apply(format_nba_name)
        sub["__date_str"] = str(date_str)
        team_rows.append(sub[["__date_str", "player_name", "Current Status", "Reason"]])

    if team_rows:
        master = pd.concat(team_rows, ignore_index=True).drop_duplicates(
            subset=["__date_str", "player_name"], keep="last"
        )
    else:
        master = pd.DataFrame(
            columns=["__date_str", "player_name", "Current Status", "Reason"]
        )

    if "Current Status" in gl.columns:
        gl = gl.drop(columns=["Current Status"])
    if "Reason" in gl.columns:
        gl = gl.drop(columns=["Reason"])

    merged = gl.merge(master, on=["__date_str", "player_name"], how="left")
    merged["Current Status"] = merged["Current Status"].fillna("Available")
    merged["Reason"] = merged["Reason"].fillna("N/A")
    merged = merged.drop(columns=["__date_str"])
    return merged


def enrich_team_csv_in_place(
    csv_path: Path,
    reports_by_date: dict[str, pd.DataFrame | None],
    *,
    team_full_name: str,
    season: str,
) -> TeamIngestSummary:
    """
    Read one canonical team CSV, merge injury reports, recompute labels,
    and write back to the same path. Returns a small summary dict.
    """
    df = pd.read_csv(csv_path, parse_dates=["GAME_DATE"])
    enriched = merge_team_injury_reports(
        df, reports_by_date, team_full_name=team_full_name
    )
    labeled = add_injury_labels(enriched, player_col="player_name")
    if "source_team" not in labeled.columns:
        parsed = parse_team_canonical_filename(csv_path.name)
        if parsed:
            labeled["source_team"] = parsed[0]
    if "canonical_season" not in labeled.columns:
        labeled["canonical_season"] = season
    labeled.to_csv(csv_path, index=False)
    return TeamIngestSummary(
        slug=parse_team_canonical_filename(csv_path.name)[0] if parse_team_canonical_filename(csv_path.name) else "",
        season=season,
        full_name=team_full_name,
        rows_total=len(labeled),
        rows_with_injury_status=int((labeled["Current Status"] != "Available").sum()),
        true_injury_flag_sum=int(pd.to_numeric(labeled["true_injury_flag"], errors="coerce").fillna(0).sum()),
        next_game_injury_sum=int(pd.to_numeric(labeled["next_game_injury"], errors="coerce").fillna(0).sum()),
    )


# Aliases for franchises whose nba_api `full_name` differs from the name used
# in the daily NBA injury report. Add new mappings here if `nbainjuries`
# coverage reports list a team as 0 despite the team having had a real
# injury report that day (see `docs/INJURY_REPORTS.md`).
NBA_API_TO_INJURY_REPORT_NAME: dict[str, str] = {
    "Los Angeles Clippers": "LA Clippers",
}


def _team_slug_to_full_name() -> dict[str, str]:
    """Map canonical slug (e.g. `"pacers"`) → NBA injury-report team name (`"Indiana Pacers"`)."""
    from .team_slug import nba_api_team_rows

    out: dict[str, str] = {}
    for row in nba_api_team_rows():
        slug = canonical_slug_for_nba_team_row(row)
        full = str(row.get("full_name") or "").strip()
        if slug and full:
            out[slug] = NBA_API_TO_INJURY_REPORT_NAME.get(full, full)
    return out


def run_injury_report_ingest(
    *,
    teams_dir: Path | None = None,
    season: str | None = None,
    team_slugs: list[str] | None = None,
    cache_dir: Path | None = None,
    api_sleep_s: float = 0.4,
    progress: bool = True,
) -> list[TeamIngestSummary]:
    """
    For every canonical team CSV matching the filters, fetch its game-date
    injury reports (cached) and rewrite the CSV in place with populated
    `Current Status`, `Reason`, `true_injury_flag`, and `next_game_injury`.

    Returns one `TeamIngestSummary` per team CSV processed.
    """
    root = teams_dir or TEAMS_DIR
    cache_root = cache_dir or (root.parent / "injury_reports")
    full_name_map = _team_slug_to_full_name()
    summaries: list[TeamIngestSummary] = []

    candidate_paths: list[Path] = []
    for p in sorted(root.glob("*.csv")):
        parsed = parse_team_canonical_filename(p.name)
        if not parsed:
            continue
        slug, season_token = parsed
        if season is not None and season_token != season:
            continue
        if team_slugs is not None and slug not in team_slugs:
            continue
        candidate_paths.append(p)

    if not candidate_paths:
        return summaries

    all_dates: set[str] = set()
    per_path_dates: dict[Path, list[str]] = {}
    for p in candidate_paths:
        df = pd.read_csv(p, parse_dates=["GAME_DATE"])
        ds = df["GAME_DATE"].dt.strftime("%Y-%m-%d").unique().tolist()
        per_path_dates[p] = ds
        all_dates.update(ds)

    if progress:
        print(
            f"Discovered {len(all_dates)} unique game dates across "
            f"{len(candidate_paths)} team CSVs; cache: {cache_root}",
            flush=True,
        )
    reports = fetch_reports_for_dates(
        all_dates,
        cache_dir=cache_root,
        api_sleep_s=api_sleep_s,
        progress=progress,
    )

    for p in candidate_paths:
        parsed = parse_team_canonical_filename(p.name)
        assert parsed is not None
        slug, season_token = parsed
        full_name = full_name_map.get(slug)
        if not full_name:
            if progress:
                print(f"  skip {slug} ({p.name}): no nba_api full_name", flush=True)
            continue
        per_team_reports = {
            d: reports.get(d) for d in per_path_dates[p] if reports.get(d) is not None
        }
        summary = enrich_team_csv_in_place(
            p,
            per_team_reports,
            team_full_name=full_name,
            season=season_token,
        )
        summaries.append(summary)
        if progress:
            print(
                f"  {slug} ({season_token}): rows={summary.rows_total} "
                f"listed={summary.rows_with_injury_status} "
                f"injuries={summary.true_injury_flag_sum} "
                f"next_game_injuries={summary.next_game_injury_sum}",
                flush=True,
            )
    return summaries
