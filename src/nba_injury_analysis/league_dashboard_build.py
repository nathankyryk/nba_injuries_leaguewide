"""Fetch league gamelogs and rebuild nba_minutes_dashboard.html with all 30 teams."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from .boxscore_listing import enrich_current_status_from_boxscore_inactive
from .datasets import iter_team_canonicals
from .dashboard_risk_model import ensure_dashboard_risk_model, score_injury_risk_column
from .dashboard_html import write_dashboard_data_js
from .dashboard_payload import gamelogs_df_to_players_payload
from .league_gamelogs import build_team_gamelogs, fetch_league_player_and_team_logs, merge_canonical_injury_extras
from .labels import LABEL_VERSION
from .nba_team_accents import accent_for_abbr, full_name_for_abbr, nickname_for_abbr
from .paths import REPO_ROOT
from .team_risk_csv import load_canonical_team_risk_df
from .team_slug import nba_api_team_rows


def _load_eval_snapshot_metrics() -> dict[str, object] | None:
    """
    Best-effort: read `docs/img/eval_report_snapshot.json` and extract a small
    set of headline numbers (calibrated XGB, stacked, naive baseline) for the
    dashboard hero. Returns `None` if the snapshot is missing or unparsable so
    the dashboard still works without it.
    """
    snap_path = REPO_ROOT / "data" / "eval_snapshot.json"
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None

    pooled = snap.get("pooled_league_dashboard_xgb_tail25pct") or {}
    rows = pooled.get("rows") or []

    def _row(name: str) -> dict | None:
        for r in rows:
            if str(r.get("name")) == name:
                return r
        return None

    cal = _row("model_injury_risk_score_calibrated") or _row("model_injury_risk_score")
    stacked = _row("model_injury_risk_score_stacked")
    naive = _row("baseline_current_listing")

    def _fnum(x: object) -> float | None:
        try:
            if x is None:
                return None
            f = float(x)
            if f != f:  # NaN
                return None
            return f
        except (TypeError, ValueError):
            return None

    out: dict[str, object] = {
        "test_n": pooled.get("test_n"),
        "prevalence": _fnum(rows[0].get("prevalence")) if rows else None,
    }
    if cal:
        out["calibrated_auc"] = _fnum(cal.get("roc_auc"))
        out["calibrated_pr_auc"] = _fnum(cal.get("pr_auc"))
        out["calibrated_brier"] = _fnum(cal.get("brier"))
        out["calibrated_brier_skill_score"] = _fnum(cal.get("brier_skill_score"))
        out["calibrated_log_loss"] = _fnum(cal.get("log_loss"))
        out["calibrated_ece_10"] = _fnum(cal.get("ece_10"))
        out["calibrated_precision_at_30pct"] = _fnum(cal.get("precision_at_30pct"))
        out["calibrated_recall_at_30pct"] = _fnum(cal.get("recall_at_30pct"))
        out["calibrated_alert_rate_at_30pct"] = _fnum(cal.get("alert_rate_at_30pct"))
    if stacked:
        out["stacked_auc"] = _fnum(stacked.get("roc_auc"))
        out["stacked_pr_auc"] = _fnum(stacked.get("pr_auc"))
        out["stacked_brier"] = _fnum(stacked.get("brier"))
        out["stacked_log_loss"] = _fnum(stacked.get("log_loss"))
    if naive:
        out["naive_baseline_auc"] = _fnum(naive.get("roc_auc"))
        out["naive_baseline_pr_auc"] = _fnum(naive.get("pr_auc"))
        out["naive_baseline_brier"] = _fnum(naive.get("brier"))
    return out


def _canonical_identity(slug: str, df: pd.DataFrame) -> tuple[str, str, str, str]:
    """
    Build `(id, abbr, name, nickname)` for a canonical team frame without
    requiring nba_api lookups.

    Display strings come from the curated ``nba_team_accents.TEAM_FULL_NAME`` /
    ``TEAM_NICKNAME`` maps keyed by abbreviation. The canonical CSVs only carry
    the abbreviation in their ``team`` column, so trusting that column would
    leak ``"PHI"`` into the dashboard dropdown instead of ``"Philadelphia 76ers"``.
    """
    abbr = "UNK"
    if "TEAM_ABBREVIATION" in df.columns and df["TEAM_ABBREVIATION"].notna().any():
        abbr = str(df["TEAM_ABBREVIATION"].dropna().iloc[0]).strip().upper() or "UNK"

    slug_pretty = str(slug).replace("_", " ").title()
    name = full_name_for_abbr(abbr, fallback=slug_pretty)
    nickname = nickname_for_abbr(abbr, fallback=slug_pretty)

    team_id = slug
    if "TEAM_ID" in df.columns and df["TEAM_ID"].notna().any():
        team_id = str(df["TEAM_ID"].dropna().iloc[0]).strip() or slug

    return team_id, abbr, name, nickname


def build_league_payload(
    *,
    season: str,
    api_sleep_s: float,
    nba_timeout_s: float = 120.0,
    boxscore_listing: bool = True,
    boxscore_api_sleep_s: float = 0.22,
) -> dict:
    ensure_dashboard_risk_model()
    player_games, team_games = fetch_league_player_and_team_logs(season, nba_timeout_s=nba_timeout_s)
    season_slug = season.strip()
    inactive_cache: dict[str, pd.DataFrame | None] = {}

    teams_payload: list[dict] = []
    max_dates: list[object] = []
    for t in nba_api_team_rows():
        tid = str(t["id"])
        abbr = t["abbreviation"]
        name = t["full_name"]
        nickname = str(t.get("nickname") or "").strip() or name
        gl = build_team_gamelogs(
            season=season,
            team_id=tid,
            team_abbr=abbr,
            player_games=player_games,
            team_games=team_games,
            api_sleep_s=api_sleep_s,
            nba_timeout_s=nba_timeout_s,
        )
        risk_df = load_canonical_team_risk_df(abbr, season_slug=season_slug)
        gl = merge_canonical_injury_extras(gl, risk_df)
        if boxscore_listing:
            gl = enrich_current_status_from_boxscore_inactive(
                gl,
                cache=inactive_cache,
                api_sleep_s=boxscore_api_sleep_s,
                nba_timeout_s=nba_timeout_s,
            )
        gl = score_injury_risk_column(gl)
        if "GAME_DATE" in gl.columns and len(gl):
            try:
                max_dates.append(pd.to_datetime(gl["GAME_DATE"], errors="coerce").max())
            except Exception:
                pass

        players = gamelogs_df_to_players_payload(gl)
        if not players:
            continue
        teams_payload.append(
            {
                "id": tid,
                "abbr": abbr,
                "name": name,
                "nickname": nickname,
                "accent_color": accent_for_abbr(abbr),
                "players": players,
            }
        )

    teams_payload.sort(key=lambda x: (str(x.get("nickname") or x["name"]).lower(), x["abbr"]))
    cutoff = max(max_dates) if max_dates else None
    meta: dict[str, object] = {
        "label_version": LABEL_VERSION,
        "risk_artifact": "artifacts/dashboard_risk_xgb.joblib",
        "api_season_token": season,
        "n_teams": len(teams_payload),
        "last_game_date_in_payload": str(cutoff)[:10] if cutoff is not None and str(cutoff) != "NaT" else None,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metrics = _load_eval_snapshot_metrics()
    if metrics:
        meta["eval_metrics"] = metrics
    return {
        "season": season,
        "meta": meta,
        "teams": teams_payload,
    }


def build_league_payload_from_canonical(
    *,
    season_slug: str = "2023-24",
    teams_dir: Path | None = None,
) -> dict:
    """
    Offline payload builder:
    read canonical CSVs from disk, re-score with current artifact, and emit the
    same dashboard payload schema as `build_league_payload` without nba_api calls.
    """
    ensure_dashboard_risk_model()
    teams_payload: list[dict] = []
    max_dates: list[object] = []

    for slug, df in iter_team_canonicals(teams_dir=teams_dir, season_slug=season_slug):
        if "source_team" not in df.columns:
            df = df.copy()
            df["source_team"] = slug
        scored = score_injury_risk_column(df)

        if "GAME_DATE" in scored.columns and len(scored):
            try:
                max_dates.append(pd.to_datetime(scored["GAME_DATE"], errors="coerce").max())
            except Exception:
                pass

        players = gamelogs_df_to_players_payload(scored)
        if not players:
            continue

        team_id, abbr, name, nickname = _canonical_identity(slug, scored)
        teams_payload.append(
            {
                "id": team_id,
                "abbr": abbr,
                "name": name,
                "nickname": nickname,
                "accent_color": accent_for_abbr(abbr),
                "players": players,
            }
        )

    if not teams_payload:
        raise FileNotFoundError(f"No team CSVs found for season={season_slug!r} under {teams_dir}")

    teams_payload.sort(key=lambda x: (str(x.get("nickname") or x["name"]).lower(), x["abbr"]))
    cutoff = max(max_dates) if max_dates else None
    meta: dict[str, object] = {
        "label_version": LABEL_VERSION,
        "risk_artifact": "artifacts/dashboard_risk_xgb.joblib",
        "api_season_token": season_slug,
        "payload_source": "canonical_csv_offline",
        "n_teams": len(teams_payload),
        "last_game_date_in_payload": str(cutoff)[:10] if cutoff is not None and str(cutoff) != "NaT" else None,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metrics = _load_eval_snapshot_metrics()
    if metrics:
        meta["eval_metrics"] = metrics
    return {
        "season": season_slug,
        "meta": meta,
        "teams": teams_payload,
    }


def rebuild_league_dashboard(
    *,
    season: str = "2023-24",
    html_path: Path | None = None,
    api_sleep_s: float = 0.65,
    nba_timeout_s: float = 120.0,
    boxscore_listing: bool = True,
    boxscore_api_sleep_s: float = 0.22,
) -> Path:
    html_path = html_path or (REPO_ROOT / "nba_minutes_dashboard.html")
    payload = build_league_payload(
        season=season,
        api_sleep_s=api_sleep_s,
        nba_timeout_s=nba_timeout_s,
        boxscore_listing=boxscore_listing,
        boxscore_api_sleep_s=boxscore_api_sleep_s,
    )
    write_dashboard_data_js(html_path.parent, payload)
    nteams = len(payload["teams"])
    nplayers = sum(len(t["players"]) for t in payload["teams"])
    data_js = html_path.parent / "nba_dashboard_data.js"
    print(f"Updated {data_js} with {nteams} teams, {nplayers} player entries (API season={season})")
    return html_path


def rescore_league_dashboard_from_canonical(
    *,
    season: str = "2023-24",
    teams_dir: Path | None = None,
    html_path: Path | None = None,
) -> Path:
    """
    Offline equivalent of `rebuild_league_dashboard`:
    use on-disk canonical CSVs only, re-score with the current artifact, and
    rewrite `nba_dashboard_data.js`.
    """
    html_path = html_path or (REPO_ROOT / "nba_minutes_dashboard.html")
    payload = build_league_payload_from_canonical(
        season_slug=season,
        teams_dir=teams_dir,
    )
    write_dashboard_data_js(html_path.parent, payload)
    nteams = len(payload["teams"])
    nplayers = sum(len(t["players"]) for t in payload["teams"])
    data_js = html_path.parent / "nba_dashboard_data.js"
    print(
        "Updated "
        f"{data_js} with {nteams} teams, {nplayers} player entries "
        f"(offline canonical rescore, season={season})"
    )
    return html_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rebuild league-wide dashboard HTML (requires nba_api + network).")
    p.add_argument("--season", default="2023-24")
    p.add_argument("--html", type=Path, default=None, help="Dashboard HTML path (default: repo root)")
    p.add_argument("--api-sleep", type=float, default=0.65, help="Seconds between nba_api team calls")
    p.add_argument(
        "--nba-timeout",
        type=float,
        default=120.0,
        help="Per-request timeout (seconds) for stats.nba.com (default 120)",
    )
    p.add_argument(
        "--no-boxscore-listing",
        action="store_true",
        help="Skip BoxScoreSummary inactive → Current Status=Out enrichment (faster; fewer markers)",
    )
    p.add_argument(
        "--boxscore-api-sleep",
        type=float,
        default=0.22,
        help="Seconds between unique-game BoxScoreSummary calls (default 0.22)",
    )
    args = p.parse_args(argv)
    try:
        rebuild_league_dashboard(
            season=args.season,
            html_path=args.html,
            api_sleep_s=args.api_sleep,
            nba_timeout_s=args.nba_timeout,
            boxscore_listing=not args.no_boxscore_listing,
            boxscore_api_sleep_s=args.boxscore_api_sleep,
        )
    except ImportError as e:
        print("Missing dependency: pip install nba_api", file=sys.stderr)
        print(e, file=sys.stderr)
        return 1
    except Exception as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
