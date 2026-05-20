from __future__ import annotations

import argparse
import sys
from datetime import datetime, UTC
from pathlib import Path

from .canonical_team_ingest import default_multi_seasons, run_multi_season_ingest
from .eval_report import run_eval_report
from .paths import REPO_ROOT
from .team_paths import TEAMS_DIR


def _new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def cmd_rebuild_league_dashboard(args: argparse.Namespace) -> int:
    from .league_dashboard_build import rebuild_league_dashboard

    try:
        rebuild_league_dashboard(
            season=args.season,
            html_path=args.html,
            api_sleep_s=args.api_sleep,
            nba_timeout_s=args.nba_timeout,
            boxscore_listing=not getattr(args, "no_boxscore_listing", False),
            boxscore_api_sleep_s=float(getattr(args, "boxscore_api_sleep", 0.22)),
        )
    except ImportError as exc:
        print('Install nba_api: pip install nba_api  or  pip install -e ".[dashboard]"', file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def cmd_rescore_league_dashboard(args: argparse.Namespace) -> int:
    from .league_dashboard_build import rescore_league_dashboard_from_canonical

    try:
        teams_dir = args.teams_dir.resolve() if getattr(args, "teams_dir", None) else None
        rescore_league_dashboard_from_canonical(
            season=args.season,
            teams_dir=teams_dir,
            html_path=args.html,
        )
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def cmd_eval_report(args: argparse.Namespace) -> int:
    # `eval-report` prints unicode characters (en-dash, minus, arrows, ~=) that
    # the default Windows cp1252 console can't encode. Force stdout/stderr to
    # UTF-8 so the report doesn't bail mid-print into `eval_extensions_error`.
    try:
        for _stream in (sys.stdout, sys.stderr):
            reconf = getattr(_stream, "reconfigure", None)
            if callable(reconf):
                reconf(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raw = getattr(args, "json_out", "") or ""
    out_path = Path(raw).resolve() if str(raw).strip() else None
    seasons = list(args.seasons) if getattr(args, "seasons", None) else []
    season_slug: str | list[str] | None
    if not seasons:
        season_slug = None
    elif len(seasons) == 1:
        season_slug = seasons[0]
    else:
        season_slug = seasons
    teams_dir = args.teams_dir.resolve() if getattr(args, "teams_dir", None) else None
    raw_team = getattr(args, "team", "") or ""
    team_slugs = [s.strip().lower() for s in raw_team.split(",") if s.strip()] or None
    if getattr(args, "no_group_holdout", False):
        ght: list[str] | None = []
    elif getattr(args, "eval_holdout_teams", "").strip():
        ght = [s.strip().lower() for s in args.eval_holdout_teams.split(",") if s.strip()]
    else:
        ght = None
    run_eval_report(
        write_json=out_path,
        teams_dir=teams_dir,
        season_slug=season_slug,
        team_slugs=team_slugs,
        group_holdout_teams=ght,
    )
    return 0


def cmd_ingest_team_canonicals(args: argparse.Namespace) -> int:
    seasons = list(args.seasons) if args.seasons else default_multi_seasons()
    teams_dir = args.teams_dir.resolve() if args.teams_dir else None
    skip = not args.force
    try:
        return run_multi_season_ingest(
            seasons,
            teams_dir=teams_dir,
            api_sleep_s=args.api_sleep,
            nba_timeout_s=args.nba_timeout,
            skip_existing=skip,
            force=bool(args.force),
            score=not args.no_score,
        )
    except ImportError as exc:
        print('Install nba_api (and xgboost for scoring): pip install -e ".[dashboard]"', file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1


def cmd_train_risk_artifact(_args: argparse.Namespace) -> int:
    from nba_injury_analysis.dashboard_risk_model import ensure_dashboard_risk_model

    p = ensure_dashboard_risk_model()
    print(f"Dashboard risk model ready at {p}")
    return 0


def cmd_ingest_injury_reports(args: argparse.Namespace) -> int:
    """
    Enrich existing canonical team CSVs with daily NBA injury-report context
    pulled via the `nbainjuries` package. Re-runs `add_injury_labels` so
    `true_injury_flag` / `next_game_injury` reflect the populated data.

    Idempotent: per-date reports are cached under `data/injury_reports/` so
    re-runs skip the network round trip.
    """
    try:
        from nba_injury_analysis.injury_report_ingest import run_injury_report_ingest
    except ImportError as exc:
        print(exc, file=sys.stderr)
        return 1

    teams_dir = args.teams_dir.resolve() if getattr(args, "teams_dir", None) else None
    cache_dir = args.cache_dir.resolve() if getattr(args, "cache_dir", None) else None
    raw_team = getattr(args, "team", "") or ""
    team_slugs = [s.strip().lower() for s in raw_team.split(",") if s.strip()] or None
    season = args.season if getattr(args, "season", "") else None

    try:
        summaries = run_injury_report_ingest(
            teams_dir=teams_dir,
            season=season,
            team_slugs=team_slugs,
            cache_dir=cache_dir,
            api_sleep_s=float(args.api_sleep),
            progress=True,
        )
    except ImportError as exc:
        print(
            'nbainjuries not installed. pip install nbainjuries  or  pip install -e ".[dashboard]"',
            file=sys.stderr,
        )
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"\nProcessed {len(summaries)} team CSVs")
    if summaries:
        total_inj = sum(s.true_injury_flag_sum for s in summaries)
        total_rows = sum(s.rows_total for s in summaries)
        listed = sum(s.rows_with_injury_status for s in summaries)
        print(
            f"  total rows: {total_rows:,}  listed (non-Available): {listed:,}  "
            f"true_injury_flag positives: {total_inj:,}"
        )
    return 0


def cmd_tune_risk_artifact(args: argparse.Namespace) -> int:
    """
    Run grouped time-series CV grid search on the pooled panel and print a
    markdown ranking. Optionally write the full result (per-fold AUCs) to JSON.

    Does **not** rewrite the shipped XGB params automatically — the user reviews
    the result and decides whether to promote `best_params` into
    `dashboard_risk_model.league_dashboard_xgb_params`. This keeps the search
    transparent and avoids silent param drift on every run.
    """
    try:
        from nba_injury_analysis.datasets import load_pooled_teams
        from nba_injury_analysis.hyperparameter_search import run_grouped_time_series_search
    except ImportError as exc:
        print(exc, file=sys.stderr)
        return 1

    teams_dir = args.teams_dir.resolve() if getattr(args, "teams_dir", None) else None
    seasons = list(args.seasons) if getattr(args, "seasons", None) else []
    if not seasons:
        season_slug: str | list[str] | None = None
    elif len(seasons) == 1:
        season_slug = seasons[0]
    else:
        season_slug = seasons

    try:
        pool = load_pooled_teams(teams_dir=teams_dir, season_slug=season_slug)
    except FileNotFoundError as exc:
        print(f"No canonical team CSVs found: {exc}", file=sys.stderr)
        return 1

    raw_out = getattr(args, "json_out", "") or ""
    out_path = Path(raw_out).resolve() if str(raw_out).strip() else None

    res = run_grouped_time_series_search(
        pool,
        n_folds=int(args.n_folds),
        initial_train_frac=float(args.initial_train_frac),
        write_json=out_path,
    )

    print(f"\n## Hyperparameter search — grouped time-series CV ({res.n_folds} folds)\n")
    print("| rank | mean_auc | std_auc | max_depth | n_estimators | learning_rate |")
    print("| --- | --- | --- | --- | --- | --- |")
    for i, c in enumerate(res.candidates, start=1):
        p = c.params
        print(
            f"| {i} | {c.mean_auc:.4f} | {c.std_auc:.4f} | "
            f"{p.get('max_depth')} | {p.get('n_estimators')} | {p.get('learning_rate')} |"
        )

    print("\n### Best params (paste into `league_dashboard_xgb_params` if promoting)\n")
    print("```python")
    for k, v in res.best_params.items():
        print(f"{k}: {v!r}")
    print("```")
    if out_path:
        print(f"\nFull per-fold results written to {out_path}")
    return 0


def cmd_pool_manifest(args: argparse.Namespace) -> int:
    import json
    from datetime import timezone

    root = (args.teams_dir or TEAMS_DIR).resolve()
    if not root.is_dir():
        print(f"Not a directory: {root}", file=sys.stderr)
        return 1
    rows: list[dict] = []
    for p in sorted(root.glob("*_*.csv")):
        st = p.stat()
        try:
            rel = p.relative_to(REPO_ROOT)
        except ValueError:
            rel = p
        rows.append(
            {
                "path": str(rel).replace("\\", "/"),
                "bytes": st.st_size,
                "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    blob = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "n_files": len(rows),
        "files": rows,
    }
    raw = getattr(args, "json_out", "") or ""
    if str(raw).strip():
        outp = Path(raw).resolve()
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        print(f"Wrote {outp}")
    else:
        print(json.dumps(blob, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NBA injury analysis operational CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    p_league = subparsers.add_parser(
        "rebuild-league-dashboard",
        help="Fetch all 30 teams via nba_api and rebuild dashboard (requires: pip install nba_api)",
    )
    p_league.add_argument("--season", default="2023-24")
    p_league.add_argument("--html", type=Path, default=None, help="Dashboard HTML path (default: repo root)")
    p_league.add_argument("--api-sleep", type=float, default=0.65, help="Seconds between per-team nba_api calls")
    p_league.add_argument(
        "--nba-timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds for stats.nba.com (default 120)",
    )
    p_league.add_argument(
        "--no-boxscore-listing",
        action="store_true",
        help="Skip BoxScore inactive → Out markers (faster rebuild)",
    )
    p_league.add_argument(
        "--boxscore-api-sleep",
        type=float,
        default=0.22,
        help="Seconds between unique-game BoxScoreSummary calls (default 0.22)",
    )
    p_rescore = subparsers.add_parser(
        "rescore-league-dashboard",
        help="Offline rescore from existing data/teams CSVs -> nba_dashboard_data.js (no nba_api)",
    )
    p_rescore.add_argument("--season", default="2023-24")
    p_rescore.add_argument("--html", type=Path, default=None, help="Dashboard HTML path (default: repo root)")
    p_rescore.add_argument(
        "--teams-dir",
        type=Path,
        default=None,
        help=f"Alternate data/teams directory (default: {TEAMS_DIR})",
    )
    p_ingest = subparsers.add_parser(
        "ingest-team-canonicals",
        help="Fetch all 30 teams via nba_api → data/teams/{slug}_{season}.csv (default: 3 seasons)",
    )
    p_ingest.add_argument(
        "--season",
        action="append",
        dest="seasons",
        metavar="SEASON",
        help="nba_api season token (repeatable), e.g. 2023-24. Default: 2021-22 2022-23 2023-24",
    )
    p_ingest.add_argument(
        "--teams-dir",
        type=Path,
        default=None,
        help=f"Output directory (default: {TEAMS_DIR})",
    )
    p_ingest.add_argument(
        "--api-sleep",
        type=float,
        default=0.85,
        help="Seconds between per-team PlayerGameLogs calls (default 0.85)",
    )
    p_ingest.add_argument(
        "--nba-timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds for stats.nba.com (default 120)",
    )
    p_ingest.add_argument("--force", action="store_true", help="Overwrite existing canonical CSVs")
    p_ingest.add_argument(
        "--no-score",
        action="store_true",
        help="Skip injury_risk_score column (no xgboost / artifact needed)",
    )
    p_eval = subparsers.add_parser(
        "eval-report",
        help="League pooled model metrics, baselines, calibration, multi-horizon, holdouts",
    )
    p_eval.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to write machine-readable results JSON",
    )
    p_eval.add_argument(
        "--teams-dir",
        type=Path,
        default=None,
        help=f"Alternate data/teams directory (default: {TEAMS_DIR})",
    )
    p_eval.add_argument(
        "--season",
        action="append",
        dest="seasons",
        metavar="SEASON",
        help="Restrict pool to season token(s), e.g. 2023-24 (repeatable for multiple)",
    )
    p_eval.add_argument(
        "--team",
        type=str,
        default="",
        metavar="SLUGS",
        help="Comma-separated canonical slugs to include (default: all on disk), e.g. pacers,bulls",
    )
    p_eval.add_argument(
        "--eval-holdout-teams",
        type=str,
        default="",
        metavar="SLUGS",
        help="Comma-separated franchises to withhold entirely from train for group holdout "
        "(default: auto ~25%% of teams, deterministic).",
    )
    p_eval.add_argument(
        "--no-group-holdout",
        action="store_true",
        help="Skip whole-team franchise holdout block only (latest-season holdout still runs when ≥2 seasons)",
    )
    subparsers.add_parser(
        "train-risk-artifact",
        help="Train pooled XGB from data/teams/* CSVs → artifacts/dashboard_risk_xgb.joblib (no nba_api)",
    )
    p_inj = subparsers.add_parser(
        "ingest-injury-reports",
        help="Enrich existing data/teams/*.csv with NBA daily injury reports via nbainjuries (cached per date)",
    )
    p_inj.add_argument(
        "--teams-dir",
        type=Path,
        default=None,
        help=f"Alternate data/teams directory (default: {TEAMS_DIR})",
    )
    p_inj.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory to cache per-date injury reports (default: data/injury_reports/)",
    )
    p_inj.add_argument(
        "--season",
        type=str,
        default="",
        help="Restrict to one season token, e.g. 2023-24 (default: all on disk)",
    )
    p_inj.add_argument(
        "--team",
        type=str,
        default="",
        metavar="SLUGS",
        help="Comma-separated canonical slugs to include (default: all on disk)",
    )
    p_inj.add_argument(
        "--api-sleep",
        type=float,
        default=0.4,
        help="Seconds between fresh per-date nbainjuries fetches (cached dates skip sleep)",
    )
    p_tune = subparsers.add_parser(
        "tune-risk-artifact",
        help="Grouped time-series CV grid search on pooled panel (prints ranking; does not auto-promote)",
    )
    p_tune.add_argument(
        "--teams-dir",
        type=Path,
        default=None,
        help=f"Alternate data/teams directory (default: {TEAMS_DIR})",
    )
    p_tune.add_argument(
        "--season",
        action="append",
        dest="seasons",
        metavar="SEASON",
        help="Restrict pool to season token(s), e.g. 2023-24 (repeatable). Default: all seasons.",
    )
    p_tune.add_argument(
        "--n-folds",
        type=int,
        default=4,
        help="Number of forward-chaining chronological folds (default: 4)",
    )
    p_tune.add_argument(
        "--initial-train-frac",
        type=float,
        default=0.5,
        help="Pool fraction used as inner train at fold 0 (default: 0.5)",
    )
    p_tune.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to write per-fold results JSON",
    )
    p_man = subparsers.add_parser(
        "pool-manifest",
        help="List canonical data/teams CSV paths + sizes + mtimes (reproducibility snapshot)",
    )
    p_man.add_argument(
        "--teams-dir",
        type=Path,
        default=None,
        help=f"Teams directory (default: {TEAMS_DIR})",
    )
    p_man.add_argument(
        "--json-out",
        type=str,
        default="",
        metavar="PATH",
        help="Optional path to write manifest JSON (default: print to stdout)",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "rebuild-league-dashboard":
        return cmd_rebuild_league_dashboard(args)
    if args.command == "rescore-league-dashboard":
        return cmd_rescore_league_dashboard(args)
    if args.command == "ingest-team-canonicals":
        return cmd_ingest_team_canonicals(args)
    if args.command == "eval-report":
        return cmd_eval_report(args)
    if args.command == "train-risk-artifact":
        return cmd_train_risk_artifact(args)
    if args.command == "ingest-injury-reports":
        return cmd_ingest_injury_reports(args)
    if args.command == "tune-risk-artifact":
        return cmd_tune_risk_artifact(args)
    if args.command == "pool-manifest":
        return cmd_pool_manifest(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
