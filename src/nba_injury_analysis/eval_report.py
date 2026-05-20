"""CLI-backed evaluation report: league-wide dashboard model first, then slice-specific baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import (
    audit_next_game_injury_shift_consistency,
    calendar_global_holdout_mask,
    chronological_tail_mask,
    default_team_holdout_slugs,
    eval_rows,
    holdout_earliest_season_mask,
    holdout_latest_season_mask,
    holdout_team_mask,
    per_group_eval,
)


def _cell(v: object) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _print_table(title: str, rows: list[dict]) -> None:
    print(f"\n## {title}\n")
    if not rows:
        print("_no rows_")
        return
    keys = list(rows[0].keys())
    print("| " + " | ".join(keys) + " |")
    print("| " + " | ".join("---" for _ in keys) + " |")
    for r in rows:
        print("| " + " | ".join(_cell(r[k]) for k in keys) + " |")


def _json_sanitize(obj: object) -> object:
    """Make eval-report JSON strict (no NaN/Infinity)."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    if hasattr(obj, "item"):  # numpy scalar
        try:
            return _json_sanitize(obj.item())
        except Exception:
            return str(obj)
    return obj


def _model_auc_from_eval_rows(rows: list[dict]) -> float | None:
    for row in rows:
        if row.get("name") == "model_injury_risk_score":
            v = row.get("roc_auc")
            if v is not None and v == v:
                return float(v)
    return None


def _pooled_league_dashboard_eval(
    out: dict,
    *,
    teams_dir: Path | None = None,
    season_slug: str | list[str] | None = None,
    team_slugs: list[str] | None = None,
    group_holdout_teams: list[str] | None = None,
) -> None:
    """
    Fit league dashboard XGB on the 75% chronological train split only, then score the 25% tail
    (per source_team) on held-out rows only: honest metrics for the league-wide model spec.
    """
    try:
        from .dashboard_risk_model import fit_league_dashboard_xgb_train_frame
        from .datasets import load_pooled_teams
        from .league_risk_features import DASHBOARD_RISK_FEATURE_COLUMNS, ensure_workload_features_for_risk
    except Exception:
        return
    try:
        pool = load_pooled_teams(
            team_slugs=team_slugs,
            teams_dir=teams_dir,
            season_slug=season_slug,
        )
    except FileNotFoundError:
        return
    if "next_game_injury" not in pool.columns or "source_team" not in pool.columns:
        return
    base = ensure_workload_features_for_risk(pool.copy())
    aud = audit_next_game_injury_shift_consistency(base)
    out["label_shift_audit_next_game_injury"] = aud
    if aud.get("skipped"):
        pass
    elif not aud.get("ok", True):
        print(
            f"\n_WARNING: `next_game_injury` shift audit found {aud['n_mismatch']} / "
            f"{aud['n_checked']} mismatches vs next-row `true_injury_flag` "
            "(expected per `labels.add_injury_labels`); check player/date sort in ingest._\n"
        )
    else:
        print(
            f"\n_Label timing audit: `next_game_injury` aligns with next-row `true_injury_flag` "
            f"on n={aud['n_checked']} player-rows (player-sorted timelines)._"
        )

    scored = base.copy()
    test_m = chronological_tail_mask(scored, "source_team", test_frac=0.25)
    train_m = ~test_m
    train_part = scored.loc[train_m & scored["next_game_injury"].notna()]
    if len(train_part) < 200:
        return
    clf = fit_league_dashboard_xgb_train_frame(train_part)
    test_ix = scored.index[test_m & scored["next_game_injury"].notna()]
    X_te = (
        scored.loc[test_ix, DASHBOARD_RISK_FEATURE_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    scored["injury_risk_score"] = float("nan")
    scored.loc[test_ix, "injury_risk_score"] = clf.predict_proba(X_te.to_numpy(dtype=float))[:, 1]

    r = eval_rows(
        scored,
        test_mask=test_m,
        train_mask=train_m,
        model_score_col="injury_risk_score",
        player_col="player_name",
    )
    tail_model_auc = _model_auc_from_eval_rows(r["rows"])
    out["pooled_league_dashboard_xgb_tail25pct"] = r
    _print_table(
        "Pooled canonical teams: league dashboard XGB (same spec as artifact; refit on 75% train split only, "
        "eval on 25% chronological tail per source_team)",
        r["rows"],
    )
    print(f"\n_train n={r['train_n']}, test n={r['test_n']}_\n")

    pg = per_group_eval(
        scored,
        "source_team",
        y_col="next_game_injury",
        test_mask=test_m,
        train_mask=train_m,
        model_score_col="injury_risk_score",
        player_col="player_name",
    )
    out["pooled_league_dashboard_per_team"] = pg.to_dict(orient="records")
    _print_table(
        "Per-team (same split): league dashboard model vs baselines",
        pg.to_dict(orient="records"),
    )
    model_rows = pg.loc[pg["name"] == "model_injury_risk_score"].copy()
    finite = model_rows.loc[model_rows["roc_auc"].notna()].sort_values("group")
    out["pooled_league_dashboard_per_team_model_finite"] = finite.to_dict(orient="records")
    n_teams = int(model_rows["group"].nunique()) if len(model_rows) else 0
    n_def = len(finite)
    print(
        f"\n_{n_def} / {n_teams} franchises show a defined model ROC-AUC on the 25% tail. "
        "Blank cells in the table above mean the held-out tail for that team has a single class for "
        "`next_game_injury` (AUC is undefined), not a tooling bug._\n"
    )
    _print_table(
        "Per-team model only (ROC-AUC defined - see note above)",
        finite.to_dict(orient="records"),
    )

    try:
        from .eval_extras import run_tail_checklist_extensions

        ext = run_tail_checklist_extensions(
            scored,
            train_m,
            test_m,
            clf,
            train_part,
            finite_per_team=finite,
        )
        for k, v in ext.items():
            out[k] = v
        if ext.get("xgb_tail25pct_metrics_ci"):
            _print_table(
                "Headline tail XGB — probability/ranking metrics with 95% percentile bootstrap CIs (n_boot=1000)",
                [ext["xgb_tail25pct_metrics_ci"]],
            )
            print()
        if ext.get("calibrated_xgb_tail25pct_metrics_ci"):
            _print_table(
                "Isotonic-calibrated XGB on same tail — probability/ranking metrics with 95% percentile bootstrap CIs "
                "(calibrator fit on stratified-random 20%% holdout of train; base XGB never sees those rows)",
                [ext["calibrated_xgb_tail25pct_metrics_ci"]],
            )
            print()
        if ext.get("stacked_xgb_tail25pct_metrics_ci"):
            _print_table(
                "Stacked meta-learner on same tail — logistic over (calibrated_xgb, current_listing, "
                "roll5_prior_injury_rate) — keeps persistence baseline strength + adds workload signal",
                [ext["stacked_xgb_tail25pct_metrics_ci"]],
            )
            print()
            coefs = ext.get("stacked_meta_logistic_coefs")
            if coefs:
                intercept = ext.get("stacked_meta_logistic_intercept", float("nan"))
                print(
                    "_meta logistic weights: " +
                    ", ".join(f"{k}={v:+.3f}" for k, v in coefs.items()) +
                    f", intercept={float(intercept):+.3f}_\n"
                )
        if ext.get("reliability_bins_tail25pct"):
            _print_table(
                "Calibration — reliability bins (tail 25%, pooled XGB scores; mean_pred vs obs_rate)",
                ext["reliability_bins_tail25pct"],
            )
            print()
        if ext.get("calibrated_xgb_tail25pct_reliability_bins"):
            _print_table(
                "Calibration — reliability bins after isotonic calibration "
                "(should track mean_pred ~= obs_rate more closely than the uncalibrated bins above)",
                ext["calibrated_xgb_tail25pct_reliability_bins"],
            )
            print()
        if ext.get("logistic_same_features_tail25pct"):
            _print_table(
                "Alternative model — logistic regression (same 18 features, StandardScaler, balanced class_weight)",
                [ext["logistic_same_features_tail25pct"]],
            )
            print()
        if ext.get("ablation_zero_groups_tail25pct"):
            _print_table(
                "Ablation — refit XGB with feature group zeroed in train only (same tail test)",
                ext["ablation_zero_groups_tail25pct"],
            )
            print()
        if ext.get("permutation_importance_train_sample") and isinstance(
            ext["permutation_importance_train_sample"], list
        ):
            _print_table(
                "Global drivers — permutation importance (ROC-AUC, train subsample; higher = more loss when shuffled)",
                ext["permutation_importance_train_sample"],
            )
            print()
        for k in sorted(ext):
            if k.startswith("xgb_tail25pct_role_") and isinstance(ext[k], dict):
                _print_table(f"Fairness slice — {k}", [ext[k]])
                print()
        if ext.get("threshold_tuning_note"):
            print(f"\n_{ext['threshold_tuning_note']}_\n")
        if ext.get("xgb_test_at_tuned_threshold"):
            _print_table("XGB at tuned probability threshold (see note above)", [ext["xgb_test_at_tuned_threshold"]])
            print()
        bad = ext.get("per_team_auc_below_gate_0_55_n5000") or []
        if bad:
            print("\n## Per-team gate warnings (model AUC < 0.55 and n ≥ 5000 on tail)\n")
            for row in bad:
                print(f"- **{row.get('group')}**: AUC={row.get('roc_auc'):.4f}, n={int(row.get('n', 0))}")
            print()
        mh = ext.get("multi_horizon_tail25pct") or {}
        if isinstance(mh, dict) and any(
            isinstance(v, dict) and "roc_auc" in v for v in mh.values()
        ):
            rows = []
            for k, v in mh.items():
                if isinstance(v, dict) and "roc_auc" in v:
                    rows.append({"horizon": k, **v})
            if rows:
                _print_table(
                    "Multi-horizon XGB (same hyperparameters, refit per horizon on the train slice; same tail rows)",
                    rows,
                )
                print()
        if ext.get("local_high_risk_snapshots"):
            print("\n## Local snapshots — top tail risk rows (feature names ranked by |value − train median|)\n")
            for snap in ext["local_high_risk_snapshots"]:
                print(f"- {snap.get('player')} @ {snap.get('game_date')} score={snap.get('injury_risk_score'):.4f} → {snap.get('top_features_by_abs_delta_vs_train_median')}")
            print()
    except Exception as exc:
        out["eval_extensions_error"] = str(exc)
        print(f"\n_WARNING: extended eval block skipped: {exc}_\n")

    # --- Checklist §2: strict group holdouts (no rows from held-out units in train fit) ---
    if group_holdout_teams is None:
        hold_slugs = default_team_holdout_slugs(base["source_team"].dropna().unique().tolist())
    elif len(group_holdout_teams) == 0:
        hold_slugs = []
    else:
        hold_slugs = list(group_holdout_teams)

    def _fit_score_eval(
        work: pd.DataFrame,
        tr_m: pd.Series,
        te_m: pd.Series,
        *,
        title: str,
        out_key: str,
        note: str,
        min_train: int = 200,
    ) -> dict | None:
        tr_m = tr_m.reindex(work.index, fill_value=False)
        te_m = te_m.reindex(work.index, fill_value=False)
        tr_part = work.loc[tr_m & work["next_game_injury"].notna()]
        if len(tr_part) < min_train or not (te_m & work["next_game_injury"].notna()).any():
            return None
        clf_h = fit_league_dashboard_xgb_train_frame(tr_part)
        w = work.copy()
        w["injury_risk_score"] = float("nan")
        te_ix = work.index[te_m & work["next_game_injury"].notna()]
        Xh = (
            work.loc[te_ix, DASHBOARD_RISK_FEATURE_COLUMNS]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        w.loc[te_ix, "injury_risk_score"] = clf_h.predict_proba(Xh.to_numpy(dtype=float))[:, 1]
        rh = eval_rows(
            w,
            test_mask=te_m,
            train_mask=tr_m,
            model_score_col="injury_risk_score",
            player_col="player_name",
        )
        out[out_key] = {**rh, "note": note}
        _print_table(title, rh["rows"])
        print(f"\n_train n={rh['train_n']}, test n={rh['test_n']}_\n")
        return rh

    tr_cal, te_cal, cal_cutoff = calendar_global_holdout_mask(base, test_frac=0.25)
    if cal_cutoff is not None and te_cal.any():
        note_cal = f"first_test_row_game_date={cal_cutoff}"
        r_cal = _fit_score_eval(
            base,
            tr_cal,
            te_cal,
            title=(
                "Pooled calendar split — latest 25% of **all** rows after sorting the full pool by "
                "GAME_DATE (then row id); train only on earlier rows (same XGB spec, refit on train only). "
                "Contrasts with the headline split, which takes the 25% tail **per franchise**."
            ),
            out_key="pooled_league_dashboard_xgb_calendar_global_25pct",
            note=note_cal,
        )
        if r_cal and tail_model_auc is not None:
            auc_cal = _model_auc_from_eval_rows(r_cal["rows"])
            if auc_cal is not None and auc_cal == auc_cal:
                delta_cal = auc_cal - tail_model_auc
                print(
                    f"_vs per-team chronological tail model ROC-AUC: per-team_tail={tail_model_auc:.4f}, "
                    f"pool_calendar_global={auc_cal:.4f}, delta={delta_cal:+.4f} "
                    "(large gap means the two split geometries disagree; neither is a gold deployment test)._"
                )
                print()

    if hold_slugs:
        tr_h, te_h = holdout_team_mask(base, set(hold_slugs))
        note_teams = "held_out_teams=" + ",".join(sorted(hold_slugs))
        r_ht = _fit_score_eval(
            base,
            tr_h,
            te_h,
            title=(
                "Group holdout — entire franchise(s) withheld from training; "
                "eval only on those teams (same XGB spec, refit on train pool only)"
            ),
            out_key="pooled_league_dashboard_xgb_holdout_whole_teams",
            note=note_teams,
        )
        if r_ht and tail_model_auc is not None:
            auc_ht = _model_auc_from_eval_rows(r_ht["rows"])
            if auc_ht is not None and auc_ht == auc_ht:
                delta = auc_ht - tail_model_auc
                print(
                    f"_vs chronological tail model ROC-AUC: tail={tail_model_auc:.4f}, "
                    f"whole-team holdout={auc_ht:.4f}, delta={delta:+.4f} "
                    "(large negative drop suggests weak cross-franchise generalization)._"
                )
                print()

    tr_s, te_s, latest_season = holdout_latest_season_mask(base)
    if latest_season and te_s.any():
        note_season = f"held_out_season={latest_season}"
        r_hs = _fit_score_eval(
            base,
            tr_s,
            te_s,
            title=(
                "Group holdout — latest season withheld from training; "
                "eval only on that season (same XGB spec, refit on prior seasons only)"
            ),
            out_key="pooled_league_dashboard_xgb_holdout_latest_season",
            note=note_season,
        )
        if r_hs and tail_model_auc is not None:
            auc_s = _model_auc_from_eval_rows(r_hs["rows"])
            if auc_s is not None and auc_s == auc_s:
                delta_s = auc_s - tail_model_auc
                print(
                    f"_vs chronological tail model ROC-AUC: tail={tail_model_auc:.4f}, "
                    f"latest-season holdout ({latest_season})={auc_s:.4f}, delta={delta_s:+.4f} "
                    "(large negative drop suggests calendar / rule drift vs older seasons)._"
                )
                print()

    tr_e, te_e, earliest_season = holdout_earliest_season_mask(base)
    if earliest_season and te_e.any():
        note_es = f"held_out_season={earliest_season}"
        r_he = _fit_score_eval(
            base,
            tr_e,
            te_e,
            title=(
                "Group holdout — earliest season withheld from training; "
                "eval only on that season (same XGB spec, refit on later seasons only)"
            ),
            out_key="pooled_league_dashboard_xgb_holdout_earliest_season",
            note=note_es,
        )
        if r_he and tail_model_auc is not None:
            auc_e = _model_auc_from_eval_rows(r_he["rows"])
            if auc_e is not None and auc_e == auc_e:
                delta_e = auc_e - tail_model_auc
                print(
                    f"_vs chronological tail model ROC-AUC: tail={tail_model_auc:.4f}, "
                    f"earliest-season holdout ({earliest_season})={auc_e:.4f}, delta={delta_e:+.4f} "
                    "(stress for cold-start / older rulebook vs recent seasons)._"
                )
                print()


def run_eval_report(
    *,
    write_json: Path | None = None,
    teams_dir: Path | None = None,
    season_slug: str | list[str] | None = None,
    team_slugs: list[str] | None = None,
    group_holdout_teams: list[str] | None = None,
) -> dict:
    out: dict = {}

    _pooled_league_dashboard_eval(
        out,
        teams_dir=teams_dir,
        season_slug=season_slug,
        team_slugs=team_slugs,
        group_holdout_teams=group_holdout_teams,
    )

    if write_json:
        write_json.parent.mkdir(parents=True, exist_ok=True)
        safe = _json_sanitize(out)
        write_json.write_text(json.dumps(safe, indent=2), encoding="utf-8")
        print(f"\nWrote {write_json}\n")

    return out
