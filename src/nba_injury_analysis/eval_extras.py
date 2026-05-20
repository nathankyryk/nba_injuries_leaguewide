"""Checklist §3–§5 extensions for `eval-report`: calibration bins, logistic baseline, ablations, importances."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dashboard_risk_model import (
    fit_calibrated_dashboard_classifier_train_frame,
    fit_league_dashboard_xgb_train_frame,
)
from .evaluation import binary_metrics, binary_metrics_with_ci, confusion_matrix_counts, reliability_bins
from .league_risk_features import ABLATION_FEATURE_GROUPS, DASHBOARD_RISK_FEATURE_COLUMNS
from .stacking import fit_stacked_dashboard_classifier_train_frame


def _x_matrix(df: pd.DataFrame, ix: pd.Index, cols: list[str]) -> np.ndarray:
    return (
        df.loc[ix, cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )


def run_tail_checklist_extensions(
    scored: pd.DataFrame,
    train_m: pd.Series,
    test_m: pd.Series,
    clf_xgb: Any,
    train_part: pd.DataFrame,
    *,
    finite_per_team: pd.DataFrame | None = None,
    max_perm_samples: int = 10000,
) -> dict[str, Any]:
    """
    Pooled tail split only. Mutates nothing; returns JSON-serializable blocks for `eval-report`.
    """
    out: dict[str, Any] = {}
    y_col = "next_game_injury"
    test_ix = scored.index[test_m & scored[y_col].notna()]
    train_ix = scored.index[train_m & scored[y_col].notna()]
    if len(test_ix) < 200 or len(train_ix) < 200:
        return out

    y_test = scored.loc[test_ix, y_col].to_numpy(dtype=float)
    s_xgb = scored.loc[test_ix, "injury_risk_score"].to_numpy(dtype=float)
    out["reliability_bins_tail25pct"] = reliability_bins(y_test, s_xgb, n_bins=10)
    if "true_injury_flag" in scored.columns:
        s_list = (
            scored.loc[test_ix, "true_injury_flag"]
            .fillna(0)
            .astype(float)
            .to_numpy(dtype=float)
        )
        out["baseline_listing_confusion_at_50pct"] = confusion_matrix_counts(
            y_test, s_list, threshold=0.5
        )

    # Headline metrics with percentile bootstrap CIs (cheap to compute on one slice;
    # turned off for per-team loops to keep the report fast).
    out["xgb_tail25pct_metrics_ci"] = {
        "name": "model_injury_risk_score",
        **binary_metrics_with_ci(y_test, s_xgb, n_boot=1000),
    }

    # Isotonic-calibrated XGB on the same tail (calibrated on a stratified-random
    # holdout of train rows, so the calibrator never sees those rows during base
    # XGB fit). Compared head-to-head with uncalibrated XGB on identical test rows.
    try:
        cal_clf = fit_calibrated_dashboard_classifier_train_frame(train_part, calib_frac=0.2)
        X_te_cal = _x_matrix(scored, test_ix, DASHBOARD_RISK_FEATURE_COLUMNS)
        s_cal = cal_clf.predict_proba(X_te_cal)[:, 1]
        out["calibrated_xgb_tail25pct_metrics_ci"] = {
            "name": "model_injury_risk_score_calibrated",
            **binary_metrics_with_ci(y_test, s_cal, n_boot=1000),
        }
        out["calibrated_xgb_tail25pct_reliability_bins"] = reliability_bins(y_test, s_cal, n_bins=10)
        out["calibrated_xgb_confusion_at_30pct"] = confusion_matrix_counts(
            y_test, s_cal, threshold=0.30
        )
    except Exception as exc:
        out["calibrated_xgb_error"] = str(exc)

    # Stacked meta-model: calibrated XGB + logistic over (xgb_score, current_listing, roll5_prior).
    # Designed to absorb the naive "persistence" baseline strength on top of workload-driven XGB signal.
    try:
        stack_clf = fit_stacked_dashboard_classifier_train_frame(train_part)
        test_frame = scored.loc[test_ix].copy()
        s_stack = stack_clf.predict_proba_from_frame(test_frame)[:, 1]
        out["stacked_xgb_tail25pct_metrics_ci"] = {
            "name": "model_injury_risk_score_stacked",
            **binary_metrics_with_ci(y_test, s_stack, n_boot=1000),
        }
        out["stacked_xgb_tail25pct_reliability_bins"] = reliability_bins(y_test, s_stack, n_bins=10)
        # Report the level-2 logistic coefficients so the reader can see how the
        # blender weighted XGB vs the naive persistence inputs.
        try:
            coefs = stack_clf.meta_clf.coef_[0].tolist()
            out["stacked_meta_logistic_coefs"] = {
                name: float(c) for name, c in zip(stack_clf.meta_feature_names, coefs)
            }
            out["stacked_meta_logistic_intercept"] = float(stack_clf.meta_clf.intercept_[0])
        except Exception:
            pass
    except Exception as exc:
        out["stacked_xgb_error"] = str(exc)

    X_tr = _x_matrix(scored, train_ix, DASHBOARD_RISK_FEATURE_COLUMNS)
    X_te = _x_matrix(scored, test_ix, DASHBOARD_RISK_FEATURE_COLUMNS)
    y_tr = scored.loc[train_ix, y_col].to_numpy(dtype=int)

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
    )
    pipe.fit(X_tr, y_tr)
    s_lr = pipe.predict_proba(X_te)[:, 1]
    m_lr = binary_metrics(y_test, s_lr)
    out["logistic_same_features_tail25pct"] = {"name": "model_logistic_balanced", **m_lr}

    # F1-optimal probability threshold on last 15% of train rows (chronological), applied to XGB test probs
    tr_order = scored.loc[train_ix].sort_values("GAME_DATE", kind="mergesort").index
    n_tr = len(tr_order)
    cut = max(int(n_tr * 0.85), min(n_tr - 50, n_tr - 1))
    val_ix = tr_order[cut:]
    inner_tr_ix = tr_order[:cut]
    if len(val_ix) >= 100 and len(inner_tr_ix) >= 200:
        inner_clf = fit_league_dashboard_xgb_train_frame(scored.loc[inner_tr_ix])
        X_val = _x_matrix(scored, val_ix, DASHBOARD_RISK_FEATURE_COLUMNS)
        y_val = scored.loc[val_ix, y_col].to_numpy(dtype=int)
        p_val = inner_clf.predict_proba(X_val)[:, 1]
        best_t, best_f1 = 0.5, 0.0
        for t in np.linspace(0.03, 0.97, 48):
            f1 = float(f1_score(y_val, (p_val >= t).astype(int), zero_division=0))
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        y_hat = (s_xgb >= best_t).astype(int)
        out["threshold_tuning_note"] = (
            f"val_slice=last_15pct_train_chronological; F1={best_f1:.4f} at prob>={best_t:.4f} "
            "(XGB refit on inner 85% only for tuning; test probs from headline tail XGB)."
        )
        out["xgb_test_at_tuned_threshold"] = {
            "threshold": best_t,
            "f1": float(f1_score(y_test, y_hat, zero_division=0)),
            "precision": float(np.sum(y_hat & y_test) / max(np.sum(y_hat), 1)),
            "recall": float(np.sum(y_hat & y_test) / max(np.sum(y_test), 1)),
        }

    # Permutation importance (global drivers) on a train subsample
    rng = np.random.default_rng(42)
    tr_arr = np.asarray(train_ix)
    sub_n = min(max_perm_samples, len(tr_arr))
    sub_pos = rng.choice(len(tr_arr), size=sub_n, replace=False)
    sub_tr = pd.Index(tr_arr[sub_pos])
    X_sub = _x_matrix(scored, sub_tr, DASHBOARD_RISK_FEATURE_COLUMNS)
    y_sub = scored.loc[sub_tr, y_col].to_numpy(dtype=int)
    try:
        r = permutation_importance(
            clf_xgb,
            X_sub,
            y_sub,
            n_repeats=4,
            random_state=42,
            n_jobs=1,
            scoring="roc_auc",
        )
        order = np.argsort(-r.importances_mean)
        top = order[: min(12, len(order))]
        out["permutation_importance_train_sample"] = [
            {
                "feature": DASHBOARD_RISK_FEATURE_COLUMNS[j],
                "importance_mean": float(r.importances_mean[j]),
                "importance_std": float(r.importances_std[j]),
            }
            for j in top
        ]
    except Exception as exc:
        out["permutation_importance_train_sample"] = {"error": str(exc)}

    # Ablation: zero-out feature groups and refit
    ab_rows: list[dict[str, Any]] = []
    for group_name, zcols in ABLATION_FEATURE_GROUPS.items():
        zf = frozenset(zcols)
        clf_a = fit_league_dashboard_xgb_train_frame(train_part, zero_columns=zf)
        s_a = clf_a.predict_proba(X_te)[:, 1]
        m_a = binary_metrics(y_test, s_a)
        ab_rows.append({"ablation": f"zero_{group_name}", **m_a})
    out["ablation_zero_groups_tail25pct"] = ab_rows

    # Role bins (heavy vs lighter minutes proxy)
    if "MIN" in scored.columns:
        mn = pd.to_numeric(scored["MIN"], errors="coerce").fillna(0.0)
        heavy = mn >= 28.0
        for label, role_m in (("minutes_ge_28", heavy), ("minutes_lt_28", ~heavy)):
            mrole = role_m.reindex(scored.index, fill_value=False)
            te_r = test_m & mrole & scored[y_col].notna()
            tr_r = train_m & scored[y_col].notna()
            if te_r.sum() < 80:
                continue
            s_r = scored.loc[scored.index[te_r], "injury_risk_score"].to_numpy(dtype=float)
            y_r = scored.loc[scored.index[te_r], y_col].to_numpy(dtype=float)
            out[f"xgb_tail25pct_role_{label}"] = {**binary_metrics(y_r, s_r), "test_n": float(te_r.sum())}

    # Local snapshots: top risk test rows
    use = scored.loc[test_ix].copy()
    use["_p"] = s_xgb
    med = scored.loc[train_ix, DASHBOARD_RISK_FEATURE_COLUMNS].median(numeric_only=True)
    top_rows = use.nlargest(3, "_p")
    snaps: list[dict[str, Any]] = []
    for ridx, row in top_rows.iterrows():
        deltas = []
        for c in DASHBOARD_RISK_FEATURE_COLUMNS:
            v = float(row.get(c, 0) or 0)
            mu = float(med.get(c, 0) or 0)
            deltas.append((c, abs(v - mu)))
        deltas.sort(key=lambda x: -x[1])
        snaps.append(
            {
                "row": str(ridx),
                "player": str(row.get("player_name", "")),
                "game_date": str(row.get("GAME_DATE", "")),
                "injury_risk_score": float(row["_p"]),
                "top_features_by_abs_delta_vs_train_median": [d[0] for d in deltas[:5]],
            }
        )
    out["local_high_risk_snapshots"] = snaps

    # Per-team acceptance flags (league-wide gates)
    if finite_per_team is not None and len(finite_per_team):
        bad = []
        for _, row in finite_per_team.iterrows():
            auc = row.get("roc_auc")
            n = row.get("n")
            g = row.get("group")
            if auc is None or auc != auc or n is None:
                continue
            if float(n) >= 5000 and float(auc) < 0.55:
                bad.append({"group": g, "roc_auc": float(auc), "n": float(n)})
        out["per_team_auc_below_gate_0_55_n5000"] = bad

    # Multi-horizon eval: train horizon-specific XGBs (same hyperparameters as
    # the 1-game model) and score the same tail rows against next_3game_injury
    # and next_7game_injury. Demonstrates whether longer horizons smooth the
    # noise of single-game outcomes — more decision-relevant for load management.
    horizon_block: dict[str, Any] = {}
    for horizon_col in ("next_3game_injury", "next_7game_injury"):
        if horizon_col not in scored.columns:
            horizon_block[horizon_col] = {"skipped": "label_missing"}
            continue
        h_test_ix = scored.index[test_m & scored[horizon_col].notna()]
        h_train_part = scored.loc[
            train_m & scored[horizon_col].notna(), :
        ].copy()
        if len(h_test_ix) < 200 or len(h_train_part) < 500:
            horizon_block[horizon_col] = {"skipped": "insufficient_rows"}
            continue
        # The XGB trainer expects `next_game_injury`; rename for this fit only.
        h_train_part = h_train_part.assign(next_game_injury=h_train_part[horizon_col])
        h_clf = fit_league_dashboard_xgb_train_frame(h_train_part)
        X_h_te = _x_matrix(scored, h_test_ix, DASHBOARD_RISK_FEATURE_COLUMNS)
        p_h = h_clf.predict_proba(X_h_te)[:, 1]
        y_h = scored.loc[h_test_ix, horizon_col].to_numpy(dtype=float)
        horizon_block[horizon_col] = {
            "name": f"xgb_{horizon_col}",
            **binary_metrics_with_ci(y_h, p_h, n_boot=1000),
        }
    out["multi_horizon_tail25pct"] = horizon_block

    return out
