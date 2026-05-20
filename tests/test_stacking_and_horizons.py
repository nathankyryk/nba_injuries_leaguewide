"""Tests for multi-horizon labels, new `true_injury_flag` feature, and stacked classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_injury_analysis.labels import add_injury_labels
from nba_injury_analysis.league_risk_features import (
    DASHBOARD_RISK_FEATURE_COLUMNS,
)


# --- multi-horizon labels -------------------------------------------------


def _build_labels_frame(flags: list[int]) -> pd.DataFrame:
    """One synthetic player with a controlled current_status_history."""
    n = len(flags)
    df = pd.DataFrame(
        {
            "player_name": ["Test Player"] * n,
            "GAME_DATE": pd.date_range("2024-01-01", periods=n, freq="D"),
            "MIN": [30] * n,
            "PLUS_MINUS": [0] * n,
            "PTS": [10] * n,
            "Current Status": ["Out" if f else "" for f in flags],
            "Reason": ["Injury/Illness - knee" if f else "" for f in flags],
        }
    )
    return df


def test_multi_horizon_labels_basic() -> None:
    flags = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    df = _build_labels_frame(flags)
    out = add_injury_labels(df)
    assert "next_game_injury" in out.columns
    assert "next_3game_injury" in out.columns
    assert "next_7game_injury" in out.columns

    # flags = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    # next_3 at row i = max(flag[i+1], flag[i+2], flag[i+3])
    n3 = out["next_3game_injury"].tolist()
    assert n3[0] == 1.0  # max(0,1,0)
    assert n3[1] == 1.0  # max(1,0,0)
    assert n3[2] == 0.0  # max(0,0,0)
    assert n3[3] == 0.0

    # next_7 at row 0 = max(flag[1..7]) = 1
    n7 = out["next_7game_injury"].tolist()
    assert n7[0] == 1.0
    assert n7[1] == 1.0
    assert n7[2] == 0.0


def test_multi_horizon_tail_is_nan() -> None:
    flags = [0, 0, 0, 0, 1]
    df = _build_labels_frame(flags)
    out = add_injury_labels(df)
    assert pd.isna(out["next_game_injury"].iloc[-1])
    assert pd.isna(out["next_3game_injury"].iloc[-1])
    assert pd.isna(out["next_7game_injury"].iloc[-1])


def test_multi_horizon_no_leakage_at_current_row() -> None:
    flags = [1, 0, 0, 0, 0, 0, 0, 0]
    df = _build_labels_frame(flags)
    out = add_injury_labels(df)
    assert out["next_game_injury"].iloc[0] == 0.0
    assert out["next_3game_injury"].iloc[0] == 0.0
    assert out["next_7game_injury"].iloc[0] == 0.0


# --- DASHBOARD_RISK_FEATURE_COLUMNS contract -----------------------------


def test_true_injury_flag_is_in_feature_columns() -> None:
    assert "true_injury_flag" in DASHBOARD_RISK_FEATURE_COLUMNS
    assert len(set(DASHBOARD_RISK_FEATURE_COLUMNS)) == len(DASHBOARD_RISK_FEATURE_COLUMNS)


# --- Stacked classifier --------------------------------------------------


def _build_synthetic_panel(n_players: int = 80, n_games: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(n_players):
        for g in range(n_games):
            current_inj = int(rng.random() < 0.18)
            minutes = 0.0 if current_inj else float(rng.uniform(5, 38))
            rows.append(
                {
                    "player_name": f"player_{pid}",
                    "GAME_DATE": pd.Timestamp("2024-01-01") + pd.Timedelta(days=g),
                    "Current Status": "Out" if current_inj else "",
                    "Reason": "Injury/Illness - knee" if current_inj else "",
                    "MIN": minutes,
                    "is_dnp": bool(current_inj),
                    "is_played": not bool(current_inj),
                    "USG_PCT": float(rng.uniform(0.1, 0.35)),
                    "FTA": float(rng.uniform(0, 8)),
                    "PLUS_MINUS": float(rng.uniform(-15, 15)),
                    "source_team": "TST",
                    "PTS": float(rng.uniform(0, 30)),
                }
            )
    return pd.DataFrame(rows)


def test_stacked_dashboard_classifier_predict_shape_and_range() -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("sklearn")
    from nba_injury_analysis.league_risk_features import ensure_workload_features_for_risk
    from nba_injury_analysis.stacking import (
        StackedDashboardClassifier,
        fit_stacked_dashboard_classifier_train_frame,
    )

    panel = _build_synthetic_panel()
    panel = add_injury_labels(panel)
    panel = ensure_workload_features_for_risk(panel)
    train_df = panel.loc[panel["next_game_injury"].notna()].copy()
    assert train_df["next_game_injury"].nunique() == 2

    stk = fit_stacked_dashboard_classifier_train_frame(train_df)
    assert isinstance(stk, StackedDashboardClassifier)

    p = stk.predict_proba_from_frame(train_df)
    assert p.shape == (len(train_df), 2)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert ((p >= 0.0) & (p <= 1.0)).all()

    # Meta logistic exposed for transparency
    assert stk.meta_feature_names == [
        "xgb_calibrated_score",
        "current_listing_flag",
        "roll5_prior_injury_rate",
    ]
    assert stk.meta_clf.coef_.shape == (1, 3)


def test_stacked_classifier_rejects_missing_columns() -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("sklearn")
    from nba_injury_analysis.league_risk_features import ensure_workload_features_for_risk
    from nba_injury_analysis.stacking import fit_stacked_dashboard_classifier_train_frame

    panel = _build_synthetic_panel()
    panel = add_injury_labels(panel)
    panel = ensure_workload_features_for_risk(panel)
    train_df = panel.loc[panel["next_game_injury"].notna()].copy()
    stk = fit_stacked_dashboard_classifier_train_frame(train_df)
    bad = train_df.drop(columns=["true_injury_flag"])
    with pytest.raises(ValueError):
        stk.predict_proba_from_frame(bad)
