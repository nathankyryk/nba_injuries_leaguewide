"""Smoke tests for league-wide workload feature builder."""
from __future__ import annotations

import pandas as pd

from nba_injury_analysis.league_risk_features import (
    DASHBOARD_RISK_FEATURE_COLUMNS,
    add_workload_risk_features,
    ensure_workload_features_for_risk,
)


def test_add_workload_risk_features_builds_model_columns():
    df = pd.DataFrame(
        {
            "player_name": ["A", "A", "A", "A"],
            "GAME_DATE": pd.to_datetime(
                ["2023-10-25", "2023-10-27", "2023-10-29", "2023-10-31"]
            ),
            "MIN": [30.0, 0.0, 28.0, 32.0],
            "is_dnp": [False, True, False, False],
            "is_played": [True, False, True, True],
            "USG_PCT": [20.0, 0.0, 22.0, 21.0],
            "FTA": [2.0, 0.0, 1.0, 3.0],
        }
    )
    out = add_workload_risk_features(df)
    for c in DASHBOARD_RISK_FEATURE_COLUMNS:
        assert c in out.columns, c


def test_ensure_skips_when_columns_present():
    base = pd.DataFrame({"a": [1]})
    for c in DASHBOARD_RISK_FEATURE_COLUMNS:
        base[c] = 0.0
    assert ensure_workload_features_for_risk(base).shape == base.shape
