"""Tests for bootstrap CIs, isotonic calibration wrapper, and HP search folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_injury_analysis.evaluation import (
    binary_metrics_with_ci,
    bootstrap_binary_metric_ci,
)
from nba_injury_analysis.hyperparameter_search import (
    DEFAULT_PARAM_GRID,
    build_chronological_folds,
)


# --- bootstrap CIs ---------------------------------------------------------


def test_bootstrap_ci_returns_nan_for_small_sample() -> None:
    y = np.array([0, 0, 1, 1], dtype=float)
    s = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    ci = bootstrap_binary_metric_ci(y, s, n_boot=200)
    assert np.isnan(ci["roc_auc_ci_lo"]) and np.isnan(ci["roc_auc_ci_hi"])
    assert ci["n_boot_effective"] == 0.0


def test_bootstrap_ci_brackets_point_metric() -> None:
    rng = np.random.default_rng(0)
    n = 800
    y = rng.integers(0, 2, size=n).astype(float)
    s = 0.5 + 0.3 * (2 * y - 1) + 0.2 * rng.standard_normal(n)
    s = np.clip(s, 0.01, 0.99)
    out = binary_metrics_with_ci(y, s, n_boot=300)
    assert out["roc_auc"] > 0.5
    assert out["roc_auc_ci_lo"] <= out["roc_auc"] <= out["roc_auc_ci_hi"]
    assert out["brier_ci_lo"] <= out["brier"] <= out["brier_ci_hi"]
    assert out["roc_auc_ci_lo"] < out["roc_auc_ci_hi"]


def test_bootstrap_ci_handles_single_class_after_resample() -> None:
    y = np.concatenate([np.zeros(99), np.ones(1)]).astype(float)
    s = np.linspace(0, 1, 100)
    ci = bootstrap_binary_metric_ci(y, s, n_boot=200, random_state=1)
    # Either we get a CI back, or the function gracefully returned NaN — never crashes.
    assert "roc_auc_ci_lo" in ci


# --- isotonic calibration wrapper ----------------------------------------


def test_isotonic_calibrated_classifier_predict_proba_shape() -> None:
    pytest.importorskip("xgboost")
    from sklearn.isotonic import IsotonicRegression
    from xgboost import XGBClassifier

    rng = np.random.default_rng(0)
    n, d = 400, 4
    X = rng.standard_normal((n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    clf = XGBClassifier(
        n_estimators=40, max_depth=3, learning_rate=0.1, random_state=0, n_jobs=1
    )
    clf.fit(X, y)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    raw = clf.predict_proba(X)[:, 1]
    iso.fit(raw, y)

    from nba_injury_analysis.dashboard_risk_model import IsotonicCalibratedClassifier

    wrap = IsotonicCalibratedClassifier(clf, iso, classes_=np.array([0, 1]))
    p = wrap.predict_proba(X)
    assert p.shape == (n, 2)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert ((p >= 0.0) & (p <= 1.0)).all()
    yhat = wrap.predict(X)
    assert yhat.shape == (n,)


# --- HP search fold builder ---------------------------------------------


def test_default_param_grid_is_compact() -> None:
    # Defendable to a reviewer: small grid, three axes.
    assert set(DEFAULT_PARAM_GRID.keys()) == {"max_depth", "n_estimators", "learning_rate"}
    total = 1
    for v in DEFAULT_PARAM_GRID.values():
        total *= len(v)
    assert total <= 64


def test_build_chronological_folds_basic() -> None:
    n = 6000
    df = pd.DataFrame(
        {
            "GAME_DATE": pd.date_range("2022-10-01", periods=n, freq="h"),
            "source_team": ["a"] * (n // 2) + ["b"] * (n - n // 2),
            "next_game_injury": [0] * n,
        },
        index=range(n),
    )
    folds = build_chronological_folds(df, n_folds=3, initial_train_frac=0.5)
    assert len(folds) == 3
    for tr_ix, va_ix in folds:
        assert len(tr_ix) > 0
        assert len(va_ix) > 0
        assert df.loc[tr_ix, "GAME_DATE"].max() <= df.loc[va_ix, "GAME_DATE"].min()
    # Each subsequent fold's train window extends past the previous.
    train_sizes = [len(tr) for tr, _ in folds]
    assert train_sizes[0] < train_sizes[-1]


def test_build_chronological_folds_returns_empty_when_too_small() -> None:
    df = pd.DataFrame({"GAME_DATE": pd.date_range("2022-01-01", periods=30, freq="D")})
    folds = build_chronological_folds(df, n_folds=4, initial_train_frac=0.5)
    assert folds == []
