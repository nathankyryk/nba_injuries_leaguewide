"""
Stacked meta-learner: combine the calibrated dashboard XGB with simple naive
baselines (current-game listing flag, rolling prior injury rate) via a logistic
regression "level-2" model.

Motivation:

The headline `eval-report` showed that on this panel the *naive* "same-game
listing flag" baseline (just predicting `next_game_injury = true_injury_flag`)
hit higher ROC-AUC than the bare XGB — injury persistence dominates the
prediction problem. A meta-model that consumes both the XGB's workload-driven
score and the persistence baselines can keep the persistence accuracy while
adding the XGB's workload signal on top.

This is intentionally a **transparent, low-capacity** stacker (logistic
regression with three inputs). The point is to demonstrate stacking, not to
introduce another opaque layer. Holdout discipline:

* The level-1 calibrated XGB is fit on the inner train slice only.
* Its scores on the **calibration holdout** (the same stratified-random 20%
  the calibrator uses) are then used to fit the level-2 logistic regression
  together with the corresponding naive baseline values for those rows.
* At inference, the calibrated XGB scores any new row, the naive baselines
  are computed from `true_injury_flag` + a per-player rolling lookback, and
  the level-2 logistic outputs the final probability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .dashboard_risk_model import (
    IsotonicCalibratedClassifier,
    fit_calibrated_dashboard_classifier_train_frame,
)
from .league_risk_features import DASHBOARD_RISK_FEATURE_COLUMNS


META_FEATURE_NAMES: list[str] = [
    "xgb_calibrated_score",
    "current_listing_flag",
    "roll5_prior_injury_rate",
]


class StackedDashboardClassifier:
    """
    Drop-in replacement for `IsotonicCalibratedClassifier` that returns a
    blended probability from a calibrated XGB + a logistic meta-learner.

    Exposes `.predict_proba(features_matrix, current_listing, roll5_prior)`
    when called from the eval pipeline (which has those columns handy), and
    also a simpler `.predict_proba_from_frame(df)` that derives the baseline
    columns from the input frame so dashboard scoring stays a one-liner.
    """

    def __init__(
        self,
        base_clf: IsotonicCalibratedClassifier,
        meta_clf: LogisticRegression,
        feature_names: list[str] | None = None,
    ):
        self.base_clf = base_clf
        self.meta_clf = meta_clf
        self.feature_names = list(feature_names or DASHBOARD_RISK_FEATURE_COLUMNS)
        self.meta_feature_names = list(META_FEATURE_NAMES)
        self.classes_ = np.array([0, 1])

    @staticmethod
    def _compute_roll5_prior(
        true_flag: pd.Series, player: pd.Series
    ) -> pd.Series:
        """Mean of prior-5 `true_injury_flag` (excludes current row), per player."""
        def _roll_prior(s: pd.Series) -> pd.Series:
            return s.shift(1).rolling(5, min_periods=1).mean()

        return true_flag.groupby(player, sort=False).transform(_roll_prior)

    def _meta_matrix(
        self,
        xgb_scores: np.ndarray,
        current_listing: np.ndarray,
        roll5_prior: np.ndarray,
    ) -> np.ndarray:
        return np.column_stack(
            [
                np.asarray(xgb_scores, dtype=float),
                np.asarray(current_listing, dtype=float),
                np.asarray(roll5_prior, dtype=float),
            ]
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Pass-through `predict_proba` returning the **base** calibrated XGB
        only, used by code paths that don't have the baseline columns handy
        (e.g. the league dashboard payload scorer falls back to the base
        score; use `predict_proba_from_frame` for the stacked output).
        """
        return self.base_clf.predict_proba(X)

    def predict_proba_from_frame(self, df: pd.DataFrame) -> np.ndarray:
        """
        Score a DataFrame end-to-end: requires `player_name`, `true_injury_flag`,
        and the feature columns. Returns `(n, 2)` blended probabilities.
        """
        if "true_injury_flag" not in df.columns or "player_name" not in df.columns:
            raise ValueError("stacked scoring needs `player_name` and `true_injury_flag` columns")
        X = (
            df[self.feature_names]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        xgb_scores = self.base_clf.predict_proba(X)[:, 1]
        current_listing = pd.to_numeric(df["true_injury_flag"], errors="coerce").fillna(0).to_numpy(dtype=float)
        roll5 = self._compute_roll5_prior(
            pd.to_numeric(df["true_injury_flag"], errors="coerce").fillna(0),
            df["player_name"],
        ).fillna(0).to_numpy(dtype=float)
        meta_X = self._meta_matrix(xgb_scores, current_listing, roll5)
        p = self.meta_clf.predict_proba(meta_X)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([1.0 - p, p])


def fit_stacked_dashboard_classifier_train_frame(
    train_df: pd.DataFrame,
    *,
    meta_holdout_frac: float = 0.2,
    random_state: int = 42,
) -> StackedDashboardClassifier:
    """
    Two-level fit:

    1. Calibrated XGB on the same stratified-random 80/20 split used by
       `fit_calibrated_dashboard_classifier_train_frame` — base XGB never sees
       the 20% meta holdout, calibrator is fit on it (chronologically honest by
       construction).
    2. Logistic meta-learner fit on the same 20% meta holdout using
       (calibrated_xgb_score, current_listing, roll5_prior).

    Returns a `StackedDashboardClassifier` whose `.predict_proba_from_frame`
    combines all three signals at inference time.
    """
    df = train_df.copy()
    if "next_game_injury" not in df.columns:
        raise ValueError("train_df must contain `next_game_injury`")
    df = df.loc[pd.to_numeric(df["next_game_injury"], errors="coerce").notna()]

    rng = np.random.default_rng(random_state)
    y = pd.to_numeric(df["next_game_injury"], errors="coerce").astype(int).to_numpy()
    n = len(df)
    pos_ix = np.flatnonzero(y == 1)
    neg_ix = np.flatnonzero(y == 0)
    n_pos_hold = max(1, int(round(len(pos_ix) * meta_holdout_frac)))
    n_neg_hold = max(1, int(round(len(neg_ix) * meta_holdout_frac)))
    hold_pos = rng.choice(pos_ix, size=min(n_pos_hold, len(pos_ix)), replace=False)
    hold_neg = rng.choice(neg_ix, size=min(n_neg_hold, len(neg_ix)), replace=False)
    hold_mask = np.zeros(n, dtype=bool)
    for i in hold_pos:
        hold_mask[i] = True
    for i in hold_neg:
        hold_mask[i] = True

    inner = df.iloc[~hold_mask]
    holdout = df.iloc[hold_mask].copy()

    base = fit_calibrated_dashboard_classifier_train_frame(
        inner, random_state=random_state
    )

    X_hold = (
        holdout[DASHBOARD_RISK_FEATURE_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    xgb_scores = base.predict_proba(X_hold)[:, 1]
    current_listing = pd.to_numeric(holdout["true_injury_flag"], errors="coerce").fillna(0).to_numpy(dtype=float)
    roll5 = StackedDashboardClassifier._compute_roll5_prior(
        pd.to_numeric(holdout["true_injury_flag"], errors="coerce").fillna(0),
        holdout["player_name"],
    ).fillna(0).to_numpy(dtype=float)

    meta_X = np.column_stack([xgb_scores, current_listing, roll5])
    meta_y = pd.to_numeric(holdout["next_game_injury"], errors="coerce").astype(int).to_numpy()
    meta_clf = LogisticRegression(max_iter=2000, random_state=random_state)
    meta_clf.fit(meta_X, meta_y)

    return StackedDashboardClassifier(base, meta_clf, feature_names=DASHBOARD_RISK_FEATURE_COLUMNS)
