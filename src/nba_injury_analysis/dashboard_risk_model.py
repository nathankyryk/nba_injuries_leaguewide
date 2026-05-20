"""Train/load pooled XGB model for `injury_risk_score` on league + canonical team gamelogs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from .league_risk_features import DASHBOARD_RISK_FEATURE_COLUMNS, ensure_workload_features_for_risk
from .paths import REPO_ROOT

ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RISK_MODEL_PATH = ARTIFACTS_DIR / "dashboard_risk_xgb.joblib"


class IsotonicCalibratedClassifier:
    """
    Lightweight isotonic-regression calibration wrapper.

    Wraps a fitted base classifier (e.g. XGBClassifier) plus an `IsotonicRegression`
    fitted on a chronologically-held-out calibration slice. Exposes the same
    `predict_proba` shape as the base (n_samples, 2) so it is a drop-in replacement
    inside `score_injury_risk_column` and the dashboard payload code.

    Calibration in this codebase uses a **chronological** holdout (last `calib_frac`
    of train rows by `GAME_DATE`) so the calibrator never sees future rows relative
    to the rows used to fit the base XGB — same time-respecting principle as the
    headline 25% tail evaluation.
    """

    def __init__(self, base_clf: Any, calibrator: IsotonicRegression, classes_: np.ndarray):
        self.base_clf = base_clf
        self.calibrator = calibrator
        self.classes_ = np.asarray(classes_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.base_clf.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        cal = np.clip(cal, 1e-6, 1 - 1e-6)
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)[:, 1]
        return (p >= 0.5).astype(int)


def league_dashboard_xgb_params(*, scale_pos_weight: float | None = None) -> dict[str, Any]:
    """
    Shipped XGB hyperparameters for the pooled league dashboard model.

    The grid that produced these values is reproducible via
    `python -m nba_injury_analysis.cli tune-risk-artifact`
    (see `docs/HYPERPARAMETER_TUNING.md` for the runbook and last result).

    `base_score=0.5` and explicit `objective` guard against XGBoost 3.x crashes
    when `scale_pos_weight` pushes the auto-derived prior out of (0, 1) on
    rare-positive folds (prevalence ≈ 1–2% here).
    """
    # Promoted from grouped time-series CV grid search on the 30-team 2023-24
    # pool **after** adding `true_injury_flag` to the feature set so the model
    # sees the strong same-game persistence signal directly (see
    # `reports/hp_search_with_persistence.json` and `docs/HYPERPARAMETER_TUNING.md`).
    # Best candidate scored mean_val_auc=0.9461 (std=0.0057) across 4
    # forward-chaining folds; the top 5 candidates were within 0.001 AUC of
    # each other — slow + shallow + many trees is a stable ridge in this grid.
    d: dict[str, Any] = {
        "max_depth": 3,
        "n_estimators": 400,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": -1,
        "base_score": 0.5,
        "objective": "binary:logistic",
    }
    if scale_pos_weight is not None and scale_pos_weight > 0:
        d["scale_pos_weight"] = float(scale_pos_weight)
    return d


def build_league_dashboard_classifier(*, scale_pos_weight: float | None = None) -> Any:
    return XGBClassifier(**league_dashboard_xgb_params(scale_pos_weight=scale_pos_weight))


def _neg_pos_weight(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 1:
        return 1.0
    return float(n_neg / n_pos)


def fit_league_dashboard_xgb_train_frame(
    train_df: pd.DataFrame,
    *,
    zero_columns: frozenset[str] | None = None,
) -> Any:
    """
    Fit the league dashboard XGB on `train_df` only (same hyperparameters as the shipped artifact).
    Used for honest chronological evaluation without fitting on the held-out tail.

    `scale_pos_weight` is set from the train label imbalance (class imbalance checklist §3).
    `zero_columns`: optional feature names forced to 0.0 before fit (ablation).
    """
    df = ensure_workload_features_for_risk(train_df.copy())
    y = pd.to_numeric(df["next_game_injury"], errors="coerce")
    mask = y.notna()
    df = df.loc[mask]
    y = y.loc[mask].astype(int)
    X = df[DASHBOARD_RISK_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if zero_columns:
        zc = {c for c in zero_columns if c in X.columns}
        for c in zc:
            X[c] = 0.0
    spw = _neg_pos_weight(y.to_numpy())
    clf = build_league_dashboard_classifier(scale_pos_weight=spw)
    clf.fit(X.to_numpy(dtype=float), y.to_numpy())
    return clf


def fit_calibrated_dashboard_classifier_train_frame(
    train_df: pd.DataFrame,
    *,
    calib_frac: float = 0.2,
    random_state: int = 42,
    zero_columns: frozenset[str] | None = None,
) -> IsotonicCalibratedClassifier:
    """
    Train the league dashboard XGB then fit an isotonic calibrator on a
    **stratified random** holdout of `train_df`. Returns an
    `IsotonicCalibratedClassifier` wrapper that is API-compatible with the bare
    XGB (drop-in for `score_injury_risk_column`).

    Why stratified random (not chronological)?
        With the current public ingest, injury-report labels only exist for the
        most recent season (older seasons have empty `Current Status`/`Reason`,
        so `true_injury_flag` is identically zero there). A chronological holdout
        of the train rows would land entirely on the older seasons and contain
        no positives, making the isotonic calibrator collapse to a constant.
        Stratified random matches sklearn's `CalibratedClassifierCV` default and
        guarantees both classes are represented in the calibration slice while
        keeping the base XGB from ever seeing those exact rows during fit.

    Steps:
    1. Stratified random split: `calib_frac` of rows held out for calibration,
       preserving the positive rate in both halves.
    2. Fit XGB on the inner train slice (same hyperparameters as
       `build_league_dashboard_classifier`, `scale_pos_weight` from inner labels).
    3. Score the calibration slice; fit `IsotonicRegression` on
       (raw_prob, y_calib) to produce a monotone calibration map.

    Falls back to the bare XGB wrapped with an identity calibrator when the
    calibration slice would be < 100 rows or single-class.
    """
    df = ensure_workload_features_for_risk(train_df.copy())
    y = pd.to_numeric(df["next_game_injury"], errors="coerce")
    mask = y.notna()
    df = df.loc[mask]
    y = y.loc[mask].astype(int)
    n = len(df)
    if n < 200:
        clf = fit_league_dashboard_xgb_train_frame(df, zero_columns=zero_columns)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        return IsotonicCalibratedClassifier(clf, iso, classes_=np.array([0, 1]))

    rng = np.random.default_rng(random_state)
    pos_ix = np.flatnonzero(y.to_numpy() == 1)
    neg_ix = np.flatnonzero(y.to_numpy() == 0)
    n_pos_cal = max(1, int(round(len(pos_ix) * calib_frac)))
    n_neg_cal = max(1, int(round(len(neg_ix) * calib_frac)))
    cal_pos = rng.choice(pos_ix, size=min(n_pos_cal, len(pos_ix)), replace=False)
    cal_neg = rng.choice(neg_ix, size=min(n_neg_cal, len(neg_ix)), replace=False)
    cal_pos_set = set(int(i) for i in cal_pos)
    cal_neg_set = set(int(i) for i in cal_neg)
    cal_mask = np.zeros(n, dtype=bool)
    for i in cal_pos_set | cal_neg_set:
        cal_mask[i] = True
    inner = df.iloc[~cal_mask]
    calib = df.iloc[cal_mask]
    y_calib = y.iloc[cal_mask]

    base_clf = fit_league_dashboard_xgb_train_frame(inner, zero_columns=zero_columns)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    if len(calib) < 100 or len(np.unique(y_calib.to_numpy())) < 2:
        iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        return IsotonicCalibratedClassifier(base_clf, iso, classes_=np.array([0, 1]))

    X_calib = calib[DASHBOARD_RISK_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if zero_columns:
        for c in (z for z in zero_columns if z in X_calib.columns):
            X_calib[c] = 0.0
    raw = base_clf.predict_proba(X_calib.to_numpy(dtype=float))[:, 1]
    iso.fit(raw, y_calib.to_numpy(dtype=float))
    return IsotonicCalibratedClassifier(base_clf, iso, classes_=np.array([0, 1]))


def _train_default_model() -> Any:
    from .datasets import load_pooled_teams

    pool = load_pooled_teams()
    df = ensure_workload_features_for_risk(pool)
    y = pd.to_numeric(df["next_game_injury"], errors="coerce")
    mask = y.notna()
    df_lab = df.loc[mask]
    return fit_calibrated_dashboard_classifier_train_frame(df_lab)


def ensure_dashboard_risk_model(path: Path | None = None) -> Path:
    """Train (once) from pooled `data/teams/*` CSVs and persist; subsequent calls are no-ops."""
    from datetime import datetime, timezone

    from .labels import LABEL_VERSION

    path = path or RISK_MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    clf = _train_default_model()
    is_calibrated = isinstance(clf, IsotonicCalibratedClassifier)
    joblib.dump(
        {
            "model": clf,
            "features": DASHBOARD_RISK_FEATURE_COLUMNS,
            "label_version": LABEL_VERSION,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "calibrated": bool(is_calibrated),
            "calibration_method": "isotonic_stratified_random_20pct" if is_calibrated else None,
        },
        path,
    )
    return path


def load_dashboard_risk_model(path: Path | None = None) -> tuple[Any, list[str]]:
    p = ensure_dashboard_risk_model(path)
    blob = joblib.load(p)
    return blob["model"], list(blob["features"])


def score_injury_risk_column(df: pd.DataFrame, *, model_path: Path | None = None) -> pd.DataFrame:
    """
    Add or overwrite `injury_risk_score` using the dashboard XGB + workload features.
    Expects columns compatible with `add_workload_risk_features` / canonical team CSVs.
    """
    out = ensure_workload_features_for_risk(df.copy())
    model, feats = load_dashboard_risk_model(model_path)
    X = out[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["injury_risk_score"] = model.predict_proba(X.to_numpy(dtype=float))[:, 1]
    return out
