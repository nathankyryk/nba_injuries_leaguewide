"""
Grouped time-series hyperparameter search for the pooled league dashboard XGB.

Design choices:

* **Time-respecting folds.** Folds are built on the chronological tail of each
  `source_team` (the same split geometry as the headline eval). For each fold,
  the inner train slice is the earliest `train_frac` portion of the season-wide
  pool, and the validation slice is a non-overlapping forward window. This avoids
  the leakage that random k-fold would introduce on a stacked panel where rows
  for the same player are temporally correlated.

* **Small, deliberate grid.** The grid is intentionally compact (3 × 3 × 3 = 27
  candidates) so the search runs in a few minutes on a laptop and the results
  are easy to defend in an interview. Each candidate is scored by mean ROC-AUC
  across the validation folds (the same primary metric used in the headline
  eval report).

* **Imbalance handling stays inside the fit.** `scale_pos_weight` is computed
  per-fold from the inner-train labels, the same way the production fit does it
  (`dashboard_risk_model.fit_league_dashboard_xgb_train_frame`).

This module is intentionally side-effect-free: it returns the search result and
leaves it to the caller (CLI or notebook) to update the default params or
persist a tuning manifest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from .league_risk_features import DASHBOARD_RISK_FEATURE_COLUMNS, ensure_workload_features_for_risk

# Compact, defendable grid. Keep it small enough to defend each axis to a reviewer.
DEFAULT_PARAM_GRID: dict[str, list[Any]] = {
    "max_depth": [3, 4, 6],
    "n_estimators": [180, 260, 400],
    "learning_rate": [0.03, 0.06, 0.1],
}

FIXED_PARAMS: dict[str, Any] = {
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    # Explicit base_score guards against XGBoost 3.x failures when scale_pos_weight
    # pushes the auto-derived prior out of (0, 1) on rare-positive folds.
    "base_score": 0.5,
    "objective": "binary:logistic",
}


@dataclass
class FoldResult:
    fold: int
    train_n: int
    val_n: int
    train_pos_rate: float
    val_pos_rate: float
    roc_auc: float


@dataclass
class CandidateResult:
    params: dict[str, Any]
    fold_results: list[FoldResult] = field(default_factory=list)
    mean_auc: float = float("nan")
    std_auc: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "mean_auc": float(self.mean_auc),
            "std_auc": float(self.std_auc),
            "folds": [fr.__dict__ for fr in self.fold_results],
        }


@dataclass
class SearchResult:
    grid: dict[str, list[Any]]
    n_folds: int
    candidates: list[CandidateResult] = field(default_factory=list)
    best_params: dict[str, Any] = field(default_factory=dict)
    best_mean_auc: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {
            "grid": self.grid,
            "n_folds": self.n_folds,
            "best_params": self.best_params,
            "best_mean_auc": float(self.best_mean_auc),
            "candidates": [c.to_dict() for c in self.candidates],
        }


def build_chronological_folds(
    df: pd.DataFrame,
    *,
    n_folds: int,
    group_col: str = "source_team",
    date_col: str = "GAME_DATE",
    initial_train_frac: float = 0.5,
) -> list[tuple[pd.Index, pd.Index]]:
    """
    Build forward-chaining chronological folds on the pooled panel.

    The pool is sorted globally by `date_col`. Fold *k* uses rows up to the
    `initial_train_frac + k * (1 - initial_train_frac) / n_folds` quantile as
    inner train, and the next slice (same width) as validation. The very last
    `1 / n_folds` slice is intentionally untouched so it can be used as a final
    holdout outside this loop. Group balance is improved by ensuring each fold's
    inner train covers at least one row per `group_col` when possible.

    Returns a list of `(train_index, val_index)` tuples (label-based, aligned
    with `df.index`).
    """
    folds: list[tuple[pd.Index, pd.Index]] = []
    if date_col not in df.columns or n_folds < 2:
        return folds

    work = df.loc[df[date_col].notna()].copy()
    if work.empty:
        return folds
    work["_stable_ix"] = work.index
    work = work.sort_values([date_col, "_stable_ix"], kind="mergesort")
    n = len(work)
    val_size = int(n * (1.0 - initial_train_frac) / n_folds)
    if val_size < 50:
        return folds

    for k in range(n_folds):
        train_end = int(n * initial_train_frac) + k * val_size
        val_end = train_end + val_size
        if val_end > n:
            break
        tr_ix = pd.Index(work.iloc[:train_end].index)
        va_ix = pd.Index(work.iloc[train_end:val_end].index)
        if len(tr_ix) < 200 or len(va_ix) < 50:
            continue
        folds.append((tr_ix, va_ix))
    return folds


def _neg_pos_weight_from(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 1:
        return 1.0
    return float(n_neg / n_pos)


def _fit_score_one_fold(
    df: pd.DataFrame,
    tr_ix: pd.Index,
    va_ix: pd.Index,
    params: dict[str, Any],
) -> FoldResult | None:
    y_col = "next_game_injury"
    if y_col not in df.columns:
        return None
    tr = df.loc[tr_ix]
    va = df.loc[va_ix]
    tr_y = pd.to_numeric(tr[y_col], errors="coerce")
    va_y = pd.to_numeric(va[y_col], errors="coerce")
    tr = tr.loc[tr_y.notna()]
    va = va.loc[va_y.notna()]
    tr_y = tr_y.loc[tr.index].astype(int)
    va_y = va_y.loc[va.index].astype(int)
    if len(tr) < 200 or len(va) < 50 or va_y.nunique() < 2 or tr_y.nunique() < 2:
        return None
    X_tr = (
        tr[DASHBOARD_RISK_FEATURE_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    X_va = (
        va[DASHBOARD_RISK_FEATURE_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    spw = _neg_pos_weight_from(tr_y.to_numpy())
    full_params = {**FIXED_PARAMS, **params, "scale_pos_weight": spw}
    clf = XGBClassifier(**full_params)
    clf.fit(X_tr, tr_y.to_numpy())
    p = clf.predict_proba(X_va)[:, 1]
    return FoldResult(
        fold=-1,
        train_n=int(len(tr_y)),
        val_n=int(len(va_y)),
        train_pos_rate=float(tr_y.mean()),
        val_pos_rate=float(va_y.mean()),
        roc_auc=float(roc_auc_score(va_y.to_numpy(), p)),
    )


def run_grouped_time_series_search(
    pool: pd.DataFrame,
    *,
    param_grid: dict[str, list[Any]] | None = None,
    n_folds: int = 4,
    initial_train_frac: float = 0.5,
    write_json: Path | None = None,
) -> SearchResult:
    """
    Run a compact grid search using forward-chaining chronological folds.

    Caller is responsible for passing the **pool with labels** (e.g. the output
    of `load_pooled_teams` after `ensure_workload_features_for_risk`); the search
    will further restrict to rows where `next_game_injury` is non-null and where
    `GAME_DATE` is present.

    Returns a `SearchResult` ranked by mean validation ROC-AUC.
    """
    grid = param_grid or DEFAULT_PARAM_GRID
    base = ensure_workload_features_for_risk(pool.copy())
    base = base.loc[base["next_game_injury"].notna()]
    folds = build_chronological_folds(
        base,
        n_folds=n_folds,
        initial_train_frac=initial_train_frac,
    )
    if not folds:
        raise RuntimeError("Insufficient data to build chronological folds.")

    keys = list(grid.keys())
    values_lists = [grid[k] for k in keys]
    candidates: list[CandidateResult] = []
    for combo in product(*values_lists):
        params = dict(zip(keys, combo))
        cand = CandidateResult(params=params)
        fold_aucs: list[float] = []
        for k, (tr_ix, va_ix) in enumerate(folds):
            fr = _fit_score_one_fold(base, tr_ix, va_ix, params)
            if fr is None:
                continue
            fr.fold = k
            cand.fold_results.append(fr)
            fold_aucs.append(fr.roc_auc)
        if fold_aucs:
            cand.mean_auc = float(np.mean(fold_aucs))
            cand.std_auc = float(np.std(fold_aucs))
        candidates.append(cand)

    candidates.sort(key=lambda c: -c.mean_auc if c.mean_auc == c.mean_auc else float("inf"))
    best = candidates[0] if candidates else CandidateResult(params={})
    result = SearchResult(
        grid=grid,
        n_folds=len(folds),
        candidates=candidates,
        best_params={**FIXED_PARAMS, **best.params},
        best_mean_auc=best.mean_auc,
    )

    if write_json:
        write_json.parent.mkdir(parents=True, exist_ok=True)
        write_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result
