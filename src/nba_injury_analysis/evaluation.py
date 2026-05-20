"""Baselines and metrics for honest reporting (checklist §0–§3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Weighted absolute calibration gap over equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[mask]
    y_score = np.clip(y_score[mask], 1e-6, 1 - 1e-6)
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (y_score >= lo) & (y_score <= hi if i == int(n_bins) - 1 else y_score < hi)
        if not np.any(in_bin):
            continue
        weight = float(np.mean(in_bin))
        ece += weight * abs(float(np.mean(y_score[in_bin])) - float(np.mean(y_true[in_bin])))
    return float(ece)


def confusion_matrix_counts(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.30,
) -> dict[str, int | float]:
    """2x2 counts at a fixed probability threshold (positive = alert)."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[mask].astype(int)
    y_hat = (y_score[mask] >= float(threshold)).astype(int)
    tp = int(np.sum((y_hat == 1) & (y_true == 1)))
    fp = int(np.sum((y_hat == 1) & (y_true == 0)))
    fn = int(np.sum((y_hat == 0) & (y_true == 1)))
    tn = int(np.sum((y_hat == 0) & (y_true == 0)))
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": int(len(y_true)),
    }


def _threshold_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    y_hat = y_score >= float(threshold)
    tp = float(np.sum((y_hat == 1) & (y_true == 1)))
    n_alerts = float(np.sum(y_hat))
    n_pos = float(np.sum(y_true == 1))
    return {
        f"precision_at_{int(threshold * 100):02d}pct": tp / n_alerts if n_alerts else float("nan"),
        f"recall_at_{int(threshold * 100):02d}pct": tp / n_pos if n_pos else float("nan"),
        f"alert_rate_at_{int(threshold * 100):02d}pct": n_alerts / float(len(y_true)) if len(y_true) else float("nan"),
    }


def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    alert_threshold: float = 0.30,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[mask]
    y_score = np.clip(y_score[mask], 1e-6, 1 - 1e-6)
    prevalence = float(np.mean(y_true)) if len(y_true) else float("nan")
    brier = float(brier_score_loss(y_true, y_score)) if len(y_true) else float("nan")
    null_brier = prevalence * (1.0 - prevalence) if prevalence == prevalence else float("nan")
    base = {
        "n": float(len(y_true)),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "brier": brier,
        "brier_skill_score": 1.0 - (brier / null_brier) if null_brier and null_brier > 0 else float("nan"),
        "log_loss": float(log_loss(y_true, y_score, labels=[0, 1])) if len(y_true) else float("nan"),
        "ece_10": expected_calibration_error(y_true, y_score, n_bins=10),
        "prevalence": prevalence,
        **_threshold_metrics(y_true, y_score, alert_threshold),
    }
    if len(np.unique(y_true)) < 2:
        return base
    return {
        **base,
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }


def bootstrap_binary_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Percentile-bootstrap 95% CIs for ROC-AUC, PR-AUC, Brier, and log loss on a single test slice.

    Returns NaN bounds when fewer than `2 * min(n_pos, n_neg)` valid rows are available
    or when resamples collapse to a single class. Designed to be cheap (vectorized score
    resampling, no model refit).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[m]
    y_score = np.clip(y_score[m], 1e-6, 1 - 1e-6)
    n = len(y_true)
    out_nan = {
        "roc_auc_ci_lo": float("nan"),
        "roc_auc_ci_hi": float("nan"),
        "pr_auc_ci_lo": float("nan"),
        "pr_auc_ci_hi": float("nan"),
        "brier_ci_lo": float("nan"),
        "brier_ci_hi": float("nan"),
        "log_loss_ci_lo": float("nan"),
        "log_loss_ci_hi": float("nan"),
        "n_boot_effective": 0.0,
    }
    if n < 50 or len(np.unique(y_true)) < 2:
        return out_nan

    rng = np.random.default_rng(random_state)
    aucs: list[float] = []
    aps: list[float] = []
    briers: list[float] = []
    losses: list[float] = []
    for _ in range(int(n_boot)):
        ix = rng.integers(0, n, size=n)
        yt = y_true[ix]
        ys = y_score[ix]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, ys)))
        aps.append(float(average_precision_score(yt, ys)))
        briers.append(float(brier_score_loss(yt, ys)))
        losses.append(float(log_loss(yt, ys, labels=[0, 1])))
    if len(aucs) < max(50, int(n_boot * 0.25)):
        return out_nan
    lo_q = float(alpha / 2.0)
    hi_q = float(1.0 - alpha / 2.0)
    return {
        "roc_auc_ci_lo": float(np.quantile(aucs, lo_q)),
        "roc_auc_ci_hi": float(np.quantile(aucs, hi_q)),
        "pr_auc_ci_lo": float(np.quantile(aps, lo_q)),
        "pr_auc_ci_hi": float(np.quantile(aps, hi_q)),
        "brier_ci_lo": float(np.quantile(briers, lo_q)),
        "brier_ci_hi": float(np.quantile(briers, hi_q)),
        "log_loss_ci_lo": float(np.quantile(losses, lo_q)),
        "log_loss_ci_hi": float(np.quantile(losses, hi_q)),
        "n_boot_effective": float(len(aucs)),
    }


def binary_metrics_with_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, float]:
    """Point metrics from `binary_metrics` plus percentile bootstrap CIs."""
    base = binary_metrics(y_true, y_score)
    ci = bootstrap_binary_metric_ci(
        y_true,
        y_score,
        n_boot=n_boot,
        alpha=alpha,
        random_state=random_state,
    )
    return {**base, **ci}


def prevalence_baseline(train_y: np.ndarray, n_test: int) -> np.ndarray:
    p = float(np.mean(train_y)) if len(train_y) else 0.0
    return np.full(n_test, p, dtype=float)


def chronological_tail_mask(df: pd.DataFrame, group_col: str, *, test_frac: float) -> pd.Series:
    """Last `test_frac` of rows per group after sorting by GAME_DATE (index-stable boolean series)."""
    mask = pd.Series(False, index=df.index)
    if group_col not in df.columns:
        return mask
    for _, sub in df.groupby(group_col, sort=False):
        sub = sub.sort_values("GAME_DATE")
        n = len(sub)
        if n == 0:
            continue
        start = int(n * (1.0 - test_frac))
        mask.loc[sub.index[start:]] = True
    return mask


def calendar_global_holdout_mask(
    df: pd.DataFrame,
    *,
    test_frac: float,
    date_col: str = "GAME_DATE",
) -> tuple[pd.Series, pd.Series, object | None]:
    """
    Pool-wide chronological split: rows sorted by `date_col` then index (stable);
    the last `test_frac` of rows are test, the rest train.

    Mimics a single calendar cutoff on the stacked pool (all teams), as opposed to
    `chronological_tail_mask` which takes the tail **per** `source_team`.
    Rows with missing `date_col` are treated as train-only (never in test).
    """
    train_m = pd.Series(True, index=df.index)
    test_m = pd.Series(False, index=df.index)
    if date_col not in df.columns or test_frac <= 0 or test_frac >= 1:
        return train_m, test_m, None
    sub = df.loc[df[date_col].notna(), [date_col]].copy()
    if len(sub) == 0:
        return train_m, test_m, None
    sub["_stable_ix"] = sub.index
    sub = sub.sort_values([date_col, "_stable_ix"], kind="mergesort")
    n = len(sub)
    start = int(n * (1.0 - test_frac))
    if start >= n:
        return train_m, test_m, None
    test_ix = sub.index[start:]
    test_m.loc[test_ix] = True
    train_m = ~test_m
    cutoff = sub[date_col].iloc[start]
    return train_m, test_m, cutoff


def audit_next_game_injury_shift_consistency(
    df: pd.DataFrame,
    *,
    player_col: str = "player_name",
    date_col: str = "GAME_DATE",
    y_col: str = "next_game_injury",
    flag_col: str = "true_injury_flag",
) -> dict[str, Any]:
    """
    For each player timeline (sorted by GAME_DATE), verify `y_col` matches the *next* row's
    `flag_col` (same contract as `labels.add_injury_labels`). Does not prove feature
    innocence; catches ingest / sort bugs.
    """
    need = {player_col, date_col, y_col, flag_col}
    if not need.issubset(df.columns):
        return {"ok": True, "skipped": True, "n_checked": 0, "n_mismatch": 0}
    bad = 0
    checked = 0
    for _, sub in df.groupby(player_col, sort=False):
        sub = sub.sort_values(date_col, kind="mergesort")
        f = pd.to_numeric(sub[flag_col], errors="coerce")
        y = pd.to_numeric(sub[y_col], errors="coerce")
        exp = f.shift(-1)
        m = exp.notna() & y.notna()
        if not m.any():
            continue
        checked += int(m.sum())
        bad += int((exp[m].astype(float).values != y[m].astype(float).values).sum())
    return {
        "ok": bad == 0,
        "skipped": False,
        "n_checked": checked,
        "n_mismatch": bad,
    }


def holdout_team_mask(
    df: pd.DataFrame,
    holdout_slugs: set[str],
    *,
    team_col: str = "source_team",
) -> tuple[pd.Series, pd.Series]:
    """
    Strict group split: train only on rows whose franchise is not held out;
    test only on held-out franchises. Index-aligned with `df`.
    """
    train_m = pd.Series(True, index=df.index)
    test_m = pd.Series(False, index=df.index)
    if team_col not in df.columns or not holdout_slugs:
        return train_m, test_m
    norm = {str(s).strip().lower() for s in holdout_slugs if s is not None and str(s).strip()}
    if not norm:
        return train_m, test_m
    s = df[team_col].astype(str).str.strip().str.lower()
    test_m = s.isin(norm)
    train_m = ~test_m
    return train_m, test_m


def holdout_latest_season_mask(
    df: pd.DataFrame,
    *,
    season_col: str = "canonical_season",
) -> tuple[pd.Series, pd.Series, str | None]:
    """
    Train on all seasons except the chronologically latest token; test only on that season.
    Requires at least two distinct season strings.
    """
    train_m = pd.Series(True, index=df.index)
    test_m = pd.Series(False, index=df.index)
    if season_col not in df.columns:
        return train_m, test_m, None
    seasons = sorted(df[season_col].dropna().astype(str).unique().tolist())
    if len(seasons) < 2:
        return train_m, test_m, None
    latest = seasons[-1]
    test_m = df[season_col].astype(str) == latest
    train_m = ~test_m
    return train_m, test_m, latest


def holdout_earliest_season_mask(
    df: pd.DataFrame,
    *,
    season_col: str = "canonical_season",
) -> tuple[pd.Series, pd.Series, str | None]:
    """
    Train on all seasons except the lexicographically earliest token; test only on that season.
    Complements `holdout_latest_season_mask` for temporal drift / cold-start stress.
    """
    train_m = pd.Series(True, index=df.index)
    test_m = pd.Series(False, index=df.index)
    if season_col not in df.columns:
        return train_m, test_m, None
    seasons = sorted(df[season_col].dropna().astype(str).unique().tolist())
    if len(seasons) < 2:
        return train_m, test_m, None
    earliest = seasons[0]
    test_m = df[season_col].astype(str) == earliest
    train_m = ~test_m
    return train_m, test_m, earliest


def reliability_bins(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """
    Decile reliability table: mean predicted vs observed rate per score bin (checklist §3).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[m]
    y_score = y_score[m]
    if len(y_true) < n_bins * 5:
        return []
    order = np.argsort(y_score, kind="mergesort")
    edges = np.linspace(0, len(order), n_bins + 1, dtype=int)
    rows: list[dict[str, Any]] = []
    for b in range(n_bins):
        sl = order[edges[b] : edges[b + 1]]
        if len(sl) == 0:
            continue
        rows.append(
            {
                "bin": b + 1,
                "n": float(len(sl)),
                "mean_pred": float(np.mean(y_score[sl])),
                "obs_rate": float(np.mean(y_true[sl])),
            }
        )
    return rows


def default_team_holdout_slugs(all_slugs: list[str]) -> list[str]:
    """
    Deterministic franchise holdout set (~len/4 teams, 3–10) from sorted unique slugs.
    Returns [] when the pool is too small for a meaningful stress test.
    """
    u = sorted({str(x).strip().lower() for x in all_slugs if x is not None and str(x).strip()})
    if len(u) < 6:
        return []
    n_hold = min(10, max(3, len(u) // 4))
    if n_hold >= len(u):
        return []
    out: list[str] = []
    denom = max(n_hold - 1, 1)
    for i in range(n_hold):
        j = int(round(i * (len(u) - 1) / denom))
        j = min(max(0, j), len(u) - 1)
        if u[j] not in out:
            out.append(u[j])
    for t in reversed(u):
        if len(out) >= n_hold:
            break
        if t not in out:
            out.append(t)
    # Leave at least one franchise entirely in train
    if len(set(u) - set(out)) == 0:
        return []
    return out[:n_hold]


def prior_injury_roll(df: pd.DataFrame, player_col: str, window: int = 5) -> pd.Series:
    """Mean injury flag over prior `window` games (excludes current row)."""
    def _roll_prior(s: pd.Series) -> pd.Series:
        return s.shift(1).rolling(window, min_periods=1).mean()

    return df.groupby(player_col, sort=False)["true_injury_flag"].transform(_roll_prior)


def eval_rows(
    df: pd.DataFrame,
    *,
    y_col: str = "next_game_injury",
    test_mask: pd.Series,
    train_mask: pd.Series,
    model_score_col: str | None = "injury_risk_score",
    player_col: str = "player_name",
    compute_ci: bool = False,
    ci_n_boot: int = 1000,
) -> dict[str, Any]:
    """
    Compute metrics on test rows for model (if present) and naive baselines.

    When `compute_ci` is True, each row also includes percentile bootstrap CIs
    (`roc_auc_ci_lo/hi`, `brier_ci_lo/hi`) — useful for headline tables, skipped
    for per-team / per-fold loops where the extra cost matters.
    """
    use = df[test_mask & df[y_col].notna()].copy()
    tr = df[train_mask & df[y_col].notna()].copy()
    y_test = use[y_col].to_numpy(dtype=float)
    n_test = len(use)
    train_y = tr[y_col].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    metric_fn = (
        (lambda y, s: binary_metrics_with_ci(y, s, n_boot=ci_n_boot))
        if compute_ci
        else binary_metrics
    )

    def add(name: str, scores: np.ndarray) -> None:
        m = metric_fn(y_test, scores)
        rows.append({"name": name, **m})

    add("baseline_always_zero", np.zeros(n_test))
    add("baseline_prevalence_train", prevalence_baseline(train_y, n_test))
    if "true_injury_flag" in use.columns:
        add("baseline_current_listing", use["true_injury_flag"].to_numpy(dtype=float))
        pr = prior_injury_roll(df, player_col)
        add("baseline_roll5_prior_injury_rate", pr.loc[use.index].fillna(0).to_numpy(dtype=float))

    if model_score_col and model_score_col in use.columns and use[model_score_col].notna().any():
        add(f"model_{model_score_col}", use[model_score_col].to_numpy(dtype=float))

    return {"test_n": n_test, "train_n": len(tr), "rows": rows}


def per_group_eval(
    df: pd.DataFrame,
    group_col: str,
    *,
    y_col: str = "next_game_injury",
    test_mask: pd.Series,
    train_mask: pd.Series,
    model_score_col: str | None = None,
    player_col: str = "player_name",
) -> pd.DataFrame:
    out_rows: list[dict[str, Any]] = []
    for g, sub in df.groupby(group_col, sort=False):
        r = eval_rows(
            sub,
            y_col=y_col,
            test_mask=test_mask.reindex(sub.index, fill_value=False),
            train_mask=train_mask.reindex(sub.index, fill_value=False),
            model_score_col=model_score_col,
            player_col=player_col,
        )
        for row in r["rows"]:
            out_rows.append({"group": g, **row})
    return pd.DataFrame(out_rows)
