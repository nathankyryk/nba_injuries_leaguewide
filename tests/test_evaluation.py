import numpy as np
import pandas as pd

from nba_injury_analysis.evaluation import (
    audit_next_game_injury_shift_consistency,
    binary_metrics,
    calendar_global_holdout_mask,
    confusion_matrix_counts,
    default_team_holdout_slugs,
    holdout_earliest_season_mask,
    holdout_latest_season_mask,
    holdout_team_mask,
    prevalence_baseline,
)


def test_binary_metrics_perfect_ranking() -> None:
    y = np.array([0, 0, 1, 1], dtype=float)
    s = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    m = binary_metrics(y, s)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["brier"] < 0.25
    assert m["brier_skill_score"] > 0.0
    assert m["log_loss"] < 0.4
    assert m["ece_10"] >= 0.0
    assert m["precision_at_30pct"] == 1.0
    assert m["recall_at_30pct"] == 1.0


def test_prevalence_baseline() -> None:
    b = prevalence_baseline(np.array([0.0, 1.0, 0.0]), 4)
    assert len(b) == 4
    assert np.allclose(b, 1.0 / 3.0)


def test_eval_report_json_sanitize() -> None:
    from nba_injury_analysis.eval_report import _json_sanitize

    out = _json_sanitize({"x": float("nan"), "y": [1.0, float("inf")]})
    assert out["x"] is None
    assert out["y"] == [1.0, None]


def test_holdout_team_mask() -> None:
    df = pd.DataFrame(
        {"source_team": ["a", "a", "b", "b"], "x": [1, 2, 3, 4]},
        index=[10, 11, 12, 13],
    )
    tr, te = holdout_team_mask(df, {"b"})
    assert tr.loc[[10, 11]].all() and not tr.loc[[12, 13]].any()
    assert not te.loc[[10, 11]].any() and te.loc[[12, 13]].all()


def test_holdout_latest_season_mask() -> None:
    df = pd.DataFrame(
        {
            "canonical_season": ["2021-22", "2021-22", "2023-24", "2023-24"],
            "x": [1, 2, 3, 4],
        },
        index=[0, 1, 2, 3],
    )
    tr, te, latest = holdout_latest_season_mask(df)
    assert latest == "2023-24"
    assert tr.loc[[0, 1]].all() and not tr.loc[[2, 3]].any()
    assert not te.loc[[0, 1]].any() and te.loc[[2, 3]].all()


def test_holdout_latest_season_single_season_returns_no_holdout() -> None:
    df = pd.DataFrame({"canonical_season": ["2023-24"] * 3})
    tr, te, latest = holdout_latest_season_mask(df)
    assert latest is None
    assert tr.all() and not te.any()


def test_default_team_holdout_slugs_small_pool_empty() -> None:
    assert default_team_holdout_slugs(["a", "b", "c", "d", "e"]) == []


def test_calendar_global_holdout_mask() -> None:
    df = pd.DataFrame(
        {
            "GAME_DATE": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "x": [1, 2, 3, 4],
        },
        index=[40, 41, 42, 43],
    )
    tr, te, cutoff = calendar_global_holdout_mask(df, test_frac=0.25)
    assert te.sum() == 1 and not te.loc[40]
    assert te.loc[43] and tr.loc[40]
    assert cutoff == pd.Timestamp("2020-01-04")


def test_calendar_global_holdout_nat_excluded_from_test() -> None:
    df = pd.DataFrame(
        {
            "GAME_DATE": [pd.NaT, pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")],
        },
        index=[0, 1, 2],
    )
    tr, te, _ = calendar_global_holdout_mask(df, test_frac=0.5)
    assert not te.loc[0]


def test_audit_next_game_injury_shift_consistency_ok() -> None:
    df = pd.DataFrame(
        {
            "player_name": ["a", "a", "a"],
            "GAME_DATE": pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-05"]),
            "true_injury_flag": [0, 1, 0],
            "next_game_injury": [1, 0, float("nan")],
        }
    )
    r = audit_next_game_injury_shift_consistency(df)
    assert r["ok"] and r["n_mismatch"] == 0 and r["n_checked"] == 2


def test_audit_next_game_injury_shift_consistency_detects_bug() -> None:
    df = pd.DataFrame(
        {
            "player_name": ["a", "a"],
            "GAME_DATE": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "true_injury_flag": [0, 1],
            "next_game_injury": [0, float("nan")],
        }
    )
    r = audit_next_game_injury_shift_consistency(df)
    assert not r["ok"] and r["n_mismatch"] >= 1


def test_holdout_earliest_season_mask() -> None:
    df = pd.DataFrame(
        {
            "canonical_season": ["2021-22", "2021-22", "2023-24", "2023-24"],
            "x": [1, 2, 3, 4],
        },
        index=[0, 1, 2, 3],
    )
    tr, te, earliest = holdout_earliest_season_mask(df)
    assert earliest == "2021-22"
    assert te.loc[[0, 1]].all() and not te.loc[[2, 3]].any()


def test_confusion_matrix_counts() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0], dtype=float)
    y_score = np.array([0.9, 0.2, 0.8, 0.1, 0.4, 0.05], dtype=float)
    cm = confusion_matrix_counts(y_true, y_score, threshold=0.5)
    assert cm == {"threshold": 0.5, "tp": 1, "fp": 1, "fn": 2, "tn": 2, "n": 6}


def test_reliability_bins_basic() -> None:
    from nba_injury_analysis.evaluation import reliability_bins

    y = np.array([0, 1] * 50, dtype=float)
    s = np.linspace(0.01, 0.99, 100)
    rows = reliability_bins(y, s, n_bins=5)
    assert len(rows) == 5
    assert all("mean_pred" in r and "obs_rate" in r for r in rows)


def test_default_team_holdout_slugs_deterministic_subset() -> None:
    slugs = [f"t{i:02d}" for i in range(12)]
    h1 = default_team_holdout_slugs(slugs)
    h2 = default_team_holdout_slugs(list(reversed(slugs)))
    assert h1 == h2
    assert 3 <= len(h1) <= 10
    assert set(h1) <= set(slugs)
    assert len(set(slugs) - set(h1)) >= 1
