import pandas as pd

from nba_injury_analysis.labels import LABEL_VERSION, add_injury_labels, compute_true_injury_flag


def test_label_version_is_set() -> None:
    assert LABEL_VERSION


def test_true_injury_flag_status_out() -> None:
    df = pd.DataFrame(
        {
            "player_name": ["A"],
            "GAME_DATE": ["2024-01-01"],
            "Current Status": ["Out"],
            "Reason": ["Knee soreness"],
        }
    )
    assert int(compute_true_injury_flag(df).iloc[0]) == 1


def test_true_injury_flag_rest_excluded() -> None:
    df = pd.DataFrame(
        {
            "player_name": ["A"],
            "GAME_DATE": ["2024-01-01"],
            "Current Status": ["Out"],
            "Reason": ["Rest"],
        }
    )
    assert int(compute_true_injury_flag(df).iloc[0]) == 0


def test_next_game_injury_shift() -> None:
    df = pd.DataFrame(
        {
            "player_name": ["A", "A", "A"],
            "GAME_DATE": ["2024-01-01", "2024-01-03", "2024-01-05"],
            "Current Status": ["Out", "Available", "Available"],
            "Reason": ["Ankle", "N/A", "N/A"],
        }
    )
    out = add_injury_labels(df)
    assert list(out["true_injury_flag"]) == [1, 0, 0]
    assert out["next_game_injury"].iloc[:2].tolist() == [0.0, 0.0]
    assert pd.isna(out["next_game_injury"].iloc[2])
