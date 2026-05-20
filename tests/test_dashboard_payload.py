from __future__ import annotations

import pandas as pd

from nba_injury_analysis.dashboard_payload import gamelogs_df_to_players_payload, listed_status


def test_listed_status_exact_tokens() -> None:
    assert listed_status("Out") == "Out"
    assert listed_status("QUESTIONABLE") == "Questionable"
    assert listed_status("  Doubtful ") == "Doubtful"


def test_listed_status_prefix_with_details() -> None:
    assert listed_status("Questionable — knee") == "Questionable"
    assert listed_status("Doubtful (ankle)") == "Doubtful"
    assert listed_status("Out; rest") == "Out"


def test_listed_status_rejects_unrelated() -> None:
    assert listed_status("Available") is None
    assert listed_status("Probable") is None
    assert listed_status("outlier joke") is None


def test_gamelogs_payload_listed_status_on_rows() -> None:
    df = pd.DataFrame(
        {
            "player_name": ["A", "A"],
            "GAME_DATE": pd.to_datetime(["2024-01-01", "2024-01-03"]),
            "GAME_ID": ["x1", "x2"],
            "MATCHUP": ["vs. BOS", "vs. MIA"],
            "WL": ["W", "L"],
            "MIN": [32.0, 0.0],
            "PTS": [10.0, 0.0],
            "REB": [5.0, 0.0],
            "AST": [2.0, 0.0],
            "FTA": [1.0, 0.0],
            "TS_PCT": [50.0, float("nan")],
            "USG_PCT": [20.0, float("nan")],
            "NET_RATING": [1.0, float("nan")],
            "PLUS_MINUS": [2.0, float("nan")],
            "OFF_RATING": [float("nan"), float("nan")],
            "DEF_RATING": [float("nan"), float("nan")],
            "roll_median": [30.0, float("nan")],
            "is_dnp": [False, True],
            "is_played": [True, False],
            "is_low_min": [False, False],
            "injury_risk_score": [float("nan"), float("nan")],
            "Current Status": [pd.NA, "Questionable (knee)"],
        }
    )
    players = gamelogs_df_to_players_payload(df)
    assert players and len(players[0]["rows"]) == 2
    assert players[0]["rows"][0]["listed_status"] is None
    assert players[0]["rows"][1]["listed_status"] == "Questionable"
