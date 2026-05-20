import pandas as pd

from nba_injury_analysis.boxscore_listing import enrich_current_status_from_boxscore_inactive


def test_enrich_sets_out_when_inactive_and_dnp() -> None:
    cache = {
        "0022300001": pd.DataFrame(
            {"GAME_ID": ["0022300001"], "player_id": [2544], "team": ["LAL"]}
        )
    }
    gl = pd.DataFrame(
        {
            "GAME_ID": ["0022300001"],
            "player_id": [2544],
            "team": ["LAL"],
            "MIN": [0.0],
            "is_dnp": [True],
            "Current Status": [pd.NA],
        }
    )
    out = enrich_current_status_from_boxscore_inactive(gl, cache=cache, api_sleep_s=0.0)
    assert str(out["Current Status"].iloc[0]) == "Out"


def test_enrich_preserves_existing_questionable() -> None:
    cache = {"g1": pd.DataFrame({"GAME_ID": ["g1"], "player_id": [1], "team": ["LAL"]})}
    gl = pd.DataFrame(
        {
            "GAME_ID": ["g1"],
            "player_id": [1],
            "team": ["LAL"],
            "MIN": [0.0],
            "is_dnp": [True],
            "Current Status": ["Questionable"],
        }
    )
    out = enrich_current_status_from_boxscore_inactive(gl, cache=cache, api_sleep_s=0.0)
    assert out["Current Status"].iloc[0] == "Questionable"


def test_enrich_does_not_label_played_minutes_as_out() -> None:
    cache = {"g1": pd.DataFrame({"GAME_ID": ["g1"], "player_id": [1], "team": ["LAL"]})}
    gl = pd.DataFrame(
        {
            "GAME_ID": ["g1"],
            "player_id": [1],
            "team": ["LAL"],
            "MIN": [32.0],
            "is_dnp": [False],
            "Current Status": [pd.NA],
        }
    )
    out = enrich_current_status_from_boxscore_inactive(gl, cache=cache, api_sleep_s=0.0)
    assert pd.isna(out["Current Status"].iloc[0]) or str(out["Current Status"].iloc[0]).strip() == ""
