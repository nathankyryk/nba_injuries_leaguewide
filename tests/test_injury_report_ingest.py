"""Tests for the nbainjuries-backed injury-report ingest pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_injury_analysis.injury_report_ingest import (
    enrich_team_csv_in_place,
    format_nba_name,
    merge_team_injury_reports,
)


def test_format_nba_name_handles_last_first_comma() -> None:
    assert format_nba_name("Haliburton, Tyrese") == "Tyrese Haliburton"
    assert format_nba_name("Smith, John Paul") == "John Paul Smith"


def test_format_nba_name_passthrough_when_no_comma() -> None:
    assert format_nba_name("Tyrese Haliburton") == "Tyrese Haliburton"
    assert format_nba_name(None) == "None"


def _toy_gamelog() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_name": ["Tyrese Haliburton", "Andrew Nembhard", "Tyrese Haliburton"],
            "GAME_DATE": pd.to_datetime(["2024-01-15", "2024-01-15", "2024-01-17"]),
            "MIN": [30, 25, 0],
        }
    )


def _toy_report_2024_01_15() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Team": ["Indiana Pacers", "Indiana Pacers", "Chicago Bulls"],
            "Player Name": ["Haliburton, Tyrese", "Nembhard, Andrew", "LaVine, Zach"],
            "Current Status": ["Questionable", "Available", "Out"],
            "Reason": ["Injury/Illness - Right Hamstring; Strain", "N/A", "Injury/Illness - Right Ankle; Sprain"],
            "GAME_DATE": ["2024-01-15"] * 3,
        }
    )


def test_merge_team_injury_reports_attaches_status_and_reason() -> None:
    gl = _toy_gamelog()
    reports = {"2024-01-15": _toy_report_2024_01_15(), "2024-01-17": None}
    out = merge_team_injury_reports(gl, reports, team_full_name="Indiana Pacers")
    h = out[out["player_name"] == "Tyrese Haliburton"].sort_values("GAME_DATE")
    assert list(h["Current Status"]) == ["Questionable", "Available"]
    assert h.iloc[0]["Reason"].startswith("Injury/Illness")
    nem = out[out["player_name"] == "Andrew Nembhard"].iloc[0]
    assert nem["Current Status"] == "Available"


def test_merge_team_injury_reports_other_team_unaffected() -> None:
    gl = _toy_gamelog()
    reports = {"2024-01-15": _toy_report_2024_01_15()}
    out = merge_team_injury_reports(gl, reports, team_full_name="Chicago Bulls")
    # No Pacers players appear in the Bulls slice, so everything is "Available".
    assert (out["Current Status"] == "Available").all()


def test_enrich_team_csv_in_place_recomputes_labels(tmp_path: Path) -> None:
    p = tmp_path / "pacers_2023-24.csv"
    gl = _toy_gamelog()
    gl.to_csv(p, index=False)
    reports = {"2024-01-15": _toy_report_2024_01_15(), "2024-01-17": None}
    summary = enrich_team_csv_in_place(
        p,
        reports,
        team_full_name="Indiana Pacers",
        season="2023-24",
    )
    out = pd.read_csv(p, parse_dates=["GAME_DATE"])
    assert "Current Status" in out.columns
    assert "Reason" in out.columns
    assert "true_injury_flag" in out.columns
    assert "next_game_injury" in out.columns
    assert summary.rows_total == 3
    # Haliburton is listed Questionable on 2024-01-15 → true_injury_flag = 1 for that row.
    h = out[(out["player_name"] == "Tyrese Haliburton") & (out["GAME_DATE"] == pd.Timestamp("2024-01-15"))]
    assert int(h["true_injury_flag"].iloc[0]) == 1
