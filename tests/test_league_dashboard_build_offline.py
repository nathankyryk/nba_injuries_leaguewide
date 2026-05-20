from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nba_injury_analysis import league_dashboard_build as ldb


def _minimal_team_csv(path: Path) -> None:
    df = pd.DataFrame(
        {
            "player_name": ["Tyrese Haliburton", "Tyrese Haliburton"],
            "GAME_DATE": pd.to_datetime(["2024-01-01", "2024-01-03"]),
            "GAME_ID": ["g1", "g2"],
            "MATCHUP": ["IND vs. BOS", "IND @ MIA"],
            "WL": ["W", "L"],
            "MIN": [35.0, 34.0],
            "PTS": [24.0, 20.0],
            "REB": [4.0, 3.0],
            "AST": [11.0, 10.0],
            "FTA": [6.0, 5.0],
            "TS_PCT": [62.0, 58.0],
            "USG_PCT": [26.0, 25.0],
            "NET_RATING": [8.0, 4.0],
            "PLUS_MINUS": [6.0, -2.0],
            "roll_median": [34.0, 34.0],
            "is_dnp": [False, False],
            "is_played": [True, True],
            "is_low_min": [False, False],
            "TEAM_ID": ["1610612754", "1610612754"],
            "TEAM_ABBREVIATION": ["IND", "IND"],
            "team": ["Indiana Pacers", "Indiana Pacers"],
            "source_team": ["pacers", "pacers"],
        }
    )
    df.to_csv(path, index=False)


def test_build_payload_from_canonical_offline(monkeypatch, tmp_path: Path) -> None:
    teams_dir = tmp_path / "teams"
    teams_dir.mkdir()
    _minimal_team_csv(teams_dir / "pacers_2023-24.csv")

    monkeypatch.setattr(ldb, "ensure_dashboard_risk_model", lambda: Path("artifact"))

    def _fake_score(df: pd.DataFrame, *, model_path: Path | None = None) -> pd.DataFrame:
        out = df.copy()
        out["injury_risk_score"] = [0.1234] * len(out)
        return out

    monkeypatch.setattr(ldb, "score_injury_risk_column", _fake_score)

    payload = ldb.build_league_payload_from_canonical(season_slug="2023-24", teams_dir=teams_dir)
    assert payload["season"] == "2023-24"
    assert payload["meta"]["payload_source"] == "canonical_csv_offline"
    assert len(payload["teams"]) == 1
    team = payload["teams"][0]
    assert team["abbr"] == "IND"
    assert team["name"] == "Indiana Pacers"
    assert team["players"]
    row0 = team["players"][0]["rows"][0]
    assert row0["injury_risk"] == 0.1234


def test_canonical_identity_uses_full_team_name(monkeypatch, tmp_path: Path) -> None:
    # Real canonical CSVs only store the abbreviation in the `team` column.
    # The payload should still surface the full franchise name for the dropdown.
    teams_dir = tmp_path / "teams"
    teams_dir.mkdir()
    df = pd.DataFrame(
        {
            "player_name": ["Joel Embiid"],
            "GAME_DATE": pd.to_datetime(["2024-01-01"]),
            "GAME_ID": ["g1"],
            "MATCHUP": ["PHI vs. BOS"],
            "WL": ["W"],
            "MIN": [33.0],
            "PTS": [30.0],
            "REB": [10.0],
            "AST": [5.0],
            "FTA": [10.0],
            "TS_PCT": [62.0],
            "USG_PCT": [33.0],
            "NET_RATING": [9.0],
            "PLUS_MINUS": [7.0],
            "roll_median": [33.0],
            "is_dnp": [False],
            "is_played": [True],
            "is_low_min": [False],
            "TEAM_ID": ["1610612755"],
            "TEAM_ABBREVIATION": ["PHI"],
            "team": ["PHI"],
            "source_team": ["76ers"],
        }
    )
    df.to_csv(teams_dir / "76ers_2023-24.csv", index=False)

    monkeypatch.setattr(ldb, "ensure_dashboard_risk_model", lambda: Path("artifact"))
    monkeypatch.setattr(
        ldb,
        "score_injury_risk_column",
        lambda df, model_path=None: df.assign(injury_risk_score=0.5),
    )

    payload = ldb.build_league_payload_from_canonical(season_slug="2023-24", teams_dir=teams_dir)
    team = payload["teams"][0]
    assert team["abbr"] == "PHI"
    assert team["name"] == "Philadelphia 76ers"
    assert team["nickname"] == "76ers"


def test_rescore_league_dashboard_from_canonical_writes_js(monkeypatch, tmp_path: Path) -> None:
    teams_dir = tmp_path / "teams"
    teams_dir.mkdir()
    _minimal_team_csv(teams_dir / "pacers_2023-24.csv")
    html = tmp_path / "nba_minutes_dashboard.html"
    html.write_text("<html></html>", encoding="utf-8")

    monkeypatch.setattr(ldb, "ensure_dashboard_risk_model", lambda: Path("artifact"))
    monkeypatch.setattr(
        ldb,
        "score_injury_risk_column",
        lambda df, model_path=None: df.assign(injury_risk_score=0.4321),
    )

    out = ldb.rescore_league_dashboard_from_canonical(
        season="2023-24",
        teams_dir=teams_dir,
        html_path=html,
    )
    assert out == html
    js = tmp_path / "nba_dashboard_data.js"
    assert js.exists()
    text = js.read_text(encoding="utf-8")
    assert "const DATA = " in text
    blob = text.split("const DATA = ", 1)[1].split(";", 1)[0]
    payload = json.loads(blob)
    assert payload["meta"]["payload_source"] == "canonical_csv_offline"
    assert payload["teams"][0]["abbr"] == "IND"
