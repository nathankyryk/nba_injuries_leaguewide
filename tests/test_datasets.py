from pathlib import Path

import pandas as pd

from nba_injury_analysis.datasets import iter_team_canonicals, load_pooled_teams


def test_load_pooled_teams_concat(tmp_path: Path) -> None:
    teams = tmp_path / "teams"
    teams.mkdir()
    cols = ["player_name", "GAME_DATE", "source_team", "MIN"]
    pd.DataFrame(
        {
            "player_name": ["A"],
            "GAME_DATE": ["2024-01-01"],
            "source_team": ["bulls"],
            "MIN": [10.0],
        }
    ).to_csv(teams / "bulls_2023-24.csv", index=False)
    pd.DataFrame(
        {
            "player_name": ["B"],
            "GAME_DATE": ["2024-01-02"],
            "source_team": ["cavs"],
            "MIN": [20.0],
        }
    ).to_csv(teams / "cavs_2023-24.csv", index=False)

    out = load_pooled_teams(teams_dir=teams)
    assert len(out) == 2
    assert set(out["source_team"]) == {"bulls", "cavs"}
    assert set(out["canonical_season"]) == {"2023-24"}


def test_load_pooled_teams_season_filter(tmp_path: Path) -> None:
    teams = tmp_path / "teams"
    teams.mkdir()
    base = {"player_name": ["A"], "GAME_DATE": ["2024-01-01"], "MIN": [1.0]}
    pd.DataFrame({**base, "source_team": ["bulls"]}).to_csv(teams / "bulls_2022-23.csv", index=False)
    pd.DataFrame({**base, "source_team": ["bulls"]}).to_csv(teams / "bulls_2023-24.csv", index=False)
    out = load_pooled_teams(teams_dir=teams, season_slug="2023-24")
    assert len(out) == 1
    assert out["canonical_season"].iloc[0] == "2023-24"


def test_iter_team_canonicals_skips_legacy_cavs_when_cavaliers_present(tmp_path: Path) -> None:
    teams = tmp_path / "teams"
    teams.mkdir()
    base = {"player_name": ["A"], "GAME_DATE": ["2024-01-01"], "MIN": [1.0]}
    pd.DataFrame({**base, "source_team": ["cavs"]}).to_csv(teams / "cavs_2023-24.csv", index=False)
    pd.DataFrame({**base, "source_team": ["cavaliers"]}).to_csv(
        teams / "cavaliers_2023-24.csv", index=False
    )
    slugs = {slug for slug, _ in iter_team_canonicals(teams_dir=teams, season_slug="2023-24")}
    assert slugs == {"cavaliers"}
    out = load_pooled_teams(teams_dir=teams, season_slug="2023-24")
    assert set(out["source_team"].unique()) == {"cavaliers"}


def test_iter_team_canonicals_yields_seasons(tmp_path: Path) -> None:
    teams = tmp_path / "teams2"
    teams.mkdir()
    pd.DataFrame(
        {"player_name": ["X"], "GAME_DATE": ["2023-01-01"], "source_team": ["x"], "MIN": [5.0]}
    ).to_csv(teams / "bulls_2021-22.csv", index=False)
    seasons = {s for _, df in iter_team_canonicals(teams_dir=teams) for s in df["canonical_season"].unique()}
    assert seasons == {"2021-22"}
