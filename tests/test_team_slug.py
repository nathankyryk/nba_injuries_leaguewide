from nba_injury_analysis.team_slug import parse_team_canonical_filename


def test_parse_team_canonical_filename_trail_blazers() -> None:
    assert parse_team_canonical_filename("trail_blazers_2023-24.csv") == ("trail_blazers", "2023-24")


def test_parse_team_canonical_filename_simple() -> None:
    assert parse_team_canonical_filename("bulls_2022-23.csv") == ("bulls", "2022-23")


def test_parse_team_canonical_filename_rejects_bad() -> None:
    assert parse_team_canonical_filename("readme.csv") is None
    assert parse_team_canonical_filename("bulls.csv") is None
