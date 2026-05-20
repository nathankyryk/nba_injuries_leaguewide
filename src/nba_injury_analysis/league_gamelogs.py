"""Build per-team enriched regular-season gamelogs (LeagueGameLog + PlayerGameLogs Advanced)."""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

STAT_COLS = ["MIN", "PTS", "REB", "AST", "FTA"]


def _is_recoverable_nba_request_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    needles = (
        "timeout",
        "expecting value",
        "connection",
        "temporarily unavailable",
        "503",
        "502",
        "429",
        "remote end closed",
        "connection aborted",
        "connection reset",
    )
    return any(n in msg for n in needles) or isinstance(
        exc, (requests.exceptions.ReadTimeout, requests.exceptions.ConnectTimeout, json.JSONDecodeError)
    )


def _league_gamelog_with_retries(
    *,
    season: str,
    player_or_team: str,
    timeout_s: float,
    max_attempts: int = 8,
) -> pd.DataFrame:
    from nba_api.stats.endpoints import LeagueGameLog

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation=player_or_team,
                timeout=timeout_s,
            ).get_data_frames()[0]
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectTimeout) as e:
            last_err = e
            time.sleep(min(8.0, 2.0 * (attempt + 1)))
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            if not _is_recoverable_nba_request_error(e):
                raise
            time.sleep(min(8.0, 2.0 * (attempt + 1)))
        except Exception as e:
            last_err = e
            if not _is_recoverable_nba_request_error(e) or attempt == max_attempts - 1:
                raise
            time.sleep(min(8.0, 2.0 * (attempt + 1)))
    assert last_err is not None
    raise last_err


def fetch_league_player_and_team_logs(
    season: str, *, nba_timeout_s: float = 120.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    player_games = _league_gamelog_with_retries(
        season=season, player_or_team="P", timeout_s=nba_timeout_s
    )
    player_games["TEAM_ID"] = player_games["TEAM_ID"].astype(str)
    player_games["GAME_ID"] = player_games["GAME_ID"].astype(str)
    player_games["GAME_DATE"] = pd.to_datetime(player_games["GAME_DATE"])

    team_games = _league_gamelog_with_retries(
        season=season, player_or_team="T", timeout_s=nba_timeout_s
    )
    return player_games, team_games


def _prep_team_schedule(team_games: pd.DataFrame, team_abbr: str) -> pd.DataFrame:
    team_sched = team_games[team_games["TEAM_ABBREVIATION"] == team_abbr].copy()
    team_sched["TEAM_ID"] = team_sched["TEAM_ID"].astype(str)
    team_sched["GAME_ID"] = team_sched["GAME_ID"].astype(str)
    team_sched["GAME_DATE"] = pd.to_datetime(team_sched["GAME_DATE"])
    team_sched["PTS"] = pd.to_numeric(team_sched["PTS"], errors="coerce").fillna(0)
    team_sched["PLUS_MINUS"] = pd.to_numeric(team_sched["PLUS_MINUS"], errors="coerce").fillna(0)
    team_sched = team_sched.rename(columns={"PTS": "TEAM_PTS", "PLUS_MINUS": "GAME_MARGIN"})
    team_sched["OPP_PTS"] = (team_sched["TEAM_PTS"] - team_sched["GAME_MARGIN"]).round().astype(int)
    return team_sched[
        [
            "TEAM_ID",
            "TEAM_ABBREVIATION",
            "GAME_ID",
            "GAME_DATE",
            "MATCHUP",
            "WL",
            "TEAM_PTS",
            "OPP_PTS",
            "GAME_MARGIN",
        ]
    ].sort_values("GAME_DATE")


def build_team_gamelogs(
    *,
    season: str,
    team_id: str,
    team_abbr: str,
    player_games: pd.DataFrame,
    team_games: pd.DataFrame,
    api_sleep_s: float = 0.65,
    nba_timeout_s: float = 120.0,
) -> pd.DataFrame:
    from nba_api.stats.endpoints import PlayerGameLogs

    time.sleep(api_sleep_s)
    last_err: Exception | None = None
    adv_logs = None
    for attempt in range(8):
        try:
            adv_logs = PlayerGameLogs(
                season_nullable=season,
                season_type_nullable="Regular Season",
                team_id_nullable=str(team_id),
                measure_type_player_game_logs_nullable="Advanced",
                timeout=nba_timeout_s,
            ).get_data_frames()[0]
            break
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectTimeout) as e:
            last_err = e
            time.sleep(min(8.0, 2.0 * (attempt + 1)))
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            if not _is_recoverable_nba_request_error(e):
                raise
            time.sleep(min(8.0, 2.0 * (attempt + 1)))
        except Exception as e:
            last_err = e
            if not _is_recoverable_nba_request_error(e) or attempt == 7:
                raise
            time.sleep(min(8.0, 2.0 * (attempt + 1)))
    if adv_logs is None:
        assert last_err is not None
        raise last_err

    adv_cols = ["PLAYER_ID", "GAME_ID", "TS_PCT", "USG_PCT", "NET_RATING", "PIE"]
    adv_df = adv_logs[[c for c in adv_cols if c in adv_logs.columns]].copy()
    adv_df["PLAYER_ID"] = adv_df["PLAYER_ID"].astype(int)
    adv_df["GAME_ID"] = adv_df["GAME_ID"].astype(str)
    for c in ["TS_PCT", "USG_PCT", "PIE"]:
        if c in adv_df.columns:
            adv_df[c] = (adv_df[c] * 100).round(1)

    team_sched = _prep_team_schedule(team_games, team_abbr)
    team_players = set(
        player_games.loc[player_games["TEAM_ABBREVIATION"] == team_abbr, "PLAYER_ID"].astype(int).tolist()
    )

    all_logs: list[pd.DataFrame] = []
    for (pid, pname), player_df in player_games.groupby(["PLAYER_ID", "PLAYER_NAME"], sort=False):
        if int(pid) not in team_players:
            continue

        stints = []
        for (_, tabb), grp in player_df.groupby(["TEAM_ID", "TEAM_ABBREVIATION"], sort=False):
            stints.append(
                {
                    "tabb": tabb,
                    "grp": grp.sort_values("GAME_DATE").copy(),
                    "first_game": grp["GAME_DATE"].min(),
                }
            )
        stints.sort(key=lambda s: s["first_game"])

        for i, stint in enumerate(stints):
            if stint["tabb"] != team_abbr:
                continue

            _played_cols = ["GAME_ID"] + [c for c in STAT_COLS if c in stint["grp"].columns]
            if "PLUS_MINUS" in stint["grp"].columns:
                _played_cols.append("PLUS_MINUS")
            played = stint["grp"][_played_cols].copy()

            p_adv = adv_df[adv_df["PLAYER_ID"] == int(pid)]
            played = played.merge(p_adv.drop(columns=["PLAYER_ID"]), on="GAME_ID", how="left")

            lo = team_sched["GAME_DATE"].min() if i == 0 else stint["first_game"]
            hi = (
                stints[i + 1]["first_game"] - pd.Timedelta(days=1)
                if i + 1 < len(stints)
                else team_sched["GAME_DATE"].max()
            )
            merged = team_sched.merge(played, on="GAME_ID", how="left")

            for col in STAT_COLS:
                merged[col] = pd.to_numeric(merged.get(col, 0), errors="coerce").fillna(0)
            if "PLUS_MINUS" in merged.columns:
                merged["PLUS_MINUS"] = pd.to_numeric(merged["PLUS_MINUS"], errors="coerce")

            merged.insert(0, "player_id", int(pid))
            merged.insert(1, "player_name", pname)
            merged.insert(2, "team", team_abbr)
            merged = merged[(merged["GAME_DATE"] >= lo) & (merged["GAME_DATE"] <= hi)].copy()
            all_logs.append(merged)

    gamelogs = pd.concat(all_logs, ignore_index=True)
    if "PLUS_MINUS" in gamelogs.columns:
        gamelogs["PLUS_MINUS"] = pd.to_numeric(gamelogs["PLUS_MINUS"], errors="coerce")
    gamelogs["MIN"] = pd.to_numeric(gamelogs["MIN"], errors="coerce").fillna(0).round(1)
    gamelogs = gamelogs.sort_values("MIN", ascending=False).drop_duplicates(
        ["player_id", "GAME_ID"], keep="first"
    )
    gamelogs = gamelogs.sort_values(["player_name", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    enriched: list[pd.DataFrame] = []
    for _, grp in gamelogs.groupby("player_id", sort=False):
        grp = grp.sort_values("GAME_DATE").copy()
        minv = pd.to_numeric(grp["MIN"], errors="coerce").fillna(0).round(1)
        grp["MIN"] = minv
        grp["is_dnp"] = minv.eq(0)
        grp["is_played"] = minv.gt(0)
        played_avg = round(float(minv[grp["is_played"]].mean()), 1) if grp["is_played"].any() else 0.0
        low_thr = round(played_avg * 0.75, 1)
        grp["is_low_min"] = grp["is_played"] & minv.le(low_thr)
        grp["after_dnp"] = grp["is_played"] & grp["is_dnp"].shift(1).eq(True)
        grp["before_dnp"] = grp["is_played"] & grp["is_dnp"].shift(-1).eq(True)
        grp["roll_median"] = (
            minv.where(grp["is_played"]).rolling(window=5, center=True, min_periods=1).median().round(1)
        )
        enriched.append(grp)

    return pd.concat(enriched, ignore_index=True).sort_values(
        ["player_name", "GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)


def merge_injury_risk_columns(gamelogs: pd.DataFrame, risk_df: pd.DataFrame | None) -> pd.DataFrame:
    """Left-merge injury_risk_score (+ Current Status when present) from a team canonical CSV."""
    if risk_df is None or risk_df.empty:
        out = gamelogs.copy()
        out["injury_risk_score"] = pd.NA
        return out
    risk_cols = ["player_name", "GAME_DATE", "injury_risk_score"]
    if "Current Status" in risk_df.columns:
        risk_cols.append("Current Status")
    r = risk_df[risk_cols].drop_duplicates(["player_name", "GAME_DATE"], keep="last")
    return gamelogs.merge(r, on=["player_name", "GAME_DATE"], how="left")


def merge_canonical_injury_extras(gamelogs: pd.DataFrame, risk_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Merge optional `true_injury_flag`, `Current Status`, and `Reason` from a canonical team CSV
    before computing workload features / model scores (improves inj_last_* for teams with raw merges).
    """
    out = gamelogs.copy()
    if risk_df is None or risk_df.empty:
        if "true_injury_flag" not in out.columns:
            out["true_injury_flag"] = 0
        return out
    keys = ["player_name", "GAME_DATE"]
    pick = [c for c in ("true_injury_flag", "Current Status", "Reason") if c in risk_df.columns]
    if not pick:
        if "true_injury_flag" not in out.columns:
            out["true_injury_flag"] = 0
        return out
    sub = risk_df[keys + pick].drop_duplicates(keys, keep="last")
    for c in pick:
        if c in out.columns:
            out = out.drop(columns=[c])
    out = out.merge(sub, on=keys, how="left")
    if "true_injury_flag" in out.columns:
        out["true_injury_flag"] = (
            pd.to_numeric(out["true_injury_flag"], errors="coerce").fillna(0).astype(int)
        )
    else:
        out["true_injury_flag"] = 0
    return out


def merge_pacers_risk_scores(gamelogs: pd.DataFrame, risk_csv: pd.DataFrame | None) -> pd.DataFrame:
    """Back-compat alias for merge_injury_risk_columns."""
    return merge_injury_risk_columns(gamelogs, risk_csv)
