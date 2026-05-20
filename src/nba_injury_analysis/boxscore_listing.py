"""Derive game-day `Out` listings from BoxScoreSummary inactive rosters (stats.nba.com)."""
from __future__ import annotations

import json
import time
from typing import MutableMapping

import numpy as np
import pandas as pd
import requests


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


def _inactive_players_dataframe(game_id: str, *, nba_timeout_s: float) -> pd.DataFrame | None:
    from nba_api.stats.endpoints import BoxScoreSummaryV2

    dfs = BoxScoreSummaryV2(game_id=game_id, timeout=nba_timeout_s).get_data_frames()
    for df in dfs:
        cols = set(df.columns)
        if {"PLAYER_ID", "TEAM_ABBREVIATION", "FIRST_NAME", "LAST_NAME"}.issubset(cols):
            return df[["PLAYER_ID", "TEAM_ABBREVIATION"]].copy()
    return None


def fetch_inactive_players_for_game(
    game_id: str,
    *,
    cache: MutableMapping[str, pd.DataFrame | None],
    api_sleep_s: float,
    nba_timeout_s: float,
    max_attempts: int = 6,
) -> pd.DataFrame | None:
    """
    Return inactive players for `game_id` (columns player_id, team) or None on failure.
    Populates `cache` so league rebuilds dedupe across franchises.
    """
    gid = str(game_id)
    if gid in cache:
        return cache[gid]
    if api_sleep_s > 0:
        time.sleep(api_sleep_s)
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            raw = _inactive_players_dataframe(gid, nba_timeout_s=nba_timeout_s)
            if raw is None or raw.empty:
                cache[gid] = raw
                return raw
            fr = raw.rename(columns={"PLAYER_ID": "player_id", "TEAM_ABBREVIATION": "team"})
            fr["player_id"] = pd.to_numeric(fr["player_id"], errors="coerce").astype("Int64")
            fr["team"] = fr["team"].astype(str)
            fr = fr.dropna(subset=["player_id"]).copy()
            fr["player_id"] = fr["player_id"].astype(int)
            fr["GAME_ID"] = gid
            cache[gid] = fr
            return fr
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectTimeout) as e:
            last_err = e
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            if not _is_recoverable_nba_request_error(e):
                cache[gid] = None
                return None
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
        except Exception as e:
            last_err = e
            if not _is_recoverable_nba_request_error(e) or attempt == max_attempts - 1:
                cache[gid] = None
                return None
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
    assert last_err is not None
    cache[gid] = None
    return None


def _status_blank(series: pd.Series) -> pd.Series:
    s = series.astype(object).where(series.notna(), other=None)

    def one(v: object) -> bool:
        if v is None:
            return True
        if isinstance(v, float) and pd.isna(v):
            return True
        t = str(v).strip()
        if not t or t.lower() == "nan":
            return True
        return False

    return s.map(one)


def enrich_current_status_from_boxscore_inactive(
    gamelogs: pd.DataFrame,
    *,
    cache: MutableMapping[str, pd.DataFrame | None],
    api_sleep_s: float = 0.0,
    nba_timeout_s: float = 120.0,
) -> pd.DataFrame:
    """
    For rows with no injury-report `Current Status`, set `Out` when the player appears on that
    game's inactive list and logged 0 minutes (box score; not the pregame Q/D/O report).
    """
    out = gamelogs.copy()
    if "Current Status" not in out.columns:
        out["Current Status"] = pd.NA
    # Allow string labels without float64 assignment warnings when gamelogs used numeric NaNs only.
    out["Current Status"] = out["Current Status"].astype(object)
    if "GAME_ID" not in out.columns or "player_id" not in out.columns or "team" not in out.columns:
        return out

    out["GAME_ID"] = out["GAME_ID"].astype(str)
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce").astype("Int64")

    gids = out["GAME_ID"].unique().tolist()
    markers: list[pd.DataFrame] = []
    for gid in gids:
        inv = fetch_inactive_players_for_game(
            gid, cache=cache, api_sleep_s=api_sleep_s, nba_timeout_s=nba_timeout_s
        )
        if inv is not None and not inv.empty:
            markers.append(inv[["GAME_ID", "player_id", "team"]])
    if not markers:
        return out
    marker = pd.concat(markers, ignore_index=True).drop_duplicates(
        subset=["GAME_ID", "player_id", "team"], keep="last"
    )
    marker = marker.assign(_inactive=1)
    out2 = out.copy()
    out2.insert(0, "_row", np.arange(len(out2), dtype=np.int64))
    merged = out2.merge(marker, on=["GAME_ID", "player_id", "team"], how="left")
    blank_m = _status_blank(merged["Current Status"])
    if "is_dnp" in merged.columns:
        dnp_m = merged["is_dnp"].astype(bool)
    else:
        dnp_m = pd.to_numeric(merged["MIN"], errors="coerce").fillna(0).eq(0)
    fill_m = merged["_inactive"].eq(1) & blank_m & dnp_m
    rows = merged.loc[fill_m, "_row"].astype(np.int64).to_numpy()
    if len(rows):
        out.iloc[rows, out.columns.get_loc("Current Status")] = "Out"
    return out
