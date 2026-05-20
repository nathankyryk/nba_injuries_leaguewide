"""Frozen injury label logic (source of truth for `next_game_injury` / `true_injury_flag`).

Multi-horizon targets:

* `next_game_injury` — next single game's `true_injury_flag` (the headline binary target).
* `next_3game_injury` — 1 if **any** of the next 1, 2, or 3 games is flagged, else 0.
* `next_7game_injury` — 1 if **any** of the next 1..7 games is flagged, else 0.

The longer-horizon targets smooth out single-game noise and are operationally
more useful for medical / load-management decisions.
"""

from __future__ import annotations

import re

import pandas as pd

LABEL_VERSION = "2026-05-16-multi-horizon"

# Regex bundles (frozen; bump LABEL_VERSION if you change them).
_INJURY_REASON_PATTERN = (
    r"Sprain|Bruise|Strain|Soreness|Fracture|Spasm|Pain|Tear|Contusion|"
    r"Concussion|Knee|Ankle|Hamstring|Back|Hip|Shin|Finger|Wrist|Quad|"
    r"Tibialis|Foot|Shoulder|Elbow|Groin|Thigh|Calf|Achilles"
)
_NON_INJURY_EXCLUSION_PATTERN = (
    r"(?<!Injury/)Illness|Infection|Rest|Management|Personal|"
    r"G League|Coach|Not With Team|DNP - Coach|Trade"
)


def compute_true_injury_flag(frame: pd.DataFrame) -> pd.Series:
    """Row-level injury proxy from report status + reason text."""
    status = frame["Current Status"]
    reason = frame["Reason"].astype(str)
    inj = (
        status.isin(["Out", "Questionable", "Doubtful"])
        | reason.str.contains(_INJURY_REASON_PATTERN, flags=re.IGNORECASE, na=False)
    ) & ~reason.str.contains(_NON_INJURY_EXCLUSION_PATTERN, flags=re.IGNORECASE, na=False)
    return inj.astype(int)


def _any_in_next_k_games(flag: pd.Series, k: int) -> pd.Series:
    """
    Per-player series: 1 if **any** of the next 1..k rows (strictly future) has
    `flag == 1`, else 0. Tail rows where no future row exists at all yield NaN
    so downstream code can drop / mask them; tail rows with fewer than k future
    rows use whatever future window is available.
    """
    shifted_cols = [flag.shift(-i) for i in range(1, k + 1)]
    df = pd.concat(shifted_cols, axis=1)
    has_any_future = df.notna().any(axis=1)
    result = df.fillna(0).max(axis=1)
    return result.where(has_any_future)


def add_injury_labels(frame: pd.DataFrame, *, player_col: str = "player_name") -> pd.DataFrame:
    """
    Sort by player and date, add `true_injury_flag`, `next_game_injury`,
    `next_3game_injury`, and `next_7game_injury`.

    All "next" targets are strictly future (the current row is excluded), so
    using these as labels next to features that include the current row is
    leakage-safe.
    """
    out = frame.copy()
    if "GAME_DATE" in out.columns:
        out["GAME_DATE"] = pd.to_datetime(out["GAME_DATE"], errors="coerce")
    out = out.sort_values([player_col, "GAME_DATE"]).reset_index(drop=True)
    out["true_injury_flag"] = compute_true_injury_flag(out)
    groups = out.groupby(player_col, sort=False)["true_injury_flag"]
    out["next_game_injury"] = groups.shift(-1)
    out["next_3game_injury"] = groups.transform(lambda s: _any_in_next_k_games(s, 3))
    out["next_7game_injury"] = groups.transform(lambda s: _any_in_next_k_games(s, 7))
    return out
