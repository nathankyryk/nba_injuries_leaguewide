"""Workload + listing-derived features for league-wide injury risk scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Dashboard XGB input columns (keep in sync with `dashboard_risk_model` / training CLI).
# `true_injury_flag` is the *current* row's body-injury label — giving the model the
# strong persistence signal explicitly. It cleanly precedes `next_game_injury`
# (which is the next row's flag) so this is not leakage.
DASHBOARD_RISK_FEATURE_COLUMNS: list[str] = [
    "rest_days",
    "short_rest",
    "consec_short_rest",
    "game_density_7d",
    "days_since_dnp",
    "roll_min_10",
    "roll_min_20",
    "workload_spike",
    "workload_zscore",
    "acwr",
    "acwr_ewma",
    "USG_PCT",
    "roll_usg_10",
    "usg_spike",
    "FTA_per_36",
    "true_injury_flag",
    "inj_last_3",
    "inj_last_10",
    "questionable_return",
]


ABLATION_FEATURE_GROUPS: dict[str, list[str]] = {
    "schedule_rest": [
        "rest_days",
        "short_rest",
        "consec_short_rest",
        "game_density_7d",
        "days_since_dnp",
    ],
    "workload_minutes": [
        "roll_min_10",
        "roll_min_20",
        "workload_spike",
        "workload_zscore",
        "acwr",
        "acwr_ewma",
        "FTA_per_36",
    ],
    "listing_usage": [
        "USG_PCT",
        "roll_usg_10",
        "usg_spike",
        "true_injury_flag",
        "inj_last_3",
        "inj_last_10",
        "questionable_return",
    ],
}


def add_workload_risk_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Add workload / rest / usage / listing-recency columns for rows with at least:
    player_name, GAME_DATE, MIN, is_dnp, is_played, USG_PCT (optional), FTA (optional).
    """
    out = frame.copy()
    if "true_injury_flag" not in out.columns:
        out["true_injury_flag"] = 0
    if "Current Status" not in out.columns:
        out["Current Status"] = np.nan

    g = out.groupby("player_name", sort=False)

    out["rest_days_raw"] = g["GAME_DATE"].diff().dt.days.sub(1).fillna(99)
    out["rest_days"] = out["rest_days_raw"].clip(upper=4)
    out["back_to_back"] = (out["rest_days_raw"] == 0).astype(int)
    out["short_rest"] = (out["rest_days_raw"] <= 1).astype(int)

    out["consec_short_rest"] = (
        g["short_rest"].transform(lambda s: s.rolling(5, min_periods=1).sum()).fillna(0)
    )

    out["game_density_7d"] = (
        g["GAME_DATE"].transform(lambda s: s.rolling(7, min_periods=1).count()).fillna(0)
    )

    def days_since_dnp(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.sort_values("GAME_DATE").copy()
        result: list[int] = []
        last_dnp_date = None
        for _, row in grp.iterrows():
            result.append(20 if last_dnp_date is None else min((row["GAME_DATE"] - last_dnp_date).days, 20))
            if bool(row["is_dnp"]):
                last_dnp_date = row["GAME_DATE"]
        grp["days_since_dnp"] = result
        return grp

    parts: list[pd.DataFrame] = []
    for _, grp in out.groupby("player_name", sort=False):
        parts.append(days_since_dnp(grp))
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["player_name", "GAME_DATE"]).reset_index(drop=True)
    g = out.groupby("player_name", sort=False)

    for w in (3, 5, 10, 20):
        out[f"roll_min_{w}"] = g["MIN"].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        out[f"roll_min_{w}_sum"] = g["MIN"].transform(lambda s, w=w: s.rolling(w, min_periods=1).sum())

    prior_min_mean_10 = g["MIN"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    out["workload_spike"] = out["MIN"] - prior_min_mean_10
    out["workload_trend"] = out["roll_min_5"] - out["roll_min_10"]

    out["player_min_std"] = g["MIN"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).std())
    out["workload_zscore"] = (out["MIN"] - prior_min_mean_10) / (out["player_min_std"] + 1e-6)

    out["min_acute"] = g["MIN"].transform(lambda x: x.rolling(window=7, min_periods=1).mean())
    out["min_chronic"] = g["MIN"].transform(lambda x: x.rolling(window=28, min_periods=1).mean())
    out["acwr"] = out["min_acute"] / (out["min_chronic"] + 1e-6)

    out["min_ewm_acute"] = g["MIN"].transform(lambda x: x.ewm(span=7, adjust=False).mean())
    out["min_ewm_chronic"] = g["MIN"].transform(lambda x: x.ewm(span=28, adjust=False).mean())
    out["acwr_ewma"] = out["min_ewm_acute"] / (out["min_ewm_chronic"] + 1e-6)

    out["USG_PCT"] = pd.to_numeric(out["USG_PCT"], errors="coerce").fillna(0)
    out["roll_usg_5"] = g["USG_PCT"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    out["roll_usg_10"] = g["USG_PCT"].transform(lambda s: s.rolling(10, min_periods=1).mean())
    prior_usg_mean_5 = g["USG_PCT"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    out["usg_spike"] = out["USG_PCT"] - prior_usg_mean_5

    if "FTA" in out.columns:
        minv = pd.to_numeric(out["MIN"], errors="coerce").fillna(0)
        fta = pd.to_numeric(out["FTA"], errors="coerce").fillna(0)
        out["FTA_per_36"] = np.where(minv > 0, (fta / minv) * 36, 0.0)
    else:
        out["FTA_per_36"] = 0.0

    for w in (3, 5, 10):
        out[f"inj_last_{w}"] = (
            g["true_injury_flag"]
            .transform(lambda s, w=w: s.rolling(w, min_periods=1).sum())
            .fillna(0)
        )

    out["prev_status"] = g["Current Status"].shift(1)
    out["questionable_return"] = ((out["prev_status"] == "Questionable") & (out["is_played"] == True)).astype(int)
    out.drop(columns=["prev_status"], inplace=True)
    return out


def ensure_workload_features_for_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Apply `add_workload_risk_features` unless all model inputs already exist."""
    if all(c in df.columns for c in DASHBOARD_RISK_FEATURE_COLUMNS):
        return df
    return add_workload_risk_features(df)