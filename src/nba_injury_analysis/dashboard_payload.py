"""Serialize enriched gamelog DataFrames into the static dashboard JSON schema."""
from __future__ import annotations

import re

import pandas as pd

_LISTING_LEAD_RE = re.compile(r"^\s*(?P<w>out|questionable|doubtful)\b", re.IGNORECASE)


def injury_tier_from_prob(p: object) -> str | None:
    """
    Absolute risk bands used by the UI labels.
    - low: < 15%
    - medium (displayed as "Elevated"): 15% .. < 30%
    - high: >= 30%
    """
    try:
        if p is None or (isinstance(p, float) and pd.isna(p)):
            return None
        v = float(p)
    except (TypeError, ValueError):
        return None
    if pd.isna(v):
        return None
    if v >= 0.30:
        return "high"
    if v >= 0.15:
        return "medium"
    return "low"


def injury_tier_group(s: pd.Series) -> pd.Series:
    return s.apply(injury_tier_from_prob)


def listed_status(raw) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    m = _LISTING_LEAD_RE.match(s)
    if not m:
        return None
    w = m.group("w").lower()
    return {"out": "Out", "questionable": "Questionable", "doubtful": "Doubtful"}[w]


def gamelogs_df_to_players_payload(gamelogs: pd.DataFrame) -> list[dict]:
    """Rows must include columns used by regen_dashboard_payload / dashboard JS."""
    if "injury_risk_score" not in gamelogs.columns:
        gamelogs = gamelogs.copy()
        gamelogs["injury_risk_score"] = pd.NA

    gl = gamelogs.copy()
    gl["injury_risk_tier"] = gl["injury_risk_score"].apply(injury_tier_from_prob)

    players: list = []
    for player_name, grp in gl.groupby("player_name", sort=False):
        grp = grp.sort_values(["GAME_DATE", "GAME_ID"]).copy()
        played = grp[grp["is_played"]].copy()
        if played.empty:
            continue

        def get_avg(col: str, is_pct: bool = False):
            val = played[col].mean() if col in played and played[col].notna().any() else None
            return round(float(val), 1) if val is not None else None

        players.append(
            {
                "player": player_name,
                "games_played": int(grp["is_played"].sum()),
                "dnp_count": int(grp["is_dnp"].sum()),
                "avg_min": round(float(played["MIN"].mean()), 1),
                "avg_pts": round(float(played["PTS"].mean()), 1),
                "avg_reb": round(float(played["REB"].mean()), 1),
                "avg_ast": round(float(played["AST"].mean()), 1),
                "avg_fta": round(float(played["FTA"].mean()), 1),
                "season_advanced": {
                    "TS%": get_avg("TS_PCT"),
                    "USG%": get_avg("USG_PCT"),
                    "NET RTG": get_avg("NET_RATING"),
                    "OFF RTG": get_avg("OFF_RATING"),
                    "DEF RTG": get_avg("DEF_RATING"),
                    "BPM": get_avg("PLUS_MINUS"),
                },
                "rows": [
                    {
                        "date": row["GAME_DATE"].strftime("%Y-%m-%d"),
                        "matchup": row["MATCHUP"],
                        "wl": row["WL"],
                        "min": round(float(row["MIN"]), 1),
                        "roll": None if pd.isna(row["roll_median"]) else round(float(row["roll_median"]), 1),
                        "dnp": bool(row["is_dnp"]),
                        "played": bool(row["is_played"]),
                        "low": bool(row["is_low_min"]),
                        "injury_risk": round(float(row["injury_risk_score"]), 4)
                        if pd.notna(row.get("injury_risk_score"))
                        else None,
                        "injury_risk_tier": None
                        if pd.isna(row.get("injury_risk_tier"))
                        else str(row["injury_risk_tier"]),
                        "listed_status": listed_status(row.get("Current Status")),
                        "pts": round(float(row["PTS"]), 1),
                        "reb": round(float(row["REB"]), 1),
                        "ast": round(float(row["AST"]), 1),
                        "fta": round(float(row["FTA"]), 1),
                        "ts_pct_game": round(float(row["TS_PCT"]), 1) if pd.notna(row.get("TS_PCT")) else None,
                        "usg_pct_game": round(float(row["USG_PCT"]), 1) if pd.notna(row.get("USG_PCT")) else None,
                        "net_rating_game": round(float(row["NET_RATING"]), 1)
                        if pd.notna(row.get("NET_RATING"))
                        else None,
                        "plus_minus_game": round(float(row["PLUS_MINUS"]), 1)
                        if pd.notna(row.get("PLUS_MINUS"))
                        else None,
                    }
                    for _, row in grp.iterrows()
                ],
            }
        )

    players.sort(key=lambda p: (-p["avg_min"], p["player"]))
    return players
