"""Print headline metrics from a saved eval-report JSON. Tiny human-readable summary
used to update README / docs after a rerun."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt(x: object) -> str:
    if isinstance(x, (int, float)):
        return f"{x:.4f}"
    return str(x)


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/eval_report_stacked_horizons.json")
    d = json.load(open(path, encoding="utf-8"))

    print("---- HEADLINE TAIL (pooled 25% per-team chronological) ----")
    for k in (
        "xgb_tail25pct_metrics_ci",
        "calibrated_xgb_tail25pct_metrics_ci",
        "stacked_xgb_tail25pct_metrics_ci",
    ):
        v = d.get(k)
        if not v:
            continue
        print(
            f"  {v['name']:42s} AUC={_fmt(v['roc_auc'])}  "
            f"CI=[{_fmt(v['roc_auc_ci_lo'])},{_fmt(v['roc_auc_ci_hi'])}]  "
            f"Brier={_fmt(v['brier'])}  CI=[{_fmt(v['brier_ci_lo'])},{_fmt(v['brier_ci_hi'])}]  "
            f"n={int(v['n'])}  prev={_fmt(v['prevalence'])}"
        )

    coefs = d.get("stacked_meta_logistic_coefs")
    if coefs:
        print()
        print("Stacked meta-logistic weights:")
        for k, v in coefs.items():
            print(f"  {k:32s} = {v:+.3f}")
        print(
            f"  {'intercept':32s} = {d['stacked_meta_logistic_intercept']:+.3f}"
        )

    pooled = d.get("pooled_league_dashboard_xgb_tail25pct", {})
    rows = pooled.get("rows") or []
    if rows:
        print()
        print("---- BASELINES + XGB ON SAME TAIL (raw per-row baselines) ----")
        for r in rows:
            print(
                f"  {r['name']:38s} AUC={_fmt(r.get('roc_auc'))}  "
                f"Brier={_fmt(r.get('brier'))}"
            )

    mh = d.get("multi_horizon_tail25pct", {})
    if isinstance(mh, dict):
        print()
        print("---- MULTI-HORIZON ----")
        for h, v in mh.items():
            if isinstance(v, dict) and "roc_auc" in v:
                print(
                    f"  {h:22s} AUC={_fmt(v['roc_auc'])}  "
                    f"CI=[{_fmt(v['roc_auc_ci_lo'])},{_fmt(v['roc_auc_ci_hi'])}]  "
                    f"Brier={_fmt(v['brier'])}  prev={_fmt(v['prevalence'])}"
                )

    hot = d.get("pooled_league_dashboard_xgb_holdout_whole_teams", {})
    hot_rows = hot.get("rows") if isinstance(hot, dict) else None
    if hot_rows:
        print()
        print("---- STRICT GROUP HOLDOUT (whole teams kept out of training) ----")
        for r in hot_rows:
            print(
                f"  {r['name']:38s} AUC={_fmt(r.get('roc_auc'))}  "
                f"Brier={_fmt(r.get('brier'))}"
            )

    cg = d.get("pooled_league_dashboard_xgb_calendar_global_25pct", {})
    cg_rows = cg.get("rows") if isinstance(cg, dict) else None
    if cg_rows:
        print()
        print("---- CALENDAR GLOBAL 25% TAIL ----")
        for r in cg_rows:
            print(
                f"  {r['name']:38s} AUC={_fmt(r.get('roc_auc'))}  "
                f"Brier={_fmt(r.get('brier'))}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
