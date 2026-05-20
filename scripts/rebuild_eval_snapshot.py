"""Rebuild `data/eval_snapshot.json` from a fresh `eval-report` JSON.

Keeps headline metrics for the dashboard credibility strip and README confusion
matrix rendering. Injects calibrated + stacked rows into the pooled comparison table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "data" / "eval_snapshot.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in-json",
        type=Path,
        default=REPO / "reports" / "eval_report_stacked_horizons.json",
    )
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    full = json.loads(args.in_json.read_text(encoding="utf-8"))

    pooled = full.get("pooled_league_dashboard_xgb_tail25pct", {})
    rows = list(pooled.get("rows", []))
    for k, label in (
        ("calibrated_xgb_tail25pct_metrics_ci", "model_injury_risk_score_calibrated"),
        ("stacked_xgb_tail25pct_metrics_ci", "model_injury_risk_score_stacked"),
    ):
        block = full.get(k)
        if isinstance(block, dict) and block.get("roc_auc") is not None:
            metric_keys = (
                "n",
                "roc_auc",
                "pr_auc",
                "brier",
                "brier_skill_score",
                "log_loss",
                "ece_10",
                "prevalence",
                "precision_at_30pct",
                "recall_at_30pct",
                "alert_rate_at_30pct",
            )
            row = {"name": label}
            row.update({mk: block.get(mk) for mk in metric_keys})
            rows.append(row)

    snapshot = {
        "meta": {
            "split": (
                "Pooled canonical teams (30 teams, 2023-24) - "
                "25 percent chronological tail per source_team (train on earlier 75 percent only)."
            ),
            "generated_note": (
                "Rebuild: python -m nba_injury_analysis.cli eval-report --json-out reports/last_eval.json "
                "&& python scripts/rebuild_eval_snapshot.py --in-json reports/last_eval.json"
            ),
            "train_n": pooled.get("train_n"),
            "test_n": pooled.get("test_n"),
        },
        "pooled_league_dashboard_xgb_tail25pct": {
            "train_n": pooled.get("train_n"),
            "test_n": pooled.get("test_n"),
            "rows": rows,
        },
        "logistic_same_features_tail25pct": full.get("logistic_same_features_tail25pct"),
        "reliability_bins_tail25pct": (
            full.get("calibrated_xgb_tail25pct_reliability_bins")
            or full.get("reliability_bins_tail25pct")
        ),
        "multi_horizon_tail25pct": full.get("multi_horizon_tail25pct"),
        "stacked_meta_logistic_coefs": full.get("stacked_meta_logistic_coefs"),
        "stacked_meta_logistic_intercept": full.get("stacked_meta_logistic_intercept"),
        "calibrated_xgb_confusion_at_30pct": full.get("calibrated_xgb_confusion_at_30pct"),
        "baseline_listing_confusion_at_50pct": full.get("baseline_listing_confusion_at_50pct"),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
