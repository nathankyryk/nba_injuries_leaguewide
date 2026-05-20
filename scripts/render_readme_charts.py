#!/usr/bin/env python3
"""
Render the README confusion-matrix figure from `data/eval_snapshot.json`.

Writes `readme/confusion_matrices.svg` (and optional PNG for local preview).
Requires matplotlib: pip install matplotlib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_JSON = REPO / "data" / "eval_snapshot.json"
DEFAULT_OUT = REPO / "readme"

# Shared style palette
BG = "#ffffff"
INK = "#0f172a"
MUTED = "#64748b"
ACCENT_TEAL = "#0f766e"
NEUTRAL = "#94a3b8"
FONT = "DejaVu Sans"  # ships with matplotlib; avoids the unicode dash issue from system-ui


def _apply_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "font.family": FONT,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _row_by_name(rows: list[dict], name: str) -> dict | None:
    for r in rows:
        if str(r.get("name")) == name:
            return r
    return None


def confusion_from_threshold_metrics(
    *,
    n: float,
    prevalence: float,
    precision: float,
    recall: float,
    threshold: float,
) -> dict[str, int | float]:
    n_i = int(round(n))
    n_pos = int(round(n * prevalence))
    tp = int(round(recall * n_pos))
    n_alerts = int(round(tp / precision)) if precision > 0 else 0
    fp = max(n_alerts - tp, 0)
    fn = max(n_pos - tp, 0)
    tn = max(n_i - tp - fp - fn, 0)
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n_i}


def _calibrated_confusion(data: dict) -> dict[str, int | float]:
    direct = data.get("calibrated_xgb_confusion_at_30pct")
    if isinstance(direct, dict) and direct.get("n"):
        return {k: direct[k] for k in ("threshold", "tp", "fp", "fn", "tn", "n")}

    rows = (data.get("pooled_league_dashboard_xgb_tail25pct") or {}).get("rows") or []
    cal = _row_by_name(rows, "model_injury_risk_score_calibrated") or _row_by_name(
        rows, "model_injury_risk_score"
    )
    if not cal:
        raise SystemExit("No calibrated model row in snapshot.")
    p, r = cal.get("precision_at_30pct"), cal.get("recall_at_30pct")
    if p is None or r is None or p != p or r != r:
        raise SystemExit("Snapshot missing precision/recall at 30% for calibrated model.")
    return confusion_from_threshold_metrics(
        n=float(cal.get("n", 0)),
        prevalence=float(cal.get("prevalence", 0)),
        precision=float(p),
        recall=float(r),
        threshold=0.30,
    )


def _listing_confusion(data: dict) -> dict[str, int | float]:
    direct = data.get("baseline_listing_confusion_at_50pct")
    if isinstance(direct, dict) and direct.get("n"):
        return {k: direct[k] for k in ("threshold", "tp", "fp", "fn", "tn", "n")}

    rows = (data.get("pooled_league_dashboard_xgb_tail25pct") or {}).get("rows") or []
    base = _row_by_name(rows, "baseline_current_listing")
    if not base:
        raise SystemExit("No baseline_current_listing row in snapshot.")
    p, r = base.get("precision_at_30pct"), base.get("recall_at_30pct")
    if p is None or r is None or p != p or r != r:
        raise SystemExit("Snapshot missing precision/recall at 30% for listing baseline.")
    return confusion_from_threshold_metrics(
        n=float(base.get("n", 0)),
        prevalence=float(base.get("prevalence", 0)),
        precision=float(p),
        recall=float(r),
        threshold=0.30,
    )


def _save_figure(fig: Any, out_dir: Path, stem: str, *, png: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight", facecolor=BG)
    print(f"Wrote {svg_path}")
    if png:
        png_path = out_dir / f"{stem}.png"
        fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor=BG)
        print(f"Wrote {png_path}")


def plot_confusion_matrices(data: dict, out_dir: Path, *, png: bool) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    cal = _calibrated_confusion(data)
    listing = _listing_confusion(data)
    meta = data.get("meta") or {}
    test_n = meta.get("test_n", cal.get("n"))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    fig.suptitle(
        "Confusion matrices  ·  held-out 25% per-team chronological tail",
        fontsize=13,
        fontweight="bold",
        color=INK,
        y=1.00,
    )
    fig.text(
        0.5,
        0.93,
        f"Test n = {test_n:,}    ·    threshold = 30%",
        ha="center",
        fontsize=9.5,
        color=MUTED,
    )

    panels = (
        (axes[0], cal, "Calibrated XGB", ACCENT_TEAL),
        (axes[1], listing, "Listing persistence baseline", NEUTRAL),
    )
    for ax, cm, title, accent in panels:
        mat = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]], dtype=float)
        total = mat.sum()
        ax.set_axisbelow(True)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                pct = val / total if total else 0.0
                tag = ["TP", "FN", "FP", "TN"][i * 2 + j]
                is_correct = tag in ("TP", "TN")
                bg = accent if is_correct else "#fde68a" if tag == "FN" else "#fecaca"
                alpha = 0.18 + 0.55 * (val / max(mat.max(), 1)) if is_correct else 0.85
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.45, -i - 0.45),
                        0.9,
                        0.9,
                        facecolor=bg,
                        edgecolor=accent if is_correct else "#94a3b8",
                        alpha=alpha if is_correct else 1.0,
                        linewidth=1.0,
                    )
                )
                ax.text(j, -i + 0.12, tag, ha="center", va="center", fontsize=9, color=MUTED, fontweight="bold")
                ax.text(
                    j,
                    -i - 0.06,
                    f"{val:,}",
                    ha="center",
                    va="center",
                    fontsize=15,
                    fontweight="bold",
                    color=INK,
                )
                ax.text(j, -i - 0.27, f"{pct:.1%}", ha="center", va="center", fontsize=8.5, color=MUTED)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-1.6, 0.6)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, -1])
        ax.set_xticklabels(["Predicted: alert", "Predicted: no alert"], fontsize=9, color=INK)
        ax.set_yticklabels(["Actually positive", "Actually negative"], fontsize=9, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_aspect("equal")

        recall = cm["tp"] / max(cm["tp"] + cm["fn"], 1)
        precision = cm["tp"] / max(cm["tp"] + cm["fp"], 1)
        ax.set_title(
            f"{title}\nprecision {precision:.1%}   ·   recall {recall:.1%}",
            fontsize=11,
            color=INK,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    _save_figure(fig, out_dir, "confusion_matrices", png=png)
    plt.close(fig)


def main() -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required: pip install matplotlib") from exc

    _apply_style(plt)

    ap = argparse.ArgumentParser(description="Render README confusion-matrix figure.")
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--png",
        action="store_true",
        help="Also write confusion_matrices.png (SVG is always written).",
    )
    args = ap.parse_args()
    data = _load(args.json)
    plot_confusion_matrices(data, args.out_dir, png=args.png)


if __name__ == "__main__":
    main()
