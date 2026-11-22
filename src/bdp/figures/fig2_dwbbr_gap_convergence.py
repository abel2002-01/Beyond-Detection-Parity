"""
Figure 2 — DWBBR per-epoch training CIoU gap convergence.

Single panel: female − male training CIoU gap (pp) on primary y-axis (left),
female instance weight on secondary y-axis (right), across 50 epochs.
Horizontal dashed reference line at y=0.

CVPR style: Times New Roman, 3.25 in wide, 300 DPI, no chart title.
Output: figures/fig2_training_gap_convergence_final.{pdf,png}
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_CSV     = PROJECT_ROOT / "outputs" / "phase2" / "dwbbr_bdd100k" / "dwbbr_metrics.csv"
OUT_DIR      = PROJECT_ROOT / "figures"

COLUMN_W_IN = 3.25
FIG_H_IN    = 2.20
DPI         = 300

plt.rcParams.update({
    "font.family":       "Times New Roman",
    "mathtext.fontset":  "stix",
    "font.size":         7,
    "axes.labelsize":    7,
    "axes.titlesize":    7,
    "xtick.labelsize":   6,
    "ytick.labelsize":   6,
    "legend.fontsize":   6,
    "legend.framealpha": 0.9,
    "legend.edgecolor":  "0.7",
    "axes.linewidth":    0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size":  2.5,
    "ytick.major.size":  2.5,
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

# Paul Tol bright palette (same as Fig 1)
COLOR_GAP    = "#4477AA"   # blue  — gap line
COLOR_WEIGHT = "#EE6677"   # red   — weight line


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (epochs, gap_pp, female_weight)."""
    epochs, gaps, weights = [], [], []
    with DATA_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ep  = int(row["epoch"])
            gap = (float(row["iou_gender_female"]) - float(row["iou_gender_male"])) * 100
            w   = float(row["w_gender_female"])
            epochs.append(ep)
            gaps.append(gap)
            weights.append(w)
    return np.array(epochs), np.array(gaps), np.array(weights)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    epochs, gaps, weights = load_data()

    fig, ax1 = plt.subplots(figsize=(COLUMN_W_IN, FIG_H_IN))

    # ── Primary axis: gap ─────────────────────────────────────────────────────
    line_gap, = ax1.plot(
        epochs, gaps,
        color=COLOR_GAP, linewidth=1.0, linestyle="-",
        label="Female − Male gap",
        zorder=3,
    )
    ax1.axhline(0, color="black", linewidth=0.6, linestyle="--", zorder=2)

    ax1.set_xlabel("Epoch", labelpad=3)
    ax1.set_ylabel("Female − Male CIoU (pp)", color=COLOR_GAP, labelpad=3)
    ax1.tick_params(axis="y", colors=COLOR_GAP)
    ax1.spines["left"].set_edgecolor(COLOR_GAP)
    ax1.spines["top"].set_visible(False)

    # y-range: give a little headroom above 0 and below the minimum gap
    gap_min = gaps.min()
    ax1.set_ylim(gap_min * 1.18, abs(gap_min) * 0.25)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:+.1f}"))

    ax1.set_xlim(1, 50)
    ax1.set_xticks([1, 10, 20, 30, 40, 50])
    ax1.grid(axis="y", linewidth=0.4, color="0.88", zorder=0)
    ax1.set_axisbelow(True)

    # ── Secondary axis: female weight ─────────────────────────────────────────
    ax2 = ax1.twinx()
    line_wt, = ax2.plot(
        epochs, weights,
        color=COLOR_WEIGHT, linewidth=1.0, linestyle="-",
        label="Female loss weight",
        zorder=3,
    )
    ax2.set_ylabel("Female loss weight", color=COLOR_WEIGHT, labelpad=3)
    ax2.tick_params(axis="y", colors=COLOR_WEIGHT)
    ax2.spines["right"].set_edgecolor(COLOR_WEIGHT)
    ax2.spines["top"].set_visible(False)

    # weight axis: start slightly below min, end slightly above max
    w_lo = weights.min() - 0.003
    w_hi = weights.max() + 0.003
    ax2.set_ylim(w_lo, w_hi)
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax2.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, prune="both"))

    # ── Legend ────────────────────────────────────────────────────────────────
    lines  = [line_gap, line_wt]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", framealpha=0.9,
               edgecolor="0.7", fontsize=6, handlelength=1.6)

    fig.tight_layout(pad=0.4)

    for ext in ("pdf", "png"):
        path = OUT_DIR / f"fig2_training_gap_convergence_final.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
