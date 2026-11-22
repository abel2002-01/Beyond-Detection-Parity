"""
Figure 1 — Phase 1 localization gap bar chart.

Two-panel figure (gender top, age bottom).
Each panel: 4 dataset groups × 3 detectors showing IoU gap (weaker − reference group).
Significance stars from Mann-Whitney U (p < 0.05 = *).

CVPR style: Times New Roman, 3.25 in wide, 300 DPI, no chart title.
Output: figures/fig1_phase1_gap_bars.{pdf,png}
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Latest Phase 1 batch run (outputs/phase1_batch_<timestamp>/), as written by
# python -m bdp.phase1.batch_analysis
DATA_CSV     = sorted((PROJECT_ROOT / "outputs").glob("phase1_batch_2*"))[-1] / "batch_results_wide.csv"
OUT_DIR      = PROJECT_ROOT / "figures"

# ── CVPR style globals ────────────────────────────────────────────────────────
COLUMN_W_IN  = 6.50   # full text width (both columns + gutter)
FIG_H_IN     = 8.50   # ≈3.5 in per panel after hspace + legend margin
DPI          = 300

plt.rcParams.update({
    "font.family":           "Times New Roman",
    "mathtext.fontset":      "stix",
    "font.size":             7,
    "axes.labelsize":        7,
    "axes.titlesize":        7,
    "xtick.labelsize":       6,
    "ytick.labelsize":       6,
    "legend.fontsize":       6,
    "legend.framealpha":     0.9,
    "legend.edgecolor":      "0.7",
    "axes.linewidth":        0.6,
    "xtick.major.width":     0.6,
    "ytick.major.width":     0.6,
    "xtick.major.size":      2.5,
    "ytick.major.size":      2.5,
    "xtick.direction":       "out",
    "ytick.direction":       "out",
    "pdf.fonttype":          42,   # TrueType in PDF (no Type 3)
    "ps.fonttype":           42,
})

# ── Data ─────────────────────────────────────────────────────────────────────
DATASETS   = ["bdd100k", "citypersons", "eurocity_day", "eurocity_night"]
DSET_LABEL = ["BDD100K", "CityPersons", "EuroCity-D", "EuroCity-N"]
DETECTORS  = ["yolox", "retinanet", "cascade_rcnn"]
DET_LABEL  = ["YOLOX", "RetinaNet", "Cascade R-CNN"]

# Colorblind-safe (Paul Tol bright)
COLORS = ["#4477AA", "#EE6677", "#228833"]
HATCHES = ["", "//", "xx"]

BAR_W  = 0.22
OFFSETS = np.array([-BAR_W, 0.0, BAR_W])


def load_data(demographic: str) -> dict[tuple[str, str], tuple[float, bool]]:
    """Return {(dataset, detector): (iou_gap, significant)}."""
    out: dict[tuple[str, str], tuple[float, bool]] = {}
    with DATA_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["demographic"] != demographic:
                continue
            key = (row["dataset"], row["detector"])
            out[key] = (float(row["iou_gap"]), row["significant"].strip().lower() == "true")
    return out


def draw_panel(
    ax:     plt.Axes,
    data:   dict[tuple[str, str], tuple[float, bool]],
    ylabel: str,
    ylim:   tuple[float, float],
    yticks: list[float],
) -> None:
    xs = np.arange(len(DATASETS))

    for di, (det, color, hatch) in enumerate(zip(DETECTORS, COLORS, HATCHES)):
        gaps, sigs = [], []
        for ds in DATASETS:
            gap, sig = data.get((ds, det), (0.0, False))
            gaps.append(gap * 100)   # convert to percentage points
            sigs.append(sig)

        bars = ax.bar(
            xs + OFFSETS[di],
            gaps,
            width    = BAR_W,
            color    = color,
            hatch    = hatch,
            edgecolor = "white",
            linewidth = 0.4,
            label    = DET_LABEL[di],
            zorder   = 3,
        )

        # Significance star just outside the bar tip
        for bar, sig, gap in zip(bars, sigs, gaps):
            if sig:
                y_star = gap - 0.06 if gap < 0 else gap + 0.06
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_star,
                    "*",
                    ha="center",
                    va="top" if gap < 0 else "bottom",
                    fontsize=6,
                    color="black",
                    fontweight="bold",
                )

    ax.axhline(0, color="black", linewidth=0.6, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(DSET_LABEL, rotation=0)
    ax.set_ylabel(ylabel, labelpad=3)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}")
    )
    ax.grid(axis="y", linewidth=0.4, color="0.85", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    gender_data = load_data("gender")
    age_data    = load_data("age")

    fig, (ax_g, ax_a) = plt.subplots(
        2, 1,
        figsize     = (COLUMN_W_IN, FIG_H_IN),
        sharex      = False,
        gridspec_kw = {"hspace": 0.28},
    )

    # ── Panel A: gender gap ───────────────────────────────────────────────────
    draw_panel(
        ax    = ax_g,
        data  = gender_data,
        ylabel = "Female − Male IoU (pp)",
        ylim  = (-3.2, 0.55),
        yticks = [-3.0, -2.0, -1.0, 0.0],
    )
    ax_g.text(
        -0.14, 1.04, "(a)", transform=ax_g.transAxes,
        fontsize=7, fontweight="bold", va="top",
    )

    # ── Panel B: age gap ──────────────────────────────────────────────────────
    draw_panel(
        ax    = ax_a,
        data  = age_data,
        ylabel = "Child − Adult IoU (pp)",
        ylim  = (-5.85, 0.95),
        yticks = [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0],
    )
    ax_a.text(
        -0.14, 1.04, "(b)", transform=ax_a.transAxes,
        fontsize=7, fontweight="bold", va="top",
    )

    # ── Shared legend ─────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(facecolor=c, hatch=h, edgecolor="white", linewidth=0.4, label=l)
        for c, h, l in zip(COLORS, HATCHES, DET_LABEL)
    ]
    star_handle = plt.Line2D(
        [], [], marker="*", color="black", linestyle="None",
        markersize=5, label="p < 0.05"
    )
    handles.append(star_handle)

    fig.legend(
        handles    = handles,
        loc        = "lower center",
        ncol       = 4,
        framealpha = 0.9,
        edgecolor  = "0.7",
        fontsize   = 6,
        bbox_to_anchor = (0.5, -0.01),
        handlelength = 1.6,
        handleheight = 0.9,
        columnspacing = 0.9,
    )

    for ext in ("pdf", "png"):
        path = OUT_DIR / f"fig1_phase1_gap_bars_final.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
