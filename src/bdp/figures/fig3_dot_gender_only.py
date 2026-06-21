"""
Figure 3 dot plot — gender axis only (Male / Female).
Adult and Child removed following Action 5 scoping decision.
"""

from __future__ import annotations
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_CSV     = PROJECT_ROOT / "outputs" / "phase3" / "per_group_val_iou.csv"
OUT_DIR      = PROJECT_ROOT / "figures"

COLUMN_W_IN = 3.25
FIG_H_IN    = 2.80
DPI         = 300

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6, "legend.fontsize": 6, "legend.framealpha": 0.9,
    "legend.edgecolor": "0.7", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

COLOR_DW = "#4477AA"
COLOR_BL = "#EE6677"
DOT_OFF  = 0.13
CAP_HW   = 0.10
DOT_SIZE = 28


def ci95(vals):
    n, m = len(vals), np.mean(vals)
    se = np.std(vals, ddof=1) / np.sqrt(n)
    return m, m - stats.t.ppf(0.975, n-1)*se, m + stats.t.ppf(0.975, n-1)*se


def load_data():
    groups = [("male", "gender_code", "0"), ("female", "gender_code", "1")]
    rows = list(csv.DictReader(DATA_CSV.open(encoding="utf-8")))
    out = {}
    for model in ("dwbbr", "baseline"):
        out[model] = {}
        for name, axis, code in groups:
            vals = [float(r["ciou"]) for r in rows
                    if r["model"] == model and r[axis] == code]
            out[model][name] = ci95(vals) + (len(vals),)
    # Overall mean over gender groups only
    gender_vals = [float(r["ciou"]) for r in rows
                   if r["gender_code"] in ("0", "1")]
    out["_mean"] = float(np.mean(gender_vals))
    return out


def draw_ci(ax, x, m, lo, hi, color):
    ax.plot([x, x], [lo, hi], color=color, linewidth=1.0, zorder=3)
    for y in (lo, hi):
        ax.plot([x-CAP_HW, x+CAP_HW], [y, y],
                color=color, linewidth=0.8, zorder=3)
    ax.scatter([x], [m], s=DOT_SIZE, color=color,
               zorder=5, edgecolors="white", linewidths=0.5)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    overall = data.pop("_mean")

    keys   = ["male", "female"]
    labels = ["Male", "Female"]
    xs = np.arange(2, dtype=float)

    fig, ax = plt.subplots(figsize=(COLUMN_W_IN, FIG_H_IN))

    for model, color, off, lbl in [
        ("dwbbr",    COLOR_DW, -DOT_OFF, "DWBBR"),
        ("baseline", COLOR_BL,  DOT_OFF, "Baseline"),
    ]:
        for i, g in enumerate(keys):
            m, lo, hi, _ = data[model][g]
            draw_ci(ax, xs[i]+off, m, lo, hi, color)
        ax.scatter([], [], s=DOT_SIZE, color=color,
                   edgecolors="white", linewidths=0.5, label=lbl)

    ax.axhline(overall, color="0.35", lw=0.8, ls="--", zorder=2,
               label=f"Overall mean ({overall:.3f})")

    # Shade Female column
    ax.axvspan(xs[1] - 0.46, xs[1] + 0.46,
               facecolor="#EBEBEB", linewidth=0, zorder=0)

    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylabel("Val CIoU", labelpad=3)
    ax.set_ylim(0.755, 0.830)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.01))
    ax.grid(axis="y", lw=0.4, color="0.82", zorder=1)
    ax.set_axisbelow(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.5, 1.5)

    ax.legend(loc="upper right", fontsize=6, handlelength=1.4,
              handletextpad=0.5, borderpad=0.5, labelspacing=0.35,
              scatterpoints=1)

    fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.10)

    for ext in ("pdf", "png"):
        p = OUT_DIR / f"fig3_val_ciou_comparison_final.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
