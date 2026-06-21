"""
Figure 3 Option A — Bar chart version.
ylim=(0.75, 0.855), bars anchored at 0.75 with edgecolor=none so the
bar rectangle starts flush against the x-axis spine.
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

Y_LO       = 0.75
Y_HI       = 0.855
W_LO       = 0.755   # whisker clip — slightly inside axis so slashes are visible
W_HI       = 0.845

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
BAR_W   = 0.30
CAP_HW  = BAR_W * 0.28
MARK_HW = CAP_HW * 1.9
MARK_DY = 0.0038


def ci95(vals):
    n, m = len(vals), np.mean(vals)
    se = np.std(vals, ddof=1) / np.sqrt(n)
    return m, m - stats.t.ppf(0.975, n-1)*se, m + stats.t.ppf(0.975, n-1)*se


def load_data():
    groups = [("male","gender_code","0"),("female","gender_code","1"),
              ("adult","age_code","0"),("child","age_code","1")]
    rows = list(csv.DictReader(DATA_CSV.open(encoding="utf-8")))
    out = {}
    for model in ("dwbbr","baseline"):
        out[model] = {}
        for name, axis, code in groups:
            vals = [float(r["ciou"]) for r in rows
                    if r["model"]==model and r[axis]==code]
            out[model][name] = ci95(vals) + (len(vals),)
    out["_mean"] = float(np.mean([float(r["ciou"]) for r in rows]))
    return out


def slash(ax, x, y):
    for dy in (-MARK_DY/2, MARK_DY/2):
        ax.plot([x-MARK_HW, x+MARK_HW], [y+dy, y+dy],
                color="black", linewidth=0.8, zorder=6)


def whisker(ax, x, m, lo, hi):
    lp = max(lo, W_LO); hp = min(hi, W_HI)
    ax.plot([x, x], [lp, hp], color="black", linewidth=0.7, zorder=4)
    if lo < W_LO: slash(ax, x, W_LO)
    else: ax.plot([x-CAP_HW, x+CAP_HW], [lo,lo], color="black", lw=0.7, zorder=4)
    if hi > W_HI: slash(ax, x, W_HI)
    else: ax.plot([x-CAP_HW, x+CAP_HW], [hi,hi], color="black", lw=0.7, zorder=4)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    data = load_data()
    overall = data.pop("_mean")

    keys   = ["male","female","adult","child"]
    labels = ["Male","Female","Adult","Child"]
    xs = np.arange(4)

    fig, ax = plt.subplots(figsize=(COLUMN_W_IN, FIG_H_IN))

    for model, color, off, lbl in [
        ("dwbbr", COLOR_DW, -BAR_W/2, "DWBBR"),
        ("baseline", COLOR_BL, BAR_W/2, "Baseline"),
    ]:
        for i, g in enumerate(keys):
            m, lo, hi, _ = data[model][g]
            xp = xs[i] + off
            # edgecolor="none" eliminates the white border that caused the gap
            ax.bar(xp, m - 0.75, bottom=0.75, width=BAR_W,
                   color=color, edgecolor="none", zorder=3,
                   label=lbl if i == 0 else None)
            whisker(ax, xp, m, lo, hi)

    ax.axhline(overall, color="0.35", lw=0.8, ls="--", zorder=2,
               label=f"Overall mean ({overall:.3f})")

    # Female annotations
    gi = keys.index("female")
    for model, off in [("dwbbr",-BAR_W/2),("baseline",BAR_W/2)]:
        m, lo, hi, _ = data[model]["female"]
        gap = (m - data[model]["male"][0]) * 100
        ax.text(xs[gi]+off, min(hi,W_HI)+0.018,
                f"gap vs male: {gap:+.1f} pp",
                ha="center", va="bottom", fontsize=5,
                color="black", clip_on=False, zorder=7)

    # Child footnote
    dg = (data["dwbbr"]["child"][0]  - data["dwbbr"]["adult"][0])  * 100
    bg = (data["baseline"]["child"][0] - data["baseline"]["adult"][0]) * 100
    fig.text(0.5, 0.012,
             f"Child (n=17/16) — gap vs adult: DWBBR {dg:+.1f} pp, Baseline {bg:+.1f} pp",
             ha="center", va="bottom", fontsize=5, color="0.3")

    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_ylabel("Val CIoU", labelpad=3)
    ax.set_ylim(Y_LO, Y_HI)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_: f"{v:.2f}"))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.02))
    ax.grid(axis="y", lw=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=6, handlelength=1.4,
              handletextpad=0.5, borderpad=0.5, labelspacing=0.35)

    fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.18)
    for ext in ("pdf","png"):
        p = OUT_DIR / f"fig3_bar.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
