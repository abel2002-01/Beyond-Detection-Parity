"""
Figure 3 — Val per-group CIoU comparison: DWBBR vs Baseline.

Grouped bar chart: 4 demographic groups (Male, Female, Adult, Child),
2 bars per group (DWBBR / Baseline), 95% CI error bars.

Fix notes:
- Bars anchored at Y_LO via bottom=Y_LO; height = mean - Y_LO.
- CI whiskers pre-clipped to [WHISKER_LO, WHISKER_HI] before drawing;
  double-slash markers added manually at the clipped endpoints.
- Female bars annotated horizontally above CI caps.
- Child group gap in footnote (wide CI, n=17/16).

CVPR style: Times New Roman, 3.25 in wide, 300 DPI, no chart title.
Output: figures/fig3_val_pergroup_ciou.{pdf,png}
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

Y_LO        = 0.75    # axis limits (exact)
Y_HI        = 0.85
WHISKER_LO  = 0.755   # CI whiskers clipped slightly inside axis boundaries
WHISKER_HI  = 0.845   # so slash marks do not coincide with axis lines

plt.rcParams.update({
    "font.family":       "Times New Roman",
    "mathtext.fontset":  "stix",
    "font.size":         7,
    "axes.labelsize":    7,
    "axes.titlesize":    7,
    "xtick.labelsize":   6.5,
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

COLOR_DWBBR    = "#4477AA"
COLOR_BASELINE = "#EE6677"
BAR_W   = 0.30
CAP_HW  = BAR_W * 0.28
MARK_HW = CAP_HW * 1.9    # half-width of double-slash marks
MARK_DY = 0.0038           # vertical spacing between the two slash lines


def ci95(vals: list[float]) -> tuple[float, float, float]:
    n = len(vals)
    m = np.mean(vals)
    se = np.std(vals, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, df=n - 1)
    return m, m - t * se, m + t * se


def load_data() -> dict:
    groups = [
        ("male",   "gender_code", "0"),
        ("female", "gender_code", "1"),
        ("adult",  "age_code",    "0"),
        ("child",  "age_code",    "1"),
    ]
    rows = list(csv.DictReader(DATA_CSV.open(encoding="utf-8")))
    out: dict = {}
    for model in ("dwbbr", "baseline"):
        out[model] = {}
        for name, axis, code in groups:
            vals = [float(r["ciou"]) for r in rows
                    if r["model"] == model and r[axis] == code]
            m, lo, hi = ci95(vals)
            out[model][name] = (m, lo, hi, len(vals))
    out["_overall_mean"] = float(np.mean([float(r["ciou"]) for r in rows]))
    return out


def draw_slash(ax: plt.Axes, x: float, y: float) -> None:
    """Two horizontal lines centred at (x, y) to mark a truncated whisker."""
    for dy in (-MARK_DY / 2, +MARK_DY / 2):
        ax.plot([x - MARK_HW, x + MARK_HW], [y + dy, y + dy],
                color="black", linewidth=0.8, zorder=6)


def draw_whisker(ax: plt.Axes, x: float, mean: float,
                 ci_lo: float, ci_hi: float) -> None:
    """
    Pre-clip the CI to [WHISKER_LO, WHISKER_HI] before drawing.
    If ci_lo < WHISKER_LO the bottom cap is replaced with a slash mark.
    If ci_hi > WHISKER_HI the top cap is replaced with a slash mark.
    """
    lo_plot = ci_lo if ci_lo >= WHISKER_LO else WHISKER_LO
    hi_plot = ci_hi if ci_hi <= WHISKER_HI else WHISKER_HI

    # Single continuous whisker stem from pre-clipped lo to pre-clipped hi
    ax.plot([x, x], [lo_plot, hi_plot], color="black", linewidth=0.7, zorder=4)

    # Bottom end
    if ci_lo < WHISKER_LO:
        draw_slash(ax, x, WHISKER_LO)
    else:
        ax.plot([x - CAP_HW, x + CAP_HW], [ci_lo, ci_lo],
                color="black", linewidth=0.7, zorder=4)

    # Top end
    if ci_hi > WHISKER_HI:
        draw_slash(ax, x, WHISKER_HI)
    else:
        ax.plot([x - CAP_HW, x + CAP_HW], [ci_hi, ci_hi],
                color="black", linewidth=0.7, zorder=4)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    data         = load_data()
    overall_mean: float = data.pop("_overall_mean")

    group_keys   = ["male", "female", "adult", "child"]
    group_labels = ["Male", "Female", "Adult", "Child"]
    xs = np.arange(len(group_keys))

    fig, ax = plt.subplots(figsize=(COLUMN_W_IN, FIG_H_IN))

    model_cfg = [
        ("dwbbr",    COLOR_DWBBR,    -BAR_W / 2, "DWBBR"),
        ("baseline", COLOR_BASELINE,  BAR_W / 2,  "Baseline"),
    ]

    for model, color, offset, label in model_cfg:
        for i, g in enumerate(group_keys):
            m, lo, hi, _ = data[model][g]
            x_pos = xs[i] + offset

            # Fix 1: bar starts at Y_LO; height = mean − Y_LO
            ax.bar(
                x_pos, m - Y_LO,
                bottom=Y_LO,
                width=BAR_W, color=color,
                edgecolor="white", linewidth=0.4,
                label=label if i == 0 else None,   # avoid duplicate legend entries
                zorder=3,
            )

            # Fix 2: explicit pre-clipped whiskers
            draw_whisker(ax, x_pos, m, lo, hi)

    # ── Overall reference line ──────────────────────────────────────────────────
    ax.axhline(overall_mean, color="0.35", linewidth=0.8, linestyle="--",
               zorder=2, label=f"Overall mean ({overall_mean:.3f})")

    # ── Female gap annotations — horizontal, above CI caps ─────────────────────
    gi_f = group_keys.index("female")
    for model, offset in [("dwbbr", -BAR_W / 2), ("baseline", BAR_W / 2)]:
        m, lo, hi, _ = data[model]["female"]
        gap_pp = (m - data[model]["male"][0]) * 100
        hi_vis = min(hi, WHISKER_HI)
        ax.text(
            xs[gi_f] + offset, hi_vis + 0.018,
            f"gap vs male: {gap_pp:+.1f} pp",
            ha="center", va="bottom",
            rotation=0, fontsize=5,
            color="black", clip_on=False, zorder=7,
        )

    # ── Child gap footnote ──────────────────────────────────────────────────────
    dw_gap = (data["dwbbr"]["child"][0]    - data["dwbbr"]["adult"][0])    * 100
    bl_gap = (data["baseline"]["child"][0] - data["baseline"]["adult"][0]) * 100
    fig.text(
        0.5, 0.012,
        f"Child group (n = 17/16) — gap vs adult: "
        f"DWBBR {dw_gap:+.1f} pp,  Baseline {bl_gap:+.1f} pp",
        ha="center", va="bottom",
        fontsize=5, color="0.25",
    )

    # ── Axes ───────────────────────────────────────────────────────────────────
    ax.set_xticks(xs)
    ax.set_xticklabels(group_labels)
    ax.set_ylabel("Val CIoU", labelpad=3)
    ax.set_ylim(Y_LO, Y_HI)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.02))

    ax.grid(axis="y", linewidth=0.4, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="lower left", framealpha=0.9, edgecolor="0.7",
              fontsize=6, handlelength=1.4, handletextpad=0.5,
              borderpad=0.5, labelspacing=0.35)

    fig.subplots_adjust(left=0.16, right=0.97, top=0.96, bottom=0.18)

    for ext in ("pdf", "png"):
        path = OUT_DIR / f"fig3_val_pergroup_ciou.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
