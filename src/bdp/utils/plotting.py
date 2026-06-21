"""
CVPR 2026 — publication-quality figure utilities.

Rules enforced here so individual scripts never have to think about them:
  - Times New Roman serif font
  - 300 DPI, tight bbox, embedded fonts (PDF type 42)
  - No figure titles (captions go in LaTeX)
  - No top/right spines
  - Single-column (3.5 in) and double-column (7.0 in) widths
  - Colorblind-safe palette: blue (#2196F3) vs red (#F44336)

Call setup_cvpr_style() once at the top of any plotting script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SINGLE_COL = 3.5   # inches
DOUBLE_COL = 7.0   # inches
DPI = 300

PALETTE: Dict[str, str] = {
    "group_0": "#2196F3",   # blue  — dominant group (male, adult, light)
    "group_1": "#F44336",   # red   — minority group (female, child, dark)
    "neutral": "#9E9E9E",   # gray  — aggregated / all groups
}


# ---------------------------------------------------------------------------
# Style setup
# ---------------------------------------------------------------------------

def setup_cvpr_style() -> None:
    """
    Apply CVPR-compatible rcParams globally.

    Must be called before any plt calls in a script.
    """
    matplotlib.rcParams.update({
        "font.family":          "serif",
        "font.serif":           ["Times New Roman", "DejaVu Serif"],
        "font.size":            8,
        "axes.labelsize":       8,
        "axes.titlesize":       8,
        "xtick.labelsize":      7,
        "ytick.labelsize":      7,
        "legend.fontsize":      7,
        "legend.framealpha":    0.9,
        "figure.dpi":           DPI,
        "savefig.dpi":          DPI,
        "savefig.bbox":         "tight",
        "savefig.pad_inches":   0.02,
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "axes.linewidth":       0.8,
        "xtick.major.width":    0.8,
        "ytick.major.width":    0.8,
        "lines.linewidth":      1.2,
        "pdf.fonttype":         42,   # embed fonts — required for camera-ready
        "ps.fonttype":          42,
    })


# ---------------------------------------------------------------------------
# IoU distribution figure
# ---------------------------------------------------------------------------

def plot_iou_distributions(
    df: pd.DataFrame,
    group_col: str = "group_label",
    iou_col: str = "iou",
    group_order: Optional[List[str]] = None,
    width: float = SINGLE_COL,
    height: float = 2.2,
) -> plt.Figure:
    """
    Paired violin + strip plot of IoU distributions per demographic group.

    Args:
        df:          matched-pairs DataFrame from demographic_utils.load_matched_pairs
        group_col:   column with group name strings
        iou_col:     column with IoU values
        group_order: explicit group ordering (alphabetical if None)
        width:       figure width in inches

    Returns:
        matplotlib Figure (not yet saved — caller decides the path)
    """
    import seaborn as sns

    groups = group_order or sorted(df[group_col].unique())
    colors = [
        PALETTE["group_0"] if i == 0 else PALETTE["group_1"]
        for i in range(len(groups))
    ]

    fig, ax = plt.subplots(figsize=(width, height))

    sns.violinplot(
        data=df, x=group_col, y=iou_col, order=groups,
        hue=group_col, palette=dict(zip(groups, colors)),
        inner="quartile", linewidth=0.8, legend=False, ax=ax,
    )

    ax.set_xlabel("")
    ax.set_ylabel("IoU")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylim(0, 1.05)

    return fig


# ---------------------------------------------------------------------------
# Gap summary bar chart
# ---------------------------------------------------------------------------

def plot_gap_bars(
    summary: pd.DataFrame,
    demographic: str,
    iou_col: str = "mean_iou",
    ci_lo_col: str = "ci_lo",
    ci_hi_col: str = "ci_hi",
    group_col: str = "group_label",
    width: float = SINGLE_COL,
    height: float = 1.8,
) -> plt.Figure:
    """
    Horizontal bar chart of per-group mean IoU with 95% CI error bars.

    Args:
        summary:     one row per group, with mean_iou / ci_lo / ci_hi columns
        demographic: axis label string (e.g. "Skin Tone")
    """
    groups = summary[group_col].tolist()
    means  = summary[iou_col].tolist()
    errs_lo = [m - lo for m, lo in zip(means, summary[ci_lo_col])]
    errs_hi = [hi - m for m, hi in zip(means, summary[ci_hi_col])]

    colors = [
        PALETTE["group_0"] if i == 0 else PALETTE["group_1"]
        for i in range(len(groups))
    ]

    fig, ax = plt.subplots(figsize=(width, height))
    y_pos = range(len(groups))

    ax.barh(list(y_pos), means, color=colors, xerr=[errs_lo, errs_hi],
            error_kw={"elinewidth": 0.8, "capsize": 2}, height=0.5)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(groups)
    ax.set_xlabel("Mean IoU")
    ax.set_xlim(0, 1.0)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.invert_yaxis()

    return fig


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_figure(fig: plt.Figure, path: Path, formats: Tuple[str, ...] = ("pdf", "png")) -> None:
    """
    Save a figure to one or more formats.

    PDF is the camera-ready format; PNG is for quick review.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(path.with_suffix(f".{fmt}"))
    plt.close(fig)
