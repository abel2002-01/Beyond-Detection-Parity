"""
Conceptual framework diagram for the ITSC-6172 course paper.
Generates figures/conceptual_framework.pdf and .png.
Run from the project root: python src/bdp/figures/fig0_conceptual_framework.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

# ── style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})

# ── layout constants ───────────────────────────────────────────────────────────
FIG_W, FIG_H = 6.5, 9.0          # inches — fits A4 single column
BOX_W = 5.2
BOX_H = 0.95
LEFT  = (FIG_W - BOX_W) / 2      # x of left edge of each box
GAP   = 0.55                      # vertical gap between boxes
ARROW = 0.30                      # arrow height

# y-centres of boxes, top to bottom
N = 6
total = N * BOX_H + (N - 1) * (GAP + ARROW)
y0 = FIG_H - 0.55                 # top of first box
centres = []
y = y0
for i in range(N):
    centres.append(y - BOX_H / 2)
    y -= BOX_H + GAP + ARROW

# ── colour palette ─────────────────────────────────────────────────────────────
C_METHOD  = "#F0F0F0"   # light grey — problem / construct / scope / intervention
C_FINDING = "#D6E4F7"   # muted steel blue — findings
C_BORDER  = "#333333"

# ── box definitions ────────────────────────────────────────────────────────────
boxes = [
    {
        "label":   "PROBLEM",
        "lines":   [
            "Detection Parity: binary miss / hit only",
            "No localization quality measure exists",
        ],
        "color":   C_METHOD,
        "idx":     0,
    },
    {
        "label":   "CONSTRUCT",
        "lines":   [
            r"Localization Parity (LP):  $\Delta\overline{\mathrm{IoU}} = \overline{\mathrm{IoU}}_{\mathrm{priv}} - \overline{\mathrm{IoU}}_g$",
            r"ICON$^2$ confounder control (scale $\times$ occlusion strata)",
        ],
        "color":   C_METHOD,
        "idx":     1,
    },
    {
        "label":   "PHASE 1 — AUDIT SCOPE",
        "lines":   [
            "4 datasets  ×  3 detectors",
            "Gender axis (12 cells)  +  Age axis (12 cells)",
        ],
        "color":   C_METHOD,
        "idx":     2,
    },
    {
        "label":   "FINDING 1",
        "lines":   [
            "All 12 gender cells negative  (mean −1.40 pp)",
            "All 12 age cells negative  (mean −3.27 pp)  •  35/36 survive stratification",
        ],
        "color":   C_FINDING,
        "idx":     3,
    },
    {
        "label":   "PHASE 2–3 — INTERVENTION",
        "lines":   [
            "DWBBR: demographic-weighted CIoU loss",
            "YOLOv8n  •  BDD100K  •  50 epochs  •  RTX 3050",
        ],
        "color":   C_METHOD,
        "idx":     4,
    },
    {
        "label":   "FINDING 2 — FAIRNESS-GENERALISATION GAP",
        "lines":   [
            "Training LP gap: −46.8 %  ↓   │   Validation LP gap: widens (+80 %)",
            "Loss reweighting does not generalise — open research problem",
        ],
        "color":   C_FINDING,
        "idx":     5,
    },
]

# ── arrow labels ───────────────────────────────────────────────────────────────
arrow_labels = [
    "prior work stops here",
    "Phase 1: systematic audit",
    "",
    "Phase 2–3: targeted intervention",
    "",
]

# ── draw ───────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")

for i, b in enumerate(boxes):
    cx = centres[i]
    by = cx - BOX_H / 2          # bottom-left y

    # box
    rect = FancyBboxPatch(
        (LEFT, by), BOX_W, BOX_H,
        boxstyle="round,pad=0.04",
        linewidth=0.8,
        edgecolor=C_BORDER,
        facecolor=b["color"],
        zorder=2,
    )
    ax.add_patch(rect)

    # bold label tag at top-left inside box
    ax.text(
        LEFT + 0.14, by + BOX_H - 0.17,
        b["label"],
        ha="left", va="top",
        fontsize=7.5, fontweight="bold",
        color="#111111",
        zorder=3,
    )

    # content lines
    for j, line in enumerate(b["lines"]):
        ax.text(
            LEFT + 0.14, by + BOX_H - 0.38 - j * 0.26,
            line,
            ha="left", va="top",
            fontsize=8.2,
            color="#222222",
            zorder=3,
        )

    # draw arrow below box (except last)
    if i < len(boxes) - 1:
        ax_x  = FIG_W / 2
        ay_top = by - 0.03
        ay_bot = by - GAP - ARROW + 0.03

        ax.annotate(
            "",
            xy=(ax_x, ay_bot),
            xytext=(ax_x, ay_top),
            arrowprops=dict(
                arrowstyle="->,head_width=0.25,head_length=0.12",
                color=C_BORDER,
                lw=1.0,
            ),
            zorder=1,
        )

        # arrow label (italic, small)
        lbl = arrow_labels[i]
        if lbl:
            ax.text(
                ax_x + 0.18, (ay_top + ay_bot) / 2,
                lbl,
                ha="left", va="center",
                fontsize=7.5, style="italic",
                color="#555555",
            )

# ── title ──────────────────────────────────────────────────────────────────────
ax.text(
    FIG_W / 2, FIG_H - 0.18,
    "Figure: Conceptual Framework",
    ha="center", va="top",
    fontsize=9, fontweight="bold",
    color="#111111",
)

plt.tight_layout(pad=0.3)

# ── save ───────────────────────────────────────────────────────────────────────
out_base = "c:/Users/LENOVO/Desktop/Beyond Detection Parity/latex-for-class-submission/figures/conceptual_framework"
fig.savefig(out_base + ".pdf", dpi=300, bbox_inches="tight")
fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight")
print(f"Saved: {out_base}.pdf")
print(f"Saved: {out_base}.png")
plt.close()
