"""
Check 2: Per-epoch female vs male CIoU plot for DWBBR across all 50 epochs.

Data source:
  - DWBBR: training CIoU per group per epoch from dwbbr_metrics.csv (50 epochs)
  - Baseline: no per-group training metrics recorded
  - Val CIoU data points: results from Phase 3 evaluation (best.pt + last.pt)

The training CIoU is an approximate proxy for learning dynamics; val CIoU
requires per-epoch checkpoints which were not saved.

Output: outputs/phase3/check2_per_epoch_iou.png
        outputs/phase3/check2_per_epoch_iou_data.txt  (tabular)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DWBBR_METRICS = PROJECT_ROOT / "outputs" / "phase2" / "dwbbr_bdd100k" / "dwbbr_metrics.csv"

# Val data points extracted from Phase 3 evaluation
# (model, epoch, group, val_ciou)  — best.pt results already computed
VAL_POINTS = {
    # From per_group_val_iou.csv (best.pt evaluations)
    "dwbbr_ep24_male":        0.7990,
    "dwbbr_ep24_female":      0.7715,
    "baseline_ep33_male":     0.7942,
    "baseline_ep33_female":   0.7790,
}

OUT_DIR  = PROJECT_ROOT / "outputs" / "phase3"
OUT_PNG  = OUT_DIR / "check2_per_epoch_iou.png"
OUT_DATA = OUT_DIR / "check2_per_epoch_iou_data.txt"


def load_dwbbr_metrics() -> tuple[list[int], list[float], list[float]]:
    rows  = list(csv.DictReader(DWBBR_METRICS.open(encoding="utf-8")))
    epochs = [int(r["epoch"]) for r in rows]
    male   = [float(r["iou_gender_male"])   for r in rows]
    female = [float(r["iou_gender_female"]) for r in rows]
    return epochs, male, female


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    epochs, d_male, d_female = load_dwbbr_metrics()

    # ------------------------------------------------------------------ #
    # Tabular output                                                       #
    # ------------------------------------------------------------------ #
    lines = [
        "Check 2: Per-epoch DWBBR training CIoU  (training data, not val)",
        "=" * 72,
        f"{'Epoch':>6}  {'Train CIoU male':>16}  {'Train CIoU female':>18}  {'Gap (f-m)':>10}",
        "-" * 58,
    ]
    for ep, m, f in zip(epochs, d_male, d_female):
        lines.append(f"  {ep:>4}   {m:>14.4f}    {f:>16.4f}    {f - m:>+10.4f}")

    lines += [
        "",
        "Val CIoU data points (from best.pt evaluations — only 2 epochs per model):",
        f"  DWBBR    ep 24 (best.pt): male={VAL_POINTS['dwbbr_ep24_male']:.4f}  female={VAL_POINTS['dwbbr_ep24_female']:.4f}",
        f"  Baseline ep 33 (best.pt): male={VAL_POINTS['baseline_ep33_male']:.4f}  female={VAL_POINTS['baseline_ep33_female']:.4f}",
        "",
        "NOTE: Baseline per-group training CIoU was not tracked (stock DetectionTrainer).",
        "NOTE: Val CIoU at each epoch requires per-epoch checkpoints, which were not saved.",
        "NOTE: The plot shows training CIoU trends only.",
    ]
    data_text = "\n".join(lines)
    print(data_text)
    OUT_DATA.write_text(data_text, encoding="utf-8")

    # ------------------------------------------------------------------ #
    # Plot                                                                 #
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Check 2: Per-Epoch CIoU by Gender Group\n"
        "(Training CIoU = solid lines; Val CIoU = markers; Baseline = dashed reference lines)",
        fontsize=11,
    )

    # --- Left panel: training CIoU trends (DWBBR) ---
    ax = axes[0]
    ax.plot(epochs, d_male,   color="steelblue",  linewidth=1.8, label="DWBBR train male")
    ax.plot(epochs, d_female, color="tomato",      linewidth=1.8, label="DWBBR train female")
    ax.fill_between(epochs, d_female, d_male, alpha=0.12, color="gray", label="DWBBR gap (male - female)")

    # Val points for DWBBR
    ax.scatter([24], [VAL_POINTS["dwbbr_ep24_male"]],   color="steelblue", s=80, zorder=5, marker="D",
               label=f"DWBBR val ep24 male={VAL_POINTS['dwbbr_ep24_male']:.4f}")
    ax.scatter([24], [VAL_POINTS["dwbbr_ep24_female"]], color="tomato",    s=80, zorder=5, marker="D",
               label=f"DWBBR val ep24 female={VAL_POINTS['dwbbr_ep24_female']:.4f}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("CIoU")
    ax.set_title("DWBBR: Training CIoU by gender")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.6, 1.0)
    ax.grid(True, alpha=0.3)

    # --- Right panel: val reference lines + gap ---
    ax2 = axes[1]
    ax2.plot(epochs, d_male,   color="steelblue",  linewidth=1.8, linestyle="-",  label="DWBBR train male")
    ax2.plot(epochs, d_female, color="tomato",      linewidth=1.8, linestyle="-",  label="DWBBR train female")

    # Baseline val reference (horizontal dashed)
    ax2.axhline(VAL_POINTS["baseline_ep33_male"],   color="steelblue", linewidth=1.4,
                linestyle="--", label=f"Baseline val ep33 male={VAL_POINTS['baseline_ep33_male']:.4f}")
    ax2.axhline(VAL_POINTS["baseline_ep33_female"], color="tomato",    linewidth=1.4,
                linestyle="--", label=f"Baseline val ep33 female={VAL_POINTS['baseline_ep33_female']:.4f}")

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("CIoU")
    ax2.set_title("DWBBR training CIoU vs Baseline val reference")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.set_ylim(0.6, 1.0)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
