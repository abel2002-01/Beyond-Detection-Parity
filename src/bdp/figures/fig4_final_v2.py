"""
Figure 4 final (v2 candidates) — rigorous scale-matched pairs.

2x2 grid using the four v2-selected images. Each panel shows exactly the
(female, male) pair chosen by the v2 scale/occlusion search.

GT box coordinates are hardcoded from the v2 search so only the correct
pair is drawn, even in images with multiple gendered instances.

Usage:
  python -m bdp.figures.fig4_final_v2
"""

from __future__ import annotations
import math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.phase3.evaluate_per_group_iou import iou_xyxy, ciou_xyxy, CONF_THRESH, IMGSZ

VAL_IMAGES    = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "images" / "val"
BASELINE_CKPT = (PROJECT_ROOT / "outputs" / "phase2"
                 / "baseline_bdd100k" / "weights" / "best.pt")
OUT_DIR       = PROJECT_ROOT / "figures"

# ── Selected pairs (GT coords from v2 search) ─────────────────────────────────
# Each entry: img_id, gap_pp, female GT box [x1,y1,x2,y2], male GT box
SELECTED = [
    {
        "id":      "172af249-0b1905e0",
        "gap_pp":  -4.82,
        "f_gt":    [239.0, 208.0, 318.0, 456.0],
        "m_gt":    [778.0, 233.0, 875.0, 483.0],
    },
    {
        "id":      "a9fae452-7ff5b118",
        "gap_pp":  -13.97,
        "f_gt":    [452.0, 336.0, 575.0, 546.0],
        "m_gt":    [212.0, 329.0, 291.0, 536.0],
    },
    {
        "id":      "6ea4cd53-adf2ad3a",
        "gap_pp":  -4.18,
        "f_gt":    [774.0, 372.0, 846.0, 516.0],
        "m_gt":    [963.0, 348.0, 1026.0, 495.0],
    },
    {
        "id":      "913a2cf7-7dd1ac54",
        "gap_pp":  -27.42,
        "f_gt":    [490.0, 299.0, 657.0, 575.0],
        "m_gt":    [272.0, 282.0, 363.0, 565.0],
    },
]

# ── Style ──────────────────────────────────────────────────────────────────────
COLOR_GT     = "#22AA44"
COLOR_FEMALE = "#EE6677"
COLOR_MALE   = "#4477AA"
GT_LW        = 2.0
PRED_LW      = 1.8
PRED_OFF     = 5      # outward expansion of pred box in px so GT is visible

FIG_W_IN  = 6.50
PANEL_AR  = 1280 / 720
PANEL_W   = FIG_W_IN / 2
PANEL_H   = PANEL_W / PANEL_AR
FIG_H_IN  = PANEL_H * 2 + 0.14
DPI       = 300

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
})


# ── Inference helpers ──────────────────────────────────────────────────────────

VAL_LABELS = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "labels" / "val"
VAL_DEMOG  = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "demographics" / "val"

from bdp.phase3.evaluate_per_group_iou import (
    load_gt, match_preds_to_gt, IOU_MATCH_THRESH,
)


def _gt_key(box: np.ndarray) -> tuple:
    return tuple(round(float(v), 1) for v in box)


def get_pairs(img_id: str, f_gt: list, m_gt: list, model) -> dict:
    """
    Replicate the exact phase3 greedy matching, then extract the predictions
    that were assigned to our target GT boxes.  This guarantees the displayed
    IoU values match what was reported in check3_matched_with_gtcoords.csv.
    """
    img_path   = VAL_IMAGES / f"{img_id}.png"
    label_path = VAL_LABELS / f"{img_id}.txt"
    demog_path = VAL_DEMOG  / f"{img_id}.txt"

    results = model.predict(source=str(img_path), imgsz=IMGSZ,
                            conf=CONF_THRESH, device=0, verbose=False)
    r = results[0]
    img_h, img_w   = r.orig_shape
    pred_boxes     = r.boxes.xyxy.cpu().numpy()
    pred_confs     = r.boxes.conf.cpu().numpy()

    all_gt_boxes, _ = load_gt(label_path, demog_path, img_w, img_h)

    matches = match_preds_to_gt(pred_boxes, pred_confs, all_gt_boxes,
                                IOU_MATCH_THRESH)

    # Build lookup: gt_box_key → pred_box
    gt_to_pred: dict[tuple, np.ndarray] = {}
    for pi, gi in matches:
        gt_to_pred[_gt_key(all_gt_boxes[gi])] = pred_boxes[pi]

    f_gt_a = np.array(f_gt, dtype=np.float32)
    m_gt_a = np.array(m_gt, dtype=np.float32)
    f_pred = gt_to_pred.get(_gt_key(f_gt_a))
    m_pred = gt_to_pred.get(_gt_key(m_gt_a))

    return {
        "f_gt":   f_gt_a,
        "f_pred": f_pred,
        "f_ciou": ciou_xyxy(f_pred, f_gt_a) if f_pred is not None else float("nan"),
        "m_gt":   m_gt_a,
        "m_pred": m_pred,
        "m_ciou": ciou_xyxy(m_pred, m_gt_a) if m_pred is not None else float("nan"),
    }


# ── Drawing helpers ────────────────────────────────────────────────────────────

def add_rect(ax, box, color, lw, dashed=False, offset=0, zorder=3):
    x1, y1, x2, y2 = box[0]-offset, box[1]-offset, box[2]+offset, box[3]+offset
    ls = (0, (5, 4)) if dashed else "-"
    ax.add_patch(mpatches.Rectangle(
        (x1, y1), x2-x1, y2-y1,
        linewidth=lw, edgecolor=color, facecolor="none",
        linestyle=ls, zorder=zorder,
    ))


def annotate_iou(ax, pred_box, ciou, color, above=True):
    if pred_box is None or math.isnan(ciou):
        return
    x1, y1, x2, y2 = pred_box[0]-PRED_OFF, pred_box[1]-PRED_OFF, \
                      pred_box[2]+PRED_OFF, pred_box[3]+PRED_OFF
    txt = f"IoU {ciou:.3f}"
    # Place label above or below depending on space
    if above and y1 > 20:
        ya, va = y1 - 4, "bottom"
    else:
        ya, va = y2 + 4, "top"
    ax.text(
        (x1+x2)/2, ya, txt,
        color=color, fontsize=5.5, fontweight="bold",
        ha="center", va=va,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                  edgecolor=color, linewidth=0.6, alpha=0.88),
        zorder=7,
    )


def draw_panel(ax, cand: dict, pair: dict):
    from PIL import Image
    img = np.array(Image.open(VAL_IMAGES / f"{cand['id']}.png"))
    ax.imshow(img, aspect="auto")
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax.axis("off")

    # Female
    add_rect(ax, pair["f_gt"],   COLOR_GT,     GT_LW,   dashed=False, offset=0,        zorder=4)
    if pair["f_pred"] is not None:
        add_rect(ax, pair["f_pred"], COLOR_FEMALE, PRED_LW, dashed=True,  offset=PRED_OFF, zorder=5)
        annotate_iou(ax, pair["f_pred"], pair["f_ciou"], COLOR_FEMALE, above=True)

    # Male
    add_rect(ax, pair["m_gt"],   COLOR_GT,     GT_LW,   dashed=False, offset=0,        zorder=4)
    if pair["m_pred"] is not None:
        add_rect(ax, pair["m_pred"], COLOR_MALE,   PRED_LW, dashed=True,  offset=PRED_OFF, zorder=5)
        annotate_iou(ax, pair["m_pred"], pair["m_ciou"], COLOR_MALE,   above=False)

    # Corner label
    gap = cand["gap_pp"]
    label = f"gap {gap:+.2f} pp"
    h = img.shape[0]
    ax.text(6, h-6, label, color="white", fontsize=5.2, fontweight="bold",
            ha="left", va="bottom", zorder=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black",
                      alpha=0.58, linewidth=0))


def add_legend(fig):
    gt_ln = Line2D([0],[0], color=COLOR_GT,     lw=GT_LW,
                   linestyle="-",         label="Ground-truth box")
    f_ln  = Line2D([0],[0], color=COLOR_FEMALE, lw=PRED_LW,
                   linestyle=(0,(5,4)),   label="Predicted — female")
    m_ln  = Line2D([0],[0], color=COLOR_MALE,   lw=PRED_LW,
                   linestyle=(0,(5,4)),   label="Predicted — male")
    fig.legend(handles=[gt_ln, f_ln, m_ln], loc="lower center", ncol=3,
               fontsize=6, framealpha=0.9, edgecolor="0.7",
               handlelength=2.2, handleheight=0.9, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.01))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    from ultralytics import YOLO
    OUT_DIR.mkdir(exist_ok=True)

    print(f"Loading baseline: {BASELINE_CKPT.name}")
    model = YOLO(str(BASELINE_CKPT))

    pairs = {}
    for cand in SELECTED:
        iid = cand["id"]
        print(f"  Inferring {iid} …")
        p = get_pairs(iid, cand["f_gt"], cand["m_gt"], model)
        pairs[iid] = p
        print(f"    F IoU={p['f_ciou']:.4f}  M IoU={p['m_ciou']:.4f}  "
              f"gap={( p['f_ciou']-p['m_ciou'])*100:+.2f} pp")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_IN, FIG_H_IN),
                              gridspec_kw={"hspace": 0.04, "wspace": 0.04})

    for ax, cand in zip(axes.flatten(), SELECTED):
        draw_panel(ax, cand, pairs[cand["id"]])

    add_legend(fig)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.08)

    for ext in ("pdf", "png"):
        p = OUT_DIR / f"fig4_qual_examples_final.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
