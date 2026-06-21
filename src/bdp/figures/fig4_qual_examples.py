"""
Figure 4 — Qualitative localization parity examples.

2x2 grid: baseline predicted boxes (dashed) vs GT (solid green) for 4
selected BDD100K val images. Female = dashed pink (#EE6677), Male = dashed
blue (#4477AA). GT = solid green for all.

Runs baseline inference on-the-fly so prediction boxes are real, not GT.

Usage:
  python -m bdp.figures.fig4_qual_examples
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.phase3.evaluate_per_group_iou import (
    iou_xyxy, load_gt, match_preds_to_gt,
    VAL_IMAGES, VAL_LABELS, VAL_DEMOG,
    IOU_MATCH_THRESH, CONF_THRESH, IMGSZ, MISSING,
)

# ── Selected candidates ────────────────────────────────────────────────────────
SELECTED = [
    {"id": "4bd493f1-e52a35fd", "gap_pp": -1.85},
    {"id": "a0b354a1-43f25161", "gap_pp": -2.22},
    {"id": "98347765-6ec335d2", "gap_pp": -2.29},
    {"id": "a2edb9bb-2f9278b5", "gap_pp": -3.08},
]

BASELINE_CKPT = (PROJECT_ROOT / "outputs" / "phase2"
                 / "baseline_bdd100k" / "weights" / "best.pt")
OUT_DIR = PROJECT_ROOT / "figures"

# ── Visual style ───────────────────────────────────────────────────────────────
COLOR_GT     = "#22AA44"   # solid green — GT box
COLOR_FEMALE = "#EE6677"   # dashed pink — predicted female
COLOR_MALE   = "#4477AA"   # dashed blue — predicted male
COLOR_TEXT_F = "#EE6677"
COLOR_TEXT_M = "#4477AA"

GT_LW    = 2.0
PRED_LW  = 1.8
PRED_OFF = 4               # pixel outward offset for pred box so GT is visible underneath

# ── CVPR figure dims ──────────────────────────────────────────────────────────
FIG_W_IN   = 6.50          # full two-column text width
PANEL_AR   = 1280 / 720    # BDD100K 16:9
PANEL_W_IN = FIG_W_IN / 2
PANEL_H_IN = PANEL_W_IN / PANEL_AR   # ≈1.83 in
FIG_H_IN   = PANEL_H_IN * 2 + 0.15  # two rows + tiny gap
DPI        = 300

plt.rcParams.update({
    "font.family":      "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size":        7,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})


# ── Inference helpers ──────────────────────────────────────────────────────────

def infer_image(model, img_path: Path):
    """Return (pred_boxes_xyxy, pred_confs, img_h, img_w)."""
    results = model.predict(
        source=str(img_path),
        imgsz=IMGSZ,
        conf=CONF_THRESH,
        device=0,
        verbose=False,
    )
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), 0, 0
    r = results[0]
    h, w = r.orig_shape
    return (
        r.boxes.xyxy.cpu().numpy(),
        r.boxes.conf.cpu().numpy(),
        h, w,
    )


def get_matched_boxes(img_id: str, model):
    """
    Run baseline inference on one image; return list of dicts:
      gt_box, pred_box, ciou, gender_code
    Only returns matches with known gender (0=male, 1=female).
    """
    img_path   = VAL_IMAGES / f"{img_id}.png"
    label_path = VAL_LABELS / f"{img_id}.txt"
    demog_path = VAL_DEMOG  / f"{img_id}.txt"

    pred_boxes, pred_confs, img_h, img_w = infer_image(model, img_path)
    if img_h == 0:
        return []

    gt_boxes, gt_demog = load_gt(label_path, demog_path, img_w, img_h)
    if len(gt_boxes) == 0:
        return []

    matches = match_preds_to_gt(pred_boxes, pred_confs, gt_boxes)

    records = []
    for pi, gi in matches:
        g = int(gt_demog[gi, 0])
        if g not in (0, 1):
            continue
        pb = pred_boxes[pi]
        gb = gt_boxes[gi]
        # CIoU for annotation
        from bdp.phase3.evaluate_per_group_iou import ciou_xyxy
        cv = ciou_xyxy(pb, gb)
        records.append({
            "gt_box":      gb,
            "pred_box":    pb,
            "ciou":        cv,
            "gender_code": g,
        })
    return records


# ── Drawing helpers ────────────────────────────────────────────────────────────

def add_rect(ax, box, color, lw, dashed=False, offset=0, zorder=3):
    """
    Draw a rectangle on ax. box = [x1, y1, x2, y2] in pixel coords.
    offset > 0 expands the box outward so it sits outside the GT box.
    """
    x1, y1, x2, y2 = box
    x1 -= offset; y1 -= offset
    x2 += offset; y2 += offset
    w, h = x2 - x1, y2 - y1
    ls = (0, (5, 4)) if dashed else "-"
    rect = mpatches.Rectangle(
        (x1, y1), w, h,
        linewidth=lw,
        edgecolor=color,
        facecolor="none",
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(rect)


def annotate_iou(ax, pred_box, ciou, color, img_h, idx=0):
    """
    Place IoU label outside the top-right corner of the predicted box.
    idx offsets stacked labels vertically so they don't overlap.
    """
    x2, y1 = pred_box[2] + PRED_OFF, pred_box[1] - PRED_OFF
    txt = f"IoU {ciou:.3f}"
    y_txt = y1 - 4 - idx * 16   # stack upward
    if y_txt < 12:               # flip below if too close to image top
        y_txt = pred_box[3] + PRED_OFF + 14 + idx * 16
    ax.text(
        x2, y_txt, txt,
        color=color, fontsize=5.5, fontweight="bold",
        ha="right", va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="white",
            edgecolor=color,
            linewidth=0.6,
            alpha=0.88,
        ),
        zorder=7,
    )


def draw_panel(ax, img_id: str, records: list[dict], gap_pp: float):
    """Render one panel: image + GT + pred boxes + corner label."""
    from PIL import Image
    img_path = VAL_IMAGES / f"{img_id}.png"
    img = np.array(Image.open(img_path))
    ax.imshow(img, aspect="auto")
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)   # imshow origin top-left
    ax.axis("off")

    img_h = img.shape[0]

    # Separate and track indices per gender for label stacking
    female_idx = 0
    male_idx   = 0
    for rec in records:
        gender  = rec["gender_code"]
        gt_box  = rec["gt_box"]
        pb      = rec["pred_box"]
        ciou    = rec["ciou"]
        p_color = COLOR_FEMALE if gender == 1 else COLOR_MALE
        t_color = COLOR_TEXT_F  if gender == 1 else COLOR_TEXT_M

        # GT box — solid green, no offset
        add_rect(ax, gt_box, COLOR_GT, GT_LW, dashed=False, offset=0, zorder=4)
        # Predicted box — dashed, expanded PRED_OFF px outward so GT is visible
        add_rect(ax, pb, p_color, PRED_LW, dashed=True, offset=PRED_OFF, zorder=5)
        # IoU annotation — stacked by gender to avoid overlap
        idx = female_idx if gender == 1 else male_idx
        annotate_iou(ax, pb, ciou, t_color, img_h, idx)
        if gender == 1:
            female_idx += 1
        else:
            male_idx += 1

    # Corner label: short image ID + gap
    short_id = img_id[:8] + "…"
    sign     = "+" if gap_pp > 0 else ""
    label    = f"{short_id}  gap {sign}{gap_pp:.2f} pp"
    ax.text(
        6, img_h - 6, label,
        color="white", fontsize=5.0, fontweight="bold",
        ha="left", va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="black",
            alpha=0.60,
            linewidth=0,
        ),
        zorder=7,
    )


# ── Legend ─────────────────────────────────────────────────────────────────────

def add_legend(fig):
    # Use Line2D so dashes render correctly in the legend
    from matplotlib.lines import Line2D
    gt_line = Line2D([0], [0], color=COLOR_GT,     linewidth=GT_LW,
                     linestyle="-",         label="Ground-truth box")
    f_line  = Line2D([0], [0], color=COLOR_FEMALE, linewidth=PRED_LW,
                     linestyle=(0, (5, 4)), label="Predicted box — female")
    m_line  = Line2D([0], [0], color=COLOR_MALE,   linewidth=PRED_LW,
                     linestyle=(0, (5, 4)), label="Predicted box — male")
    fig.legend(
        handles=[gt_line, f_line, m_line],
        loc="lower center",
        ncol=3,
        fontsize=6,
        framealpha=0.9,
        edgecolor="0.7",
        handlelength=2.2,
        handleheight=0.9,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, -0.01),
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    from ultralytics import YOLO
    OUT_DIR.mkdir(exist_ok=True)

    print(f"Loading baseline checkpoint: {BASELINE_CKPT.name}")
    model = YOLO(str(BASELINE_CKPT))

    # Run inference on all 4 images
    all_records = {}
    for cand in SELECTED:
        img_id = cand["id"]
        print(f"  Inferring {img_id} …")
        recs = get_matched_boxes(img_id, model)
        print(f"    {len(recs)} matched gendered instances "
              f"({sum(1 for r in recs if r['gender_code']==1)} F, "
              f"{sum(1 for r in recs if r['gender_code']==0)} M)")
        all_records[img_id] = recs

    # ── Build figure ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        2, 2,
        figsize=(FIG_W_IN, FIG_H_IN),
        gridspec_kw={"hspace": 0.04, "wspace": 0.04},
    )
    axes_flat = axes.flatten()

    for ax, cand in zip(axes_flat, SELECTED):
        img_id = cand["id"]
        draw_panel(ax, img_id, all_records[img_id], cand["gap_pp"])

    add_legend(fig)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.08)

    # Save finals
    for ext in ("pdf", "png"):
        p = OUT_DIR / f"fig4_qual_examples_final.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
