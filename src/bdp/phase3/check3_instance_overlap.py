"""
Check 3: Verify whether DWBBR and baseline evaluations matched the same val instances.

Method:
  1. Re-run inference for both models on the val set; record GT box xyxy coords
     alongside each match so GT boxes can be identified uniquely.
  2. For female GT boxes: compare the set of (image, gt_box) matched by each model.
  3. Report: overlap fraction, instances in both / DWBBR-only / baseline-only.
  4. Compare mean CIoU of shared vs non-shared female instances to check for
     selection bias.

Using GT box coordinates (rounded to 1px) as the GT instance key, since
GT boxes are deterministic across both evaluations.

Output: outputs/phase3/check3_instance_overlap.txt
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.phase3.evaluate_per_group_iou import (
    load_gt,
    match_preds_to_gt,
    ciou_xyxy,
    CONF_THRESH,
    IMGSZ,
    MISSING,
    VAL_IMAGES,
    VAL_LABELS,
    VAL_DEMOG,
    GENDER_LABELS,
    AGE_LABELS,
)

MODELS = {
    "dwbbr":    PROJECT_ROOT / "outputs" / "phase2" / "dwbbr_bdd100k"    / "weights" / "best.pt",
    "baseline": PROJECT_ROOT / "outputs" / "phase2" / "baseline_bdd100k"  / "weights" / "best.pt",
}

OUT_DIR  = PROJECT_ROOT / "outputs" / "phase3"
OUT_CSV  = OUT_DIR / "check3_matched_with_gtcoords.csv"
OUT_SUMM = OUT_DIR / "check3_instance_overlap.txt"


def evaluate_with_gt_coords(model_name: str, model_path: Path) -> list[dict]:
    """
    Same as evaluate_model but also records GT box coordinates.
    GT box xyxy (rounded to int) serves as a unique instance key within an image.
    """
    from ultralytics import YOLO
    logger.info(f"[Check3] Loading {model_name}")
    model = YOLO(str(model_path))

    img_paths = sorted(VAL_IMAGES.glob("*.*"))
    records: list[dict] = []

    for img_path in img_paths:
        stem = img_path.stem
        label_path = VAL_LABELS / f"{stem}.txt"
        demog_path  = VAL_DEMOG  / f"{stem}.txt"

        results = model.predict(
            source  = str(img_path),
            imgsz   = IMGSZ,
            conf    = CONF_THRESH,
            device  = 0,
            verbose = False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            continue

        r = results[0]
        img_h, img_w = r.orig_shape
        pred_boxes = r.boxes.xyxy.cpu().numpy()
        pred_confs = r.boxes.conf.cpu().numpy()

        gt_boxes, gt_demog = load_gt(label_path, demog_path, img_w, img_h)
        if len(gt_boxes) == 0:
            continue

        matches = match_preds_to_gt(pred_boxes, pred_confs, gt_boxes)

        for (pi, gi) in matches:
            gb = gt_boxes[gi]
            g_code = int(gt_demog[gi, 0])
            a_code = int(gt_demog[gi, 1])
            records.append({
                "model":       model_name,
                "image":       stem,
                "gt_x1":       round(float(gb[0]), 1),
                "gt_y1":       round(float(gb[1]), 1),
                "gt_x2":       round(float(gb[2]), 1),
                "gt_y2":       round(float(gb[3]), 1),
                "gt_key":      f"{stem}|{round(gb[0])}|{round(gb[1])}|{round(gb[2])}|{round(gb[3])}",
                "ciou":        round(ciou_xyxy(pred_boxes[pi], gb), 6),
                "gender_code": g_code,
                "age_code":    a_code,
            })

    logger.info(f"[Check3] {model_name}: {len(records)} records")
    return records


def overlap_analysis(
    d_recs: list[dict],
    b_recs: list[dict],
    code_col: str,
    code_val: int,
    label: str,
) -> list[str]:
    """Compare matched GT instances for one demographic group."""
    d_subset = {r["gt_key"]: r["ciou"] for r in d_recs if r[code_col] == code_val}
    b_subset = {r["gt_key"]: r["ciou"] for r in b_recs if r[code_col] == code_val}

    d_keys = set(d_subset)
    b_keys = set(b_subset)
    shared   = d_keys & b_keys
    d_only   = d_keys - b_keys
    b_only   = b_keys - d_keys

    lines: list[str] = []
    SEP = "-" * 60

    lines.append(f"\n--- {label.upper()} instance overlap ---")
    lines.append(f"  DWBBR matched:    {len(d_keys):>5,} unique GT instances")
    lines.append(f"  Baseline matched: {len(b_keys):>5,} unique GT instances")
    lines.append(f"  Shared (both):    {len(shared):>5,}  ({100*len(shared)/max(len(d_keys|b_keys),1):.1f}% of union)")
    lines.append(f"  DWBBR only:       {len(d_only):>5,}")
    lines.append(f"  Baseline only:    {len(b_only):>5,}")

    # Mean CIoU: shared vs exclusive
    if shared:
        d_shared_ciou = [d_subset[k] for k in shared]
        b_shared_ciou = [b_subset[k] for k in shared]
        lines.append(f"\n  Mean CIoU on shared instances:")
        lines.append(f"    DWBBR:    {np.mean(d_shared_ciou):.4f}  (n={len(d_shared_ciou):,})")
        lines.append(f"    Baseline: {np.mean(b_shared_ciou):.4f}  (n={len(b_shared_ciou):,})")

    if d_only:
        d_excl_ciou = [d_subset[k] for k in d_only]
        lines.append(f"\n  Mean CIoU on DWBBR-exclusive instances: {np.mean(d_excl_ciou):.4f}  (n={len(d_excl_ciou):,})")

    if b_only:
        b_excl_ciou = [b_subset[k] for k in b_only]
        lines.append(f"  Mean CIoU on Baseline-exclusive instances: {np.mean(b_excl_ciou):.4f}  (n={len(b_excl_ciou):,})")

    return lines


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    d_recs = evaluate_with_gt_coords("dwbbr",    MODELS["dwbbr"])
    b_recs = evaluate_with_gt_coords("baseline", MODELS["baseline"])

    # Save augmented CSV
    all_recs = d_recs + b_recs
    fieldnames = ["model", "image", "gt_x1", "gt_y1", "gt_x2", "gt_y2",
                  "gt_key", "ciou", "gender_code", "age_code"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_recs)

    lines: list[str] = ["=" * 70, "Check 3: GT Instance Overlap Between DWBBR and Baseline Evaluations",
                         "=" * 70,
                         f"  Models: DWBBR best.pt (ep 24)  vs  Baseline best.pt (ep 33)",
                         f"  Val set: 423 images",
                         f"  DWBBR total matched: {len(d_recs):,}",
                         f"  Baseline total matched: {len(b_recs):,}"]

    # Overall overlap
    all_d = {r["gt_key"] for r in d_recs}
    all_b = {r["gt_key"] for r in b_recs}
    shared_all = all_d & all_b
    lines.append(f"\n  Overall GT overlap:")
    lines.append(f"    Shared:        {len(shared_all):,}  ({100*len(shared_all)/max(len(all_d|all_b),1):.1f}% of union)")
    lines.append(f"    DWBBR only:    {len(all_d - all_b):,}")
    lines.append(f"    Baseline only: {len(all_b - all_d):,}")

    # Per-group overlap
    lines += overlap_analysis(d_recs, b_recs, "gender_code", 0, "male")
    lines += overlap_analysis(d_recs, b_recs, "gender_code", 1, "female")
    lines += overlap_analysis(d_recs, b_recs, "age_code",    0, "adult")
    lines += overlap_analysis(d_recs, b_recs, "age_code",    1, "child")

    # Image-level breakdown for female: same images?
    lines.append("\n\n--- Female match image breakdown ---")
    d_female_imgs = defaultdict(list)
    b_female_imgs = defaultdict(list)
    for r in d_recs:
        if r["gender_code"] == 1:
            d_female_imgs[r["image"]].append(r["ciou"])
    for r in b_recs:
        if r["gender_code"] == 1:
            b_female_imgs[r["image"]].append(r["ciou"])
    shared_imgs = set(d_female_imgs) & set(b_female_imgs)
    lines.append(f"  Images with female matches (DWBBR): {len(d_female_imgs)}")
    lines.append(f"  Images with female matches (Baseline): {len(b_female_imgs)}")
    lines.append(f"  Shared images: {len(shared_imgs)}")
    lines.append(f"  DWBBR-only images: {len(set(d_female_imgs) - set(b_female_imgs))}")
    lines.append(f"  Baseline-only images: {len(set(b_female_imgs) - set(d_female_imgs))}")
    if shared_imgs:
        d_shared_mean = np.mean([c for img in shared_imgs for c in d_female_imgs[img]])
        b_shared_mean = np.mean([c for img in shared_imgs for c in b_female_imgs[img]])
        lines.append(f"  Mean female CIoU on shared images — DWBBR: {d_shared_mean:.4f}  Baseline: {b_shared_mean:.4f}")

    summary = "\n".join(lines)
    print(summary)
    OUT_SUMM.write_text(summary, encoding="utf-8")
    logger.info(f"[Check3] Done -> {OUT_SUMM}")


if __name__ == "__main__":
    main()
