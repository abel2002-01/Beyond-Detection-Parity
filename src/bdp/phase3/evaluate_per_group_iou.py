"""
Phase 3: Per-group val IoU evaluation.

For both DWBBR (best.pt, epoch 24) and baseline (best.pt, epoch 33):
  1. Run inference on 423 val images at imgsz=416, conf >= 0.25.
  2. Match each predicted box to a GT box (greedy by confidence, IoU >= 0.5).
  3. Record CIoU of every matched pair, together with gender/age codes.

Statistics reported:
  - Mean CIoU + 95% CI per group (male, female, adult, child)
  - Gender gap (female - male) and age gap (child - adult) for both models
  - Gap reduction percentage for each axis
  - Mann-Whitney U test: DWBBR vs baseline for female group and child group

Output files:
  outputs/phase3/per_group_val_iou.csv   (one row per matched pair)
  outputs/phase3/summary.txt             (full statistics table)

Usage:
  python -m bdp.phase3.evaluate_per_group_iou
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger
from scipy import stats
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

MODELS = {
    "dwbbr":    PROJECT_ROOT / "outputs" / "phase2" / "dwbbr_bdd100k"    / "weights" / "best.pt",
    "baseline": PROJECT_ROOT / "outputs" / "phase2" / "baseline_bdd100k"  / "weights" / "best.pt",
}

VAL_IMAGES = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "images"      / "val"
VAL_LABELS = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "labels"      / "val"
VAL_DEMOG  = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "demographics" / "val"

OUT_DIR    = PROJECT_ROOT / "outputs" / "phase3"
OUT_CSV    = OUT_DIR / "per_group_val_iou.csv"
OUT_SUMM   = OUT_DIR / "summary.txt"

MISSING           = -1
IOU_MATCH_THRESH  = 0.5
CONF_THRESH       = 0.25
IMGSZ             = 416

GENDER_LABELS = {0: "male", 1: "female"}
AGE_LABELS    = {0: "adult", 1: "child"}

# ---------------------------------------------------------------------------
# Geometry helpers (pure numpy, no extra imports)
# ---------------------------------------------------------------------------

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """Plain IoU between two boxes in xyxy format. Used for matching only."""
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter + 1e-7)


def ciou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """
    Complete IoU between two boxes in xyxy format.

    CIoU = IoU - ρ²/c² - α·v
      ρ² = squared centre-to-centre distance
      c² = squared diagonal of smallest enclosing box
      v   = aspect-ratio consistency term
      α   = v / (1 - IoU + v)
    """
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter + 1e-7
    iou = inter / union

    # Smallest enclosing box diagonal²
    ex1 = min(a[0], b[0]);  ey1 = min(a[1], b[1])
    ex2 = max(a[2], b[2]);  ey2 = max(a[3], b[3])
    c2 = (ex2 - ex1) ** 2 + (ey2 - ey1) ** 2 + 1e-7

    # Squared centre distance
    cxa = (a[0] + a[2]) / 2;  cya = (a[1] + a[3]) / 2
    cxb = (b[0] + b[2]) / 2;  cyb = (b[1] + b[3]) / 2
    rho2 = (cxa - cxb) ** 2 + (cya - cyb) ** 2

    # Aspect-ratio consistency
    wa = a[2] - a[0];  ha = a[3] - a[1]
    wb = b[2] - b[0];  hb = b[3] - b[1]
    v = (4.0 / (math.pi ** 2)) * (
        math.atan2(wb, hb + 1e-7) - math.atan2(wa, ha + 1e-7)
    ) ** 2
    alpha = v / (1.0 - iou + v + 1e-7)

    return float(iou - rho2 / c2 - alpha * v)


# ---------------------------------------------------------------------------
# GT loader
# ---------------------------------------------------------------------------

def load_gt(label_path: Path, demog_path: Path, img_w: int, img_h: int):
    """
    Load GT boxes and per-instance demographics for one image.

    Returns:
        gt_boxes : (N, 4) float32  xyxy pixel coords
        gt_demog : (N, 2) int      [gender_code, age_code]  (-1 = missing)
    """
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 2), dtype=int)

    label_lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    demog_lines = (
        demog_path.read_text(encoding="utf-8").strip().splitlines()
        if demog_path.exists() else []
    )

    boxes, demog = [], []
    for i, line in enumerate(label_lines):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        boxes.append([
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        ])
        if i < len(demog_lines):
            d = demog_lines[i].strip().split()
            g = int(d[0]) if len(d) >= 1 else MISSING
            a = int(d[1]) if len(d) >= 2 else MISSING
        else:
            g, a = MISSING, MISSING
        demog.append([g, a])

    return (
        np.array(boxes, dtype=np.float32).reshape(-1, 4),
        np.array(demog, dtype=int).reshape(-1, 2),
    )


# ---------------------------------------------------------------------------
# Prediction matcher
# ---------------------------------------------------------------------------

def match_preds_to_gt(
    pred_boxes: np.ndarray,   # (M, 4) xyxy
    pred_confs: np.ndarray,   # (M,) confidence
    gt_boxes:   np.ndarray,   # (N, 4) xyxy
    iou_thresh: float = IOU_MATCH_THRESH,
) -> list[tuple[int, int]]:
    """
    Greedy matching sorted by confidence (highest first).

    Returns list of (pred_idx, gt_idx) pairs where IoU >= iou_thresh.
    Each GT box is matched at most once.
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return []

    order = np.argsort(pred_confs)[::-1]
    matched_gt: set[int] = set()
    matches: list[tuple[int, int]] = []

    for pi in order:
        best_iou, best_gi = -1.0, -1
        for gi in range(len(gt_boxes)):
            if gi in matched_gt:
                continue
            v = iou_xyxy(pred_boxes[pi], gt_boxes[gi])
            if v > best_iou:
                best_iou, best_gi = v, gi
        if best_gi >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_gi)
            matches.append((int(pi), int(best_gi)))

    return matches


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model_name: str, model_path: Path) -> list[dict]:
    """
    Run inference on every val image and collect matched-pair records.

    Each record: model, image, ciou, gender_code, age_code, label_type
    """
    logger.info(f"[Phase3] Loading {model_name} from {model_path.name}")
    model = YOLO(str(model_path))

    img_paths = sorted(VAL_IMAGES.glob("*.*"))
    records: list[dict] = []
    n_imgs_with_matches = 0

    for img_path in img_paths:
        stem = img_path.stem
        label_path = VAL_LABELS / f"{stem}.txt"
        demog_path  = VAL_DEMOG  / f"{stem}.txt"

        # Inference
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
        img_h, img_w = r.orig_shape          # (H, W)
        pred_boxes = r.boxes.xyxy.cpu().numpy()   # (M, 4)
        pred_confs = r.boxes.conf.cpu().numpy()   # (M,)

        gt_boxes, gt_demog = load_gt(label_path, demog_path, img_w, img_h)
        if len(gt_boxes) == 0:
            continue

        matches = match_preds_to_gt(pred_boxes, pred_confs, gt_boxes)
        if matches:
            n_imgs_with_matches += 1

        for (pi, gi) in matches:
            ciou_val = ciou_xyxy(pred_boxes[pi], gt_boxes[gi])
            g_code   = int(gt_demog[gi, 0])
            a_code   = int(gt_demog[gi, 1])

            has_g = g_code != MISSING
            has_a = a_code != MISSING
            if has_g and has_a:
                ltype = "fully_labeled"
            elif has_g:
                ltype = "gender_only"
            elif has_a:
                ltype = "age_only"
            else:
                ltype = "unlabeled"

            records.append({
                "model":       model_name,
                "image":       stem,
                "ciou":        round(ciou_val, 6),
                "gender_code": g_code,
                "age_code":    a_code,
                "label_type":  ltype,
            })

    logger.info(
        f"[Phase3] {model_name}: {len(records)} matched pairs "
        f"across {n_imgs_with_matches}/{len(img_paths)} images"
    )
    return records


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def mean_ci(values: list[float], confidence: float = 0.95) -> tuple[float, float, float]:
    """Return (mean, lower_95ci, upper_95ci) using t-distribution."""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    if n == 1:
        return values[0], values[0], values[0]
    arr = np.array(values)
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf((1 + confidence) / 2, df=n - 1))
    return m, m - t_crit * se, m + t_crit * se


def gap_reduction_pct(base_gap: float, dwbbr_gap: float) -> float:
    """
    Percentage reduction in absolute gap magnitude.
    Positive = DWBBR reduced the gap.
    """
    if abs(base_gap) < 1e-9:
        return float("nan")
    return (abs(base_gap) - abs(dwbbr_gap)) / abs(base_gap) * 100.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Run inference for both models ----
    all_records: list[dict] = []
    for name, path in MODELS.items():
        all_records.extend(evaluate_model(name, path))

    # ---- Save raw records ----
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "image", "ciou", "gender_code", "age_code", "label_type"]
        )
        writer.writeheader()
        writer.writerows(all_records)
    logger.info(f"[Phase3] Saved {len(all_records)} records -> {OUT_CSV}")

    # ---- Group records by (model, group_axis, code) ----
    # gender groups: only records where gender_code != MISSING
    # age groups:    only records where age_code != MISSING
    group_ious: dict[str, dict[str, list[float]]] = {
        "dwbbr":    defaultdict(list),
        "baseline": defaultdict(list),
    }

    for rec in all_records:
        m     = rec["model"]
        ciou  = rec["ciou"]
        g     = rec["gender_code"]
        a     = rec["age_code"]
        if g != MISSING:
            group_ious[m][f"gender_{GENDER_LABELS[g]}"].append(ciou)
        if a != MISSING:
            group_ious[m][f"age_{AGE_LABELS[a]}"].append(ciou)

    # ---- Build statistics table ----
    groups_ordered = [
        ("gender_male",   "male",   "gender"),
        ("gender_female", "female", "gender"),
        ("age_adult",     "adult",  "age"),
        ("age_child",     "child",  "age"),
    ]

    lines: list[str] = []
    SEP = "=" * 80

    def add(s: str = "") -> None:
        lines.append(s)

    add(SEP)
    add("Per-Group Val CIoU  —  DWBBR (ep 24)  vs  Baseline (ep 33)")
    add(SEP)
    add(f"{'Group':<16} {'Model':<10} {'N':>6} {'Mean CIoU':>10} {'95% CI Lo':>10} {'95% CI Hi':>10}")
    add("-" * 68)

    stats_cache: dict[tuple[str, str], tuple[float, float, float, int]] = {}

    for key, label, axis in groups_ordered:
        for model in ("dwbbr", "baseline"):
            vals = group_ious[model].get(key, [])
            m, lo, hi = mean_ci(vals)
            stats_cache[(model, key)] = (m, lo, hi, len(vals))
            n = len(vals)
            add(f"  {label:<14} {model:<10} {n:>6,} {m:>10.4f} {lo:>10.4f} {hi:>10.4f}")
        add("")

    # ---- Gaps ----
    add(SEP)
    add("Gap Analysis  (negative = weaker group trails reference)")
    add(SEP)
    add(f"{'Axis':<12} {'Gap metric':<30} {'DWBBR':>10} {'Baseline':>10} {'Reduction%':>12}")
    add("-" * 74)

    for axis_name, weak_key, ref_key in [
        ("gender", "gender_female", "gender_male"),
        ("age",    "age_child",     "age_adult"),
    ]:
        d_weak,  *_ = stats_cache[("dwbbr",    weak_key)]
        d_ref,   *_ = stats_cache[("dwbbr",    ref_key)]
        b_weak,  *_ = stats_cache[("baseline", weak_key)]
        b_ref,   *_ = stats_cache[("baseline", ref_key)]

        d_gap = d_weak - d_ref
        b_gap = b_weak - b_ref
        reduc = gap_reduction_pct(b_gap, d_gap)

        weak_label = weak_key.split("_")[1]
        ref_label  = ref_key.split("_")[1]
        label = f"{weak_label} - {ref_label}"
        add(f"  {axis_name:<12} {label:<30} {d_gap:>+10.4f} {b_gap:>+10.4f} {reduc:>11.1f}%")

    add("")

    # ---- Mann-Whitney U tests ----
    add(SEP)
    add("Mann-Whitney U test  (one-sided: H1 = DWBBR > baseline for weaker group)")
    add(SEP)

    for group_key, group_label in [("gender_female", "female"), ("age_child", "child")]:
        d_vals = group_ious["dwbbr"].get(group_key, [])
        b_vals = group_ious["baseline"].get(group_key, [])
        if len(d_vals) < 2 or len(b_vals) < 2:
            add(f"  {group_label:<10}  insufficient data (n_dwbbr={len(d_vals)}, n_base={len(b_vals)})")
            continue
        u_stat, p_val = stats.mannwhitneyu(d_vals, b_vals, alternative="greater")
        n_d, n_b = len(d_vals), len(b_vals)
        sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns")
        add(
            f"  {group_label:<10}  n_dwbbr={n_d:,}  n_base={n_b:,}  "
            f"U={u_stat:.0f}  p={p_val:.4f}  {sig}"
        )

    add("")
    add(SEP)
    add("Coverage summary (matched pairs per labeling type)")
    add(SEP)
    for model in ("dwbbr", "baseline"):
        counts: dict[str, int] = defaultdict(int)
        for rec in all_records:
            if rec["model"] == model:
                counts[rec["label_type"]] += 1
        total = sum(counts.values())
        add(f"  {model}:  total={total:,}  " +
            "  ".join(f"{k}={v:,}" for k, v in sorted(counts.items())))

    summary_text = "\n".join(lines)

    # ---- Print ----
    print(summary_text)

    # ---- Save ----
    OUT_SUMM.write_text(summary_text, encoding="utf-8")
    logger.info(f"[Phase3] Summary saved -> {OUT_SUMM}")


if __name__ == "__main__":
    main()
