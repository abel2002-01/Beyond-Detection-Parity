"""
Fix 6 preparation — Fig 4 candidate finder.

Searches the BDD100K val set for images that contain both a female and a
male pedestrian matched by the baseline model, where:

  (a) Both gender groups have at least one matched instance.
  (b) Mean female-baseline IoU and mean male-baseline IoU differ >= MIN_GAP_PP.
  (c) Every qualifying instance has a GT box height >= MIN_BOX_H pixels
      (proxy for not-heavily-occluded; BDD100K demographic labels already
      require legible faces, so this filters out very small / distant figures).

Outputs:
  outputs/phase2/fig4_candidates/
      candidate_list.csv          — ranked list of candidate images
      <image_id>_thumb.jpg        — annotated thumbnail per candidate

Usage:
  python -m bdp.phase2.fig4_candidates
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ── Paths ──────────────────────────────────────────────────────────────────────
CHECK3_CSV  = PROJECT_ROOT / "outputs" / "phase3" / "check3_matched_with_gtcoords.csv"
VAL_IMAGES  = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "images" / "val"
OUT_DIR     = PROJECT_ROOT / "outputs" / "phase2" / "fig4_candidates"

# ── Thresholds ─────────────────────────────────────────────────────────────────
MIN_GAP_PP  = 1.5     # minimum |female_iou - male_iou| in percentage points
MIN_BOX_H   = 80      # minimum GT box height in pixels (occlusion proxy)
TOP_N       = 8       # candidates to evaluate; user picks 4

# ── Colours (BGR for OpenCV) ───────────────────────────────────────────────────
COLOR_FEMALE = (0, 100, 220)   # blue
COLOR_MALE   = (0, 180, 60)    # green
COLOR_TEXT   = (255, 255, 255)


def load_baseline_records() -> dict[str, list[dict]]:
    """
    Load check3 CSV; return {image_id: [record, ...]} for baseline only.
    Each record has: ciou, gender_code, gt box coords.
    """
    per_image: dict[str, list[dict]] = defaultdict(list)
    with CHECK3_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] != "baseline":
                continue
            g = int(row["gender_code"])
            if g not in (0, 1):      # skip unknown gender
                continue
            h = float(row["gt_y2"]) - float(row["gt_y1"])
            if h < MIN_BOX_H:        # skip small (likely distant / occluded)
                continue
            per_image[row["image"]].append({
                "ciou":        float(row["ciou"]),
                "gender_code": g,
                "gt_x1": float(row["gt_x1"]),
                "gt_y1": float(row["gt_y1"]),
                "gt_x2": float(row["gt_x2"]),
                "gt_y2": float(row["gt_y2"]),
                "box_h": h,
            })
    return per_image


def find_candidates(per_image: dict[str, list[dict]]) -> list[dict]:
    """
    Filter images with both genders present and gap >= MIN_GAP_PP.
    Returns list sorted by absolute gap descending.
    """
    candidates = []
    for img_id, recs in per_image.items():
        female = [r for r in recs if r["gender_code"] == 1]
        male   = [r for r in recs if r["gender_code"] == 0]
        if not female or not male:
            continue

        f_ciou = np.mean([r["ciou"] for r in female])
        m_ciou = np.mean([r["ciou"] for r in male])
        gap_pp = (f_ciou - m_ciou) * 100.0     # negative = female worse

        if abs(gap_pp) < MIN_GAP_PP:
            continue

        candidates.append({
            "image_id":        img_id,
            "n_female":        len(female),
            "n_male":          len(male),
            "female_ciou":     round(f_ciou, 4),
            "male_ciou":       round(m_ciou, 4),
            "gap_pp":          round(gap_pp, 2),
            "abs_gap":         round(abs(gap_pp), 2),
            "female_recs":     female,
            "male_recs":       male,
        })

    # Prefer representative gap: sort by distance from the group mean gap (−1.52)
    # rather than by extremes, so examples are near the average, not cherry-picked.
    GROUP_MEAN_GAP = -1.52
    candidates.sort(key=lambda c: abs(c["gap_pp"] - GROUP_MEAN_GAP))
    return candidates


def draw_thumbnail(img_id: str, female_recs: list[dict],
                   male_recs: list[dict], out_path: Path) -> bool:
    """
    Draw GT boxes for female (blue) and male (green) instances on the image.
    Annotate each box with CIoU value. Save to out_path.
    Returns True on success.
    """
    try:
        import cv2
    except ImportError:
        print("  [WARN] opencv-python not installed — skipping thumbnail generation")
        return False

    img_path = VAL_IMAGES / f"{img_id}.png"
    if not img_path.exists():
        img_path = VAL_IMAGES / f"{img_id}.jpg"
    if not img_path.exists():
        print(f"  [WARN] Image not found: {img_id}")
        return False

    img = cv2.imread(str(img_path))
    if img is None:
        return False

    h_img, w_img = img.shape[:2]
    font        = cv2.FONT_HERSHEY_SIMPLEX
    font_scale  = 0.55
    thickness   = 2

    def draw_box(rec: dict, color: tuple, label: str) -> None:
        x1, y1, x2, y2 = (int(rec["gt_x1"]), int(rec["gt_y1"]),
                           int(rec["gt_x2"]), int(rec["gt_y2"]))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        txt = f"{label} IoU={rec['ciou']:.3f}"
        (tw, th), _ = cv2.getTextSize(txt, font, font_scale, 1)
        ty = y1 - 6 if y1 - th - 6 >= 0 else y1 + th + 6
        cv2.rectangle(img, (x1, ty - th - 2), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(img, txt, (x1 + 2, ty), font, font_scale,
                    COLOR_TEXT, 1, cv2.LINE_AA)

    for rec in female_recs:
        draw_box(rec, COLOR_FEMALE, "F")
    for rec in male_recs:
        draw_box(rec, COLOR_MALE, "M")

    # Resize to thumbnail width 640px, keep aspect
    thumb_w = 640
    scale   = thumb_w / w_img
    thumb   = cv2.resize(img, (thumb_w, int(h_img * scale)),
                         interpolation=cv2.INTER_AREA)

    cv2.imwrite(str(out_path), thumb, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return True


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading baseline matched records …")
    per_image = load_baseline_records()
    print(f"  Images with >=1 labeled match: {len(per_image)}")

    print(f"Finding candidates (gap >= {MIN_GAP_PP} pp, box height >= {MIN_BOX_H} px) ...")
    candidates = find_candidates(per_image)
    print(f"  Total qualifying: {len(candidates)}")

    if not candidates:
        print("No candidates found — try lowering MIN_GAP_PP or MIN_BOX_H.")
        return

    top = candidates[:TOP_N]

    # ── Save candidate list CSV ────────────────────────────────────────────────
    csv_path = OUT_DIR / "candidate_list.csv"
    fieldnames = ["rank", "image_id", "n_female", "n_male",
                  "female_ciou", "male_ciou", "gap_pp"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rank, c in enumerate(top, 1):
            w.writerow({k: c[k] for k in fieldnames if k != "rank"} | {"rank": rank})

    # ── Print summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  Top {len(top)} candidates (sorted by proximity to group mean gap −1.52 pp)")
    print(f"{'='*72}")
    print(f"  {'Rank':>4}  {'Image ID':<26}  {'F-IoU':>7}  {'M-IoU':>7}  "
          f"{'Gap pp':>8}  {'nF':>3}  {'nM':>3}")
    print("  " + "-" * 66)
    for rank, c in enumerate(top, 1):
        print(f"  {rank:>4}  {c['image_id']:<26}  {c['female_ciou']:>7.4f}  "
              f"{c['male_ciou']:>7.4f}  {c['gap_pp']:>+8.2f}  "
              f"{c['n_female']:>3}  {c['n_male']:>3}")
    print(f"{'='*72}")
    print(f"\nGroup mean gap for reference: −1.52 pp (baseline val set)\n")

    # ── Generate thumbnails ────────────────────────────────────────────────────
    print("Generating thumbnails …")
    saved = 0
    for rank, c in enumerate(top, 1):
        thumb_path = OUT_DIR / f"{rank:02d}_{c['image_id']}_thumb.jpg"
        ok = draw_thumbnail(
            c["image_id"], c["female_recs"], c["male_recs"], thumb_path
        )
        status = f"saved → {thumb_path.name}" if ok else "FAILED"
        print(f"  [{rank}] {c['image_id']}  {status}")
        if ok:
            saved += 1

    print(f"\nDone. {saved}/{len(top)} thumbnails saved → {OUT_DIR}")
    print(f"Candidate list → {csv_path}")


if __name__ == "__main__":
    main()
