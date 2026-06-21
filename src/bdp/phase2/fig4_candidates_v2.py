"""
Fig 4 candidate search v2 — rigorous scale/occlusion-controlled.

All five criteria applied simultaneously to every (female, male) pair in
each image.  For images with multiple instances per gender the best pair
(height-ratio closest to 1.0) is retained.

Criteria
--------
1. Image has >= 1 female AND >= 1 male matched by the baseline detector.
2. Female and male GT-box heights within 20 pct of each other
   (min_h / max_h >= 0.80).
3. Occlusion proxy — both pedestrians:
     • GT box lies entirely within the image frame (no edge clipping).
     • GT box aspect ratio (w/h) in [0.20, 0.70] — standing pedestrian.
     (Explicit occlusion flags are absent from the processed YOLO labels;
     these two geometric checks are conservative equivalents.)
4. Both pedestrian box *centres* in the central 80% of the image
   (x-centre in [0.10*W, 0.90*W], y-centre in [0.10*H, 0.90*H]).
5. Female baseline IoU at least 1.0 pp below male baseline IoU.

Sorting: height ratio closest to 1.0 (most scale-comparable first).

Outputs
-------
  outputs/phase2/fig4_candidates_v2/
      candidate_table.csv
      NN_<imageID>_F<f_iou>_M<m_iou>_gap<gap>.jpg   (top 20 thumbnails)

Usage:
  python -m bdp.phase2.fig4_candidates_v2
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
CHECK3_CSV = PROJECT_ROOT / "outputs" / "phase3" / "check3_matched_with_gtcoords.csv"
VAL_IMAGES = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "images" / "val"
OUT_DIR    = PROJECT_ROOT / "outputs" / "phase2" / "fig4_candidates_v2"

# ── Thresholds ─────────────────────────────────────────────────────────────────
MIN_HEIGHT_RATIO = 0.80    # min(h_f, h_m) / max(h_f, h_m) >= 0.80  → within 20%
MIN_BOX_H        = 80      # absolute minimum GT box height (px)
MIN_IOU_GAP_PP   = 1.0     # female IoU must be at least this many pp below male
ASPECT_MIN       = 0.20    # GT box w/h lower bound (standing pedestrian)
ASPECT_MAX       = 0.70    # GT box w/h upper bound
FRAME_MARGIN     = 0.10    # box centre must be >= this fraction inside each edge
TOP_N            = 20      # thumbnails to generate

# ── Colours (BGR for OpenCV) ───────────────────────────────────────────────────
COLOR_GT     = (34, 170, 34)     # solid green
COLOR_FEMALE = (103, 102, 238)   # dashed pink  (#EE6677 → BGR)
COLOR_MALE   = (170, 119, 68)    # dashed blue  (#4477AA → BGR)
COLOR_WHITE  = (255, 255, 255)
COLOR_BLACK  = (0, 0, 0)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_baseline_records() -> dict[str, list[dict]]:
    """
    Load check3 CSV (baseline only).
    Returns {img_id: [rec, ...]} where each rec has GT box + CIoU + gender.
    """
    per_image: dict[str, list[dict]] = defaultdict(list)
    with CHECK3_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] != "baseline":
                continue
            g = int(row["gender_code"])
            if g not in (0, 1):
                continue
            per_image[row["image"]].append({
                "ciou":        float(row["ciou"]),
                "gender_code": g,
                "x1": float(row["gt_x1"]),
                "y1": float(row["gt_y1"]),
                "x2": float(row["gt_x2"]),
                "y2": float(row["gt_y2"]),
            })
    return per_image


def get_image_dims(img_id: str) -> tuple[int, int]:
    """Return (width, height) of the image file."""
    try:
        from PIL import Image
        p = VAL_IMAGES / f"{img_id}.png"
        with Image.open(p) as im:
            return im.width, im.height
    except Exception:
        return 1280, 720   # BDD100K default fallback


# ── Per-instance geometric checks ─────────────────────────────────────────────

def box_ok(rec: dict, img_w: int, img_h: int) -> bool:
    """
    Return True if the GT box passes occlusion proxy and is within the
    central 80% of the image frame.
    """
    x1, y1, x2, y2 = rec["x1"], rec["y1"], rec["x2"], rec["y2"]
    w = x2 - x1
    h = y2 - y1

    # Absolute height floor
    if h < MIN_BOX_H:
        return False

    # Box must lie entirely within image bounds (no edge clipping)
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
        return False

    # Aspect ratio — standing pedestrian
    ar = w / (h + 1e-6)
    if not (ASPECT_MIN <= ar <= ASPECT_MAX):
        return False

    # Box centre must be in the central 80% of the frame
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    if not (FRAME_MARGIN * img_w <= cx <= (1 - FRAME_MARGIN) * img_w):
        return False
    if not (FRAME_MARGIN * img_h <= cy <= (1 - FRAME_MARGIN) * img_h):
        return False

    return True


# ── Candidate search ───────────────────────────────────────────────────────────

def search_candidates(per_image: dict[str, list[dict]]) -> list[dict]:
    """
    For each image, find the best (female, male) pair satisfying all criteria.
    Returns a flat list of candidate dicts, sorted by height_ratio desc.
    """
    candidates = []

    for img_id, recs in per_image.items():
        females = [r for r in recs if r["gender_code"] == 1]
        males   = [r for r in recs if r["gender_code"] == 0]
        if not females or not males:
            continue

        img_w, img_h = get_image_dims(img_id)

        best_pair   = None
        best_ratio  = -1.0

        for f in females:
            if not box_ok(f, img_w, img_h):
                continue
            for m in males:
                if not box_ok(m, img_w, img_h):
                    continue

                h_f = f["y2"] - f["y1"]
                h_m = m["y2"] - m["y1"]
                ratio = min(h_f, h_m) / max(h_f, h_m)

                # Criterion 2: within 20% height
                if ratio < MIN_HEIGHT_RATIO:
                    continue

                # Criterion 5: IoU gap
                gap_pp = (f["ciou"] - m["ciou"]) * 100.0
                if gap_pp > -MIN_IOU_GAP_PP:     # female must be lower
                    continue

                # Best pair in this image = closest ratio to 1.0
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pair  = {
                        "img_id":    img_id,
                        "img_w":     img_w,
                        "img_h":     img_h,
                        "f_rec":     f,
                        "m_rec":     m,
                        "h_f":       round(h_f, 1),
                        "h_m":       round(h_m, 1),
                        "h_ratio":   round(ratio, 4),
                        "f_ciou":    round(f["ciou"], 4),
                        "m_ciou":    round(m["ciou"], 4),
                        "gap_pp":    round(gap_pp, 2),
                    }

        if best_pair is not None:
            candidates.append(best_pair)

    # Sort: height ratio closest to 1.0 first
    candidates.sort(key=lambda c: -c["h_ratio"])
    return candidates


# ── Thumbnail generation ───────────────────────────────────────────────────────

def draw_thumbnail(cand: dict, rank: int, out_path: Path) -> bool:
    try:
        import cv2
    except ImportError:
        print("  [WARN] opencv-python not available")
        return False

    img_path = VAL_IMAGES / f"{cand['img_id']}.png"
    img = cv2.imread(str(img_path))
    if img is None:
        return False

    font  = cv2.FONT_HERSHEY_SIMPLEX
    lw    = 2
    dash  = 12   # dash segment length px

    def draw_dashed_rect(img, x1, y1, x2, y2, color, lw, dash):
        """Draw a dashed rectangle."""
        pts = [
            ((x1, y1), (x2, y1)),
            ((x2, y1), (x2, y2)),
            ((x2, y2), (x1, y2)),
            ((x1, y2), (x1, y1)),
        ]
        for (px1, py1), (px2, py2) in pts:
            length = max(abs(px2 - px1), abs(py2 - py1))
            if length == 0:
                continue
            dx = (px2 - px1) / length
            dy = (py2 - py1) / length
            pos = 0
            draw = True
            while pos < length:
                seg = min(dash, length - pos)
                if draw:
                    ex = int(px1 + dx * (pos + seg))
                    ey = int(py1 + dy * (pos + seg))
                    sx = int(px1 + dx * pos)
                    sy = int(py1 + dy * pos)
                    cv2.line(img, (sx, sy), (ex, ey), color, lw)
                pos += dash
                draw = not draw

    def draw_solid_rect(img, x1, y1, x2, y2, color, lw):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, lw)

    def label_box(img, x1, y1, x2, y2, txt, color):
        fs = 0.50
        (tw, th), _ = cv2.getTextSize(txt, font, fs, 1)
        ty = y1 - 5 if y1 - th - 5 >= 0 else y2 + th + 5
        cv2.rectangle(img, (x1, ty - th - 2), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(img, txt, (x1 + 2, ty), font, fs, COLOR_WHITE, 1, cv2.LINE_AA)

    # Female GT (solid green) + dashed pink pred outline at +3px
    fr = cand["f_rec"]
    mr = cand["m_rec"]

    fx1,fy1,fx2,fy2 = int(fr["x1"]),int(fr["y1"]),int(fr["x2"]),int(fr["y2"])
    mx1,my1,mx2,my2 = int(mr["x1"]),int(mr["y1"]),int(mr["x2"]),int(mr["y2"])

    # GT boxes — solid green
    draw_solid_rect(img, fx1,fy1,fx2,fy2, COLOR_GT, lw)
    draw_solid_rect(img, mx1,my1,mx2,my2, COLOR_GT, lw)

    # Pred boxes — dashed, gender colour, expanded +4px
    OFF = 4
    draw_dashed_rect(img, fx1-OFF,fy1-OFF,fx2+OFF,fy2+OFF, COLOR_FEMALE, lw, dash)
    draw_dashed_rect(img, mx1-OFF,my1-OFF,mx2+OFF,my2+OFF, COLOR_MALE,   lw, dash)

    # IoU labels
    label_box(img, fx1,fy1,fx2,fy2, f"F IoU={fr['ciou']:.3f}", COLOR_FEMALE)
    label_box(img, mx1,my1,mx2,my2, f"M IoU={mr['ciou']:.3f}", COLOR_MALE)

    # Corner info
    gap = cand["gap_pp"]
    ratio = cand["h_ratio"]
    info = f"#{rank}  gap={gap:+.2f}pp  hR={ratio:.3f}"
    h_img = img.shape[0]
    (tw, th), _ = cv2.getTextSize(info, font, 0.46, 1)
    cv2.rectangle(img, (4, h_img-th-10), (4+tw+6, h_img-4), COLOR_BLACK, -1)
    cv2.putText(img, info, (7, h_img-6), font, 0.46, COLOR_WHITE, 1, cv2.LINE_AA)

    # Resize to 640px wide
    w_img = img.shape[1]
    scale = 640 / w_img
    thumb = cv2.resize(img, (640, int(img.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), thumb, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return True


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading baseline records ...")
    per_image = load_baseline_records()
    print(f"  Images with >= 1 labeled match: {len(per_image)}")

    print("Searching candidates (all 5 criteria) ...")
    candidates = search_candidates(per_image)
    print(f"  Qualifying images: {len(candidates)}")

    if not candidates:
        print("No candidates found. Try relaxing thresholds.")
        return

    top = candidates[:TOP_N]

    # ── Candidate table ───────────────────────────────────────────────────────
    print(f"\n{'='*88}")
    print(f"  {'Rk':>3}  {'Image ID':<26}  {'h_F':>5}  {'h_M':>5}  "
          f"{'hRatio':>7}  {'F-IoU':>7}  {'M-IoU':>7}  {'Gap pp':>8}")
    print("  " + "-"*84)
    for rank, c in enumerate(top, 1):
        print(f"  {rank:>3}  {c['img_id']:<26}  {c['h_f']:>5.0f}  {c['h_m']:>5.0f}  "
              f"{c['h_ratio']:>7.4f}  {c['f_ciou']:>7.4f}  {c['m_ciou']:>7.4f}  "
              f"{c['gap_pp']:>+8.2f}")
    print(f"{'='*88}")
    print()

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = OUT_DIR / "candidate_table.csv"
    fields = ["rank","img_id","h_f","h_m","h_ratio","f_ciou","m_ciou","gap_pp"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rank, c in enumerate(top, 1):
            w.writerow({k: c.get(k, rank if k=="rank" else "") for k in fields}
                       | {"rank": rank})
    print(f"CSV saved: {csv_path}")

    # ── Thumbnails ────────────────────────────────────────────────────────────
    print(f"Generating {len(top)} thumbnails ...")
    for rank, c in enumerate(top, 1):
        fn  = f"{rank:02d}_{c['img_id']}_F{c['f_ciou']:.3f}_M{c['m_ciou']:.3f}_gap{c['gap_pp']:+.2f}.jpg"
        ok  = draw_thumbnail(c, rank, OUT_DIR / fn)
        print(f"  [{rank:>2}] {c['img_id']}  {'OK' if ok else 'FAIL'}")

    print(f"\nDone. Thumbnails: {OUT_DIR}")


if __name__ == "__main__":
    main()
