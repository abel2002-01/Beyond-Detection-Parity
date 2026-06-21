"""
Fig 4 candidate search v3 — representative gap range, tighter scale match.

Criteria (all must hold simultaneously):
  1. Image has >=1 female AND >=1 male matched by baseline detector.
  2. Gap: female_iou - male_iou in [-3.0, -1.0] pp  (representative, not extreme).
  3. Height ratio min/max >= 0.85  (within 15%).
  4. Both GT boxes fully within image frame (no edge clipping).
  5. Both GT box aspect ratios in [0.20, 0.70]  (standing pedestrian).
  6. Both box centres in central 80% of frame.
  7. Both box heights >= 80 px.

Sorted: height ratio closest to 1.0 first.
Top 16 thumbnails saved to outputs/phase2/fig4_candidates_v3/.

Usage:
  python -m bdp.phase2.fig4_candidates_v3
"""

from __future__ import annotations

import csv, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

CHECK3_CSV = PROJECT_ROOT / "outputs" / "phase3" / "check3_matched_with_gtcoords.csv"
VAL_IMAGES = PROJECT_ROOT / "artifact" / "phase2" / "bdd100k" / "images" / "val"
OUT_DIR    = PROJECT_ROOT / "outputs" / "phase2" / "fig4_candidates_v3"

# ── Thresholds ─────────────────────────────────────────────────────────────────
GAP_MIN      = -3.0    # pp  (female must be at least 1 pp below male)
GAP_MAX      = -1.0    # pp  (female must not be more than 3 pp below male)
MIN_H_RATIO  =  0.85   # within 15%
MIN_BOX_H    = 80      # px
ASPECT_MIN   = 0.20
ASPECT_MAX   = 0.70
FRAME_MARGIN = 0.10
TOP_N        = 16

COLOR_GT     = (34, 170, 34)
COLOR_FEMALE = (103, 102, 238)
COLOR_MALE   = (170, 119, 68)


def load_baseline(per_image):
    with CHECK3_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] != "baseline":
                continue
            g = int(row["gender_code"])
            if g not in (0, 1):
                continue
            per_image[row["image"]].append({
                "ciou": float(row["ciou"]),
                "gender_code": g,
                "x1": float(row["gt_x1"]), "y1": float(row["gt_y1"]),
                "x2": float(row["gt_x2"]), "y2": float(row["gt_y2"]),
            })


def img_dims(img_id):
    try:
        from PIL import Image
        with Image.open(VAL_IMAGES / f"{img_id}.png") as im:
            return im.width, im.height
    except Exception:
        return 1280, 720


def box_ok(r, img_w, img_h):
    x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
    h = y2 - y1; w = x2 - x1
    if h < MIN_BOX_H: return False
    if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h: return False
    ar = w / (h + 1e-6)
    if not (ASPECT_MIN <= ar <= ASPECT_MAX): return False
    cx = (x1 + x2) / 2; cy = (y1 + y2) / 2
    if not (FRAME_MARGIN * img_w <= cx <= (1 - FRAME_MARGIN) * img_w): return False
    if not (FRAME_MARGIN * img_h <= cy <= (1 - FRAME_MARGIN) * img_h): return False
    return True


def search(per_image):
    candidates = []
    for img_id, recs in per_image.items():
        females = [r for r in recs if r["gender_code"] == 1]
        males   = [r for r in recs if r["gender_code"] == 0]
        if not females or not males:
            continue
        iw, ih = img_dims(img_id)
        best, best_ratio = None, -1.0
        for f in females:
            if not box_ok(f, iw, ih): continue
            for m in males:
                if not box_ok(m, iw, ih): continue
                hf = f["y2"] - f["y1"]; hm = m["y2"] - m["y1"]
                ratio = min(hf, hm) / max(hf, hm)
                if ratio < MIN_H_RATIO: continue
                gap_pp = (f["ciou"] - m["ciou"]) * 100.0
                if not (GAP_MIN <= gap_pp <= GAP_MAX): continue
                if ratio > best_ratio:
                    best_ratio = ratio
                    best = {"img_id": img_id, "img_w": iw, "img_h": ih,
                            "f_rec": f, "m_rec": m,
                            "h_f": round(hf, 1), "h_m": round(hm, 1),
                            "h_ratio": round(ratio, 4),
                            "f_ciou": round(f["ciou"], 4),
                            "m_ciou": round(m["ciou"], 4),
                            "gap_pp": round(gap_pp, 2)}
        if best:
            candidates.append(best)
    candidates.sort(key=lambda c: -c["h_ratio"])
    return candidates


def draw_thumb(cand, rank, out_path):
    try:
        import cv2
    except ImportError:
        return False
    img = cv2.imread(str(VAL_IMAGES / f"{cand['img_id']}.png"))
    if img is None:
        return False

    font  = cv2.FONT_HERSHEY_SIMPLEX
    lw    = 2; dash = 14

    def dashed_rect(img, x1, y1, x2, y2, color):
        for (px1,py1),(px2,py2) in [((x1,y1),(x2,y1)),((x2,y1),(x2,y2)),
                                     ((x2,y2),(x1,y2)),((x1,y2),(x1,y1))]:
            L = max(abs(px2-px1), abs(py2-py1))
            if L == 0: continue
            dx=(px2-px1)/L; dy=(py2-py1)/L
            pos=0; draw=True
            while pos < L:
                seg=min(dash,L-pos)
                if draw:
                    cv2.line(img,(int(px1+dx*pos),int(py1+dy*pos)),
                             (int(px1+dx*(pos+seg)),int(py1+dy*(pos+seg))),color,lw)
                pos+=dash; draw=not draw

    def label(img, x1, y1, x2, y2, txt, color):
        fs=0.48; (tw,th),_=cv2.getTextSize(txt,font,fs,1)
        ty=y1-5 if y1-th-5>=0 else y2+th+5
        cv2.rectangle(img,(x1,ty-th-2),(x1+tw+4,ty+2),color,-1)
        cv2.putText(img,txt,(x1+2,ty),font,fs,(255,255,255),1,cv2.LINE_AA)

    fr=cand["f_rec"]; mr=cand["m_rec"]
    fx1,fy1,fx2,fy2=int(fr["x1"]),int(fr["y1"]),int(fr["x2"]),int(fr["y2"])
    mx1,my1,mx2,my2=int(mr["x1"]),int(mr["y1"]),int(mr["x2"]),int(mr["y2"])
    cv2.rectangle(img,(fx1,fy1),(fx2,fy2),COLOR_GT,lw)
    cv2.rectangle(img,(mx1,my1),(mx2,my2),COLOR_GT,lw)
    OFF=4
    dashed_rect(img,fx1-OFF,fy1-OFF,fx2+OFF,fy2+OFF,COLOR_FEMALE)
    dashed_rect(img,mx1-OFF,my1-OFF,mx2+OFF,my2+OFF,COLOR_MALE)
    label(img,fx1,fy1,fx2,fy2,f"F {fr['ciou']:.3f}",COLOR_FEMALE)
    label(img,mx1,my1,mx2,my2,f"M {mr['ciou']:.3f}",COLOR_MALE)

    h_img=img.shape[0]; info=f"#{rank} gap={cand['gap_pp']:+.2f}pp hR={cand['h_ratio']:.3f}"
    (tw,th),_=cv2.getTextSize(info,font,0.44,1)
    cv2.rectangle(img,(4,h_img-th-10),(4+tw+6,h_img-4),(0,0,0),-1)
    cv2.putText(img,info,(7,h_img-6),font,0.44,(255,255,255),1,cv2.LINE_AA)

    scale=640/img.shape[1]
    thumb=cv2.resize(img,(640,int(img.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path),thumb,[cv2.IMWRITE_JPEG_QUALITY,90])
    return True


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_image = defaultdict(list)
    load_baseline(per_image)
    print(f"Images with labeled matches: {len(per_image)}")

    cands = search(per_image)
    print(f"Qualifying candidates (all criteria): {len(cands)}")

    top = cands[:TOP_N]

    # Table
    print(f"\n{'='*82}")
    print(f"  {'Rk':>3}  {'Image ID':<26}  {'h_F':>5}  {'h_M':>5}  "
          f"{'hRatio':>7}  {'F-IoU':>7}  {'M-IoU':>7}  {'Gap pp':>8}")
    print("  " + "-"*78)
    for rank, c in enumerate(top, 1):
        print(f"  {rank:>3}  {c['img_id']:<26}  {c['h_f']:>5.0f}  "
              f"{c['h_m']:>5.0f}  {c['h_ratio']:>7.4f}  {c['f_ciou']:>7.4f}  "
              f"{c['m_ciou']:>7.4f}  {c['gap_pp']:>+8.2f}")
    print(f"{'='*82}\n")

    # CSV
    csv_path = OUT_DIR / "candidate_table_v3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rank","img_id","h_f","h_m",
                                           "h_ratio","f_ciou","m_ciou","gap_pp"])
        w.writeheader()
        for rank, c in enumerate(top, 1):
            w.writerow({"rank": rank, **{k: c[k] for k in
                        ["img_id","h_f","h_m","h_ratio","f_ciou","m_ciou","gap_pp"]}})

    # Thumbnails
    print(f"Generating {len(top)} thumbnails ...")
    for rank, c in enumerate(top, 1):
        fn = (f"{rank:02d}_{c['img_id']}_"
              f"F{c['f_ciou']:.3f}_M{c['m_ciou']:.3f}_gap{c['gap_pp']:+.2f}.jpg")
        ok = draw_thumb(c, rank, OUT_DIR / fn)
        print(f"  [{rank:>2}] {c['img_id']}  {'OK' if ok else 'FAIL'}")

    print(f"\nDone -> {OUT_DIR}")


if __name__ == "__main__":
    main()
