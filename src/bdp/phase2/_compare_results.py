"""Print DWBBR vs baseline side-by-side comparison."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DWBBR_CSV  = ROOT / "outputs" / "phase2" / "dwbbr_bdd100k"  / "results.csv"
BASE_CSV   = ROOT / "outputs" / "phase2" / "baseline_bdd100k" / "results.csv"
DWBBR_DEMO = ROOT / "outputs" / "phase2" / "dwbbr_bdd100k"  / "dwbbr_metrics.csv"

def load(path):
    return list(csv.DictReader(path.open()))

def best(rows, key="metrics/mAP50-95(B)"):
    return max(rows, key=lambda r: float(r[key]))

def ep(rows, n):
    return next(r for r in rows if r["epoch"] == str(n))

d_rows = load(DWBBR_CSV)
b_rows = load(BASE_CSV)
dm_rows = load(DWBBR_DEMO)

d_best = best(d_rows)
b_best = best(b_rows)
d50    = ep(d_rows, 50)
b50    = ep(b_rows, 50)
dm50   = ep(dm_rows, 50)

KEYS = [
    ("metrics/mAP50-95(B)",  "val mAP50-95"),
    ("metrics/mAP50(B)",     "val mAP50"),
    ("metrics/precision(B)", "val precision"),
    ("metrics/recall(B)",    "val recall"),
    ("val/box_loss",         "val box_loss"),
]

def fmt(r, k): return f"{float(r[k]):.4f}"

SEP = "=" * 74
print(SEP)
print("DWBBR vs Baseline — epoch 50")
print(SEP)
print(f"{'Metric':<22}  {'DWBBR':>10}  {'Baseline':>10}  {'Delta':>10}")
print("-" * 58)
for k, label in KEYS:
    dv = float(d50[k])
    bv = float(b50[k])
    delta = dv - bv
    sign = "+" if delta >= 0 else ""
    print(f"  {label:<20}  {dv:>10.4f}  {bv:>10.4f}  {sign}{delta:>9.4f}")

print()
print(SEP)
print(f"DWBBR vs Baseline — best epoch  (DWBBR: ep {d_best['epoch']}  |  Baseline: ep {b_best['epoch']})")
print(SEP)
print(f"{'Metric':<22}  {'DWBBR':>10}  {'Baseline':>10}  {'Delta':>10}")
print("-" * 58)
for k, label in KEYS:
    dv = float(d_best[k])
    bv = float(b_best[k])
    delta = dv - bv
    sign = "+" if delta >= 0 else ""
    print(f"  {label:<20}  {dv:>10.4f}  {bv:>10.4f}  {sign}{delta:>9.4f}")

print()
print(SEP)
print("DWBBR demographic metrics at epoch 50")
print(SEP)
print(f"  iou_gender_male    = {dm50['iou_gender_male']}")
print(f"  iou_gender_female  = {dm50['iou_gender_female']}   (gap vs male: {float(dm50['iou_gender_male'])-float(dm50['iou_gender_female']):.4f})")
print(f"  w_gender_female    = {dm50['w_gender_female']}")
print(f"  iou_age_adult      = {dm50['iou_age_adult']}")
print(f"  iou_age_child      = {dm50['iou_age_child']}   (gap vs adult: {float(dm50['iou_age_adult'])-float(dm50['iou_age_child']):.4f})")
print(f"  w_age_child        = {dm50['w_age_child']}")
print()
print("Note: training CIoU != val IoU (different image sets). Per-group VAL IoU")
print("requires a separate inference pass over the val set — pending Phase 3.")
