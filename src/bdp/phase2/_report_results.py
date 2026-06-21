import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "outputs" / "phase2" / "dwbbr_bdd100k" / "results.csv"
DWBBR = ROOT / "outputs" / "phase2" / "dwbbr_bdd100k" / "dwbbr_metrics.csv"

rows = list(csv.DictReader(CSV.open()))
best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
ep50 = next(r for r in rows if r["epoch"] == "50")

print("=== Epoch 50 (results.csv) ===")
for k, v in ep50.items():
    print(f"  {k}: {v}")

print(f"\n=== Best mAP50-95 @ epoch {best['epoch']} ===")
for k, v in best.items():
    print(f"  {k}: {v}")

print("\n=== DWBBR metrics epoch 50 ===")
drows = list(csv.DictReader(DWBBR.open()))
dep50 = next(r for r in drows if r["epoch"] == "50")
for k, v in dep50.items():
    print(f"  {k}: {v}")
