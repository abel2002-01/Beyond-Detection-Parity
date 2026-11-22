"""
Multi-seed runner — Fix 4 (Option A).

WARNING: do not use main() to reproduce the paper. It trains all six models one
after another in ONE Python process, and every run after the first starts from
a different state even with the same seed, so its seed labels cannot be
reproduced. Use src/bdp/phase2/fresh_multiseed.py (one process per run).
This module is kept for its helpers (_base_overrides, eval_gender_gap).

Trains baseline + DWBBR for each seed in SEEDS, then evaluates per-group
val CIoU for every run and prints a summary table.

All hyperparameters are identical to the original single-seed run.
Outputs land in:
  outputs/phase2/baseline_seed{seed}/
  outputs/phase2/dwbbr_seed{seed}/

Usage:
  python -m bdp.phase2.multiseed_runner
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from bdp.utils.io_utils import load_config, set_seeds
from bdp.phase2.trainer import DWBBRTrainer
from bdp.phase3.evaluate_per_group_iou import (
    evaluate_model, VAL_IMAGES, VAL_LABELS, VAL_DEMOG,
    mean_ci, MISSING,
)

# ── Configuration ──────────────────────────────────────────────────────────────
SEEDS = [42, 123, 7]

DATASET_YAML = str(PROJECT_ROOT / "artifact" / "phase2" / "bdd100k.yaml")
OUT_BASE     = PROJECT_ROOT / "outputs" / "phase2"
OUT_RESULTS  = PROJECT_ROOT / "outputs" / "phase2" / "multiseed_results.csv"

GENDER_LABELS = {0: "male", 1: "female"}
AGE_LABELS    = {0: "adult", 1: "child"}


# ── Training helpers ───────────────────────────────────────────────────────────

def _base_overrides(seed: int, name: str, cfg: dict) -> dict:
    p2 = cfg["phase2"]
    return {
        "model":         "yolov8n.pt",
        "data":          DATASET_YAML,
        "task":          "detect",
        "project":       str(OUT_BASE),
        "name":          name,
        "epochs":        p2["epochs"],
        "imgsz":         p2["img_size"],
        "batch":         p2["batch_size"],
        "device":        0,
        "workers":       0,
        "seed":          seed,
        "lr0":           p2["lr0"],
        "lrf":           0.01,
        "warmup_epochs": 3.0,
        # Augmentation lock — identical to original runs
        "mosaic":        0.0,
        "mixup":         0.0,
        "copy_paste":    0.0,
        "degrees":       0.0,
        "translate":     0.0,
        "scale":         0.0,
        "shear":         0.0,
        "perspective":   0.0,
        "flipud":        0.0,
        "fliplr":        0.5,
        "hsv_h":         0.015,
        "hsv_s":         0.7,
        "hsv_v":         0.4,
        "cache":         False,
        "pretrained":    True,
        "verbose":       True,
        "exist_ok":      True,
        "fraction":      1.0,
    }


def train_baseline(seed: int, cfg: dict) -> Path:
    name = f"baseline_seed{seed}"
    print(f"\n{'='*70}")
    print(f"  BASELINE  seed={seed}  →  {name}")
    print(f"{'='*70}")
    set_seeds(seed)
    overrides = _base_overrides(seed, name, cfg)
    trainer = DetectionTrainer(overrides=overrides)
    trainer.train()
    best = OUT_BASE / name / "weights" / "best.pt"
    print(f"  Checkpoint: {best}")
    return best


def train_dwbbr(seed: int, cfg: dict) -> Path:
    name = f"dwbbr_seed{seed}"
    print(f"\n{'='*70}")
    print(f"  DWBBR     seed={seed}  →  {name}")
    print(f"{'='*70}")
    set_seeds(seed)
    overrides = _base_overrides(seed, name, cfg)
    trainer = DWBBRTrainer(overrides=overrides)
    trainer.train()
    best = OUT_BASE / name / "weights" / "best.pt"
    print(f"  Checkpoint: {best}")
    return best


# ── Evaluation helper ──────────────────────────────────────────────────────────

def eval_gender_gap(model_name: str, ckpt_path: Path) -> dict:
    """
    Run phase3-style inference on val set; return per-group mean CIoU and
    female-male gap in pp.
    """
    records = evaluate_model(model_name, ckpt_path)

    ious: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        g = rec["gender_code"]
        a = rec["age_code"]
        ciou = rec["ciou"]
        if g != MISSING:
            ious[f"gender_{GENDER_LABELS[g]}"].append(ciou)
        if a != MISSING:
            ious[f"age_{AGE_LABELS[a]}"].append(ciou)

    male_m,   *_ = mean_ci(ious["gender_male"])
    female_m, *_ = mean_ci(ious["gender_female"])
    gap_pp = (female_m - male_m) * 100.0

    return {
        "male_ciou":   male_m,
        "female_ciou": female_m,
        "gap_pp":      gap_pp,
        "n_male":      len(ious["gender_male"]),
        "n_female":    len(ious["gender_female"]),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")

    results: list[dict] = []   # one row per (seed, model)

    for seed in SEEDS:
        # --- Baseline ---
        bl_ckpt = train_baseline(seed, cfg)
        bl_eval = eval_gender_gap(f"baseline_s{seed}", bl_ckpt)
        results.append({"seed": seed, "model": "baseline", **bl_eval})

        # --- DWBBR ---
        dw_ckpt = train_dwbbr(seed, cfg)
        dw_eval = eval_gender_gap(f"dwbbr_s{seed}", dw_ckpt)
        results.append({"seed": seed, "model": "dwbbr", **dw_eval})

        # Print seed-level comparison as we go
        bl_gap = bl_eval["gap_pp"]
        dw_gap = dw_eval["gap_pp"]
        direction = "WIDER" if abs(dw_gap) > abs(bl_gap) else "narrower"
        print(f"\n  Seed {seed} interim: BL gap={bl_gap:+.2f} pp  "
              f"DW gap={dw_gap:+.2f} pp  → {direction}")

    # ── Save raw results ──────────────────────────────────────────────────────
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["seed", "model", "male_ciou", "female_ciou",
                  "gap_pp", "n_male", "n_female"]
    with OUT_RESULTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)
    print(f"\nRaw results saved → {OUT_RESULTS}")

    # ── Summary table ─────────────────────────────────────────────────────────
    bl_rows = [r for r in results if r["model"] == "baseline"]
    dw_rows = [r for r in results if r["model"] == "dwbbr"]

    bl_gaps = np.array([r["gap_pp"] for r in bl_rows])
    dw_gaps = np.array([r["gap_pp"] for r in dw_rows])

    SEP = "=" * 72
    print(f"\n\n{SEP}")
    print("  MULTI-SEED RESULTS — female minus male val CIoU gap (pp)")
    print(SEP)
    hdr = f"  {'Seed':>6}  {'BL gap (pp)':>12}  {'DW gap (pp)':>12}  {'Direction':>10}"
    print(hdr)
    print("  " + "-" * 68)

    for bl, dw in zip(bl_rows, dw_rows):
        assert bl["seed"] == dw["seed"]
        seed     = bl["seed"]
        bl_gap   = bl["gap_pp"]
        dw_gap   = dw["gap_pp"]
        # Gap widened if |DW gap| > |BL gap|
        direction = "WIDER" if abs(dw_gap) > abs(bl_gap) else "narrower"
        print(f"  {seed:>6}  {bl_gap:>+12.2f}  {dw_gap:>+12.2f}  {direction:>10}")

    print("  " + "-" * 68)
    print(f"  {'mean':>6}  {bl_gaps.mean():>+12.2f}  {dw_gaps.mean():>+12.2f}")
    print(f"  {'std':>6}  {bl_gaps.std(ddof=1):>12.2f}  {dw_gaps.std(ddof=1):>12.2f}")
    print(SEP)
    print()


if __name__ == "__main__":
    main()
