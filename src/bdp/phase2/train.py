"""
Phase 2 training entry point — DWBBR on BDD100K.

Augmentation settings deliberately conservative to prevent box removal:
  mosaic=0.0    — required: mosaic would merge 4 images, invalidating
                  the 1-to-1 demographics-file ↔ GT-instance correspondence.
  translate=0.0 — no translation; boxes near edges would otherwise be cropped.
  scale=0.0     — no random scaling; same reason.
  flipud=0.0    — no vertical flip (rare augmentation, skip for simplicity).
  fliplr=0.5    — horizontal flip is safe; it preserves N instances.
  degrees=0.0, shear=0.0, perspective=0.0 — all zero → RandomPerspective is identity.

Color augmentation (hsv_*) is retained: it does not affect boxes.

Usage:
  python -m bdp.phase2.train               # full training run
  python -m bdp.phase2.train --dry_run     # 2 epochs on 32 images (smoke test)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.utils.io_utils import load_config, set_seeds
from bdp.phase2.trainer import DWBBRTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true",
                        help="2 epochs, 32 images — smoke test only")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    set_seeds(cfg["project"]["seed"])
    p2 = cfg["phase2"]

    dataset_yaml = str(PROJECT_ROOT / "artifact" / "phase2" / "bdd100k.yaml")

    overrides = {
        # Model and data
        "model":   "yolov8n.pt",
        "data":    dataset_yaml,
        "task":    "detect",
        "project": str(PROJECT_ROOT / "outputs" / "phase2"),
        "name":    "dwbbr_bdd100k_dry" if args.dry_run else "dwbbr_bdd100k",

        # Training
        "epochs":      2      if args.dry_run else p2["epochs"],
        "imgsz":       p2["img_size"],
        "batch":       p2["batch_size"],
        "device":      0,
        "workers":     0,     # 0 is safer on Windows
        "seed":        cfg["project"]["seed"],

        # Learning rate
        "lr0":         p2["lr0"],
        "lrf":         0.01,  # final LR = lr0 * lrf
        "warmup_epochs": 3.0,

        # ---- Augmentation: no box-removing transforms ----
        "mosaic":      0.0,
        "mixup":       0.0,
        "copy_paste":  0.0,
        "degrees":     0.0,
        "translate":   0.0,
        "scale":       0.0,
        "shear":       0.0,
        "perspective": 0.0,
        "flipud":      0.0,
        "fliplr":      0.5,
        "hsv_h":       0.015,
        "hsv_s":       0.7,
        "hsv_v":       0.4,

        # Misc
        "cache":       False,
        "pretrained":  True,
        "verbose":     True,
        "exist_ok":    True,
        "fraction":    0.02 if args.dry_run else 1.0,  # 2% ≈ 34 images for smoke test
    }

    trainer = DWBBRTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
