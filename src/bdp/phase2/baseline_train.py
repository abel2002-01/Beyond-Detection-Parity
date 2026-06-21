"""
Phase 2 baseline training entry point — stock YOLOv8n, no DWBBR.

Identical hyperparameters to bdp.phase2.train (DWBBRTrainer run) except:
  - Uses ultralytics DetectionTrainer directly (uniform weights throughout)
  - Output name: baseline_bdd100k

Run:
  python -m bdp.phase2.baseline_train
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ultralytics.models.yolo.detect import DetectionTrainer

from bdp.utils.io_utils import load_config, set_seeds


def main() -> None:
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
        "name":    "baseline_bdd100k",

        # Training — identical to DWBBR run
        "epochs":        p2["epochs"],
        "imgsz":         p2["img_size"],
        "batch":         p2["batch_size"],
        "device":        0,
        "workers":       0,
        "seed":          cfg["project"]["seed"],

        # Learning rate — identical
        "lr0":           p2["lr0"],
        "lrf":           0.01,
        "warmup_epochs": 3.0,

        # Augmentation — identical lock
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

        # Misc — identical
        "cache":         False,
        "pretrained":    True,
        "verbose":       True,
        "exist_ok":      True,
        "fraction":      1.0,
    }

    trainer = DetectionTrainer(overrides=overrides)
    trainer.train()


if __name__ == "__main__":
    main()
