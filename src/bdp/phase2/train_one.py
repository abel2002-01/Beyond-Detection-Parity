"""
Train one baseline or DWBBR model in its own Python process.

Why a separate process: when several trainings run one after another in the
same process (as in multiseed_runner.py), every run after the first starts
from a different state even with the same seed, so its seed label cannot be
reproduced. A fresh process per run makes each seed reproducible.

Settings are identical to multiseed_runner._base_overrides.

Usage (by file path, so this project's src/ is imported):
  python src/bdp/phase2/train_one.py --model dwbbr --seed 123 --name dwbbr_seed123_fresh
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ultralytics.models.yolo.detect import DetectionTrainer

from bdp.phase2.multiseed_runner import _base_overrides
from bdp.phase2.trainer import DWBBRTrainer
from bdp.utils.io_utils import load_config, set_seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "dwbbr"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--name", required=True, help="output folder under outputs/phase2/")
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    set_seeds(args.seed)
    overrides = _base_overrides(args.seed, args.name, cfg)
    trainer_cls = DWBBRTrainer if args.model == "dwbbr" else DetectionTrainer
    trainer_cls(overrides=overrides).train()


if __name__ == "__main__":
    main()
