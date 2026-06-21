"""
File I/O, result persistence, and reproducibility utilities.

Every experiment writes to a timestamped directory containing:
  results.csv / results.json  — main output
  params.json                 — all parameters used
  environment.txt             — pip freeze snapshot
  git_hash.txt                — commit hash (or "not a git repo")

This makes it trivial to trace any result back to the exact code and
configuration that produced it.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seeds(seed: int = 42) -> None:
    """
    Set all random seeds for full reproducibility.

    Covers: Python random, NumPy, PyTorch (CPU + CUDA) if installed.
    Also sets PYTHONHASHSEED to prevent hash randomisation across runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            # benchmark=False trades speed for determinism — correct for research
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load a YAML config file and return it as a plain dict."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------

def make_output_dir(base_dir: Path, prefix: str) -> Path:
    """
    Create and return a timestamped output directory.

    Example: make_output_dir(outputs/, "phase1_iou_gap")
             → outputs/phase1_iou_gap_20260520_143022/
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(base_dir) / f"{prefix}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------

def save_results(
    df: pd.DataFrame,
    out_dir: Path,
    prefix: str = "results",
    params: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Write results to CSV + JSON, and optionally a params manifest.

    Args:
        df:      DataFrame of results
        out_dir: target directory (created if absent)
        prefix:  filename stem
        params:  dict of experiment parameters to record alongside results
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / f"{prefix}.csv", index=False)
    df.to_json(out_dir / f"{prefix}.json", orient="records", indent=2)

    if params is not None:
        with open(out_dir / f"{prefix}_params.json", "w", encoding="utf-8") as fh:
            json.dump(params, fh, indent=2, default=str)


def write_environment_manifest(out_dir: Path) -> None:
    """
    Write pip freeze + git hash to out_dir.

    Called once at the start of every experiment so outputs are self-contained.
    Silently skips the git step if not inside a repository.
    """
    out_dir = Path(out_dir)

    try:
        result = subprocess.run(
            ["pip", "freeze"], capture_output=True, text=True, check=True
        )
        (out_dir / "environment.txt").write_text(result.stdout, encoding="utf-8")
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        (out_dir / "git_hash.txt").write_text(result.stdout.strip(), encoding="utf-8")
    except Exception:
        (out_dir / "git_hash.txt").write_text("not a git repository", encoding="utf-8")
