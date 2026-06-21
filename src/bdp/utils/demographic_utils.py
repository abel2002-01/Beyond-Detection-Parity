"""
Loading and parsing Li et al. (2025) demographic label files.

GT format  (per line): demographic  x_min  y_min  x_max  y_max
DT format  (per line): confidence   x_min  y_min  x_max  y_max

File layout inside overall/RQ1_overall/:
  GT/{dataset}/{demographic_axis}/{image_id}.txt
  DT/{dataset}/{detector}/results_{fold}/{image_id}.txt

Outputs DataFrames, not raw arrays — all downstream analysis uses pandas
groupby/merge, so keeping data in tabular form avoids repeated reshaping.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd
from loguru import logger

from bdp.utils.iou_utils import compute_iou_matrix, match_detections

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEMOGRAPHIC_AXES: dict[str, dict[int, str]] = {
    "gender": {0: "male",  1: "female"},
    "age":    {0: "adult", 1: "child"},
    "skin":   {0: "light", 1: "dark"},
}

# Actual on-disk directory names from Li et al. zip (eurocity_*, not ecp_*)
DATASETS = ["bdd100k", "citypersons", "eurocity_day", "eurocity_night"]

DETECTORS = [
    "yolox", "retinanet", "faster_rcnn", "cascade_rcnn",
    "alfnet", "prnet", "csp", "mgan",
]

# Only BDD100K carries skin-tone labels
SKIN_DATASETS = {"bdd100k"}


# ---------------------------------------------------------------------------
# Single-file loaders
# ---------------------------------------------------------------------------

def load_gt_file(path: Path) -> pd.DataFrame:
    """
    Load one GT label file.

    Returns DataFrame with columns [demographic, x1, y1, x2, y2].
    Returns an empty DataFrame on missing or malformed files — never raises.
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["demographic", "x1", "y1", "x2", "y2"])
    try:
        df = pd.read_csv(
            path, sep=r"\s+", header=None,
            names=["demographic", "x1", "y1", "x2", "y2"],
            dtype={"demographic": int, "x1": float, "y1": float, "x2": float, "y2": float},
        ).dropna()
        return df.reset_index(drop=True)
    except Exception as exc:
        logger.warning(f"GT load failed {path}: {exc}")
        return pd.DataFrame(columns=["demographic", "x1", "y1", "x2", "y2"])


def load_dt_file(path: Path) -> pd.DataFrame:
    """
    Load one DT (detection output) label file.

    Returns DataFrame with columns [confidence, x1, y1, x2, y2].
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["confidence", "x1", "y1", "x2", "y2"])
    try:
        df = pd.read_csv(
            path, sep=r"\s+", header=None,
            names=["confidence", "x1", "y1", "x2", "y2"],
            dtype=float,
        ).dropna()
        return df.reset_index(drop=True)
    except Exception as exc:
        logger.warning(f"DT load failed {path}: {exc}")
        return pd.DataFrame(columns=["confidence", "x1", "y1", "x2", "y2"])


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def gt_dir(overall_dir: Path, dataset: str, demographic: str) -> Path:
    return Path(overall_dir) / "RQ1_overall" / "GT" / dataset / demographic


def dt_dir(overall_dir: Path, dataset: str, detector: str, fold: int) -> Path:
    return Path(overall_dir) / "RQ1_overall" / "DT" / dataset / detector / f"results_{fold}"


def list_image_ids(directory: Path) -> List[str]:
    """Sorted list of image ID stems from a label directory."""
    return sorted(p.stem for p in Path(directory).glob("*.txt"))


# ---------------------------------------------------------------------------
# Full-dataset loader
# ---------------------------------------------------------------------------

def load_matched_pairs(
    overall_dir: Path,
    dataset: str,
    demographic: str,
    detector: str,
    folds: Optional[List[int]] = None,
    iou_thresh: float = 0.5,
    dry_run_n: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load GT + DT labels for an entire dataset and return matched pairs.

    Only detected instances (IoU ≥ iou_thresh) are returned.
    Missed detections are excluded — Phase 1 conditions on detection.

    Args:
        overall_dir:  path to the extracted overall/ directory
        dataset:      one of DATASETS
        demographic:  one of DEMOGRAPHIC_AXES keys
        detector:     one of DETECTORS
        folds:        list of fold indices to aggregate; default [0..9]
        iou_thresh:   matching threshold
        dry_run_n:    if set, limit to first N image IDs (for pipeline testing)

    Returns:
        DataFrame with columns:
            image_id, fold, demographic, group_label,
            gt_x1, gt_y1, gt_x2, gt_y2, gt_height, gt_area,
            dt_confidence, dt_x1, dt_y1, dt_x2, dt_y2,
            iou
    """
    if folds is None:
        folds = list(range(10))

    gdir = gt_dir(overall_dir, dataset, demographic)
    image_ids = list_image_ids(gdir)

    if not image_ids:
        raise FileNotFoundError(
            f"No GT label files found in {gdir}.\n"
            "Have you extracted overall-001.zip? Expected path:\n"
            f"  {gdir}"
        )

    if dry_run_n is not None:
        image_ids = image_ids[:dry_run_n]
        logger.info(f"[dry_run] using {len(image_ids)} images")

    label_map = DEMOGRAPHIC_AXES[demographic]
    records: list[dict] = []
    skipped_images = 0

    for fold in folds:
        ddir = dt_dir(overall_dir, dataset, detector, fold)
        fold_images_matched = 0

        for image_id in image_ids:
            gt_df = load_gt_file(gdir / f"{image_id}.txt")
            dt_df = load_dt_file(ddir / f"{image_id}.txt")

            if gt_df.empty or dt_df.empty:
                skipped_images += 1
                continue

            gt_boxes = gt_df[["x1", "y1", "x2", "y2"]].values
            dt_boxes = dt_df[["x1", "y1", "x2", "y2"]].values
            dt_scores = dt_df["confidence"].values

            gt_matched_dt, _, _ = match_detections(
                gt_boxes, dt_boxes, dt_scores, iou_thresh=iou_thresh
            )

            for gt_idx, dt_idx in enumerate(gt_matched_dt):
                if dt_idx == -1:
                    continue  # miss — excluded from localization analysis

                gt_row = gt_df.iloc[gt_idx]
                dt_row = dt_df.iloc[dt_idx]

                gt_box = gt_row[["x1", "y1", "x2", "y2"]].values.astype(float)
                dt_box = dt_row[["x1", "y1", "x2", "y2"]].values.astype(float)

                from bdp.utils.iou_utils import compute_iou
                iou_val = compute_iou(gt_box, dt_box)

                records.append({
                    "image_id":      image_id,
                    "fold":          fold,
                    "demographic":   int(gt_row["demographic"]),
                    "group_label":   label_map[int(gt_row["demographic"])],
                    "gt_x1":         gt_box[0],
                    "gt_y1":         gt_box[1],
                    "gt_x2":         gt_box[2],
                    "gt_y2":         gt_box[3],
                    "gt_height":     float(gt_box[3] - gt_box[1]),
                    "gt_area":       float((gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])),
                    "dt_confidence": float(dt_row["confidence"]),
                    "dt_x1":         dt_box[0],
                    "dt_y1":         dt_box[1],
                    "dt_x2":         dt_box[2],
                    "dt_y2":         dt_box[3],
                    "iou":           iou_val,
                })

            fold_images_matched += 1

        logger.info(
            f"fold={fold} | matched images: {fold_images_matched} / {len(image_ids)}"
        )

    if skipped_images > 0:
        logger.warning(f"{skipped_images} image/fold combos had empty GT or DT — skipped")

    if not records:
        logger.error("No matched pairs found. Check directory paths and fold contents.")
        return pd.DataFrame()

    return pd.DataFrame(records)
