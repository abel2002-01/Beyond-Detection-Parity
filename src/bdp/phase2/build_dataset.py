"""
Phase 2 dataset builder — Li et al. GT labels → YOLO training format.

For each image:
  1. Load gender and age GT files (absolute-pixel x_min y_min x_max y_max).
  2. Cross-axis greedy IoU match at threshold=0.5 (descending IoU order).
     Canonical coordinates: gender box. Missing axis gets code -1 (→ neutral weight).
  3. Convert to YOLO format: class=0, cx/cy/w/h normalised by image dims.
  4. Write paired label + demographic metadata files (same line order, same count).
  5. Hardlink images; fall back to copy on OSError.

Outputs (artifact/phase2_dry/ for --dry_run, artifact/phase2/ for full):
  {dataset}/images/{train,val}/
  {dataset}/labels/{train,val}/         ← YOLO .txt  (0 cx cy w h per line)
  {dataset}/demographics/{train,val}/   ← meta .txt  (gender_code age_code per line)
  {dataset}/split.json
  {dataset}/conversion_stats.json

Usage:
  python -m bdp.phase2.build_dataset --dry_run          # 10 images, print stats
  python -m bdp.phase2.build_dataset                    # full BDD100K
  python -m bdp.phase2.build_dataset --datasets all     # all 4 datasets (ablation)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.utils.demographic_utils import gt_dir, list_image_ids, load_gt_file
from bdp.utils.io_utils import load_config, set_seeds
from bdp.utils.iou_utils import compute_iou_matrix
from bdp.utils.logging_utils import setup_logging

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_DIMS: Dict[str, Tuple[int, int]] = {
    "bdd100k":        (1280, 720),
    "citypersons":    (2048, 1024),
    "eurocity_day":   (1920, 1024),
    "eurocity_night": (1920, 1024),
}

GENDER_LABELS = {0: "male", 1: "female"}
AGE_LABELS    = {0: "adult", 1: "child"}
MISSING       = -1   # demographic code when axis not annotated for this instance

CROSS_AXIS_IOU_THRESH = 0.5


# ---------------------------------------------------------------------------
# Data record
# ---------------------------------------------------------------------------

class InstanceRecord(NamedTuple):
    yolo_line:   str            # "0 cx cy w h"
    gender_code: int            # 0, 1, or MISSING
    age_code:    int            # 0, 1, or MISSING
    match_iou:   Optional[float]  # gender↔age IoU for matched pairs, None otherwise


# ---------------------------------------------------------------------------
# Cross-axis IoU matching
# ---------------------------------------------------------------------------

def match_cross_axis(
    gender_df,
    age_df,
    iou_thresh: float = CROSS_AXIS_IOU_THRESH,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    Greedy IoU match between gender GT boxes and age GT boxes.

    Returns:
        matched:          [(gender_idx, age_idx, iou), ...]  sorted by descending IoU
        unmatched_gender: [gender_idx, ...]  no age partner found
        unmatched_age:    [age_idx, ...]     no gender partner found
    """
    n_g = len(gender_df)
    n_a = len(age_df)

    if n_g == 0 or n_a == 0:
        return [], list(range(n_g)), list(range(n_a))

    g_coords = gender_df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    a_coords = age_df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    iou_mat  = compute_iou_matrix(g_coords, a_coords)  # (n_g, n_a)

    # All (iou, gi, ai) pairs sorted descending
    pairs = sorted(
        [(iou_mat[gi, ai], gi, ai)
         for gi in range(n_g)
         for ai in range(n_a)],
        reverse=True,
    )

    matched:   List[Tuple[int, int, float]] = []
    used_g: set = set()
    used_a: set = set()

    for iou_val, gi, ai in pairs:
        if iou_val < iou_thresh:
            break
        if gi in used_g or ai in used_a:
            continue
        matched.append((gi, ai, float(iou_val)))
        used_g.add(gi)
        used_a.add(ai)

    unmatched_gender = [i for i in range(n_g) if i not in used_g]
    unmatched_age    = [i for i in range(n_a) if i not in used_a]
    return matched, unmatched_gender, unmatched_age


# ---------------------------------------------------------------------------
# YOLO coordinate conversion
# ---------------------------------------------------------------------------

def box_to_yolo(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> str:
    cx = float(np.clip((x1 + x2) / (2 * W), 0.0, 1.0))
    cy = float(np.clip((y1 + y2) / (2 * H), 0.0, 1.0))
    w  = float(np.clip((x2 - x1) / W,       0.0, 1.0))
    h  = float(np.clip((y2 - y1) / H,       0.0, 1.0))
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def has_oob(yolo_line: str) -> bool:
    """True if any coordinate was outside [0,1] before clamping."""
    parts = yolo_line.split()
    vals  = [float(v) for v in parts[1:]]
    # After clamping we can't detect the violation from the string alone;
    # caller checks raw coords before conversion.
    return False  # violations are caught at source; see process_image


_COORD_TOLERANCE_PX = 1.0  # allow 1-px overshoot from annotation tool rounding

def coords_in_bounds(x1, y1, x2, y2, W, H) -> bool:
    return (
        x1 >= -_COORD_TOLERANCE_PX
        and y1 >= -_COORD_TOLERANCE_PX
        and x2 <= W + _COORD_TOLERANCE_PX
        and y2 <= H + _COORD_TOLERANCE_PX
        and x1 < x2
        and y1 < y2
    )


# ---------------------------------------------------------------------------
# Single-image processor
# ---------------------------------------------------------------------------

def process_image(
    image_id: str,
    dataset: str,
    labels_dir: Path,
) -> Tuple[List[InstanceRecord], int]:
    """
    Process one image.

    Returns:
        records:     list of InstanceRecord (one per instance)
        n_oob:       number of boxes with coordinates outside image bounds
    """
    W, H = DATASET_DIMS[dataset]

    gender_df = load_gt_file(gt_dir(labels_dir, dataset, "gender") / f"{image_id}.txt")
    age_df    = load_gt_file(gt_dir(labels_dir, dataset, "age")    / f"{image_id}.txt")

    matched, unmatched_g, unmatched_a = match_cross_axis(gender_df, age_df)

    records: List[InstanceRecord] = []
    n_oob = 0

    def make_record(row, gender_code, age_code, match_iou):
        nonlocal n_oob
        x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
        if not coords_in_bounds(x1, y1, x2, y2, W, H):
            n_oob += 1
        return InstanceRecord(
            yolo_line   = box_to_yolo(x1, y1, x2, y2, W, H),
            gender_code = gender_code,
            age_code    = age_code,
            match_iou   = match_iou,
        )

    for gi, ai, iou_val in matched:
        records.append(make_record(
            gender_df.iloc[gi],
            int(gender_df.iloc[gi]["demographic"]),
            int(age_df.iloc[ai]["demographic"]),
            iou_val,
        ))

    for gi in unmatched_g:
        records.append(make_record(
            gender_df.iloc[gi],
            int(gender_df.iloc[gi]["demographic"]),
            MISSING,
            None,
        ))

    for ai in unmatched_a:
        records.append(make_record(
            age_df.iloc[ai],
            MISSING,
            int(age_df.iloc[ai]["demographic"]),
            None,
        ))

    return records, n_oob


# ---------------------------------------------------------------------------
# Image linking
# ---------------------------------------------------------------------------

def find_image_path(images_dir: Path, dataset: str, image_id: str) -> Optional[Path]:
    for ext in ("jpg", "jpeg", "png"):
        for prefix in (dataset, ""):
            p = images_dir / prefix / f"{image_id}.{ext}" if prefix else images_dir / f"{image_id}.{ext}"
            if p.exists():
                return p
    return None


def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


# ---------------------------------------------------------------------------
# Train/val stratified split (no sklearn dependency)
# ---------------------------------------------------------------------------

def stratified_split(
    image_ids: List[str],
    strat_keys: List[str],
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[str]] = defaultdict(list)
    for iid, key in zip(image_ids, strat_keys):
        groups[key].append(iid)

    train_ids: List[str] = []
    val_ids:   List[str] = []
    for ids in groups.values():
        arr = np.array(ids)
        rng.shuffle(arr)
        n_val = max(1, round(len(arr) * test_size)) if len(arr) >= 2 else 0
        val_ids.extend(arr[:n_val].tolist())
        train_ids.extend(arr[n_val:].tolist())

    return sorted(train_ids), sorted(val_ids)


def stratify_key(records: List[InstanceRecord]) -> str:
    has_female = any(r.gender_code == 1 for r in records)
    has_child  = any(r.age_code    == 1 for r in records)
    return f"f{int(has_female)}_c{int(has_child)}"


# ---------------------------------------------------------------------------
# Dataset runner
# ---------------------------------------------------------------------------

def run_dataset(
    dataset: str,
    labels_dir: Path,
    images_dir: Path,
    out_base: Path,
    dry_run: bool,
    dry_run_n: int,
    seed: int,
) -> Dict:
    out_dir = out_base / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    gender_ids = set(list_image_ids(gt_dir(labels_dir, dataset, "gender")))
    age_ids    = set(list_image_ids(gt_dir(labels_dir, dataset, "age")))
    image_ids  = sorted(gender_ids & age_ids)

    logger.info(
        f"{dataset}: {len(gender_ids)} gender IDs, {len(age_ids)} age IDs, "
        f"{len(image_ids)} intersection"
    )

    if dry_run:
        image_ids = image_ids[:dry_run_n]
        logger.info(f"  DRY RUN: capped to {len(image_ids)} images")

    # -- Process images -------------------------------------------------------
    records_by_id: Dict[str, List[InstanceRecord]] = {}
    total_oob = 0
    for iid in tqdm(image_ids, desc=f"Matching {dataset}", unit="img"):
        recs, n_oob = process_image(iid, dataset, labels_dir)
        records_by_id[iid] = recs
        total_oob += n_oob

    # -- Train / val split ----------------------------------------------------
    strat_keys = [stratify_key(records_by_id[iid]) for iid in image_ids]
    if len(image_ids) >= 5:
        train_ids, val_ids = stratified_split(image_ids, strat_keys, test_size=0.2, seed=seed)
    else:
        train_ids, val_ids = image_ids, []

    logger.info(f"  Split: {len(train_ids)} train, {len(val_ids)} val")

    # -- Write files + collect stats ------------------------------------------
    match_ious: List[float] = []

    stats: Dict = {
        "dataset":            dataset,
        "dry_run":            dry_run,
        "n_images_processed": len(image_ids),
        "n_train":            len(train_ids),
        "n_val":              len(val_ids),
        "n_boxes_total":      0,
        "n_fully_labeled":    0,
        "n_gender_only":      0,
        "n_age_only":         0,
        "n_oob_coords":       total_oob,
        "link_mode":          {"hardlink": 0, "copy": 0, "exists": 0, "missing": 0},
        "line_count_parity":  {"passed": True, "mismatches": []},
        "coordinate_bounds":  {"passed": total_oob == 0, "n_violations": total_oob,
                               "note": "1-px tolerance applied; YOLO values are clipped correctly"},
        "gender_distribution": {
            "train": {"male": 0, "female": 0, "unknown": 0},
            "val":   {"male": 0, "female": 0, "unknown": 0},
        },
        "age_distribution": {
            "train": {"adult": 0, "child": 0, "unknown": 0},
            "val":   {"adult": 0, "child": 0, "unknown": 0},
        },
    }

    for split, ids in [("train", train_ids), ("val", val_ids)]:
        lbl_dir  = out_dir / "labels"       / split
        meta_dir = out_dir / "demographics" / split
        img_dir  = out_dir / "images"       / split
        for d in (lbl_dir, meta_dir, img_dir):
            d.mkdir(parents=True, exist_ok=True)

        for iid in ids:
            recs = records_by_id[iid]

            # Collect match IoUs for stats
            match_ious.extend(r.match_iou for r in recs if r.match_iou is not None)

            # Count instance categories
            stats["n_boxes_total"] += len(recs)
            for r in recs:
                if r.gender_code != MISSING and r.age_code != MISSING:
                    stats["n_fully_labeled"] += 1
                elif r.gender_code != MISSING:
                    stats["n_gender_only"] += 1
                else:
                    stats["n_age_only"] += 1

                g_lbl = GENDER_LABELS.get(r.gender_code, "unknown")
                a_lbl = AGE_LABELS.get(r.age_code, "unknown")
                stats["gender_distribution"][split][g_lbl] += 1
                stats["age_distribution"][split][a_lbl]    += 1

            # Write YOLO label file
            lbl_path  = lbl_dir  / f"{iid}.txt"
            meta_path = meta_dir / f"{iid}.txt"
            lbl_path.write_text(
                "\n".join(r.yolo_line for r in recs) + ("\n" if recs else "")
            )
            meta_path.write_text(
                "\n".join(f"{r.gender_code} {r.age_code}" for r in recs)
                + ("\n" if recs else "")
            )

            # Line count parity check
            n_lbl  = len([l for l in lbl_path.read_text().splitlines()  if l.strip()])
            n_meta = len([l for l in meta_path.read_text().splitlines() if l.strip()])
            if n_lbl != n_meta:
                stats["line_count_parity"]["passed"] = False
                stats["line_count_parity"]["mismatches"].append(
                    {"image_id": iid, "n_label": n_lbl, "n_meta": n_meta}
                )

            # Image link
            src = find_image_path(images_dir, dataset, iid)
            if src is None:
                stats["link_mode"]["missing"] += 1
            else:
                mode = link_or_copy(src, img_dir / src.name)
                stats["link_mode"][mode] += 1

    # -- Match IoU distribution -----------------------------------------------
    if match_ious:
        arr = np.array(match_ious)
        stats["match_iou_stats"] = {
            "n_matched_pairs": int(len(arr)),
            "median":          float(np.median(arr)),
            "mean":            float(np.mean(arr)),
            "p5":              float(np.percentile(arr, 5)),
            "p95":             float(np.percentile(arr, 95)),
            "min":             float(np.min(arr)),
            "max":             float(np.max(arr)),
        }
    else:
        stats["match_iou_stats"] = {"n_matched_pairs": 0}

    # -- Save manifests -------------------------------------------------------
    (out_dir / "split.json").write_text(
        json.dumps({"dataset": dataset, "dry_run": dry_run,
                    "train": train_ids, "val": val_ids}, indent=2)
    )
    (out_dir / "conversion_stats.json").write_text(json.dumps(stats, indent=2))

    return stats


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_stats(stats: Dict) -> None:
    ds = stats["dataset"]
    pad = 42

    logger.info(f"\n{'=' * 60}")
    logger.info(f"  Conversion stats: {ds}  (dry_run={stats['dry_run']})")
    logger.info(f"{'=' * 60}")

    logger.info(
        f"  {'Images processed':<{pad}}: {stats['n_images_processed']}  "
        f"({stats['n_train']} train / {stats['n_val']} val)"
    )
    logger.info(f"  {'Boxes total':<{pad}}: {stats['n_boxes_total']}")
    logger.info(f"  {'  Fully labeled (gender + age)':<{pad}}: {stats['n_fully_labeled']}")
    logger.info(f"  {'  Gender-only (age=−1)':<{pad}}: {stats['n_gender_only']}")
    logger.info(f"  {'  Age-only    (gender=−1)':<{pad}}: {stats['n_age_only']}")

    ms = stats["match_iou_stats"]
    if ms["n_matched_pairs"] > 0:
        logger.info(
            f"  {'Match IoU (gender↔age pairs)':<{pad}}: "
            f"n={ms['n_matched_pairs']}  "
            f"median={ms['median']:.4f}  mean={ms['mean']:.4f}  "
            f"p5={ms['p5']:.4f}  p95={ms['p95']:.4f}  "
            f"min={ms['min']:.4f}  max={ms['max']:.4f}"
        )
    else:
        logger.info(f"  {'Match IoU':<{pad}}: no matched pairs")

    parity = stats["line_count_parity"]
    parity_str = "PASS" if parity["passed"] else f"FAIL ({len(parity['mismatches'])} mismatches)"
    logger.info(f"  {'Line count parity (label == meta)':<{pad}}: {parity_str}")
    if not parity["passed"]:
        for m in parity["mismatches"][:5]:
            logger.error(f"    {m['image_id']}: label={m['n_label']} meta={m['n_meta']}")

    bounds = stats["coordinate_bounds"]
    bounds_str = "PASS" if bounds["passed"] else f"FAIL ({bounds['n_violations']} violations)"
    logger.info(f"  {'Coordinate bounds [0,1]':<{pad}}: {bounds_str}")

    for split in ("train", "val"):
        gd = stats["gender_distribution"][split]
        ad = stats["age_distribution"][split]
        n  = gd["male"] + gd["female"] + gd["unknown"]
        if n == 0:
            continue
        female_pct = 100 * gd["female"] / n if n else 0
        child_pct  = 100 * ad["child"]  / n if n else 0
        logger.info(
            f"  {f'Demographics ({split})':<{pad}}: "
            f"n={n}  female={gd['female']} ({female_pct:.1f}%)  "
            f"child={ad['child']} ({child_pct:.1f}%)"
        )

    lm = stats["link_mode"]
    logger.info(
        f"  {'Image links':<{pad}}: "
        f"hardlink={lm['hardlink']}  copy={lm['copy']}  "
        f"exists={lm['exists']}  missing={lm['missing']}"
    )
    if lm["missing"] > 0:
        logger.warning(f"  {lm['missing']} images not found — labels written but no image file linked")

    logger.info(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 YOLO dataset")
    parser.add_argument("--dry_run",   action="store_true", help="Process first N images only")
    parser.add_argument("--dry_run_n", type=int, default=10, help="Number of images in dry run")
    parser.add_argument(
        "--datasets", default="bdd100k",
        help="Comma-separated dataset names, or 'all' for all four"
    )
    args = parser.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    set_seeds(cfg["project"]["seed"])

    labels_dir = Path(cfg["paths"]["labels_dir"])
    images_dir = Path(cfg["paths"]["images_dir"])
    seed       = cfg["project"]["seed"]

    out_base_name = "phase2_dry" if args.dry_run else "phase2"
    out_base      = PROJECT_ROOT / "artifact" / out_base_name
    out_base.mkdir(parents=True, exist_ok=True)

    setup_logging(log_dir=out_base / "logs")

    all_datasets = ["bdd100k", "citypersons", "eurocity_day", "eurocity_night"]
    datasets = all_datasets if args.datasets == "all" else [
        d.strip() for d in args.datasets.split(",")
    ]

    logger.info(
        f"Phase 2 dataset builder | dry_run={args.dry_run} "
        f"(n={args.dry_run_n}) | datasets={datasets}"
    )
    logger.info(f"Output: {out_base}")

    all_stats: Dict[str, Dict] = {}
    for dataset in datasets:
        stats = run_dataset(
            dataset    = dataset,
            labels_dir = labels_dir,
            images_dir = images_dir,
            out_base   = out_base,
            dry_run    = args.dry_run,
            dry_run_n  = args.dry_run_n,
            seed       = seed,
        )
        all_stats[dataset] = stats
        print_stats(stats)

    # -- Final verification gate ----------------------------------------------
    all_passed = all(
        s["line_count_parity"]["passed"] and s["coordinate_bounds"]["passed"]
        for s in all_stats.values()
    )

    if all_passed:
        logger.info("\nAll verification checks PASSED.")
        if args.dry_run:
            logger.info(
                "Dry run complete. Inspect stats above, then run without --dry_run "
                "to convert the full dataset."
            )
    else:
        logger.error("\nVerification checks FAILED. Fix issues before full run.")
        sys.exit(1)


if __name__ == "__main__":
    main()
