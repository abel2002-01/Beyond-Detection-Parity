"""
Phase 1 batch analysis — all demographic × dataset × detector combinations.

Runs fold 0 only (Li et al. folds are identical copies of the same detector
run — confirmed by byte-level comparison across all 10 results_N folders).

Combinations covered:
  - Demographic axes : gender, age  (all 4 datasets)
                       skin         (bdd100k only — only dataset with skin labels)
  - Datasets         : bdd100k, citypersons, eurocity_day, eurocity_night
  - Detectors        : yolox, retinanet, cascade_rcnn

Outputs (timestamped directory under outputs/):
  batch_results_long.csv   one row per group per combination  (27 combos × 2 groups = 54 rows)
  batch_results_wide.csv   one row per combo, groups side-by-side  (27 rows — the paper table)
  batch_mannwhitney.csv    significance results per combo
  params.json
  environment.txt

Usage:
  python -m bdp.phase1.batch_analysis
"""

from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.utils.demographic_utils import DEMOGRAPHIC_AXES, load_matched_pairs
from bdp.utils.io_utils import (
    load_config,
    make_output_dir,
    save_results,
    set_seeds,
    write_environment_manifest,
)
from bdp.utils.logging_utils import setup_logging
from bdp.phase1.measure_iou_gap import (
    compute_group_summary,
    mann_whitney_test,
    confounder_controlled_summary,
)

# ---------------------------------------------------------------------------
# Combinations to run
# ---------------------------------------------------------------------------

GENDER_AGE_DATASETS = ["bdd100k", "citypersons", "eurocity_day", "eurocity_night"]
SKIN_DATASETS       = ["bdd100k"]
DETECTORS           = ["yolox", "retinanet", "cascade_rcnn"]

def build_combinations() -> List[Tuple[str, str, str]]:
    combos = []
    for dataset, detector in product(GENDER_AGE_DATASETS, DETECTORS):
        combos.append((dataset, "gender", detector))
        combos.append((dataset, "age",    detector))
    for detector in DETECTORS:
        combos.append(("bdd100k", "skin", detector))
    return combos


# ---------------------------------------------------------------------------
# Single-combination runner
# ---------------------------------------------------------------------------

def run_one(
    dataset: str,
    demographic: str,
    detector: str,
    labels_dir: Path,
    iou_thresh: float,
    scale_bins: dict,
    n_bootstrap: int,
) -> Dict:
    """
    Run one (dataset, demographic, detector) combination.
    Returns a flat dict with all results for easy DataFrame construction.
    """
    label_map = DEMOGRAPHIC_AXES[demographic]

    df = load_matched_pairs(
        overall_dir=labels_dir,
        dataset=dataset,
        demographic=demographic,
        detector=detector,
        folds=[0],
        iou_thresh=iou_thresh,
    )

    if df.empty or len(df) < 10:
        logger.warning(f"  SKIP {dataset}/{demographic}/{detector} — too few pairs ({len(df)})")
        return {}

    summary = compute_group_summary(df, demographic, n_bootstrap=n_bootstrap, alpha=0.05)
    mw      = mann_whitney_test(df)
    strat   = confounder_controlled_summary(df, demographic, scale_bins)

    # Build flat result dict (one row per group)
    rows = []
    for _, row in summary.iterrows():
        rows.append({
            "dataset":      dataset,
            "demographic":  demographic,
            "detector":     detector,
            "group_code":   int(row["demographic_code"]),
            "group_label":  row["group_label"],
            "n":            int(row["n"]),
            "mean_iou":     float(row["mean_iou"]),
            "ci_lo":        float(row["ci_lo"]),
            "ci_hi":        float(row["ci_hi"]),
            "gap_vs_best":  float(row["gap_vs_best"]),
            "mw_stat":      float(mw["statistic"]) if mw["statistic"] else None,
            "mw_p":         float(mw["p_value"])   if mw["p_value"]   else None,
            "significant":  bool(mw["significant"]) if mw["significant"] is not None else None,
        })

    return {"rows": rows, "n_total": len(df), "strat": strat}


# ---------------------------------------------------------------------------
# Wide-format table builder
# ---------------------------------------------------------------------------

def to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot long results to one row per (dataset, demographic, detector) combo.

    Columns: dataset, demographic, detector,
             g0_label, g0_n, g0_iou, g0_ci_lo, g0_ci_hi,
             g1_label, g1_n, g1_iou, g1_ci_lo, g1_ci_hi,
             iou_gap, mw_p, significant
    """
    rows = []
    for (ds, demo, det), grp in long_df.groupby(
        ["dataset", "demographic", "detector"], sort=False
    ):
        grp = grp.sort_values("group_code").reset_index(drop=True)
        if len(grp) < 2:
            continue
        g0, g1 = grp.iloc[0], grp.iloc[1]
        rows.append({
            "dataset":     ds,
            "demographic": demo,
            "detector":    det,
            "g0_label":    g0["group_label"],
            "g0_n":        g0["n"],
            "g0_iou":      round(g0["mean_iou"], 4),
            "g0_ci":       f"[{g0['ci_lo']:.4f}, {g0['ci_hi']:.4f}]",
            "g1_label":    g1["group_label"],
            "g1_n":        g1["n"],
            "g1_iou":      round(g1["mean_iou"], 4),
            "g1_ci":       f"[{g1['ci_lo']:.4f}, {g1['ci_hi']:.4f}]",
            "iou_gap":     round(g1["mean_iou"] - g0["mean_iou"], 4),
            "mw_p":        round(g0["mw_p"], 4) if g0["mw_p"] else None,
            "significant": g0["significant"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    set_seeds(cfg["project"]["seed"])

    labels_dir  = Path(cfg["paths"]["labels_dir"])
    iou_thresh  = cfg["phase1"]["iou_threshold"]
    scale_bins  = {k: v for k, v in cfg["phase1"]["scale_bins"].items()}
    n_bootstrap = cfg["phase1"]["bootstrap_n"]

    out_dir = make_output_dir(Path(cfg["paths"]["outputs_dir"]), "phase1_batch")
    setup_logging(log_dir=out_dir / "logs")
    write_environment_manifest(out_dir)

    combos = build_combinations()
    logger.info(f"Running {len(combos)} combinations (fold 0 only) ...")
    logger.info(f"Output: {out_dir}")

    all_rows    = []
    mw_rows     = []
    strat_rows  = []
    skipped     = []

    t0 = time.time()
    for i, (dataset, demographic, detector) in enumerate(combos, 1):
        tag = f"{dataset}/{demographic}/{detector}"
        logger.info(f"[{i:02d}/{len(combos)}] {tag}")

        result = run_one(
            dataset, demographic, detector,
            labels_dir, iou_thresh, scale_bins, n_bootstrap,
        )

        if not result:
            skipped.append(tag)
            continue

        all_rows.extend(result["rows"])

        # Deduplicated MW row (same p for both group rows — store once per combo)
        r0 = result["rows"][0]
        mw_rows.append({
            "dataset": dataset, "demographic": demographic, "detector": detector,
            "n_total": result["n_total"],
            "mw_stat": r0["mw_stat"], "mw_p": r0["mw_p"],
            "significant": r0["significant"],
        })

        # Strat rows
        for _, sr in result["strat"].iterrows():
            strat_rows.append({
                "dataset": dataset, "demographic": demographic, "detector": detector,
                **sr.to_dict(),
            })

        elapsed = time.time() - t0
        eta     = elapsed / i * (len(combos) - i)
        logger.info(
            f"  n={result['n_total']:,}  "
            f"IoU_g0={result['rows'][0]['mean_iou']:.4f}  "
            f"IoU_g1={result['rows'][1]['mean_iou']:.4f}  "
            f"gap={result['rows'][1]['mean_iou']-result['rows'][0]['mean_iou']:+.4f}  "
            f"p={result['rows'][0]['mw_p']:.3e}  "
            f"ETA {eta:.0f}s"
        )

    # -- Assemble output tables -----------------------------------------------
    long_df  = pd.DataFrame(all_rows)
    wide_df  = to_wide(long_df)
    mw_df    = pd.DataFrame(mw_rows)
    strat_df = pd.DataFrame(strat_rows)

    params = {
        "detectors": DETECTORS,
        "fold": 0,
        "iou_thresh": iou_thresh,
        "n_bootstrap": n_bootstrap,
        "note": "folds_are_identical_copies_confirmed_by_byte_comparison",
    }
    save_results(long_df,  out_dir, "batch_results_long",  params=params)
    save_results(wide_df,  out_dir, "batch_results_wide",  params=params)
    save_results(mw_df,    out_dir, "batch_mannwhitney",   params=params)
    save_results(strat_df, out_dir, "batch_stratified",    params=params)

    if skipped:
        logger.warning(f"Skipped {len(skipped)} combos: {skipped}")

    # -- Print the full table --------------------------------------------------
    logger.info("\n" + "=" * 100)
    logger.info("FULL RESULTS TABLE")
    logger.info("=" * 100)

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.4f}".format)

    print(wide_df.to_string(index=False))
    print()

    sig_count = wide_df["significant"].sum()
    logger.info(f"\nSignificant gaps (p < 0.05): {sig_count} / {len(wide_df)}")
    logger.info(f"Total wall time: {time.time()-t0:.0f}s")
    logger.info(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
