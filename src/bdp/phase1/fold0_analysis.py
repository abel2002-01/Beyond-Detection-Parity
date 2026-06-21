"""
Fold-0-only Phase 1 analysis — the statistically valid single-fold result.

The 10 DT result folders in Li et al. are identical copies of the same
detector run (confirmed: same image IDs, byte-for-byte identical predictions
across all folds). Aggregating all 10 inflates N by 10x and invalidates
the independence assumption of Mann-Whitney U.

This script uses fold 0 only: 2,219 images, genuine single evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.utils.demographic_utils import load_matched_pairs
from bdp.utils.io_utils import load_config, make_output_dir, save_results, set_seeds, write_environment_manifest
from bdp.utils.logging_utils import setup_logging
from bdp.phase1.measure_iou_gap import (
    compute_group_summary,
    mann_whitney_test,
    confounder_controlled_summary,
)
from loguru import logger


def main() -> None:
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    set_seeds(cfg["project"]["seed"])

    labels_dir  = Path(cfg["paths"]["labels_dir"])
    scale_bins  = {k: v for k, v in cfg["phase1"]["scale_bins"].items()}
    out_dir     = make_output_dir(Path(cfg["paths"]["outputs_dir"]), "phase1_fold0_bdd100k_yolox_skin")
    setup_logging(log_dir=out_dir / "logs")
    write_environment_manifest(out_dir)

    logger.info("Phase 1 | FOLD 0 ONLY | bdd100k / yolox / skin")
    logger.info("Folds are identical copies — using fold 0 for valid statistics")

    df = load_matched_pairs(
        overall_dir=labels_dir,
        dataset="bdd100k",
        demographic="skin",
        detector="yolox",
        folds=[0],
        iou_thresh=cfg["phase1"]["iou_threshold"],
    )

    logger.info(f"Matched pairs : {len(df):,}  |  images : {df['image_id'].nunique():,}")
    logger.info(f"Overall IoU   : mean={df['iou'].mean():.4f}  std={df['iou'].std():.4f}")

    summary = compute_group_summary(df, "skin", n_bootstrap=10_000, alpha=0.05)
    logger.info("\n" + summary.to_string(index=False))

    mw = mann_whitney_test(df)
    logger.info(
        f"Mann-Whitney U : stat={mw['statistic']:.1f}  "
        f"p={mw['p_value']:.4e}  significant={mw['significant']}"
    )

    strat = confounder_controlled_summary(df, "skin", scale_bins)
    logger.info("Scale-bin stratified (confounder control):")
    logger.info("\n" + strat.to_string(index=False))

    params = {"dataset": "bdd100k", "detector": "yolox", "demographic": "skin",
              "folds": [0], "note": "folds_are_identical_copies"}
    save_results(df,      out_dir, "matched_pairs", params=params)
    save_results(summary, out_dir, "summary",       params=params)
    save_results(strat,   out_dir, "stratified",    params=params)

    import json
    with open(out_dir / "mannwhitney.json", "w") as fh:
        json.dump({**mw, **params}, fh, indent=2, default=str)

    gap = float(summary["gap_vs_best"].abs().max())
    logger.info("=" * 60)
    logger.info(f"  Gap (fold 0, valid N) : {gap:.4f} IoU points")
    logger.info(f"  Significant           : {mw['significant']}")
    logger.info(f"  Direction             : {'dark > light' if summary.loc[summary.demographic_code==1,'mean_iou'].values[0] > summary.loc[summary.demographic_code==0,'mean_iou'].values[0] else 'light > dark'}")
    logger.info("=" * 60)
    logger.info(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
