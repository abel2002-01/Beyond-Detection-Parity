"""
Phase 1 — Measure the localization parity gap.

Loads matched GT/DT pairs from Li et al. (2025) dataset, computes per-group
mean IoU with bootstrap 95% CIs, and runs Mann-Whitney U significance tests.

Outputs (in a timestamped directory under outputs/):
  results.csv / results.json   — per-instance matched pairs with IoU + metadata
  summary.csv / summary.json   — per-group mean IoU, CI, N, p-value
  params.json                  — full parameter record for reproducibility
  environment.txt              — pip freeze snapshot

Usage:
  # Full run (fold 0; the 10 Li et al. folds are identical copies), BDD100K, YOLOX, skin-tone axis
  python -m bdp.phase1.measure_iou_gap

  # Quick pipeline test on 100 images
  python -m bdp.phase1.measure_iou_gap --dry_run

  # Different dataset / detector / demographic
  python -m bdp.phase1.measure_iou_gap --dataset citypersons --demographic gender --detector retinanet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
from tqdm import tqdm

# Project root so the script works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.utils.demographic_utils import (
    DEMOGRAPHIC_AXES,
    load_matched_pairs,
)
from bdp.utils.io_utils import (
    load_config,
    make_output_dir,
    save_results,
    set_seeds,
    write_environment_manifest,
)
from bdp.utils.logging_utils import setup_logging
from bdp.utils.plotting import save_figure, setup_cvpr_style


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Percentile bootstrap 95% CI for the mean.

    Returns (ci_lo, ci_hi).
    """
    rng = np.random.default_rng(seed)
    means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


# ---------------------------------------------------------------------------
# Per-group summary
# ---------------------------------------------------------------------------

def compute_group_summary(
    df: pd.DataFrame,
    demographic: str,
    iou_col: str = "iou",
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Compute per-group mean IoU, bootstrap CI, and N for one demographic axis.

    Returns a DataFrame with one row per group.
    """
    label_map = DEMOGRAPHIC_AXES[demographic]
    rows = []

    groups = sorted(df["demographic"].unique())
    for g in groups:
        mask = df["demographic"] == g
        vals = df.loc[mask, iou_col].values
        mean_iou = float(vals.mean())
        ci_lo, ci_hi = bootstrap_mean_ci(vals, n_bootstrap=n_bootstrap, alpha=alpha)
        rows.append({
            "demographic_axis": demographic,
            "demographic_code":  g,
            "group_label":       label_map[g],
            "n":                 int(mask.sum()),
            "mean_iou":          mean_iou,
            "ci_lo":             ci_lo,
            "ci_hi":             ci_hi,
        })

    summary = pd.DataFrame(rows)

    # Gap vs best-performing group
    best_iou = summary["mean_iou"].max()
    summary["gap_vs_best"] = summary["mean_iou"] - best_iou   # negative = worse

    return summary


# ---------------------------------------------------------------------------
# Significance test
# ---------------------------------------------------------------------------

def mann_whitney_test(
    df: pd.DataFrame,
    iou_col: str = "iou",
) -> dict:
    """
    Two-sided Mann-Whitney U test comparing the two groups.

    Returns a dict with statistic, p_value, and an interpretation string.
    """
    groups = sorted(df["demographic"].unique())
    if len(groups) != 2:
        logger.warning(f"Expected 2 groups for Mann-Whitney, got {groups}")
        return {"statistic": None, "p_value": None, "significant": None}

    a = df.loc[df["demographic"] == groups[0], iou_col].values
    b = df.loc[df["demographic"] == groups[1], iou_col].values

    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "statistic":   float(stat),
        "p_value":     float(p),
        "significant": bool(p < 0.05),
        "n_group_0":   len(a),
        "n_group_1":   len(b),
    }


# ---------------------------------------------------------------------------
# Scale-bin stratified analysis (ICON² confounder control)
# ---------------------------------------------------------------------------

def confounder_controlled_summary(
    df: pd.DataFrame,
    demographic: str,
    scale_bins: dict,
    iou_col: str = "iou",
) -> pd.DataFrame:
    """
    Compute per-group mean IoU within each scale bin.

    Follows the ICON² methodology: if the gap persists after conditioning on
    box size, it is less likely to be explained by scale confounding.

    Returns a DataFrame with columns: scale_bin, group_label, n, mean_iou.
    """
    label_map = DEMOGRAPHIC_AXES[demographic]

    # Assign scale bin using gt_height
    def _assign_bin(height):
        for name, (lo, hi) in scale_bins.items():
            if lo <= height < hi:
                return name
        return list(scale_bins.keys())[-1]

    df = df.copy()
    df["scale_bin"] = df["gt_height"].apply(_assign_bin)

    rows = []
    for bin_name in scale_bins:
        bin_df = df[df["scale_bin"] == bin_name]
        for g in sorted(df["demographic"].unique()):
            vals = bin_df.loc[bin_df["demographic"] == g, iou_col].values
            if len(vals) < 5:
                continue
            rows.append({
                "scale_bin":    bin_name,
                "demographic_code": g,
                "group_label":  label_map[g],
                "n":            len(vals),
                "mean_iou":     float(vals.mean()),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",     default=None, help="Override primary_dataset from config")
    p.add_argument("--detector",    default=None, help="Override primary_detector from config")
    p.add_argument("--demographic", default=None, help="Override primary_demographic from config")
    p.add_argument("--iou_thresh",  type=float, default=None)
    p.add_argument("--dry_run",     action="store_true",
                   help="Run on dry_run_n images only (pipeline test)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # -- Config and seeds -----------------------------------------------------
    cfg = load_config(PROJECT_ROOT / "config" / "config.yaml")
    set_seeds(cfg["project"]["seed"])

    p1 = cfg["phase1"]
    dataset     = args.dataset     or p1["primary_dataset"]
    detector    = args.detector    or p1["primary_detector"]
    demographic = args.demographic or p1["primary_demographic"]
    iou_thresh  = args.iou_thresh  or p1["iou_threshold"]
    n_bootstrap = p1["bootstrap_n"]
    alpha       = p1["significance_alpha"]
    scale_bins  = {k: v for k, v in p1["scale_bins"].items()}
    dry_run_n   = p1["dry_run_n"] if args.dry_run else None

    params = {
        "dataset": dataset, "detector": detector, "demographic": demographic,
        "iou_thresh": iou_thresh, "n_bootstrap": n_bootstrap,
        "alpha": alpha, "dry_run": args.dry_run, "seed": cfg["project"]["seed"],
    }

    # -- Output directory -----------------------------------------------------
    prefix = f"phase1_{dataset}_{detector}_{demographic}"
    if args.dry_run:
        prefix += "_dryrun"
    out_dir = make_output_dir(Path(cfg["paths"]["outputs_dir"]), prefix)

    setup_logging(log_dir=out_dir / "logs")
    write_environment_manifest(out_dir)

    logger.info(f"Phase 1 | dataset={dataset} detector={detector} demographic={demographic}")
    logger.info(f"Output  | {out_dir}")
    if args.dry_run:
        logger.warning("DRY RUN — results are NOT representative of the full dataset")

    # -- Load matched pairs ---------------------------------------------------
    labels_dir = Path(cfg["paths"]["labels_dir"])
    # Li et al.'s results_0 ... results_9 folders are byte-identical copies of one
    # detector run, so pooling them would count every pedestrian 10 times and
    # shrink p-values and CIs. Use fold 0 only (same as batch_analysis.py).
    folds = [0]

    logger.info(f"Loading matched pairs (folds={folds}) ...")
    df = load_matched_pairs(
        overall_dir=labels_dir,
        dataset=dataset,
        demographic=demographic,
        detector=detector,
        folds=folds,
        iou_thresh=iou_thresh,
        dry_run_n=dry_run_n,
    )

    if df.empty:
        logger.error("No matched pairs loaded. Aborting.")
        sys.exit(1)

    logger.info(f"Matched pairs: {len(df):,}  |  images: {df['image_id'].nunique():,}")
    logger.info(f"Overall mean IoU: {df['iou'].mean():.4f}  std: {df['iou'].std():.4f}")

    # -- Per-group summary ----------------------------------------------------
    logger.info("Computing per-group summary with bootstrap CIs ...")
    summary = compute_group_summary(df, demographic, n_bootstrap=n_bootstrap, alpha=alpha)

    logger.info("\n" + summary.to_string(index=False))

    # -- Significance test ----------------------------------------------------
    mw = mann_whitney_test(df)
    logger.info(
        f"Mann-Whitney U: stat={mw['statistic']:.1f}  p={mw['p_value']:.4e}  "
        f"significant={mw['significant']}"
    )

    # -- Confounder control (ICON² protocol) ----------------------------------
    logger.info("Running scale-bin stratified analysis (confounder control) ...")
    stratified = confounder_controlled_summary(df, demographic, scale_bins)
    logger.info("\n" + stratified.to_string(index=False))

    # -- Save results ---------------------------------------------------------
    save_results(df,          out_dir, "matched_pairs",  params=params)
    save_results(summary,     out_dir, "summary",        params=params)
    save_results(stratified,  out_dir, "stratified",     params=params)

    import json
    with open(out_dir / "mannwhitney.json", "w") as fh:
        json.dump({**mw, **params}, fh, indent=2, default=str)

    # -- Figures --------------------------------------------------------------
    setup_cvpr_style()
    try:
        from bdp.utils.plotting import plot_iou_distributions, plot_gap_bars, save_figure
        fig = plot_iou_distributions(df, group_col="group_label")
        save_figure(fig, Path(cfg["paths"]["figures_dir"]) / f"phase1_{demographic}_iou_dist")

        fig2 = plot_gap_bars(summary, demographic=demographic)
        save_figure(fig2, Path(cfg["paths"]["figures_dir"]) / f"phase1_{demographic}_gap_bars")
        logger.info("Figures saved.")
    except Exception as e:
        logger.warning(f"Figure generation failed (non-fatal): {e}")

    # -- Decision gate --------------------------------------------------------
    gap_pts = float(summary["gap_vs_best"].abs().max())
    significant = mw["significant"]

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  Max demographic IoU gap : {gap_pts:.4f} IoU points")
    logger.info(f"  Statistically significant: {significant}")
    logger.info("=" * 60)

    if gap_pts >= 0.01 and significant:
        logger.info("DECISION: Gap >= 1 IoU point AND significant -> PROCEED to Phase 2")
    else:
        logger.warning(
            "DECISION: Gap < 1 IoU point OR not significant. "
            "Run fallback checks before concluding null result."
        )
    logger.info(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
