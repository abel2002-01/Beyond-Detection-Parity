"""
Check 1: Per-group val CIoU at epoch 50 (last.pt) for both models.

Reuses evaluate_per_group_iou functions; targets last.pt instead of best.pt.
Output: outputs/phase3/check1_epoch50.csv  +  check1_epoch50_summary.txt
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.phase3.evaluate_per_group_iou import (
    evaluate_model,
    mean_ci,
    gap_reduction_pct,
    GENDER_LABELS,
    AGE_LABELS,
    MISSING,
)

MODELS_LAST = {
    "dwbbr_ep50":    PROJECT_ROOT / "outputs" / "phase2" / "dwbbr_bdd100k"    / "weights" / "last.pt",
    "baseline_ep50": PROJECT_ROOT / "outputs" / "phase2" / "baseline_bdd100k"  / "weights" / "last.pt",
}

OUT_DIR  = PROJECT_ROOT / "outputs" / "phase3"
OUT_CSV  = OUT_DIR / "check1_epoch50.csv"
OUT_SUMM = OUT_DIR / "check1_epoch50_summary.txt"


def stats_table(all_records: list[dict]) -> str:
    group_ious: dict[str, dict[str, list[float]]] = {
        "dwbbr_ep50":    defaultdict(list),
        "baseline_ep50": defaultdict(list),
    }
    for rec in all_records:
        m    = rec["model"]
        ciou = rec["ciou"]
        g    = rec["gender_code"]
        a    = rec["age_code"]
        if g != MISSING:
            group_ious[m][f"gender_{GENDER_LABELS[g]}"].append(ciou)
        if a != MISSING:
            group_ious[m][f"age_{AGE_LABELS[a]}"].append(ciou)

    groups_ordered = [
        ("gender_male",   "male",   "gender"),
        ("gender_female", "female", "gender"),
        ("age_adult",     "adult",  "age"),
        ("age_child",     "child",  "age"),
    ]

    lines: list[str] = []
    SEP = "=" * 80

    def add(s=""):
        lines.append(s)

    add(SEP)
    add("Check 1: Per-Group Val CIoU  —  SAME EPOCH (epoch 50 / last.pt)")
    add(SEP)
    add(f"{'Group':<16} {'Model':<16} {'N':>6} {'Mean CIoU':>10} {'95% CI Lo':>10} {'95% CI Hi':>10}")
    add("-" * 74)

    cache: dict[tuple[str, str], tuple[float, float, float, int]] = {}
    for key, label, _ in groups_ordered:
        for model in ("dwbbr_ep50", "baseline_ep50"):
            vals = group_ious[model].get(key, [])
            m, lo, hi = mean_ci(vals)
            cache[(model, key)] = (m, lo, hi, len(vals))
            add(f"  {label:<14} {model:<16} {len(vals):>6,} {m:>10.4f} {lo:>10.4f} {hi:>10.4f}")
        add("")

    add(SEP)
    add("Gap Analysis")
    add(SEP)
    add(f"{'Axis':<12} {'Gap':<30} {'DWBBR ep50':>12} {'Base ep50':>12} {'Reduction%':>12}")
    add("-" * 78)
    for axis, weak_key, ref_key in [
        ("gender", "gender_female", "gender_male"),
        ("age",    "age_child",     "age_adult"),
    ]:
        d_weak, *_ = cache[("dwbbr_ep50",    weak_key)]
        d_ref,  *_ = cache[("dwbbr_ep50",    ref_key)]
        b_weak, *_ = cache[("baseline_ep50", weak_key)]
        b_ref,  *_ = cache[("baseline_ep50", ref_key)]
        d_gap = d_weak - d_ref
        b_gap = b_weak - b_ref
        reduc = gap_reduction_pct(b_gap, d_gap)
        wl = weak_key.split("_")[1]
        rl = ref_key.split("_")[1]
        add(f"  {axis:<12} {wl + ' - ' + rl:<30} {d_gap:>+12.4f} {b_gap:>+12.4f} {reduc:>11.1f}%")

    add("")
    add(SEP)
    add("Mann-Whitney U  (H1: DWBBR > baseline for weaker group, one-sided)")
    add(SEP)
    for gk, gl in [("gender_female", "female"), ("age_child", "child")]:
        dv = group_ious["dwbbr_ep50"].get(gk, [])
        bv = group_ious["baseline_ep50"].get(gk, [])
        if len(dv) < 2 or len(bv) < 2:
            add(f"  {gl:<10}  insufficient data")
            continue
        u, p = stats.mannwhitneyu(dv, bv, alternative="greater")
        sig  = "**" if p < 0.01 else ("*" if p < 0.05 else "ns")
        add(f"  {gl:<10}  n_dwbbr={len(dv):,}  n_base={len(bv):,}  U={u:.0f}  p={p:.4f}  {sig}")

    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    for name, path in MODELS_LAST.items():
        all_records.extend(evaluate_model(name, path))

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "image", "ciou", "gender_code", "age_code", "label_type"]
        )
        writer.writeheader()
        writer.writerows(all_records)

    summary = stats_table(all_records)
    print(summary)
    OUT_SUMM.write_text(summary, encoding="utf-8")
    logger.info(f"[Check1] Done. Summary -> {OUT_SUMM}")


if __name__ == "__main__":
    main()
