"""
Reproducible multi-seed comparison (Section 4.2, Table 4): one training per process.

Trains every missing run, each in its own Python process via train_one.py
(so a seed always gives the same run), then evaluates all six checkpoints.

  seed 42 : outputs/phase2/baseline_bdd100k/, outputs/phase2/dwbbr_bdd100k/
  seed 123: outputs/phase2/{baseline,dwbbr}_seed123_fresh/
  seed 7  : outputs/phase2/{baseline,dwbbr}_seed7_fresh/

A run whose weights/best.pt already exists is skipped; nothing is overwritten.

Per run it reports held-out (423-image BDD100K val) mean CIoU for male and
female pedestrians with 95% t-intervals, the female - male gap, the selected
epoch (best val mAP50-95, counted from 1) and, per seed, a one-sided
Mann-Whitney U test of DWBBR > baseline on female CIoU. For DWBBR runs it
also writes <run>/dwbbr_metrics.csv (per-epoch group training CIoU and
weights) and reports the training gap at the first and last epoch.

Outputs:
  outputs/phase2/fresh_multiseed_results.csv
  printed summary table

Usage (from the project root, by file path so this project's src/ is imported):
  python src/bdp/phase2/fresh_multiseed.py
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bdp.phase3.evaluate_per_group_iou import evaluate_model, mean_ci  # noqa: E402

OUT_BASE = PROJECT_ROOT / "outputs" / "phase2"
OUT_RESULTS = OUT_BASE / "fresh_multiseed_results.csv"
SEEDS = [42, 123, 7]

# (seed, model) -> (run folder, training log)
RUNS = {
    (42, "baseline"): ("baseline_bdd100k", "baseline_stdout.log"),
    (42, "dwbbr"): ("dwbbr_bdd100k", "train_stdout.log"),
}
for _seed in SEEDS[1:]:
    for _model in ("baseline", "dwbbr"):
        _name = f"{_model}_seed{_seed}_fresh"
        RUNS[(_seed, _model)] = (_name, f"{_name}_stdout.log")

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
GROUP_LINE = re.compile(
    r"(male|female|adult|child)\s+\(code=\d\)\s+n=\s*[\d,]+\s+mean_iou=([\d.]+)\s+weight=([\d.]+)"
)


def read_log(path: Path) -> str:
    raw = path.read_bytes()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
    return ANSI.sub("", raw.decode(enc, errors="replace")).replace("\r", "")


def epoch_metrics(log_path: Path) -> list[dict]:
    """Per-epoch DWBBR group training CIoU and weights from a training log.

    The log counts epochs from 0; rows here count from 1 (as results.csv does).
    The final validation repeats the last epoch's block; the first copy is kept.
    """
    text = read_log(log_path).replace("\n", " ")
    rows: dict[int, dict] = {}
    for chunk in text.split("[DWBBR] Epoch")[1:]:
        m = re.match(r"\s+(\d+)", chunk)
        if not m or int(m.group(1)) + 1 in rows:
            continue
        g = {name: (float(iou), float(w)) for name, iou, w in GROUP_LINE.findall(chunk)}
        if {"male", "female", "adult", "child"} <= g.keys():
            rows[int(m.group(1)) + 1] = {
                "epoch": int(m.group(1)) + 1,
                "iou_gender_male": g["male"][0], "iou_gender_female": g["female"][0],
                "w_gender_female": g["female"][1],
                "iou_age_adult": g["adult"][0], "iou_age_child": g["child"][0],
                "w_age_child": g["child"][1],
            }
    return [rows[e] for e in sorted(rows)]


def best_epoch(run_dir: Path) -> int:
    """Epoch (counted from 1) with the highest mAP50-95, i.e. the epoch saved as best.pt."""
    with (run_dir / "results.csv").open(encoding="utf-8") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    return int(max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))["epoch"])


def train_missing() -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for seed in SEEDS:
        for model in ("baseline", "dwbbr"):
            name, log_name = RUNS[(seed, model)]
            if (OUT_BASE / name / "weights" / "best.pt").exists():
                print(f"[skip] {name}: best.pt already exists", flush=True)
                continue
            print(f"[train] {name} (own process) -> log {log_name}", flush=True)
            OUT_BASE.mkdir(parents=True, exist_ok=True)
            with (OUT_BASE / log_name).open("wb") as log:
                # By file path (not -m): train_one.py puts this project's src/ first.
                proc = subprocess.run(
                    [sys.executable, str(PROJECT_ROOT / "src" / "bdp" / "phase2" / "train_one.py"),
                     "--model", model, "--seed", str(seed), "--name", name],
                    cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0:
                raise SystemExit(f"{name} failed (exit {proc.returncode}); see {OUT_BASE / log_name}")
            print(f"[done]  {name}", flush=True)


def evaluate(seed: int, model: str) -> tuple[dict, list[float]]:
    name, log_name = RUNS[(seed, model)]
    run_dir = OUT_BASE / name
    recs = evaluate_model(f"{model}_s{seed}", run_dir / "weights" / "best.pt")
    male = [r["ciou"] for r in recs if r["gender_code"] == 0]
    female = [r["ciou"] for r in recs if r["gender_code"] == 1]
    m_mean, m_lo, m_hi = mean_ci(male)
    f_mean, f_lo, f_hi = mean_ci(female)
    row = {
        "seed": seed, "model": model, "run": name, "best_epoch": best_epoch(run_dir),
        "n_male": len(male), "male_ciou": m_mean, "male_ci_lo": m_lo, "male_ci_hi": m_hi,
        "n_female": len(female), "female_ciou": f_mean, "female_ci_lo": f_lo, "female_ci_hi": f_hi,
        "gap_pp": (f_mean - m_mean) * 100.0,
        "female_mw_p_dwbbr_gt_baseline": "",
        "train_gap_first_pp": "", "train_gap_last_pp": "",
    }
    if model == "dwbbr":
        metrics = epoch_metrics(OUT_BASE / log_name)
        out = run_dir / "dwbbr_metrics.csv"
        if not out.exists():
            with out.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(metrics[0]))
                w.writeheader()
                w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
                            for r in metrics)
        gap = lambda r: (r["iou_gender_female"] - r["iou_gender_male"]) * 100.0
        row["train_gap_first_pp"], row["train_gap_last_pp"] = gap(metrics[0]), gap(metrics[-1])
    return row, female


def main() -> None:
    train_missing()

    rows = []
    for seed in SEEDS:
        bl_row, bl_female = evaluate(seed, "baseline")
        dw_row, dw_female = evaluate(seed, "dwbbr")
        # Same test as evaluate_per_group_iou.py: one-sided, H1 = DWBBR > baseline (female)
        dw_row["female_mw_p_dwbbr_gt_baseline"] = stats.mannwhitneyu(
            dw_female, bl_female, alternative="greater").pvalue
        rows += [bl_row, dw_row]

    with OUT_RESULTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    get = lambda s, m: next(r for r in rows if r["seed"] == s and r["model"] == m)
    bl = np.array([get(s, "baseline")["gap_pp"] for s in SEEDS])
    dw = np.array([get(s, "dwbbr")["gap_pp"] for s in SEEDS])
    tr = [(get(s, "dwbbr")["train_gap_first_pp"], get(s, "dwbbr")["train_gap_last_pp"]) for s in SEEDS]

    sep = "=" * 86
    print(f"\n{sep}\n  FRESH-PROCESS MULTI-SEED RESULTS (female - male CIoU gap, pp)\n{sep}")
    print(f"  {'seed':>5} {'BL held-out':>12} {'DW held-out':>12} {'DW train first->last':>22} "
          f"{'reduction':>10} {'MW p':>7}")
    for s, b, d, (t0, t1) in zip(SEEDS, bl, dw, tr):
        p = get(s, "dwbbr")["female_mw_p_dwbbr_gt_baseline"]
        print(f"  {s:>5} {b:>+12.2f} {d:>+12.2f} {t0:>+10.2f} -> {t1:>+7.2f} "
              f"{(t0 - t1) / t0 * 100:>9.1f}% {p:>7.3f}")
    t0m, t1m = np.mean([t[0] for t in tr]), np.mean([t[1] for t in tr])
    print(f"  {'mean':>5} {bl.mean():>+12.2f} {dw.mean():>+12.2f} {t0m:>+10.2f} -> {t1m:>+7.2f} "
          f"{(t0m - t1m) / t0m * 100:>9.1f}%")
    print(f"  {'SD':>5} {bl.std(ddof=1):>12.2f} {dw.std(ddof=1):>12.2f}   (sample SD, n-1)")
    t = stats.ttest_rel(dw, bl)
    print(f"  held-out relative change of mean gap: {(bl.mean() - dw.mean()) / bl.mean() * 100:+.1f}% "
          f"(positive = narrower); paired t-test over seeds p = {t.pvalue:.3f}")
    print("  female 95% CI: " + "; ".join(
        f"{r['run']} [{r['female_ci_lo']:.3f}, {r['female_ci_hi']:.3f}]" for r in rows))
    print("  best epochs: " + ", ".join(f"{r['run']}={r['best_epoch']}" for r in rows))
    print(f"{sep}\nSaved -> {OUT_RESULTS}")


if __name__ == "__main__":
    main()
