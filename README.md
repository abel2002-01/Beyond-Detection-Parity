# Beyond Detection Parity: Localization Parity in Pedestrian Detection

Code and results for the paper *Beyond Detection Parity: Localization Parity in
Pedestrian Detection* (PanAfriCon AI 2026).

Fairness audits of pedestrian detectors usually ask whether people from different
demographic groups are **detected**. This project asks whether, once detected, they
get equally **tight boxes**. **Localization Parity (LP)** is the condition that the
expected IoU between predicted and ground-truth boxes is equal across groups,
among detections that passed the IoU ≥ 0.5 match.

## Results

**Audit (Phase 1).** 4 datasets (BDD100K, CityPersons, EuroCity-Day,
EuroCity-Night) × 3 detectors (YOLOX, RetinaNet, Cascade R-CNN) × 2 axes:

| Axis | Mean gap (mean IoU) | Cells below zero | Significant (Mann–Whitney, p < 0.05) | Height-bin cells below zero |
|---|---|---|---|---|
| female − male | −1.40 pp | 12/12 | 11/12 | 35/36 |
| child − adult | −3.27 pp | 12/12 | 11/12 | 24/30 |

**Mitigation (Phases 2–3).** Demographic-Weighted Bounding Box Regression (DWBBR)
on YOLOv8n, BDD100K, seeds 42, 123 and 7, each trained in its own process:

| Seed | Training gap, epoch 1 → 50 | Held-out gap, baseline | Held-out gap, DWBBR |
|---|---|---|---|
| 42 | −2.82 → −1.50 pp (46.8% smaller) | −1.52 pp | −2.74 pp |
| 123 | −2.56 → −1.48 pp (42.2% smaller) | −1.38 pp | −1.58 pp |
| 7 | −2.41 → −1.63 pp (32.4% smaller) | −1.14 pp | −1.66 pp |
| mean ± SD | 40.8% smaller | −1.35 ± 0.19 pp | −1.99 ± 0.65 pp |

DWBBR narrows the gap on the training set but not on held-out images: the
held-out gap is wider on all three seeds (paired t-test over seeds, p = 0.17).

## Repository layout

```
src/bdp/
  utils/      IoU matching, Li et al. label/detection loaders, plotting, IO
  phase1/     LP audit (batch_analysis.py produces the paper tables)
  phase2/     dataset builder, DWBBR loss/trainer, training entry points
  phase3/     per-group held-out evaluation
  figures/    paper figure scripts
config/config.yaml   paths, height bins, hyperparameters
results/             result files behind every number in the paper (see below)
figures/             generated figures
tests/               pytest for IoU and demographic utilities
artifact/            datasets and labels (not in git, see Data)
outputs/             runs, weights and logs (not in git)
```

## Setup

Python ≥ 3.11. PyTorch and Ultralytics are installed separately (CUDA wheel);
see `setup.ps1`.

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
pip install -e .                # run inside this clone
```

`pip install -e .` must be run in this clone: if `bdp` is installed from another
copy, `python -m bdp...` runs that copy's code.

## Data

`artifact/` (about 59 GB) is not in git.

- **Phase 1 uses the detection outputs and demographic labels released by
  Li et al., "Bias Behind the Wheel" (ACM TOSEM 2025).** We analyze 3 of their 8
  detectors; no detector inference is run here. Place their files under
  `artifact/data/labels/RQ1_overall/` (`GT/{dataset}/{gender,age,skin}/`,
  `DT/{dataset}/{detector}/results_0/`). Their `results_0` … `results_9` folders
  are identical copies; all analyses use `results_0`.
- Labels were assigned from appearance by two annotators with an arbitrator
  (Li et al., Sec. 3.3.2); there is no self-identification.
- Images: BDD100K (https://bdd-data.berkeley.edu/), CityPersons
  (https://github.com/cvgroup-njust/CityPersons), EuroCity Persons
  (https://eurocity-dataset.tudelft.nl/), each under its own licence. This
  repository does not redistribute them.

## Reproducing the paper

Run all commands from the repository root.

**Phase 1: audit tables and Fig. 2**

```bash
python -m bdp.phase1.batch_analysis        # -> outputs/phase1_batch_<time>/
python -m bdp.figures.fig1_phase1_gap      # -> figures/fig1_phase1_gap_bars_final.*
```

CPU only. Height bins are fixed pixel cutoffs (short < 184 px, medium 184–271 px,
tall ≥ 271 px; `config/config.yaml`).

**Phases 2–3: DWBBR, Table 4, Figs. 3–5**

```bash
python -m bdp.phase2.build_dataset         # BDD100K training/validation split
python src/bdp/phase2/fresh_multiseed.py   # trains the 6 runs, evaluates, prints Table 4
python -m bdp.phase3.evaluate_per_group_iou    # seed-42 detail: age groups, CIs
python -m bdp.figures.fig2_dwbbr_gap_convergence   # Fig. 3 (seed-42 training curve)
python -m bdp.figures.fig3_dot_gender_only         # Fig. 4 (held-out CIoU)
python -m bdp.phase3.check3_instance_overlap       # matched pairs for example selection
python -m bdp.phase2.fig4_candidates_v3            # ranks candidate images
python -m bdp.figures.fig4_final_v3                # Fig. 5 (qualitative examples)
```

`fresh_multiseed.py` trains each run in **its own Python process**. When several
trainings share one process, every run after the first starts from a different
state even with the same seed, and its result cannot be reproduced; do not use
`multiseed_runner.py` for this. Each run takes about 35 minutes on an RTX 3050
(6 GB). Settings: YOLOv8n, 50 epochs, batch 8, 416 × 416, lr 0.01 decaying
linearly to 0.0001 after 3 warm-up epochs, `deterministic=True`; the checkpoint
with the best validation mAP50-95 is kept. On the same GPU and software
(torch 2.11 + CUDA 12.8, Ultralytics 8.4.51) a seed reproduces its run step for
step; other hardware may differ slightly.

## Result files (`results/`)

| File | Paper |
|---|---|
| `phase1/batch_results_wide.csv` | Tables 2–3, Fig. 2: gap and p per cell (also includes the skin-tone rows on BDD100K) |
| `phase1/batch_stratified.csv` | height-bin persistence (35/36, 24/30) |
| `phase1/batch_mannwhitney.csv`, `batch_results_long.csv` | per-group means, CIs and tests |
| `phase2/fresh_multiseed_results.csv` | Table 4: per seed and model, n, mean CIoU, 95% CI, gap, selected epoch, Mann–Whitney p, training gap |
| `phase2/runs/<run>/args.yaml` | full training configuration of each run |
| `phase2/runs/<run>/results.csv` | per-epoch losses and mAP (Ultralytics) |
| `phase2/runs/dwbbr_*/dwbbr_metrics.csv` | per-epoch group training CIoU and weights (Fig. 3) |
| `phase3/seed42_per_group_summary.txt` | seed-42 held-out detail, incl. age and p = 0.71 |

## Tests

```bash
pytest
```

## License

MIT (see `LICENSE`). Cite via `CITATION.cff`.
