# Beyond Detection Parity: Localization Parity in Pedestrian Detection

Research toolkit for measuring and mitigating **localization disparity** in
pedestrian detectors across demographic groups (gender, age, skin tone).

Fairness in pedestrian detection has been studied almost exclusively through
detection **recall** — whether a person is detected at all. This project
introduces **Localization Parity (LP)**: the condition in which the expected
IoU between predicted and ground-truth boxes is equal across demographic
groups, *conditioned on successful detection*. A detector can achieve equal
recall across groups while still producing systematically looser boxes for one
group — a subtler inequity that existing benchmarks do not measure.

## Findings at a glance

- **Audit (Phase 1).** Across 4 datasets (BDD100K, CityPersons, EuroCity-Day,
  EuroCity-Night) × 3 detectors (YOLOX, RetinaNet, Cascade R-CNN) × 2
  demographic axes, female pedestrians are localized less precisely than male
  in all 12 dataset–detector cells (mean gap −1.40 pp, 11/12 significant), and
  children less precisely than adults in all 12 cells (mean −3.27 pp). Gaps
  survive ICON² scale stratification.
- **Intervention (Phase 2–3).** Demographic-Weighted Bounding Box Regression
  (DWBBR) closes the *training* gap by 46.8%, but the improvement does not
  transfer to validation — revealing a **fairness–generalization gap** that
  naive loss reweighting cannot bridge.

## Repository structure

```
src/bdp/            Python package
  utils/            IoU, demographic loaders, plotting, IO helpers
  phase1/           Localization Parity audit (NumPy only, no GPU)
  phase2/           DWBBR loss / dataset / trainer + training entry point
  phase3/           Per-group validation IoU evaluation
  figures/          Paper figure generation scripts
config/config.yaml  Paths, datasets, detectors, hyperparameters
latex/              Paper source (CVPR template)
latex-for-class-submission/   Course-submission version of the paper
tests/              Pytest for IoU + demographic utilities
figures/            Final generated figures (PDF/PNG)
artifact/           Datasets & training subsets (NOT in git — see below)
outputs/            Experiment runs & trained weights (NOT in git)
```

## Setup

Requires Python ≥ 3.11. PyTorch / Ultralytics are installed separately (CUDA
wheel) — see `setup.ps1`.

```powershell
# Windows / PowerShell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\setup.ps1
```

or manually:

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements.txt
pip install -e .              # install the bdp package
# torch + ultralytics installed separately (see setup.ps1 / requirements.txt)
```

## Data

The `artifact/` directory (~59 GB of dataset zips, extracted images, and
training subsets) is **not tracked in git**. Phase 1 expects the Li et al.
(2025) demographic-labeled GT/DT files under
`artifact/data/labels/RQ1_overall/`. `config/config.yaml` paths are relative
to the repo root by default; override them with an absolute path if your
local `artifact/` copy lives elsewhere.

Source datasets (each requires separate registration/license agreement with
its original publisher; this repo does not redistribute them):

- **BDD100K** — https://bdd-data.berkeley.edu/ (Yu et al., CVPR 2020)
- **CityPersons** — https://github.com/cvgroup-njust/CityPersons (Zhang et al., CVPR 2017; derived from Cityscapes)
- **EuroCity Persons** — https://eurocity-dataset.tudelft.nl/ (Braun et al., TPAMI 2019)
- **Demographic labels** — Li et al., "Bias Behind the Wheel" (ACM TOSEM, 2025); labels obtained per that paper's data-availability terms.

## Usage

```bash
# Phase 1 — Localization Parity audit
python -m bdp.phase1.measure_iou_gap --dry_run        # quick pipeline test
python -m bdp.phase1.measure_iou_gap                  # full run

# Phase 2 — train DWBBR vs baseline (requires GPU + artifact/phase2 data)
python -m bdp.phase2.train --dry_run                  # 2-epoch smoke test
python -m bdp.phase2.train

# Phase 3 — per-group validation IoU evaluation
python -m bdp.phase3.evaluate_per_group_iou
```

## Tests

```bash
pytest
```

## License

MIT (see `pyproject.toml`).
