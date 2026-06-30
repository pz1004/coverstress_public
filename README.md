# CoverStress

CoverStress is a Python benchmark harness for evaluating conformal prediction under
controlled covariate, label, and temporal shift.  It defines cell-level experiments
that fix the dataset or generator, shift family, base predictor, conformal method,
calibration size, seed, and optional forecast horizon before measuring coverage,
efficiency, and diagnostics.

This repository is the public code release for the paper. It contains source code,
configuration files, tests, split manifests, and dataset-acquisition helpers. It
does not include manuscript sources, compiled PDFs, reviewer worklogs, local result
directories, generated table CSVs, generated figure files, or raw datasets.

## Repository Contents

- `coverstress/`: benchmark package, conformal methods, generators, dataset loaders,
  base-model adapters, metrics, analysis helpers, and CLI.
- `configs/`: benchmark cells, methods, datasets, base models, shifts, metrics, and
  split manifests used by the harness.
- `scripts/download_datasets.py`: conservative dataset downloader/stager for public
  real-tier datasets.
- `tests/`: unit and smoke tests for core benchmark behavior.
- `pyproject.toml`: package metadata and Python dependencies.
- `environment.lock.yml`: environment snapshot used for local reproduction.

## Installation

Use Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If you use conda, the environment snapshot can be used as a starting point:

```bash
conda env create -n coverstress -f environment.lock.yml
conda activate coverstress
python -m pip install -e ".[dev]"
```

## Quick Smoke Run

```bash
python -m coverstress.cli doctor
python -m coverstress.cli run-group \
  --config configs/experiments/smoke_synthetic.yaml \
  --output results/smoke_synthetic
python -m coverstress.cli aggregate \
  --results results/smoke_synthetic \
  --output tables/smoke_synthetic_summary.csv
```

Generated `results/`, `tables/`, and `figures/` outputs are intentionally ignored by
Git.  They should be regenerated from code and configs.

## Dataset Acquisition

List supported dataset routes:

```bash
python scripts/download_datasets.py --list
```

The safe default group is:

```bash
python scripts/download_datasets.py --datasets all-public --dry-run
```

`all-public` expands to Folktables, ElectricityLoadDiagrams20112014, CIFAR-10-C,
and ImageNet-Sketch.  ImageNet-C is large and requires `--include-large`.  OpenML
tasks are not included by default because task IDs must be explicit:

```bash
python scripts/download_datasets.py --datasets openml --openml-task 31
```

ImageNet validation images are not redistributed.  Point the relevant configs to a
locally licensed ImageNet validation directory.

## Tests

Run the test suite after installation:

```bash
python -m pytest -q
```

Some tests exercise optional real-tier or vision dependencies.  If your environment
does not include those dependencies or local datasets, start with the synthetic and
downloader checks:

```bash
python -m pytest -q \
  tests/test_generators.py \
  tests/test_conformal_methods.py \
  tests/test_download_datasets.py
```

## Verified Public-Repo Checks

The following checks were run from this repository root during disclosure staging:

```bash
python -m compileall -q coverstress scripts/download_datasets.py
python -m coverstress.cli doctor
python scripts/download_datasets.py --list
python -m coverstress.cli run-group \
  --config configs/experiments/smoke_synthetic.yaml \
  --output results/smoke_synthetic
python -m coverstress.cli aggregate \
  --results results/smoke_synthetic \
  --output tables/smoke_synthetic_summary.csv
python -m pytest -q
```

## Excluded From This Public Repository

The following private or generated materials are deliberately not part of this
repository:

- manuscript source files and compiled PDFs;
- submission-package directories and readiness reports;
- local `results/`, `tables/`, and rendered `figures/` artifacts;
- raw or processed datasets under `data/`;
- environment backup exports and local machine handoff logs.

These exclusions keep the public repository focused on reusable code and prevent
paper-specific build artifacts from being mistaken for source files.
