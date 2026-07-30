# CoverStress

CoverStress is fail-closed evaluation infrastructure for conformal prediction under
distribution shift. It binds scientific claims to explicit data roles, method
fidelity, expected experiment cells, checksum-protected frozen manifests, and
predeclared escalation gates. Missing, duplicate, unexpected, altered, or
method-inconsistent evidence is excluded instead of silently analyzed.

This repository is the public code release for the paper. It contains source code,
configuration files, tests, split manifests, and dataset-acquisition helpers. It
does not include manuscript sources, compiled PDFs, reviewer worklogs, local result
directories, generated table CSVs, generated figure files, or raw datasets.

## Repository Contents

- `coverstress/`: experiment contracts, fail-closed evidence lifecycle, conformal
  adapters, datasets, metrics, analysis routines, generic claim-to-evidence
  mapping, and CLI.
- `configs/`: experiment cells, versioned gate specifications, method-fidelity
  status, data roles, predictors, shifts, metrics, and split manifests.
- `scripts/download_datasets.py`: conservative dataset downloader/stager for public
  real-tier datasets.
- `coverstress reproduce-case-study`: installed, venue-neutral 480-cell workflow.
- `scripts/reproduce_public_case_study.py`: compatibility wrapper for that command.
- `docs/` and `tutorials/`: API, evidence-contract, and worked workflow guidance.
- `tests/`: unit and smoke tests for core benchmark behavior.
- `pyproject.toml`: package metadata and Python dependencies.
- `environment.lock.yml`: environment snapshot used for local reproduction.

## Installation

Use Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip wheel . --no-deps --wheel-dir dist
python -m pip install dist/coverstress-0.2.0-py3-none-any.whl
```

For development and test execution, install the source checkout explicitly:

```bash
python -m pip install -e ".[dev]"
```

The release gate builds the wheel, installs it into a fresh Python 3.12
environment, and runs the documented supported commands there. The conda
`environment.lock.yml` remains an environment snapshot rather than the
distribution artifact.

## Quick Contract Run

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

Declare the complete case-study universe without running it. An explicit workspace
root keeps generated files outside the source checkout:

```bash
workspace_root="$(mktemp -d)"
coverstress reproduce-case-study \
  --workspace-root "${workspace_root}" \
  --plan-only
```

The full public-data workflow is:

```bash
coverstress reproduce-case-study \
  --workspace-root /path/to/empty/workspace \
  --cifar10-archive /path/to/cifar-10-python.tar.gz \
  --cifar10c-archive /path/to/CIFAR-10-C.tar \
  --folktables-snapshot-root /path/to/fixed/folktables-snapshots \
  --device cuda:0 \
  --batch-size 64
```

The command uses installed, checksummed resources rather than paths in a source
checkout. It records the scientific gate decision without treating a blocked
confirmatory escalation as a software failure. Its portable output is
`audit/coverstress_case_study/portable_bundle`.

## Evidence Lifecycle

The stable commands are:

```bash
coverstress evidence-manifest --help
coverstress evaluation-gate --help
coverstress analyze-evidence --help
coverstress method-fidelity --help
coverstress validate-infrastructure --help
coverstress reproduce-case-study --help
coverstress compare-evidence-bundles --help
```

See `docs/evidence-contract.md` for inclusion rules and `docs/api.md` for complete
examples. The two executable walkthroughs are under `tutorials/`.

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
python -m ruff check coverstress tests scripts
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

## License

CoverStress is released under the Apache License 2.0. See `LICENSE`.
