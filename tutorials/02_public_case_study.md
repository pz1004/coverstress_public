# Tutorial 2: Run the Public Case-Study Workflow

The workflow keeps every generated file beneath an explicit workspace root and
refuses to overwrite an existing data, result, configuration, or audit directory.

## 1. Declare the scientific universe

The plan-only command needs no dataset or CIFAR-10-C archive.

```bash
workspace_root="$(mktemp -d)"
coverstress reproduce-case-study \
  --workspace-root "${workspace_root}" \
  --plan-only
python - <<PY
import pandas as pd
from pathlib import Path

root = Path("${workspace_root}")
cells = pd.read_csv(
    root / "audit/coverstress_case_study/diagnostic_expected_cells.csv"
)
assert len(cells) == 480
print(cells.groupby("dataset").size())
PY
```

Running the same command again fails closed because the audit output already exists.

## 2. Execute the public-data workflow

Obtain the official CIFAR-10-C archive separately, then run:

```bash
workspace_root="$(mktemp -d)"
coverstress reproduce-case-study \
  --workspace-root "${workspace_root}" \
  --cifar10-archive /absolute/path/to/cifar-10-python.tar.gz \
  --cifar10c-archive /absolute/path/to/CIFAR-10-C.tar \
  --folktables-snapshot-root /absolute/path/to/fixed/folktables \
  --device cuda:0 \
  --batch-size 64
```

The installed command stages fixed public snapshots, materializes CIFAR-10 and
CIFAR-10-C features, executes the 480 diagnostic cells, freezes a portable
manifest, builds the analysis tables, and applies the predeclared gate. A blocked
confirmatory escalation remains a successful infrastructure execution.

## 3. Verify the frozen universe

```bash
coverstress analyze-evidence \
  --evidence-manifest \
  "${workspace_root}/audit/coverstress_case_study/portable_bundle/evidence_manifest.json" \
  --output-dir "${workspace_root}/derived_analysis"
```

Compare a second independent workspace on declared keys and tolerances:

```bash
coverstress compare-evidence-bundles \
  --reference-bundle \
  "${workspace_root}/audit/coverstress_case_study/portable_bundle" \
  --candidate-bundle /path/to/second/portable_bundle \
  --output /path/to/run1_vs_run2.json
```

Do not replace seeds, admit pilot outputs, or reuse the diagnostic result as a
confirmatory performance claim.
