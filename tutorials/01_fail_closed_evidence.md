# Tutorial 1: Validate a Fail-Closed Evidence Contract

This tutorial exercises the infrastructure without downloading a dataset.

## 1. Check the supported environment

```bash
coverstress doctor
```

The command exits nonzero when a required runtime dependency cannot be imported.

## 2. Execute the registered fault suite

```bash
mkdir -p audit/tutorial_faults
fault_spec="$(
  python - <<'PY'
from importlib.resources import files

print(files("coverstress.resources").joinpath("validation/fault_injection_v1.yaml"))
PY
)"
coverstress validate-infrastructure \
  --fault-spec "${fault_spec}" \
  --output audit/tutorial_faults/report.csv
```

The report has four valid controls and 24 injected defects. The command succeeds
only when all controls remain included and every defect produces its registered
reason.

## 3. Inspect the machine-readable result

```bash
python - <<'PY'
import pandas as pd

report = pd.read_csv("audit/tutorial_faults/report.csv")
assert len(report) == 28
assert (report["case_type"] == "control").sum() == 4
assert (report["case_type"] == "fault").sum() == 24
assert report["detection_status"].astype(bool).all()
assert report["valid_control_status"].astype(bool).all()
print(report.groupby("detection_layer")["fault_id"].count())
PY
```

This is a validation tutorial, not a claim that cryptographic hashes establish
authorship or that the suite proves third-party algorithms correct.
