# Contributing to CoverStress

CoverStress accepts changes that strengthen the evaluation contract, add a
well-specified adapter, or improve reproducibility. A new result-producing path
must remain fail closed.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check coverstress tests scripts
```

## Contract requirements

- Declare every scientific cell before execution.
- Keep source, tuning, calibration, adaptation, C2ST, and test roles explicit.
- Add stable predictor, task-head, split, and selection provenance to records.
- Make missing, duplicate, unexpected, altered, or identity-inconsistent evidence
  an exclusion, not a warning.
- Add a fault-injection test for each new invariant.
- Do not silently change gate thresholds or eligibility rules. Add a versioned
  gate specification instead.

Pull requests should state the changed contract, its failure behavior, and the
smallest command that verifies the change.
