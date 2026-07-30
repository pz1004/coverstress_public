# Public API

CoverStress exposes its stable workflow through the `coverstress` command. Python
functions remain available for integration, but CLI artifacts are the preferred
interchange boundary.

## Evidence manifest

```bash
coverstress evidence-manifest \
  --result-root results/diagnostic \
  --expected-cells audit/expected_cells.csv \
  --source configs/experiment.yaml \
  --universe diagnostic \
  --bundle-root /path/to/portable/bundle \
  --output audit/evidence_manifest.json \
  --assert-pass
```

`build_evidence_manifest` records expected and observed cells, source and record
hashes, the combined record checksum, coverage, inclusion status, and exact
exclusion reasons. With `--bundle-root`, every stored path is bundle-relative and
path traversal is rejected. `load_frozen_evidence_manifest` rechecks every frozen
hash after relocation.

## Evaluation gate

```bash
coverstress evaluation-gate \
  --evidence-manifest audit/evidence_manifest.json \
  --gate-spec configs/gates/coverstress_diagnostic_v1.yaml \
  --output audit/gate.json
```

The process exits normally when a gate evaluates to a negative scientific
decision. Add `--assert-pass` only when a failed escalation should fail an
automation job.

## Analysis

```bash
coverstress analyze-evidence \
  --evidence-manifest audit/evidence_manifest.json \
  --output-dir audit/analysis
```

The command emits configured-cell summaries, equal-dataset macroaverages, exact
paired method effects, temporal effects against MSCP, calibration-size contrasts,
and paired rank-reversal support. It refuses excluded or altered evidence.

## Method fidelity

```bash
coverstress method-fidelity \
  --evidence path/to/headline_reproductions.csv \
  --output audit/method_fidelity.csv
```

An adapter enters primary comparisons only when its configured published metric is
within the declared coverage or efficiency tolerance.

## Claim-to-evidence map

The Python API keeps manuscript wording separate from venue-specific submission
packaging:

```python
from coverstress.analysis.claim_map import assert_claim_evidence_map_pass

report = assert_claim_evidence_map_pass(
    "claims.csv",
    evidence_manifest="audit/evidence_manifest.json",
    output="audit/claim_evidence_map.csv",
)
```

Each input row declares `claim_id`, `manuscript_location`, `claim`,
`evidence_artifact`, `selector`, `statistic`, and `observed_value`. An optional
`expected_sha256` makes artifact drift fail the row. The report records the
verified evidence-universe label and current artifact checksum.

## Infrastructure validation

```bash
fault_spec="$(
  python - <<'PY'
from importlib.resources import files

print(files("coverstress.resources").joinpath("validation/fault_injection_v1.yaml"))
PY
)"
coverstress validate-infrastructure \
  --fault-spec "${fault_spec}" \
  --output audit/fault_injection.csv
```

The command runs four valid controls and 24 registered injected defects. It exits
nonzero if a defect escapes, a reason differs from its registration, or any valid
control is rejected.

## Public case study

```bash
coverstress reproduce-case-study \
  --workspace-root /path/to/empty/workspace \
  --plan-only
```

`--plan-only` declares all 480 scientific cells without requiring data. Outside
plan-only mode, the workflow requires an official CIFAR-10-C archive, uses explicit
model weights and an extraction policy, and keeps all data, generated
configurations, results, and audits under the workspace root. Existing output
roots are rejected rather than overwritten.

## Cross-workspace comparison

```bash
coverstress compare-evidence-bundles \
  --reference-bundle /path/to/run-1/portable_bundle \
  --candidate-bundle /path/to/run-2/portable_bundle \
  --output audit/run1_vs_run2.json
```

The comparison verifies both bundle indexes, merges records on declared scientific
keys, checks exact provenance fields, applies the registered numerical tolerances,
and compares gate decisions plus declared summary and paired-effect tables.
