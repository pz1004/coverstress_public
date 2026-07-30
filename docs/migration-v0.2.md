# Migrating to CoverStress v0.2

Version 0.2 narrows the installed command surface to reusable experiment and
evidence controls. The supported commands are:

- `doctor`, `run-group`, and `aggregate`;
- `evidence-manifest`, `evaluation-gate`, `analyze-evidence`, and
  `method-fidelity`;
- `validate-infrastructure`;
- `reproduce-case-study` and `compare-evidence-bundles`;
- `materialize-cifar10-source` and `materialize-cifar10c`.

The evidence universes are `diagnostic`, `confirmatory`, and `release`. The old
`full` spelling remains a deprecated alias for `confirmatory`.

## Superseded functionality

| Earlier functionality | v0.2 route |
|---|---|
| IEEE-specific diagnostic gate | `evaluation-gate --gate-spec ...` |
| IEEE-specific analysis | `analyze-evidence` |
| Hard-coded validation matrix | `validate-infrastructure --fault-spec ...` |
| TMLR audit output root | `audit/coverstress_case_study` |
| Source-checkout reproduction script | installed `reproduce-case-study` command |
| Row-order reproduction comparison | keyed `compare-evidence-bundles` command |
| Recursive result discovery | explicit `--result-root` values in `evidence-manifest` |
| Submission-package and manuscript readiness utilities | intentionally outside the public package |
| Manuscript-era plotting utilities | publication scripts consume frozen CSV reports |
| Legacy release and venue audit commands | no installed replacement; these are not scientific APIs |

The v0.2 command boundary is intentional. Existing private audits remain
historical records, but they are not installed or documented as public software
interfaces.
