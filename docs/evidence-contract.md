# Evidence contract

Each result belongs to one scientific cell keyed by method, dataset, domain
detail, shift and native intensity, seed, calibration size, target miscoverage,
base predictor, and forecast horizon. A manifest includes a universe only when:

- all expected cells are present exactly once;
- no unexpected cells or non-result JSON files are present;
- configuration hashes and all frozen source and record hashes match;
- classification labels, probability width, class count, and prediction-set size
  agree;
- source and target identities are disjoint;
- temporal methods do not use the deprecated `split` alias;
- RAPS has positive selected regularization and is not APS-identical; and
- method-selection provenance is internally consistent.

Universes are `diagnostic`, `confirmatory`, and `release`. The deprecated `full`
name maps to `confirmatory`. Pilot, smoke, and diagnostic roots cannot enter a
confirmatory or release manifest.

Gate specifications are versioned, checksum-frozen YAML inputs. Thresholds, grouping and pairing
keys, minimum seed counts, method eligibility, and decision labels are therefore
reviewable before results exist.
