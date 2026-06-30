"""Experiment-manifest declaration audit helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.utils import ensure_dir, load_yaml

EXPECTED_RQ_METHODS: dict[str, tuple[str, ...]] = {
    "rq1": ("split",),
    "rq1b": ("split", "aps", "raps", "cqr"),
    "rq2": ("split", "aps", "raps"),
    "rq3": (
        "split",
        "weighted_oracle",
        "weighted_estimated_logistic",
        "bbse_label_shift",
        "lr_qr",
    ),
    "rq4": ("split", "enbpi", "aci", "agaci", "cptc", "mscp"),
    "rq5": ("split",),
}

EXPECTED_RQ_SEEDS = 100
EXPECTED_SYNTHETIC_RHO_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
EXPECTED_RQ4_HORIZONS = (1, 3, 6, 12)
EXPECTED_RQ5_N_CAL_GRID = (50, 100, 200, 500, 1000, 2000)
EXPECTED_TABLE_S1_SLICES = ("class", "demographic", "domain")
EXPECTED_TABLE_S1_MIN_N = 50
EXPECTED_TABLE_A1_TAU_GRID = (0.01, 0.02, 0.05)
EXPECTED_RQ_REQUIRES: dict[str, tuple[str, ...]] = {
    "rq1": ("base_model_id", "realized_c2st_auc"),
    "rq1b": ("base_model_id",),
}
EXPECTED_RQ_GUARDS: dict[str, tuple[str, ...]] = {
    "rq3": ("density_ratio_scope", "bbse_failure_exclusion"),
    "rq4": ("temporal_fairness", "horizon_shape"),
}
EXPECTED_RQ5_TIERS = ("synthetic", "tabular")


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, set)):
        return tuple(value)
    return (value,)


def _sorted_strings(values: Any) -> tuple[str, ...]:
    return tuple(sorted(str(value) for value in _as_tuple(values)))


def _sorted_numbers(values: Any) -> tuple[float, ...]:
    return tuple(sorted(float(value) for value in _as_tuple(values)))


def _seed_budget(value: Any) -> int:
    if isinstance(value, int):
        return int(value)
    if isinstance(value, (list, tuple, set)):
        return len(value)
    return 0


def _fmt(values: Any) -> str:
    if isinstance(values, (list, tuple, set)):
        return ",".join(str(value) for value in values)
    return str(values)


def _row(
    *,
    manifest: str,
    check_id: str,
    passed: bool,
    observed: Any,
    expected: Any,
    config_path: Path,
    details: str,
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "check_id": check_id,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "observed": _fmt(observed),
        "expected": _fmt(expected),
        "config_path": str(config_path),
        "scope": "manifest_declaration",
        "details": details,
    }


def _load_manifest(config_dir: Path, manifest: str) -> tuple[Path, dict[str, Any] | None]:
    path = config_dir / f"{manifest}.yaml"
    if not path.exists():
        return path, None
    return path, load_yaml(path)


def _check_methods(
    *,
    manifest: str,
    data: dict[str, Any],
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    expected = EXPECTED_RQ_METHODS[manifest]
    observed = _sorted_strings(data.get("methods"))
    rows.append(
        _row(
            manifest=manifest,
            check_id="methods_exact",
            passed=observed == tuple(sorted(expected)),
            observed=observed,
            expected=tuple(sorted(expected)),
            config_path=path,
            details="RQ method set must match the implementation-plan declaration.",
        )
    )


def _check_seed_budget(
    *,
    manifest: str,
    data: dict[str, Any],
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    observed = _seed_budget(data.get("seeds"))
    rows.append(
        _row(
            manifest=manifest,
            check_id="seed_budget",
            passed=observed == EXPECTED_RQ_SEEDS,
            observed=observed,
            expected=EXPECTED_RQ_SEEDS,
            config_path=path,
            details="RQ manifests must declare S=100, either as integer 100 or 100 seeds.",
        )
    )


def _check_contains(
    *,
    manifest: str,
    data: dict[str, Any],
    path: Path,
    rows: list[dict[str, Any]],
    field: str,
    expected: tuple[str, ...],
    check_id: str,
    details: str,
) -> None:
    observed = _sorted_strings(data.get(field))
    expected_sorted = tuple(sorted(expected))
    rows.append(
        _row(
            manifest=manifest,
            check_id=check_id,
            passed=set(expected_sorted).issubset(set(observed)),
            observed=observed,
            expected=expected_sorted,
            config_path=path,
            details=details,
        )
    )


def build_manifest_audit_report(
    config_dir: str | Path = "configs/experiments",
    output: str | Path | None = None,
    *,
    base_config: str | Path = "configs/base.yaml",
    shift_config_dir: str | Path = "configs/shifts",
) -> pd.DataFrame:
    """Audit experiment-manifest declarations against the implementation guide.

    This report verifies pre-registered manifest fields only. It does not prove
    that the full grid has been executed or that result artifacts are populated.
    """

    config_root = Path(config_dir)
    base_path = Path(base_config)
    shift_root = Path(shift_config_dir)
    rows: list[dict[str, Any]] = []

    for manifest in EXPECTED_RQ_METHODS:
        path, data = _load_manifest(config_root, manifest)
        if data is None:
            rows.append(
                _row(
                    manifest=manifest,
                    check_id="config_exists",
                    passed=False,
                    observed="missing",
                    expected="exists",
                    config_path=path,
                    details="Required RQ manifest is absent.",
                )
            )
            continue
        rows.append(
            _row(
                manifest=manifest,
                check_id="experiment_id",
                passed=data.get("experiment_id") == manifest,
                observed=data.get("experiment_id", "missing"),
                expected=manifest,
                config_path=path,
                details="Manifest ID must match its file stem.",
            )
        )
        _check_methods(manifest=manifest, data=data, path=path, rows=rows)
        _check_seed_budget(manifest=manifest, data=data, path=path, rows=rows)
        if manifest in EXPECTED_RQ_REQUIRES:
            _check_contains(
                manifest=manifest,
                data=data,
                path=path,
                rows=rows,
                field="requires" if manifest == "rq1" else "groupby_required",
                expected=EXPECTED_RQ_REQUIRES[manifest],
                check_id="required_fields",
                details="Manifest must name fields needed for the planned aggregate.",
            )
        if manifest in EXPECTED_RQ_GUARDS:
            _check_contains(
                manifest=manifest,
                data=data,
                path=path,
                rows=rows,
                field="guards",
                expected=EXPECTED_RQ_GUARDS[manifest],
                check_id="guard_declarations",
                details="Manifest must declare the guide-required leakage/fairness guards.",
            )
        if manifest == "rq4":
            observed = tuple(int(value) for value in _sorted_numbers(data.get("horizons")))
            rows.append(
                _row(
                    manifest=manifest,
                    check_id="horizons_exact",
                    passed=observed == EXPECTED_RQ4_HORIZONS,
                    observed=observed,
                    expected=EXPECTED_RQ4_HORIZONS,
                    config_path=path,
                    details="RQ4 must use the shared multi-step horizon tensor.",
                )
            )
        if manifest == "rq5":
            observed = tuple(int(value) for value in _sorted_numbers(data.get("n_cal_grid")))
            rows.append(
                _row(
                    manifest=manifest,
                    check_id="n_cal_grid_exact",
                    passed=observed == EXPECTED_RQ5_N_CAL_GRID,
                    observed=observed,
                    expected=EXPECTED_RQ5_N_CAL_GRID,
                    config_path=path,
                    details="RQ5 must use the planned calibration-size grid.",
                )
            )
            _check_contains(
                manifest=manifest,
                data=data,
                path=path,
                rows=rows,
                field="tiers",
                expected=EXPECTED_RQ5_TIERS,
                check_id="tiers_declared",
                details="RQ5 is limited to synthetic and tabular tiers in the guide.",
            )

    s1_path, s1_data = _load_manifest(config_root, "table_s1_worst_slice")
    if s1_data is None:
        rows.append(
            _row(
                manifest="table_s1_worst_slice",
                check_id="config_exists",
                passed=False,
                observed="missing",
                expected="exists",
                config_path=s1_path,
                details="Worst-slice companion-table manifest is absent.",
            )
        )
    else:
        observed_slices = _sorted_strings(s1_data.get("structural_slices"))
        rows.append(
            _row(
                manifest="table_s1_worst_slice",
                check_id="structural_slices_exact",
                passed=observed_slices == tuple(sorted(EXPECTED_TABLE_S1_SLICES)),
                observed=observed_slices,
                expected=tuple(sorted(EXPECTED_TABLE_S1_SLICES)),
                config_path=s1_path,
                details="Worst-slice metrics may use only structural slicers.",
            )
        )
        rows.append(
            _row(
                manifest="table_s1_worst_slice",
                check_id="min_slice_n",
                passed=int(s1_data.get("min_slice_n", -1)) == EXPECTED_TABLE_S1_MIN_N,
                observed=s1_data.get("min_slice_n", "missing"),
                expected=EXPECTED_TABLE_S1_MIN_N,
                config_path=s1_path,
                details="Primary worst-slice minima require the planned minimum slice size.",
            )
        )

    a1_path, a1_data = _load_manifest(config_root, "table_a1_violation_sensitivity")
    if a1_data is None:
        rows.append(
            _row(
                manifest="table_a1_violation_sensitivity",
                check_id="config_exists",
                passed=False,
                observed="missing",
                expected="exists",
                config_path=a1_path,
                details="Violation-rate sensitivity manifest is absent.",
            )
        )
    else:
        observed_tau = _sorted_numbers(a1_data.get("tau_grid"))
        rows.append(
            _row(
                manifest="table_a1_violation_sensitivity",
                check_id="tau_grid_exact",
                passed=observed_tau == EXPECTED_TABLE_A1_TAU_GRID,
                observed=observed_tau,
                expected=EXPECTED_TABLE_A1_TAU_GRID,
                config_path=a1_path,
                details="Table A1 must audit the planned VR_tau sensitivity grid.",
            )
        )

    if base_path.exists():
        base = load_yaml(base_path)
        observed_seed_budget = _seed_budget(base.get("seeds"))
        rows.append(
            _row(
                manifest="base",
                check_id="base_seed_budget",
                passed=observed_seed_budget == EXPECTED_RQ_SEEDS,
                observed=observed_seed_budget,
                expected=EXPECTED_RQ_SEEDS,
                config_path=base_path,
                details="Global base config should declare the full benchmark seed budget.",
            )
        )
        observed_n_cal = tuple(int(value) for value in _sorted_numbers(base.get("n_cal_grid")))
        primary_n_cal = int(base.get("primary_n_cal", -1))
        rows.append(
            _row(
                manifest="base",
                check_id="base_primary_n_cal",
                passed=primary_n_cal in observed_n_cal,
                observed=primary_n_cal,
                expected="member_of_n_cal_grid",
                config_path=base_path,
                details="Non-RQ5 manifests should use a declared primary calibration size.",
            )
        )
        rows.append(
            _row(
                manifest="base",
                check_id="base_n_cal_grid",
                passed=observed_n_cal == EXPECTED_RQ5_N_CAL_GRID,
                observed=observed_n_cal,
                expected=EXPECTED_RQ5_N_CAL_GRID,
                config_path=base_path,
                details="Global base config should expose the full RQ5 calibration grid.",
            )
        )
        rows.append(
            _row(
                manifest="base",
                check_id="base_min_slice_n",
                passed=int(base.get("min_slice_n", -1)) == EXPECTED_TABLE_S1_MIN_N,
                observed=base.get("min_slice_n", "missing"),
                expected=EXPECTED_TABLE_S1_MIN_N,
                config_path=base_path,
                details="Global base config should match the Table S1 slice threshold.",
            )
        )
        observed_tau = _sorted_numbers(base.get("tau_grid"))
        rows.append(
            _row(
                manifest="base",
                check_id="base_tau_grid",
                passed=observed_tau == EXPECTED_TABLE_A1_TAU_GRID,
                observed=observed_tau,
                expected=EXPECTED_TABLE_A1_TAU_GRID,
                config_path=base_path,
                details="Global base config should match the Table A1 tau grid.",
            )
        )
    else:
        rows.append(
            _row(
                manifest="base",
                check_id="base_config_exists",
                passed=False,
                observed="missing",
                expected="exists",
                config_path=base_path,
                details="Global base config is required for shared thresholds.",
            )
        )

    for shift_name in ("covariate", "label", "temporal"):
        shift_path = shift_root / f"{shift_name}.yaml"
        if not shift_path.exists():
            rows.append(
                _row(
                    manifest=f"shift_{shift_name}",
                    check_id="shift_config_exists",
                    passed=False,
                    observed="missing",
                    expected="exists",
                    config_path=shift_path,
                    details="Synthetic shift config is required for full-grid declaration.",
                )
            )
            continue
        shift = load_yaml(shift_path)
        observed_rho = _sorted_numbers(shift.get("rho_grid"))
        rows.append(
            _row(
                manifest=f"shift_{shift_name}",
                check_id="rho_grid_exact",
                passed=observed_rho == EXPECTED_SYNTHETIC_RHO_GRID,
                observed=observed_rho,
                expected=EXPECTED_SYNTHETIC_RHO_GRID,
                config_path=shift_path,
                details="Synthetic shift configs must declare the guide rho grid.",
            )
        )

    report = pd.DataFrame(rows).sort_values(["manifest", "check_id"]).reset_index(drop=True)
    return _write_csv(report, output) if output is not None else report


def assert_manifest_audit_pass(
    config_dir: str | Path = "configs/experiments",
    output: str | Path | None = None,
    *,
    base_config: str | Path = "configs/base.yaml",
    shift_config_dir: str | Path = "configs/shifts",
) -> pd.DataFrame:
    """Raise if any experiment-manifest declaration check fails."""

    report = build_manifest_audit_report(
        config_dir,
        output,
        base_config=base_config,
        shift_config_dir=shift_config_dir,
    )
    failures = report.loc[~report["passed"].astype(bool)]
    if not failures.empty:
        reasons = "; ".join(
            f"{row.manifest}:{row.check_id} observed={row.observed} expected={row.expected}"
            for row in failures.itertuples(index=False)
        )
        raise ValueError(f"manifest audit failed: {reasons}")
    return report
