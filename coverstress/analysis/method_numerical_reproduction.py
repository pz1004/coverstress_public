"""Deterministic numerical sanity checks for source-backed method adapters."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.methods import get_method
from coverstress.methods.lr_qr import LR_QR_SOURCE_ID
from coverstress.methods.time_series import CPTC_SOURCE_COMMIT, CPTC_SOURCE_REPO
from coverstress.utils import ensure_dir

DEFAULT_METHOD_NUMERICAL_REPRODUCTION_PATH = Path(
    "tables/p10_method_numerical_reproduction_current.csv"
)

HORIZONS = [1, 3, 6, 12]
STRICT_TOL = 1e-10
OPTIMIZER_TOL = 1e-6


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _row(
    *,
    check_id: str,
    method: str,
    source_reference: str,
    evidence_kind: str,
    passed: bool,
    observed: Any,
    expected: Any,
    tolerance: str,
    details: str,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "method": method,
        "source_reference": source_reference,
        "evidence_kind": evidence_kind,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "observed": _json(observed),
        "expected": _json(expected),
        "tolerance": tolerance,
        "details": details,
    }


def _failure_row(
    *,
    check_id: str,
    method: str,
    source_reference: str,
    evidence_kind: str,
    exc: Exception,
) -> dict[str, Any]:
    return _row(
        check_id=check_id,
        method=method,
        source_reference=source_reference,
        evidence_kind=evidence_kind,
        passed=False,
        observed={"exception": f"{exc.__class__.__name__}: {exc}"},
        expected={"exception": None},
        tolerance="no exception",
        details="method numerical reproduction check raised",
    )


def _safe_check(
    fn: Callable[[], dict[str, Any]],
    *,
    check_id: str,
    method: str,
    source_reference: str,
    evidence_kind: str,
) -> dict[str, Any]:
    try:
        return fn()
    except Exception as exc:  # pragma: no cover - defensive report path.
        return _failure_row(
            check_id=check_id,
            method=method,
            source_reference=source_reference,
            evidence_kind=evidence_kind,
            exc=exc,
        )


def _base_forecast_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y_cal = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.5, 2.4, 2.5, 3.8],
            [0.5, 1.7, 3.4, 4.6],
            [2.1, 2.8, 3.2, 3.7],
            [1.2, 2.2, 2.8, 4.2],
            [0.8, 1.9, 3.1, 4.4],
            [1.7, 2.6, 2.7, 3.9],
        ],
        dtype=float,
    )
    residuals = np.asarray(
        [
            [0.1, -0.2, 0.3, -0.4],
            [-0.5, 0.1, -0.2, 0.2],
            [0.2, -0.3, 0.1, -0.1],
            [-0.4, 0.4, -0.5, 0.3],
            [0.3, -0.1, 0.4, -0.2],
            [-0.2, 0.2, -0.3, 0.5],
            [0.5, -0.4, 0.2, -0.3],
        ],
        dtype=float,
    )
    y_pred_cal = y_cal - residuals
    y_test = np.asarray(
        [
            [1.1, 2.1, 3.2, 4.1],
            [0.7, 1.8, 2.9, 4.5],
            [1.9, 2.5, 3.0, 3.8],
        ],
        dtype=float,
    )
    y_pred_test = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0],
            [0.9, 1.6, 3.2, 4.2],
            [1.6, 2.7, 2.8, 4.0],
        ],
        dtype=float,
    )
    return y_cal, y_pred_cal, y_test, y_pred_test


def _expected_split_intervals() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_hat = np.asarray([0.5, 0.4, 0.5, 0.5], dtype=float)
    lower = np.asarray(
        [
            [0.5, 1.6, 2.5, 3.5],
            [0.4, 1.2, 2.7, 3.7],
            [1.1, 2.3, 2.3, 3.5],
        ],
        dtype=float,
    )
    upper = np.asarray(
        [
            [1.5, 2.4, 3.5, 4.5],
            [1.4, 2.0, 3.7, 4.7],
            [2.1, 3.1, 3.3, 4.5],
        ],
        dtype=float,
    )
    return q_hat, lower, upper


def _max_abs_diff(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))))


def _check_mscp_source_paper_numeric_sanity() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _base_forecast_fixture()
    expected_q, expected_lower, expected_upper = _expected_split_intervals()
    result = get_method("mscp").run(
        alpha=0.25,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    observed_q = np.asarray(result.metadata["horizon_quantiles"], dtype=float)
    diffs = {
        "q": _max_abs_diff(observed_q, expected_q),
        "lower": _max_abs_diff(result.lower, expected_lower),
        "upper": _max_abs_diff(result.upper, expected_upper),
    }
    passed = all(value <= STRICT_TOL for value in diffs.values())
    return _row(
        check_id="mscp_source_paper_numeric_sanity",
        method="mscp",
        source_reference="implementation_plan_gate_11:MSCP",
        evidence_kind="source_paper_numeric_sanity",
        passed=passed,
        observed={"max_abs_diff": diffs, "horizon_quantiles": observed_q.tolist()},
        expected={"horizon_quantiles": expected_q.tolist()},
        tolerance=f"max_abs_diff <= {STRICT_TOL:g}",
        details="MSCP fixed fixture reproduces the expected horizonwise split-conformal intervals.",
    )


def _check_enbpi_source_paper_numeric_sanity() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _base_forecast_fixture()
    expected_q, expected_lower, expected_upper = _expected_split_intervals()
    offsets = np.asarray(
        [
            [0.0, 0.05, -0.05, 0.1],
            [0.1, -0.05, 0.0, -0.1],
            [-0.1, 0.0, 0.05, 0.0],
        ],
        dtype=float,
    )
    ensemble_cal = np.stack([y_pred_cal + offset for offset in offsets], axis=1)
    ensemble_test = np.stack([y_pred_test + offset for offset in offsets], axis=1)
    result = get_method("enbpi").run(
        alpha=0.25,
        y_cal=y_cal,
        ensemble_pred_cal=ensemble_cal,
        y_test=y_test,
        ensemble_pred_test=ensemble_test,
        horizons=HORIZONS,
    )
    observed_q = np.asarray(result.metadata["horizon_quantiles"], dtype=float)
    diffs = {
        "q": _max_abs_diff(observed_q, expected_q),
        "y_pred": _max_abs_diff(result.y_pred, y_pred_test),
        "lower": _max_abs_diff(result.lower, expected_lower),
        "upper": _max_abs_diff(result.upper, expected_upper),
    }
    passed = all(value <= STRICT_TOL for value in diffs.values())
    return _row(
        check_id="enbpi_source_paper_numeric_sanity",
        method="enbpi",
        source_reference="Xu_and_Xie_2021:EnbPI",
        evidence_kind="source_paper_numeric_sanity",
        passed=passed,
        observed={"max_abs_diff": diffs, "ensemble_size": result.metadata["ensemble_size"]},
        expected={"horizon_quantiles": expected_q.tolist(), "ensemble_size": 3},
        tolerance=f"max_abs_diff <= {STRICT_TOL:g}",
        details=(
            "EnbPI fixed ensemble fixture reproduces ensemble-mean "
            "residual-quantile intervals."
        ),
    )


def _check_agaci_source_paper_numeric_sanity() -> dict[str, Any]:
    y_cal, y_pred_cal, _, y_pred_test = _base_forecast_fixture()
    y_test = np.asarray(
        [
            [2.0, 0.0, 4.0, 2.0],
            [0.0, 3.0, 5.0, 3.0],
            [1.9, 2.5, 3.0, 3.8],
        ],
        dtype=float,
    )
    expected_lower = np.asarray(
        [
            [0.5, 1.6, 2.5, 3.5],
            [-0.1, -0.4, 2.2, 2.2],
            [0.6, 0.7, 1.0, 2.0],
        ],
        dtype=float,
    )
    expected_upper = np.asarray(
        [
            [1.5, 2.4, 3.5, 4.5],
            [1.9, 3.6, 4.2, 6.2],
            [2.6, 4.7, 4.6, 6.0],
        ],
        dtype=float,
    )
    expected_mean_width = 2.45
    result = get_method("agaci", gamma_grid=[0.05, 0.2]).run(
        alpha=0.25,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    diffs = {
        "lower": _max_abs_diff(result.lower, expected_lower),
        "upper": _max_abs_diff(result.upper, expected_upper),
        "mean_interval_length": abs(float(result.mean_interval_length) - expected_mean_width),
    }
    passed = all(value <= STRICT_TOL for value in diffs.values())
    return _row(
        check_id="agaci_source_paper_numeric_sanity",
        method="agaci",
        source_reference="Zaffran_et_al_2022:AgACI",
        evidence_kind="source_paper_numeric_sanity",
        passed=passed,
        observed={
            "max_abs_diff": diffs,
            "gamma_grid": result.metadata["gamma_grid"],
            "mean_interval_length": result.mean_interval_length,
        },
        expected={"gamma_grid": [0.05, 0.2], "mean_interval_length": expected_mean_width},
        tolerance=f"max_abs_diff <= {STRICT_TOL:g}",
        details="AgACI fixed drift fixture reproduces the conservative envelope over ACI members.",
    )


def _check_cptc_released_code_boundary_numeric_sanity() -> dict[str, Any]:
    y = np.asarray([0.0, 0.2, 0.1, 0.4, 1.4, 1.6, 1.5, 1.7], dtype=float)[:, None]
    y_pred = np.asarray([0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 1.2, 1.3], dtype=float)[:, None]
    z_prob = np.asarray(
        [
            [0.8, 0.2],
            [0.7, 0.3],
            [0.6, 0.4],
            [0.55, 0.45],
            [0.3, 0.7],
            [0.2, 0.8],
            [0.25, 0.75],
            [0.15, 0.85],
        ],
        dtype=float,
    )
    z_mean = np.stack([y_pred[:, 0] - 0.05, y_pred[:, 0] + 0.05], axis=1)[:, :, None]
    expected_lower = np.asarray([-0.29, 0.49, 0.59, 0.6, 0.7], dtype=float)
    expected_upper = np.asarray([0.99, 1.429, 1.538, 1.9, 2.0], dtype=float)
    expected_covered = np.asarray([True, True, False, True, True], dtype=bool)
    expected_selected = np.asarray([2, 2, 2, 2, 2], dtype=int)
    expected_mean_width = 1.1534
    expected_final_alpha = {0: 0.23, 1: 0.17}
    expected_alpha_path = [
        {0: 0.2, 1: 0.23},
        {0: 0.2, 1: 0.26},
        {0: 0.2, 1: 0.14},
        {0: 0.23, 1: 0.14},
        {0: 0.23, 1: 0.17},
    ]
    result = get_method(
        "cptc",
        gamma=0.15,
        min_residuals=2,
        max_width=1.0,
        state_probability_threshold=0.25,
    ).run(
        alpha=0.2,
        y=y,
        y_pred=y_pred,
        z_prob=z_prob,
        z_mean=z_mean,
        warm_start=3,
        seed=7,
        horizons=HORIZONS,
    )
    lower_diff = _max_abs_diff(result.lower, expected_lower)
    upper_diff = _max_abs_diff(result.upper, expected_upper)
    mean_width_diff = abs(float(result.mean_interval_length) - expected_mean_width)
    final_alpha = result.metadata["final_alpha_by_state"]
    final_alpha_diff = max(abs(float(final_alpha[k]) - v) for k, v in expected_final_alpha.items())
    alpha_path = result.metadata["alpha_path"]
    alpha_path_diff = max(
        abs(float(observed[state]) - expected[state])
        for observed, expected in zip(alpha_path, expected_alpha_path, strict=True)
        for state in expected
    )
    selected_equal = bool(np.array_equal(result.selected_state_count, expected_selected))
    covered_equal = bool(np.array_equal(result.covered, expected_covered))
    passed = (
        lower_diff <= STRICT_TOL
        and upper_diff <= STRICT_TOL
        and mean_width_diff <= STRICT_TOL
        and final_alpha_diff <= STRICT_TOL
        and alpha_path_diff <= STRICT_TOL
        and selected_equal
        and covered_equal
        and result.metadata["source_repo"] == CPTC_SOURCE_REPO
        and result.metadata["source_commit"] == CPTC_SOURCE_COMMIT
    )
    return _row(
        check_id="cptc_released_code_boundary_numeric_sanity",
        method="cptc",
        source_reference=f"{CPTC_SOURCE_REPO}@{CPTC_SOURCE_COMMIT}",
        evidence_kind="released_code_boundary_numeric_sanity",
        passed=passed,
        observed={
            "lower_max_abs_diff": lower_diff,
            "upper_max_abs_diff": upper_diff,
            "mean_width_diff": mean_width_diff,
            "final_alpha_diff": final_alpha_diff,
            "alpha_path_diff": alpha_path_diff,
            "covered_equal": covered_equal,
            "selected_equal": selected_equal,
        },
        expected={
            "covered": expected_covered.astype(int).tolist(),
            "selected_state_count": expected_selected.tolist(),
            "mean_interval_length": expected_mean_width,
        },
        tolerance=f"numeric diffs <= {STRICT_TOL:g}; boolean arrays exact",
        details="CPTC fixed sequence reproduces state-union intervals and statewise alpha updates.",
    )


def _lr_qr_fixture() -> tuple[np.ndarray, ...]:
    proba_cal = np.asarray(
        [
            [0.82, 0.12, 0.06],
            [0.15, 0.78, 0.07],
            [0.22, 0.18, 0.60],
            [0.70, 0.20, 0.10],
            [0.10, 0.72, 0.18],
            [0.25, 0.30, 0.45],
            [0.55, 0.35, 0.10],
            [0.12, 0.28, 0.60],
        ],
        dtype=float,
    )
    y_cal = np.asarray([0, 1, 2, 0, 1, 2, 0, 2], dtype=int)
    proba_test = np.asarray(
        [
            [0.76, 0.18, 0.06],
            [0.18, 0.67, 0.15],
            [0.22, 0.24, 0.54],
            [0.45, 0.42, 0.13],
        ],
        dtype=float,
    )
    y_test = np.asarray([0, 1, 2, 1], dtype=int)
    base_cal = np.column_stack(
        [np.linspace(-1, 1, 8), np.linspace(0.5, -0.5, 8), np.sin(np.arange(8))]
    )
    base_src = np.column_stack(
        [np.linspace(-1.2, 1.2, 10), np.linspace(0.6, -0.6, 10), np.sin(np.arange(10))]
    )
    base_tgt = base_src + np.asarray([0.4, -0.2, 0.1], dtype=float)
    base_test = np.column_stack(
        [
            [-0.8, -0.1, 0.5, 0.9],
            [0.4, 0.1, -0.2, -0.4],
            [0.2, 0.6, -0.3, 0.1],
        ]
    )

    def expand(array: np.ndarray) -> np.ndarray:
        repeats = int(np.ceil(260 / array.shape[1]))
        return np.tile(array, (1, repeats))[:, :260]

    return (
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        expand(base_cal),
        expand(base_src),
        expand(base_tgt),
        expand(base_test),
    )


def _check_lr_qr_source_paper_numeric_sanity() -> dict[str, Any]:
    (
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        x_cal,
        x_source,
        x_target,
        x_test,
    ) = _lr_qr_fixture()
    result = get_method("lr_qr", max_iter=300, lambda_reg=0.02).run(
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        alpha=0.2,
        X_cal=x_cal,
        X_source_unlabeled=x_source,
        X_target_unlabeled=x_target,
        X_test=x_test,
        tier="vision",
        lambda_reg=0.02,
        max_iter=300,
    )
    expected_sets = np.asarray(
        [
            [True, False, False],
            [False, True, False],
            [False, False, True],
            [True, False, False],
        ],
        dtype=bool,
    )
    expected_covered = np.asarray([True, True, True, False], dtype=bool)
    expected_threshold = 0.4814239814135944
    threshold_diff = abs(float(result.threshold) - expected_threshold)
    passed = (
        threshold_diff <= OPTIMIZER_TOL
        and np.array_equal(result.prediction_sets, expected_sets)
        and np.array_equal(result.covered, expected_covered)
        and abs(float(result.mean_set_size) - 1.0) <= STRICT_TOL
        and result.metadata["source_paper"] == LR_QR_SOURCE_ID
        and result.metadata["feature_dim"] == 260
        and result.metadata["fit_success"] is True
        and result.metadata["uses_target_labels"] is False
        and result.metadata["uses_target_test_for_training"] is False
    )
    return _row(
        check_id="lr_qr_source_paper_numeric_sanity",
        method="lr_qr",
        source_reference=LR_QR_SOURCE_ID,
        evidence_kind="source_paper_numeric_sanity",
        passed=passed,
        observed={
            "threshold": result.threshold,
            "threshold_diff": threshold_diff,
            "prediction_sets": result.prediction_sets.astype(int).tolist(),
            "covered": result.covered.astype(int).tolist(),
            "mean_set_size": result.mean_set_size,
            "fit_success": result.metadata["fit_success"],
        },
        expected={
            "threshold": expected_threshold,
            "prediction_sets": expected_sets.astype(int).tolist(),
            "covered": expected_covered.astype(int).tolist(),
            "mean_set_size": 1.0,
        },
        tolerance=f"threshold_diff <= {OPTIMIZER_TOL:g}; sets and coverage exact",
        details=(
            "LR-QR high-dimensional fixture reproduces the learned threshold "
            "and prediction sets."
        ),
    )


METHOD_NUMERICAL_CHECKS: tuple[
    tuple[str, str, str, str, Callable[[], dict[str, Any]]], ...
] = (
    (
        "mscp_source_paper_numeric_sanity",
        "mscp",
        "implementation_plan_gate_11:MSCP",
        "source_paper_numeric_sanity",
        _check_mscp_source_paper_numeric_sanity,
    ),
    (
        "enbpi_source_paper_numeric_sanity",
        "enbpi",
        "Xu_and_Xie_2021:EnbPI",
        "source_paper_numeric_sanity",
        _check_enbpi_source_paper_numeric_sanity,
    ),
    (
        "agaci_source_paper_numeric_sanity",
        "agaci",
        "Zaffran_et_al_2022:AgACI",
        "source_paper_numeric_sanity",
        _check_agaci_source_paper_numeric_sanity,
    ),
    (
        "cptc_released_code_boundary_numeric_sanity",
        "cptc",
        f"{CPTC_SOURCE_REPO}@{CPTC_SOURCE_COMMIT}",
        "released_code_boundary_numeric_sanity",
        _check_cptc_released_code_boundary_numeric_sanity,
    ),
    (
        "lr_qr_source_paper_numeric_sanity",
        "lr_qr",
        LR_QR_SOURCE_ID,
        "source_paper_numeric_sanity",
        _check_lr_qr_source_paper_numeric_sanity,
    ),
)


def build_method_numerical_reproduction_report(output: str | Path) -> pd.DataFrame:
    """Build guide gate #11 numerical sanity evidence for method adapters."""

    rows = [
        _safe_check(
            fn,
            check_id=check_id,
            method=method,
            source_reference=source_reference,
            evidence_kind=evidence_kind,
        )
        for check_id, method, source_reference, evidence_kind, fn in METHOD_NUMERICAL_CHECKS
    ]
    return _write_csv(pd.DataFrame(rows), output)


def assert_method_numerical_reproduction_pass(output: str | Path) -> pd.DataFrame:
    """Build the numerical report and raise if any row fails."""

    report = build_method_numerical_reproduction_report(output)
    failures = report.loc[~report["passed"].astype(bool)]
    if not failures.empty:
        failed = ", ".join(failures["check_id"].astype(str).tolist())
        raise ValueError(f"method numerical reproduction failed: {failed}")
    return report


__all__ = [
    "DEFAULT_METHOD_NUMERICAL_REPRODUCTION_PATH",
    "METHOD_NUMERICAL_CHECKS",
    "assert_method_numerical_reproduction_pass",
    "build_method_numerical_reproduction_report",
]
