"""Adapter parity and sanity-check report builders."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.methods import get_method
from coverstress.methods.split import (
    ConformalPredictionResult,
    conformal_quantile,
    split_conformal_classification,
)
from coverstress.methods.time_series import CPTC_SOURCE_COMMIT, CPTC_SOURCE_REPO
from coverstress.utils import ensure_dir

HORIZONS = [1, 3, 6, 12]
CLASSIFICATION_COVERAGE_TOL = 0.03
SPLIT_SET_SIZE_TOL = 0.20
PROBABILITY_SET_SIZE_TOL = 0.40
CLASSIFICATION_THRESHOLD_TOL = 0.03


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _row(
    *,
    check_id: str,
    method: str,
    passed: bool,
    observed: Any,
    threshold: str,
    details: str,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "method": method,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "observed": observed,
        "threshold": threshold,
        "details": details,
    }


def _safe_check(fn: Callable[[], dict[str, Any]], *, check_id: str, method: str) -> dict[str, Any]:
    try:
        return fn()
    except Exception as exc:  # pragma: no cover - defensive report path.
        return _row(
            check_id=check_id,
            method=method,
            passed=False,
            observed=f"{exc.__class__.__name__}: {exc}",
            threshold="no exception",
            details="adapter parity check raised",
        )


def _forecast_fixture(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_cal = rng.normal(size=(80, 4))
    y_pred_cal = y_cal + rng.normal(scale=0.5, size=(80, 4))
    y_test = rng.normal(size=(30, 4))
    y_pred_test = y_test + rng.normal(scale=0.6, size=(30, 4))
    return y_cal, y_pred_cal, y_test, y_pred_test


def _classification_fixture(
    *,
    n_cal: int = 260,
    n_test: int = 160,
    n_classes: int = 3,
    seed: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = rng.gamma(shape=2.0, scale=1.0, size=(n_cal + n_test, n_classes))
    proba = raw / raw.sum(axis=1, keepdims=True)
    labels = np.asarray([rng.choice(n_classes, p=row) for row in proba], dtype=int)
    return proba[:n_cal], labels[:n_cal], proba[n_cal:], labels[n_cal:]


def _classification_diffs(
    reference: ConformalPredictionResult,
    candidates: dict[str, ConformalPredictionResult],
) -> tuple[float, float, float]:
    ref_cov = float(reference.covered.mean())
    ref_size = float(reference.mean_set_size)
    ref_threshold = float(reference.threshold)
    coverage_diff = max(
        abs(float(result.covered.mean()) - ref_cov) for result in candidates.values()
    )
    set_size_diff = max(
        abs(float(result.mean_set_size) - ref_size) for result in candidates.values()
    )
    threshold_diff = max(
        abs(float(result.threshold) - ref_threshold) for result in candidates.values()
    )
    return coverage_diff, set_size_diff, threshold_diff


def _check_split_cross_library_agreement() -> dict[str, Any]:
    proba_cal, y_cal, proba_test, y_test = _classification_fixture(seed=21)
    reference = split_conformal_classification(
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        alpha=0.1,
    )
    candidates = {
        method_name: get_method(method_name).run(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=0.1,
            seed=1,
        )
        for method_name in ("mapie_split", "crepes_split", "torchcp_split")
    }
    coverage_diff, set_size_diff, threshold_diff = _classification_diffs(reference, candidates)
    passed = (
        coverage_diff <= CLASSIFICATION_COVERAGE_TOL
        and set_size_diff <= SPLIT_SET_SIZE_TOL
        and threshold_diff <= CLASSIFICATION_THRESHOLD_TOL
    )
    return _row(
        check_id="split_cross_library_agreement",
        method="split",
        passed=passed,
        observed=(
            f"max_coverage_diff={coverage_diff:.6f};"
            f"max_set_size_diff={set_size_diff:.6f};"
            f"max_threshold_diff={threshold_diff:.6f}"
        ),
        threshold=(
            f"coverage<={CLASSIFICATION_COVERAGE_TOL};"
            f"set_size<={SPLIT_SET_SIZE_TOL};"
            f"threshold<={CLASSIFICATION_THRESHOLD_TOL}"
        ),
        details="Core, MAPIE, crepes, and TorchCP split adapters agree within tolerance.",
    )


def _check_probability_set_cross_library_agreement(score: str) -> dict[str, Any]:
    proba_cal, y_cal, proba_test, y_test = _classification_fixture(seed=22)
    torchcp_name = score
    mapie_name = f"mapie_{score}"
    reference = get_method(torchcp_name).run(
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        alpha=0.1,
        seed=1,
    )
    candidates = {
        mapie_name: get_method(mapie_name).run(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=0.1,
            seed=1,
        )
    }
    coverage_diff, set_size_diff, threshold_diff = _classification_diffs(reference, candidates)
    passed = (
        coverage_diff <= CLASSIFICATION_COVERAGE_TOL
        and set_size_diff <= PROBABILITY_SET_SIZE_TOL
        and threshold_diff <= CLASSIFICATION_THRESHOLD_TOL
    )
    return _row(
        check_id=f"{score}_cross_library_agreement",
        method=score,
        passed=passed,
        observed=(
            f"max_coverage_diff={coverage_diff:.6f};"
            f"max_set_size_diff={set_size_diff:.6f};"
            f"max_threshold_diff={threshold_diff:.6f}"
        ),
        threshold=(
            f"coverage<={CLASSIFICATION_COVERAGE_TOL};"
            f"set_size<={PROBABILITY_SET_SIZE_TOL};"
            f"threshold<={CLASSIFICATION_THRESHOLD_TOL}"
        ),
        details=f"TorchCP and MAPIE {score.upper()} adapters agree within tolerance.",
    )


def _check_mscp_horizon_shape() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=10)
    result = get_method("mscp").run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    passed = (
        result.covered.shape == y_test.shape
        and result.lower.shape == y_test.shape
        and result.metadata.get("horizons") == HORIZONS
        and set(result.horizon_coverage) == set(HORIZONS)
    )
    return _row(
        check_id="mscp_horizon_shape",
        method="mscp",
        passed=passed,
        observed=f"covered_shape={result.covered.shape};horizons={sorted(result.horizon_coverage)}",
        threshold="shape=(n_test,4), horizons=[1,3,6,12]",
        details="MSCP carries a horizon axis and horizon-specific quantiles.",
    )


def _check_mscp_quantiles_match_residuals() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=16)
    result = get_method("mscp").run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    scores = np.abs(y_cal - y_pred_cal)
    expected = np.asarray(
        [conformal_quantile(scores[:, idx], alpha=0.1) for idx in range(scores.shape[1])],
        dtype=float,
    )
    observed = np.asarray(result.metadata.get("horizon_quantiles"), dtype=float)
    max_diff = float(np.max(np.abs(observed - expected)))
    passed = (
        observed.shape == expected.shape
        and max_diff <= 1e-12
        and np.allclose(result.lower, y_pred_test - expected)
        and np.allclose(result.upper, y_pred_test + expected)
    )
    return _row(
        check_id="mscp_horizon_quantile_reproduction",
        method="mscp",
        passed=passed,
        observed=f"max_quantile_diff={max_diff:.6e}",
        threshold="horizon quantiles equal direct split-conformal residual quantiles",
        details="MSCP reproduces horizonwise split-conformal residual quantiles.",
    )


def _check_enbpi_ensemble_axis() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=11)
    rng = np.random.default_rng(12)
    ensemble_cal = np.stack(
        [y_pred_cal + rng.normal(scale=0.1, size=y_pred_cal.shape) for _ in range(5)],
        axis=1,
    )
    ensemble_test = np.stack(
        [y_pred_test + rng.normal(scale=0.1, size=y_pred_test.shape) for _ in range(5)],
        axis=1,
    )
    result = get_method("enbpi").run(
        alpha=0.1,
        y_cal=y_cal,
        ensemble_pred_cal=ensemble_cal,
        y_test=y_test,
        ensemble_pred_test=ensemble_test,
        horizons=HORIZONS,
    )
    passed = (
        result.covered.shape == y_test.shape
        and result.metadata.get("ensemble_size") == 5
        and result.mean_interval_length > 0.0
    )
    return _row(
        check_id="enbpi_ensemble_axis",
        method="enbpi",
        passed=passed,
        observed=f"ensemble_size={result.metadata.get('ensemble_size')};shape={result.covered.shape}",
        threshold="ensemble_size>=2 and output shape=(n_test,4)",
        details="EnbPI consumes a three-dimensional ensemble forecast tensor.",
    )


def _check_enbpi_degenerate_ensemble_matches_split() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=17)
    ensemble_cal = np.repeat(y_pred_cal[:, None, :], repeats=5, axis=1)
    ensemble_test = np.repeat(y_pred_test[:, None, :], repeats=5, axis=1)
    reference = get_method("mscp").run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    candidate = get_method("enbpi").run(
        alpha=0.1,
        y_cal=y_cal,
        ensemble_pred_cal=ensemble_cal,
        y_test=y_test,
        ensemble_pred_test=ensemble_test,
        horizons=HORIZONS,
    )
    max_lower_diff = float(np.max(np.abs(candidate.lower - reference.lower)))
    max_upper_diff = float(np.max(np.abs(candidate.upper - reference.upper)))
    coverage_equal = bool(np.array_equal(candidate.covered, reference.covered))
    passed = (
        max_lower_diff <= 1e-12
        and max_upper_diff <= 1e-12
        and coverage_equal
        and candidate.metadata.get("ensemble_size") == 5
    )
    return _row(
        check_id="enbpi_degenerate_ensemble_matches_split",
        method="enbpi",
        passed=passed,
        observed=(
            f"max_lower_diff={max_lower_diff:.6e};"
            f"max_upper_diff={max_upper_diff:.6e};"
            f"coverage_equal={coverage_equal}"
        ),
        threshold="identical ensemble members reproduce split/MSCP intervals",
        details="EnbPI collapses to horizonwise split conformal with a degenerate ensemble.",
    )


def _check_enbpi_quantiles_match_ensemble_mean_residuals() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=23)
    rng = np.random.default_rng(24)
    ensemble_cal = np.stack(
        [y_pred_cal + rng.normal(scale=0.12, size=y_pred_cal.shape) for _ in range(6)],
        axis=1,
    )
    ensemble_test = np.stack(
        [y_pred_test + rng.normal(scale=0.12, size=y_pred_test.shape) for _ in range(6)],
        axis=1,
    )
    candidate = get_method("enbpi").run(
        alpha=0.1,
        y_cal=y_cal,
        ensemble_pred_cal=ensemble_cal,
        y_test=y_test,
        ensemble_pred_test=ensemble_test,
        horizons=HORIZONS,
    )
    mean_cal = ensemble_cal.mean(axis=1)
    mean_test = ensemble_test.mean(axis=1)
    scores = np.abs(y_cal - mean_cal)
    expected = np.asarray(
        [conformal_quantile(scores[:, idx], alpha=0.1) for idx in range(scores.shape[1])],
        dtype=float,
    )
    observed = np.asarray(candidate.metadata.get("horizon_quantiles"), dtype=float)
    max_quantile_diff = float(np.max(np.abs(observed - expected)))
    max_lower_diff = float(np.max(np.abs(candidate.lower - (mean_test - expected))))
    max_upper_diff = float(np.max(np.abs(candidate.upper - (mean_test + expected))))
    passed = (
        max_quantile_diff <= 1e-12
        and max_lower_diff <= 1e-12
        and max_upper_diff <= 1e-12
        and candidate.metadata.get("rule") == "ensemble_mean_residual_quantile"
    )
    return _row(
        check_id="enbpi_ensemble_mean_residual_quantile_reproduction",
        method="enbpi",
        passed=passed,
        observed=(
            f"max_quantile_diff={max_quantile_diff:.6e};"
            f"max_lower_diff={max_lower_diff:.6e};"
            f"max_upper_diff={max_upper_diff:.6e}"
        ),
        threshold="intervals equal ensemble-mean forecast +/- residual quantiles",
        details="EnbPI reproduces the ensemble-mean residual-quantile formula.",
    )


def _check_aci_response() -> dict[str, Any]:
    base_scores = np.linspace(0.05, 2.0, 120)
    y_cal = np.tile(base_scores[:, None], (1, 4))
    y_pred_cal = np.zeros_like(y_cal)
    y_pred_test = np.zeros((40, 4))
    y_test = np.zeros((40, 4))
    y_test[20:] = 3.0
    static = get_method("mscp").run(
        alpha=0.2,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    adaptive = get_method("aci", gamma=0.05).run(
        alpha=0.2,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    alpha_path = np.asarray(adaptive.metadata["alpha_path"])
    post_static_width = float(np.mean(static.upper[20:] - static.lower[20:]))
    post_adaptive_width = float(np.mean(adaptive.upper[20:] - adaptive.lower[20:]))
    passed = bool(
        np.all(alpha_path[-1] < alpha_path[0])
        and post_adaptive_width >= post_static_width
    )
    return _row(
        check_id="aci_concept_drift_response",
        method="aci",
        passed=passed,
        observed=(
            f"final_alpha_mean={float(alpha_path[-1].mean()):.6f};"
            f"static_post_width={post_static_width:.6f};"
            f"aci_post_width={post_adaptive_width:.6f}"
        ),
        threshold="final alpha decreases and post-change width >= static split width",
        details="ACI responds to post-change misses by widening intervals.",
    )


def _check_aci_online_update_logging() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=18)
    result = get_method("aci", gamma=0.02).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    alpha_path = np.asarray(result.metadata.get("alpha_path"), dtype=float)
    initial_score_count = int(result.metadata.get("initial_score_count"))
    final_score_count = int(result.metadata.get("final_score_count"))
    passed = (
        result.metadata.get("update_scores") is True
        and initial_score_count == len(y_cal)
        and final_score_count == len(y_cal) + len(y_test)
        and alpha_path.shape == (len(y_test) + 1, len(HORIZONS))
    )
    return _row(
        check_id="aci_online_update_state_logging",
        method="aci",
        passed=passed,
        observed=(
            f"initial_score_count={initial_score_count};"
            f"final_score_count={final_score_count};"
            f"alpha_path_shape={alpha_path.shape}"
        ),
        threshold="score bank grows by n_test and alpha_path has n_test+1 rows",
        details="ACI records the online update state needed for temporal auditability.",
    )


def _check_aci_source_formula_recursion() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=25)
    alpha = 0.12
    gamma = 0.03
    candidate = get_method("aci", gamma=gamma).run(
        alpha=alpha,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    online_scores = np.abs(y_cal - y_pred_cal)
    alpha_t = np.full(len(HORIZONS), alpha, dtype=float)
    expected_lower = np.zeros_like(y_pred_test, dtype=float)
    expected_upper = np.zeros_like(y_pred_test, dtype=float)
    expected_path = [alpha_t.copy()]
    for idx in range(len(y_test)):
        quantiles = np.asarray(
            [
                conformal_quantile(online_scores[:, horizon_idx], alpha=float(alpha_t[horizon_idx]))
                for horizon_idx in range(len(HORIZONS))
            ],
            dtype=float,
        )
        expected_lower[idx] = y_pred_test[idx] - quantiles
        expected_upper[idx] = y_pred_test[idx] + quantiles
        missed = (
            (y_test[idx] < expected_lower[idx]) | (y_test[idx] > expected_upper[idx])
        ).astype(float)
        alpha_t = np.clip(alpha_t + gamma * (alpha - missed), 1e-4, 0.95)
        residual = np.abs(y_test[idx : idx + 1] - y_pred_test[idx : idx + 1])
        online_scores = np.vstack([online_scores, residual])
        expected_path.append(alpha_t.copy())
    observed_path = np.asarray(candidate.metadata.get("alpha_path"), dtype=float)
    expected_path_array = np.asarray(expected_path, dtype=float)
    max_path_diff = float(np.max(np.abs(observed_path - expected_path_array)))
    max_lower_diff = float(np.max(np.abs(candidate.lower - expected_lower)))
    max_upper_diff = float(np.max(np.abs(candidate.upper - expected_upper)))
    passed = (
        max_path_diff <= 1e-12
        and max_lower_diff <= 1e-12
        and max_upper_diff <= 1e-12
        and int(candidate.metadata.get("final_score_count")) == len(y_cal) + len(y_test)
    )
    return _row(
        check_id="aci_source_formula_recursion",
        method="aci",
        passed=passed,
        observed=(
            f"max_path_diff={max_path_diff:.6e};"
            f"max_lower_diff={max_lower_diff:.6e};"
            f"max_upper_diff={max_upper_diff:.6e}"
        ),
        threshold="manual ACI recursion matches alpha path and intervals exactly",
        details="ACI follows alpha_t+1=clip(alpha_t+gamma*(alpha-miss_t)).",
    )


def _check_agaci_union() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=13)
    member = get_method("aci", gamma=0.01).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    aggregate = get_method("agaci", gamma_grid=[0.001, 0.01]).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    passed = (
        aggregate.mean_interval_length >= member.mean_interval_length
        and aggregate.metadata.get("rule") == "conservative_union_of_aci_grid"
    )
    return _row(
        check_id="agaci_conservative_union",
        method="agaci",
        passed=passed,
        observed=(
            f"member_width={member.mean_interval_length:.6f};"
            f"agaci_width={aggregate.mean_interval_length:.6f}"
        ),
        threshold="AgACI width >= ACI member width",
        details="AgACI interval is the conservative union over its gamma grid.",
    )


def _check_agaci_exact_union_envelope() -> dict[str, Any]:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=26)
    gamma_grid = [0.001, 0.01, 0.05]
    members = [
        get_method("aci", gamma=gamma).run(
            alpha=0.1,
            y_cal=y_cal,
            y_pred_cal=y_pred_cal,
            y_test=y_test,
            y_pred_test=y_pred_test,
            horizons=HORIZONS,
        )
        for gamma in gamma_grid
    ]
    aggregate = get_method("agaci", gamma_grid=gamma_grid).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    expected_lower = np.minimum.reduce([member.lower for member in members])
    expected_upper = np.maximum.reduce([member.upper for member in members])
    max_lower_diff = float(np.max(np.abs(aggregate.lower - expected_lower)))
    max_upper_diff = float(np.max(np.abs(aggregate.upper - expected_upper)))
    metadata_widths = np.asarray(
        aggregate.metadata.get("member_mean_interval_lengths"),
        dtype=float,
    )
    expected_widths = np.asarray([member.mean_interval_length for member in members], dtype=float)
    max_width_diff = float(np.max(np.abs(metadata_widths - expected_widths)))
    passed = (
        max_lower_diff <= 1e-12
        and max_upper_diff <= 1e-12
        and max_width_diff <= 1e-12
        and aggregate.metadata.get("gamma_grid") == gamma_grid
    )
    return _row(
        check_id="agaci_exact_union_envelope",
        method="agaci",
        passed=passed,
        observed=(
            f"max_lower_diff={max_lower_diff:.6e};"
            f"max_upper_diff={max_upper_diff:.6e};"
            f"max_width_diff={max_width_diff:.6e}"
        ),
        threshold="aggregate lower/upper equal min/max over ACI gamma grid",
        details="AgACI exactly reports the conservative union envelope over its grid.",
    )


def _check_cptc_online_state_alpha_updates() -> dict[str, Any]:
    rng = np.random.default_rng(19)
    n_time = 64
    n_states = 3
    y = np.sin(np.linspace(0, 5, n_time)) + rng.normal(scale=0.1, size=n_time)
    y_pred = y + rng.normal(scale=0.2, size=n_time)
    z_prob = rng.dirichlet(np.ones(n_states), size=n_time)
    z_mean = np.stack(
        [y_pred + rng.normal(scale=0.05, size=n_time) for _ in range(n_states)],
        axis=1,
    )
    warm_start = 20
    alpha = 0.1
    result = get_method("cptc", gamma=0.2, min_residuals=4).run(
        alpha=alpha,
        y=y,
        y_pred=y_pred,
        z_prob=z_prob,
        z_mean=z_mean,
        warm_start=warm_start,
        seed=7,
        horizons=HORIZONS,
    )
    alpha_path = result.metadata.get("alpha_path")
    final_alpha_by_state = result.metadata.get("final_alpha_by_state", {})
    final_values = np.asarray(list(final_alpha_by_state.values()), dtype=float)
    alpha_changed = bool(np.any(np.abs(final_values - alpha) > 1e-12))
    passed = (
        isinstance(alpha_path, list)
        and len(alpha_path) == n_time - warm_start
        and set(final_alpha_by_state) == set(range(n_states))
        and alpha_changed
        and np.all(result.selected_state_count >= 1)
    )
    return _row(
        check_id="cptc_online_state_alpha_updates",
        method="cptc",
        passed=passed,
        observed=(
            f"alpha_path_len={len(alpha_path) if isinstance(alpha_path, list) else 'missing'};"
            f"final_alpha_min={float(final_values.min()):.6f};"
            f"final_alpha_max={float(final_values.max()):.6f}"
        ),
        threshold="one state-alpha update per post-warm-start step and final alphas change",
        details="CPTC records statewise online alpha updates after warm start.",
    )


def _check_cptc_boundary() -> dict[str, Any]:
    rng = np.random.default_rng(14)
    n_time = 64
    n_states = 3
    y = np.sin(np.linspace(0, 5, n_time)) + rng.normal(scale=0.1, size=n_time)
    y_pred = y + rng.normal(scale=0.2, size=n_time)
    z_prob = rng.dirichlet(np.ones(n_states), size=n_time)
    z_mean = np.stack(
        [y_pred + rng.normal(scale=0.05, size=n_time) for _ in range(n_states)],
        axis=1,
    )
    result = get_method("cptc", gamma=0.2, min_residuals=4).run(
        alpha=0.1,
        y=y,
        y_pred=y_pred,
        z_prob=z_prob,
        z_mean=z_mean,
        warm_start=20,
        seed=7,
        horizons=HORIZONS,
    )
    passed = (
        result.covered.shape == (n_time - 20,)
        and np.all(result.selected_state_count >= 1)
        and result.metadata.get("source_repo") == CPTC_SOURCE_REPO
        and result.metadata.get("source_commit") == CPTC_SOURCE_COMMIT
    )
    return _row(
        check_id="cptc_official_boundary_provenance",
        method="cptc",
        passed=passed,
        observed=(
            f"source_commit={result.metadata.get('source_commit')};"
            f"selected_state_min={int(result.selected_state_count.min())}"
        ),
        threshold="official repo/commit recorded and selected_state_count>=1",
        details="CPTC adapter follows the checked callable boundary and records source provenance.",
    )


def _check_lr_qr_high_dimensional() -> dict[str, Any]:
    rng = np.random.default_rng(15)
    n_cal = 60
    n_test = 25
    n_features = 300
    n_classes = 3
    X_cal = np.zeros((n_cal, n_features), dtype=float)
    X_source = np.zeros((70, n_features), dtype=float)
    X_target = np.zeros((70, n_features), dtype=float)
    X_test = np.zeros((n_test, n_features), dtype=float)
    raw = rng.gamma(shape=2.0, scale=1.0, size=(n_cal + n_test, n_classes))
    proba = raw / raw.sum(axis=1, keepdims=True)
    labels = np.asarray([rng.choice(n_classes, p=row) for row in proba], dtype=int)
    result = get_method("lr_qr", max_iter=200, lambda_reg=0.01).run(
        proba[:n_cal],
        labels[:n_cal],
        proba[n_cal:],
        labels[n_cal:],
        alpha=0.1,
        X_cal=X_cal,
        X_source_unlabeled=X_source,
        X_target_unlabeled=X_target,
        X_test=X_test,
        tier="vision",
    )
    passed = (
        result.prediction_sets.shape == (n_test, n_classes)
        and result.metadata.get("source_paper") == "arxiv:2502.13030"
        and result.metadata.get("uses_target_labels") is False
        and result.metadata.get("uses_target_test_for_training") is False
        and result.metadata.get("fit_success") is True
        and result.metadata.get("adapter_provenance_id")
    )
    return _row(
        check_id="lr_qr_high_dimensional_scope",
        method="lr_qr",
        passed=bool(passed),
        observed=(
            f"feature_dim={result.metadata.get('feature_dim')};"
            f"fit_success={result.metadata.get('fit_success')}"
        ),
        threshold="vision tier, feature_dim>=257, no target labels/test features for training",
        details="LR-QR is the high-dimensional covariate-shift recovery path.",
    )


def _check_logistic_forbidden_on_vision() -> dict[str, Any]:
    from coverstress.methods.weighted import validate_density_ratio_scope

    try:
        validate_density_ratio_scope(tier="vision", feature_dim=300)
    except ValueError as exc:
        return _row(
            check_id="logistic_density_ratio_forbidden_on_vision",
            method="weighted_estimated_logistic",
            passed="forbidden for vision" in str(exc),
            observed=str(exc),
            threshold="raises ValueError for tier='vision'",
            details="Vision covariate recovery must use LR-QR, not logistic density ratios.",
        )
    return _row(
        check_id="logistic_density_ratio_forbidden_on_vision",
        method="weighted_estimated_logistic",
        passed=False,
        observed="no exception",
        threshold="raises ValueError for tier='vision'",
        details="Vision covariate recovery must use LR-QR, not logistic density ratios.",
    )


ADAPTER_PARITY_CHECKS: tuple[tuple[str, str, Callable[[], dict[str, Any]]], ...] = (
    ("split_cross_library_agreement", "split", _check_split_cross_library_agreement),
    (
        "aps_cross_library_agreement",
        "aps",
        lambda: _check_probability_set_cross_library_agreement("aps"),
    ),
    (
        "raps_cross_library_agreement",
        "raps",
        lambda: _check_probability_set_cross_library_agreement("raps"),
    ),
    ("mscp_horizon_shape", "mscp", _check_mscp_horizon_shape),
    ("mscp_horizon_quantile_reproduction", "mscp", _check_mscp_quantiles_match_residuals),
    ("enbpi_ensemble_axis", "enbpi", _check_enbpi_ensemble_axis),
    (
        "enbpi_degenerate_ensemble_matches_split",
        "enbpi",
        _check_enbpi_degenerate_ensemble_matches_split,
    ),
    (
        "enbpi_ensemble_mean_residual_quantile_reproduction",
        "enbpi",
        _check_enbpi_quantiles_match_ensemble_mean_residuals,
    ),
    ("aci_concept_drift_response", "aci", _check_aci_response),
    ("aci_online_update_state_logging", "aci", _check_aci_online_update_logging),
    ("aci_source_formula_recursion", "aci", _check_aci_source_formula_recursion),
    ("agaci_conservative_union", "agaci", _check_agaci_union),
    ("agaci_exact_union_envelope", "agaci", _check_agaci_exact_union_envelope),
    ("cptc_official_boundary_provenance", "cptc", _check_cptc_boundary),
    ("cptc_online_state_alpha_updates", "cptc", _check_cptc_online_state_alpha_updates),
    ("lr_qr_high_dimensional_scope", "lr_qr", _check_lr_qr_high_dimensional),
    (
        "logistic_density_ratio_forbidden_on_vision",
        "weighted_estimated_logistic",
        _check_logistic_forbidden_on_vision,
    ),
)


def build_adapter_parity_report(output: str | Path) -> pd.DataFrame:
    """Build a deterministic adapter parity/sanity report."""

    rows = [
        _safe_check(check, check_id=check_id, method=method)
        for check_id, method, check in ADAPTER_PARITY_CHECKS
    ]
    return _write_csv(pd.DataFrame(rows), output)


def assert_adapter_parity_pass(output: str | Path) -> pd.DataFrame:
    report = build_adapter_parity_report(output)
    failures = report.loc[~report["passed"].astype(bool)]
    if not failures.empty:
        failed = ", ".join(failures["check_id"].astype(str).tolist())
        raise ValueError(f"adapter parity report failed: {failed}")
    return report
