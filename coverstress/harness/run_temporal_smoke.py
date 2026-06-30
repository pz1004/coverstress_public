"""Temporal smoke harness for horizon-aware conformal interval records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.methods import get_method
from coverstress.methods.time_series import (
    DEFAULT_HORIZONS,
    CPTCIntervalResult,
    TimeSeriesIntervalResult,
)
from coverstress.types import ResultRecord
from coverstress.utils import (
    cell_id,
    config_hash,
    lib_versions,
    split_id,
    stable_hash,
    to_builtin,
    write_json,
)


def _latency_fields(config: dict[str, Any]) -> dict[str, float | int | str]:
    latency = config.get("latency", {})
    return {
        "base_latency_ms": 0.0,
        "wrapper_latency_ms": 0.0,
        "total_latency_ms": 0.0,
        "latency_overhead_ratio": 0.0,
        "base_latency_p50_ms": 0.0,
        "base_latency_p95_ms": 0.0,
        "wrapper_latency_p50_ms": 0.0,
        "wrapper_latency_p95_ms": 0.0,
        "total_latency_p50_ms": 0.0,
        "total_latency_p95_ms": 0.0,
        "hardware_id": str(latency.get("hardware_id", "local-unknown")),
        "batch_size": int(latency.get("batch_size", 0)),
        "cache_policy": str(latency.get("cache_policy", "not_measured")),
        "latency_warmup": int(latency.get("warmup", 0)),
        "latency_repeats": int(latency.get("repeats", 0)),
    }


def _forecast_arrays(
    *,
    seed: int,
    rho: float,
    n_cal: int,
    n_test: int,
    horizons: tuple[int, ...],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    rng = np.random.default_rng(seed)
    horizon_scale = np.asarray(horizons, dtype=float) / max(horizons)
    cal_time = np.linspace(0.0, 1.0, n_cal)[:, None]
    test_time = np.linspace(0.0, 1.0, n_test)[:, None]
    horizon_offsets = horizon_scale[None, :]

    y_cal = (
        np.sin(2.0 * np.pi * cal_time)
        + 0.1 * horizon_offsets
        + rng.normal(scale=0.25, size=(n_cal, len(horizons)))
    )
    y_test = (
        np.sin(2.0 * np.pi * test_time)
        + 0.1 * horizon_offsets
        + rng.normal(scale=0.25, size=(n_test, len(horizons)))
    )
    cal_noise = rng.normal(scale=0.35 + 0.08 * horizon_scale, size=y_cal.shape)
    test_noise = rng.normal(scale=0.35 + 0.08 * horizon_scale, size=y_test.shape)
    drift = float(rho) * test_time * horizon_scale[None, :]
    y_pred_cal = y_cal + cal_noise
    y_pred_test = y_test - drift + test_noise

    ensemble_cal = np.stack(
        [y_pred_cal + rng.normal(scale=0.06, size=y_pred_cal.shape) for _ in range(5)],
        axis=1,
    )
    ensemble_test = np.stack(
        [y_pred_test + rng.normal(scale=0.06, size=y_pred_test.shape) for _ in range(5)],
        axis=1,
    )
    return y_cal, y_pred_cal, y_test, y_pred_test, ensemble_cal, ensemble_test


def _run_temporal_method(
    method_name: str,
    *,
    alpha: float,
    y_cal: NDArray[np.float64],
    y_pred_cal: NDArray[np.float64],
    y_test: NDArray[np.float64],
    y_pred_test: NDArray[np.float64],
    ensemble_cal: NDArray[np.float64],
    ensemble_test: NDArray[np.float64],
    horizons: tuple[int, ...],
    method_params: dict[str, Any],
) -> TimeSeriesIntervalResult:
    method = get_method("mscp" if method_name == "split" else method_name)
    if method_name == "enbpi":
        return method.run(
            alpha=alpha,
            y_cal=y_cal,
            ensemble_pred_cal=ensemble_cal,
            y_test=y_test,
            ensemble_pred_test=ensemble_test,
            horizons=horizons,
            **method_params,
        )
    return method.run(
        alpha=alpha,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=horizons,
        **method_params,
    )


def _state_inputs_from_predictions(
    y_pred: NDArray[np.float64],
    *,
    fallback_scale: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    diff = np.r_[0.0, np.diff(pred)]
    diff_scale = float(np.std(diff))
    if diff_scale <= 0 or not np.isfinite(diff_scale):
        diff_scale = 1.0
    up_probability = 1.0 / (1.0 + np.exp(-(diff / diff_scale)))
    z_prob = np.column_stack([1.0 - up_probability, up_probability]).astype(float)
    center_delta = max(float(fallback_scale) * 0.25, 1e-6)
    z_mean = np.stack([pred - center_delta, pred + center_delta], axis=1)[:, :, None]
    return z_prob, z_mean.astype(float)


def _run_cptc_horizon(
    *,
    alpha: float,
    y_cal: NDArray[np.float64],
    y_pred_cal: NDArray[np.float64],
    y_test: NDArray[np.float64],
    y_pred_test: NDArray[np.float64],
    horizons: tuple[int, ...],
    horizon_idx: int,
    method_params: dict[str, Any],
    seed: int,
) -> CPTCIntervalResult:
    method = get_method("cptc")
    y_sequence = np.r_[y_cal[:, horizon_idx], y_test[:, horizon_idx]]
    pred_sequence = np.r_[y_pred_cal[:, horizon_idx], y_pred_test[:, horizon_idx]]
    residual_scale = float(np.std(y_cal[:, horizon_idx] - y_pred_cal[:, horizon_idx]))
    if residual_scale <= 0 or not np.isfinite(residual_scale):
        residual_scale = max(float(np.std(y_cal[:, horizon_idx])), 1.0)
    z_prob, z_mean = _state_inputs_from_predictions(
        pred_sequence,
        fallback_scale=residual_scale,
    )
    params = dict(method_params)
    params.setdefault("max_width", residual_scale * 4.0)
    params.setdefault("min_residuals", max(3, min(25, len(y_cal) // 4)))
    return method.run(
        alpha=alpha,
        y=y_sequence,
        y_pred=pred_sequence,
        z_prob=z_prob,
        z_mean=z_mean,
        warm_start=len(y_cal),
        seed=seed,
        horizons=list(horizons),
        **params,
    )


def run_temporal_smoke(config: dict[str, Any], *, output: str | Path) -> list[ResultRecord]:
    """Run a tiny synthetic temporal smoke manifest and write JSON records."""

    dataset = str(config.get("dataset", "synthetic_temporal"))
    shift = str(config.get("shift", "temporal"))
    alpha = float(config.get("alpha", 0.1))
    n_cal = int(config.get("n_cal", 96))
    n_test = int(config.get("n_test", 72))
    base_model_id = str(config.get("base_model_id", "ts_xgboost_direct"))
    architecture_family = str(config.get("architecture_family", "tree_ensemble"))
    methods = [str(method) for method in config.get("methods", ["mscp", "aci", "agaci", "enbpi"])]
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    rhos = [float(rho) for rho in config.get("rhos", [0.0])]
    horizons = tuple(int(horizon) for horizon in config.get("horizons", DEFAULT_HORIZONS))
    if horizons != DEFAULT_HORIZONS:
        raise ValueError("temporal smoke requires horizons [1, 3, 6, 12]")
    method_params_by_name = dict(config.get("method_params", {}))
    output_path = Path(output)
    records: list[ResultRecord] = []
    latency = _latency_fields(config)
    update_cadence = str(config.get("update_cadence", "per_test_step"))
    latency_wrapper_id = stable_hash(
        {
            "hardware_id": latency["hardware_id"],
            "batch_size": latency["batch_size"],
            "cache_policy": latency["cache_policy"],
            "warmup": latency["latency_warmup"],
            "repeats": latency["latency_repeats"],
        },
        length=20,
    )
    state_reset_by_method = {
        "split": "none",
        "mscp": "rolling_origin",
        "aci": "rolling_origin",
        "agaci": "rolling_origin",
        "enbpi": "rolling_origin",
        "cptc": "warm_start",
    }

    for method_name in methods:
        for seed in seeds:
            for rho in rhos:
                forecast_request_id = stable_hash(
                    {
                        "dataset": dataset,
                        "kind": "temporal_smoke_precomputed_forecast",
                        "seed": seed,
                        "rho": rho,
                        "n_cal": n_cal,
                        "n_test": n_test,
                        "horizons": list(horizons),
                        "base_model_id": base_model_id,
                    },
                    length=20,
                )
                horizon_tensor_id = stable_hash(
                    {
                        "forecast_request_id": forecast_request_id,
                        "horizons": list(horizons),
                        "cal_shape": [n_cal, len(horizons)],
                        "test_shape": [n_test, len(horizons)],
                    },
                    length=20,
                )
                arrays = _forecast_arrays(
                    seed=seed,
                    rho=rho,
                    n_cal=n_cal,
                    n_test=n_test,
                    horizons=horizons,
                )
                y_cal, y_pred_cal, y_test, y_pred_test, ensemble_cal, ensemble_test = arrays
                method_params = dict(method_params_by_name.get(method_name, {}))
                horizon_metrics: list[tuple[float, float]] = []
                if method_name == "cptc":
                    for h_idx, _horizon in enumerate(horizons):
                        cptc_result = _run_cptc_horizon(
                            alpha=alpha,
                            y_cal=y_cal,
                            y_pred_cal=y_pred_cal,
                            y_test=y_test,
                            y_pred_test=y_pred_test,
                            horizons=horizons,
                            horizon_idx=h_idx,
                            method_params=method_params,
                            seed=seed,
                        )
                        horizon_metrics.append(
                            (
                                float(np.mean(cptc_result.covered)),
                                float(cptc_result.mean_interval_length),
                            )
                        )
                else:
                    result = _run_temporal_method(
                        method_name,
                        alpha=alpha,
                        y_cal=y_cal,
                        y_pred_cal=y_pred_cal,
                        y_test=y_test,
                        y_pred_test=y_pred_test,
                        ensemble_cal=ensemble_cal,
                        ensemble_test=ensemble_test,
                        horizons=horizons,
                        method_params=method_params,
                    )
                    horizon_metrics = [
                        (
                            float(result.covered[:, h_idx].mean()),
                            float(np.mean(result.upper[:, h_idx] - result.lower[:, h_idx])),
                        )
                        for h_idx, _horizon in enumerate(horizons)
                    ]
                for h_idx, horizon in enumerate(horizons):
                    cov, mean_interval_length = horizon_metrics[h_idx]
                    per_cell_config = {
                        "experiment_id": config.get("experiment_id"),
                        "dataset": dataset,
                        "method": method_name,
                        "shift": shift,
                        "rho": rho,
                        "seed": seed,
                        "n_cal": n_cal,
                        "alpha": alpha,
                        "base_model_id": base_model_id,
                        "horizon": horizon,
                        "horizons": list(horizons),
                    }
                    cfg_hash = config_hash(per_cell_config)
                    cid = cell_id({**per_cell_config, "config_hash": cfg_hash})
                    fingerprint = stable_hash(
                        {
                            "base_model_id": base_model_id,
                            "kind": "temporal_smoke_precomputed_forecast",
                            "seed": seed,
                            "n_cal": n_cal,
                            "n_test": n_test,
                            "horizons": list(horizons),
                        },
                        length=20,
                    )
                    record = ResultRecord(
                        cell_id=cid,
                        config_hash=cfg_hash,
                        method=method_name,
                        dataset=dataset,
                        split_manifest_id="synthetic_temporal_smoke",
                        source_train_id=split_id(
                            "source_train", seed=seed, n=n_cal, dataset=dataset
                        ),
                        source_tune_id=split_id(
                            "source_tune", seed=seed + 1_000, n=n_cal, dataset=dataset
                        ),
                        source_cal_id=split_id(
                            "source_cal", seed=seed + 2_000, n=n_cal, dataset=dataset
                        ),
                        target_adapt_unlabeled_id=split_id(
                            "target_adapt_unlabeled",
                            seed=seed + 3_000,
                            n=n_test,
                            dataset=dataset,
                            rho=rho,
                        ),
                        c2st_pool_id=split_id(
                            "c2st_pool", seed=seed + 4_000, n=n_test, dataset=dataset, rho=rho
                        ),
                        target_test_id=split_id(
                            "target_test", seed=seed + 5_000, n=n_test, dataset=dataset, rho=rho
                        ),
                        shift=shift,
                        rho=rho,
                        native_intensity=rho,
                        realized_intensity=float(abs(rho)),
                        realized_c2st_auc=float(min(0.99, 0.5 + 0.25 * abs(rho))),
                        divergence_estimator_id="temporal_smoke_proxy",
                        divergence_feature_map="precomputed_forecast_residuals",
                        divergence_sample_n=n_test,
                        divergence_heldout=False,
                        divergence_heldout_eval_n=0,
                        seed=seed,
                        n_cal=n_cal,
                        alpha=alpha,
                        base_model_id=base_model_id,
                        architecture_family=architecture_family,
                        horizon=horizon,
                        cov=cov,
                        signed_gap=cov - (1.0 - alpha),
                        worst_slice_cov=None,
                        slice_def=None,
                        slice_n=None,
                        eligible_slice_count=0,
                        worst_slice_ci_lo=None,
                        worst_slice_ci_hi=None,
                        mean_set_size=None,
                        mean_interval_length=mean_interval_length,
                        effective_sample_size_ratio=None,
                        bbse_condition_number=None,
                        bbse_clipping_rate=None,
                        bbse_failure_flag=None,
                        bbse_failure_reason=None,
                        base_latency_ms=float(latency["base_latency_ms"]),
                        wrapper_latency_ms=float(latency["wrapper_latency_ms"]),
                        total_latency_ms=float(latency["total_latency_ms"]),
                        latency_overhead_ratio=float(latency["latency_overhead_ratio"]),
                        base_latency_p50_ms=float(latency["base_latency_p50_ms"]),
                        base_latency_p95_ms=float(latency["base_latency_p95_ms"]),
                        wrapper_latency_p50_ms=float(latency["wrapper_latency_p50_ms"]),
                        wrapper_latency_p95_ms=float(latency["wrapper_latency_p95_ms"]),
                        total_latency_p50_ms=float(latency["total_latency_p50_ms"]),
                        total_latency_p95_ms=float(latency["total_latency_p95_ms"]),
                        hardware_id=str(latency["hardware_id"]),
                        batch_size=int(latency["batch_size"]),
                        cache_policy=str(latency["cache_policy"]),
                        latency_warmup=int(latency["latency_warmup"]),
                        latency_repeats=int(latency["latency_repeats"]),
                        lib_versions=lib_versions(),
                        base_model_fingerprint=fingerprint,
                        runtime=0.0,
                        temporal_update_cadence=update_cadence,
                        temporal_state_reset=state_reset_by_method.get(method_name, "declared"),
                        forecast_request_id=forecast_request_id,
                        horizon_tensor_id=horizon_tensor_id,
                        latency_wrapper_id=latency_wrapper_id,
                        temporal_update_count=(
                            n_test
                            if method_name in {"aci", "agaci", "enbpi", "cptc"}
                            else 0
                        ),
                        recovery_time_steps=None,
                    )
                    records.append(record)
                    write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
    return records
