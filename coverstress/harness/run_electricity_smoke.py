"""ElectricityLoadDiagrams smoke harness with direct forecast tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from coverstress.datasets.electricity_load import (
    load_electricity_long,
    select_active_electricity_meters,
)
from coverstress.datasets.forecasting import ForecastTensorBundle, make_direct_forecast_tensors
from coverstress.datasets.splits import SplitManifest, load_split_manifest
from coverstress.methods import get_method
from coverstress.methods.time_series import (
    DEFAULT_HORIZONS,
    CPTCIntervalResult,
    TimeSeriesIntervalResult,
    require_temporal_method_identity,
)
from coverstress.metrics.divergence import c2st_auc
from coverstress.types import ResultRecord
from coverstress.utils import (
    cell_id,
    config_hash,
    lib_versions,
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


def _load_long_frame(config: dict[str, Any]) -> pd.DataFrame:
    if "long_path" in config:
        frame = pd.read_csv(config["long_path"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
        frame["load"] = pd.to_numeric(frame["load"], errors="coerce").fillna(0.0).astype(float)
        return frame
    if "archive_path" not in config:
        raise ValueError("electricity_smoke requires either long_path or archive_path")
    meter_ids = config.get("meter_ids")
    if meter_ids is None and "meter_id" in config:
        meter_ids = [config["meter_id"]]
    if meter_ids is None:
        meter_ids = select_active_electricity_meters(
            config["archive_path"],
            nrows=int(config.get("nrows", 1024)),
            max_meters=int(config.get("max_meters", 3)),
        )
    return load_electricity_long(
        config["archive_path"],
        nrows=int(config.get("nrows", 1024)),
        meter_ids=[str(meter) for meter in meter_ids],
    )


def _meter_series(frame: pd.DataFrame, meter_id: str | None) -> tuple[str, NDArray[np.float64]]:
    if "meter_id" not in frame.columns or "load" not in frame.columns:
        raise ValueError("electricity long frame must contain meter_id and load columns")
    meters = sorted(str(value) for value in frame["meter_id"].dropna().unique().tolist())
    if not meters:
        raise ValueError("electricity long frame contains no meters")
    selected = meters[0] if meter_id is None else str(meter_id)
    if selected not in set(meters):
        raise ValueError(f"meter_id '{selected}' not found; available sample={meters[:5]}")
    subset = frame.loc[frame["meter_id"].astype(str) == selected].copy()
    subset = subset.sort_values("timestamp" if "timestamp" in subset.columns else "meter_id")
    series = subset["load"].to_numpy(dtype=float)
    if len(series) == 0:
        raise ValueError(f"meter_id '{selected}' has no load values")
    if not np.isfinite(series).all():
        raise ValueError(f"meter_id '{selected}' contains non-finite load values")
    if np.count_nonzero(series) == 0:
        raise ValueError(f"meter_id '{selected}' is all zero in the configured window")
    return selected, series


def _manifest_role_id(manifest: SplitManifest, role: str) -> str:
    return stable_hash(
        {
            "split_manifest_id": manifest.split_manifest_id,
            "role": role,
            "indices": manifest.role(role).tolist(),
        },
        length=20,
    )


def _run_multihorizon_method(
    method_name: str,
    *,
    bundle: ForecastTensorBundle,
    alpha: float,
    method_params: dict[str, Any],
) -> TimeSeriesIntervalResult:
    if method_name == "enbpi":
        return get_method("enbpi").run(
            alpha=alpha,
            y_cal=bundle.y_cal,
            ensemble_pred_cal=bundle.ensemble_pred_cal,
            y_test=bundle.y_test,
            ensemble_pred_test=bundle.ensemble_pred_test,
            horizons=bundle.horizons,
            **method_params,
        )
    if method_name == "cqr":
        return get_method("temporal_cqr").run(
            alpha=alpha,
            y_cal=bundle.y_cal,
            ensemble_pred_cal=bundle.ensemble_pred_cal,
            y_test=bundle.y_test,
            ensemble_pred_test=bundle.ensemble_pred_test,
            horizons=bundle.horizons,
            **method_params,
        )
    method = get_method(require_temporal_method_identity(method_name))
    return method.run(
        alpha=alpha,
        y_cal=bundle.y_cal,
        y_pred_cal=bundle.y_pred_cal,
        y_test=bundle.y_test,
        y_pred_test=bundle.y_pred_test,
        horizons=bundle.horizons,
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
    bundle: ForecastTensorBundle,
    alpha: float,
    horizon_idx: int,
    method_params: dict[str, Any],
    seed: int,
) -> CPTCIntervalResult:
    method = get_method("cptc")
    y_sequence = np.r_[bundle.y_cal[:, horizon_idx], bundle.y_test[:, horizon_idx]]
    pred_sequence = np.r_[bundle.y_pred_cal[:, horizon_idx], bundle.y_pred_test[:, horizon_idx]]
    residual_scale = float(np.std(bundle.y_cal[:, horizon_idx] - bundle.y_pred_cal[:, horizon_idx]))
    if residual_scale <= 0 or not np.isfinite(residual_scale):
        residual_scale = max(float(np.std(bundle.y_cal[:, horizon_idx])), 1.0)
    z_prob, z_mean = _state_inputs_from_predictions(
        pred_sequence,
        fallback_scale=residual_scale,
    )
    params = dict(method_params)
    params.setdefault("max_width", residual_scale * 4.0)
    params.setdefault("min_residuals", max(3, min(25, len(bundle.y_cal) // 4)))
    return method.run(
        alpha=alpha,
        y=y_sequence,
        y_pred=pred_sequence,
        z_prob=z_prob,
        z_mean=z_mean,
        warm_start=len(bundle.y_cal),
        seed=seed,
        **params,
    )


def _record_for_horizon(
    *,
    config: dict[str, Any],
    method_name: str,
    seed: int,
    horizon: int,
    horizon_idx: int,
    bundle: ForecastTensorBundle,
    manifest: SplitManifest,
    meter_id: str,
    coverage: float,
    mean_interval_length: float,
    divergence: dict[str, Any],
    latency: dict[str, float | int | str],
    base_model_id: str,
    architecture_family: str,
    temporal_update_cadence: str,
    temporal_state_reset: str,
    forecast_request_id: str,
    horizon_tensor_id: str,
    latency_wrapper_id: str,
) -> ResultRecord:
    dataset = str(config.get("dataset", "electricity_load"))
    shift = str(config.get("shift", "temporal"))
    alpha = float(config.get("alpha", 0.1))
    rho = float(config.get("rho", 1.0))
    n_cal = int(len(bundle.y_cal))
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
        "horizons": list(bundle.horizons),
        "lags": list(bundle.lags),
        "meter_id": meter_id,
        "split_manifest_id": manifest.split_manifest_id,
    }
    cfg_hash = config_hash(per_cell_config)
    cid = cell_id({**per_cell_config, "config_hash": cfg_hash})
    return ResultRecord(
        cell_id=cid,
        config_hash=cfg_hash,
        method=method_name,
        dataset=dataset,
        split_manifest_id=manifest.split_manifest_id,
        source_train_id=_manifest_role_id(manifest, "source_train"),
        source_tune_id=_manifest_role_id(manifest, "source_tune"),
        source_cal_id=_manifest_role_id(manifest, "source_cal"),
        target_adapt_unlabeled_id=_manifest_role_id(manifest, "target_adapt_unlabeled"),
        c2st_pool_id=_manifest_role_id(manifest, "c2st_pool"),
        target_test_id=_manifest_role_id(manifest, "target_test"),
        shift=shift,
        rho=rho,
        native_intensity=rho,
        realized_intensity=float(divergence["realized_c2st_auc"]),
        realized_c2st_auc=float(divergence["realized_c2st_auc"]),
        divergence_estimator_id=str(divergence["divergence_estimator_id"]),
        divergence_feature_map=str(divergence["divergence_feature_map"]),
        divergence_sample_n=int(divergence["divergence_sample_n"]),
        divergence_heldout=bool(divergence.get("heldout", False)),
        divergence_heldout_eval_n=int(divergence.get("heldout_eval_n", 0)),
        seed=seed,
        n_cal=n_cal,
        alpha=alpha,
        base_model_id=base_model_id,
        architecture_family=architecture_family,
        horizon=horizon,
        cov=coverage,
        signed_gap=coverage - (1.0 - alpha),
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
        base_model_fingerprint=bundle.base_model_fingerprint,
        runtime=0.0,
        temporal_update_cadence=temporal_update_cadence,
        temporal_state_reset=temporal_state_reset,
        forecast_request_id=forecast_request_id,
        horizon_tensor_id=horizon_tensor_id,
        latency_wrapper_id=latency_wrapper_id,
        temporal_update_count=(
            len(bundle.y_test) if method_name in {"aci", "agaci", "enbpi", "cptc"} else 0
        ),
        recovery_time_steps=None,
    )


def run_electricity_smoke(config: dict[str, Any], *, output: str | Path) -> list[ResultRecord]:
    """Run a tiny real ElectricityLoadDiagrams forecast smoke group."""

    alpha = float(config.get("alpha", 0.1))
    methods = [str(method) for method in config.get("methods", ["mscp", "aci", "agaci", "enbpi"])]
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    horizons = tuple(int(horizon) for horizon in config.get("horizons", DEFAULT_HORIZONS))
    if horizons != DEFAULT_HORIZONS:
        raise ValueError("electricity smoke requires horizons [1, 3, 6, 12]")
    lags = tuple(int(lag) for lag in config.get("lags", [1, 4, 24, 96]))
    raw_base_model_ids = config.get("base_model_ids")
    if raw_base_model_ids is None:
        base_model_ids = [str(config.get("base_model_id", "ts_xgboost_direct"))]
    else:
        base_model_ids = [str(base_model_id) for base_model_id in raw_base_model_ids]
    architecture_defaults = {
        "ts_xgboost_direct": "tree_ensemble",
        "ts_autoarima": "statistical_forecaster",
    }
    raw_architecture_by_base_model = dict(config.get("architecture_by_base_model", {}))
    architecture_by_base_model = {
        str(key): str(value) for key, value in raw_architecture_by_base_model.items()
    }
    ensemble_size = int(config.get("ensemble_size", 5))
    default_model_kwargs = dict(config.get("model_kwargs", {}))
    raw_model_kwargs_by_base_model = dict(config.get("model_kwargs_by_base_model", {}))
    model_kwargs_by_base_model = {
        str(key): dict(value) for key, value in raw_model_kwargs_by_base_model.items()
    }
    method_params_by_name = dict(config.get("method_params", {}))
    output_path = Path(output)

    frame = _load_long_frame(config)
    meter_id, series = _meter_series(frame, config.get("meter_id"))
    manifest = load_split_manifest(config["split_manifest"])
    divergence_sample_n = int(config.get("c2st_sample_n", 256))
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
        "cqr": "none",
        "mscp": "rolling_origin",
        "aci": "rolling_origin",
        "agaci": "rolling_origin",
        "enbpi": "rolling_origin",
        "cptc": "warm_start",
    }

    records: list[ResultRecord] = []
    for seed in seeds:
        for base_model_id in base_model_ids:
            model_kwargs = (
                dict(model_kwargs_by_base_model[base_model_id])
                if base_model_id in model_kwargs_by_base_model
                else dict(default_model_kwargs)
            )
            architecture_family = architecture_by_base_model.get(
                base_model_id,
                str(
                    config.get(
                        "architecture_family",
                        architecture_defaults.get(base_model_id, "unknown"),
                    )
                ),
            )
            bundle = make_direct_forecast_tensors(
                series,
                split_manifest=manifest,
                lags=lags,
                horizons=horizons,
                seed=seed,
                base_model_id=base_model_id,
                ensemble_size=ensemble_size,
                model_kwargs=model_kwargs,
            )
            forecast_request_id = stable_hash(
                {
                    "dataset": config.get("dataset", "electricity_load"),
                    "kind": "electricity_direct_forecast_tensor",
                    "seed": seed,
                    "meter_id": meter_id,
                    "split_manifest_id": manifest.split_manifest_id,
                    "base_model_id": base_model_id,
                    "lags": list(bundle.lags),
                    "horizons": list(bundle.horizons),
                    "ensemble_size": ensemble_size,
                    "model_kwargs": model_kwargs,
                },
                length=20,
            )
            horizon_tensor_id = stable_hash(
                {
                    "forecast_request_id": forecast_request_id,
                    "base_model_fingerprint": bundle.base_model_fingerprint,
                    "cal_shape": list(bundle.y_cal.shape),
                    "test_shape": list(bundle.y_test.shape),
                    "role_origins": {
                        role: values.tolist()
                        for role, values in bundle.role_origin_indices.items()
                    },
                },
                length=20,
            )
            divergence = c2st_auc(
                bundle.X_c2st_source,
                bundle.X_c2st_target,
                seed=seed,
                feature_map="electricity_lag_features",
                sample_n=min(
                    len(bundle.X_c2st_source) + len(bundle.X_c2st_target),
                    divergence_sample_n,
                ),
            )
            for method_name in methods:
                method_params = dict(method_params_by_name.get(method_name, {}))
                if method_name == "cptc":
                    for horizon_idx, horizon in enumerate(horizons):
                        result = _run_cptc_horizon(
                            bundle=bundle,
                            alpha=alpha,
                            horizon_idx=horizon_idx,
                            method_params=method_params,
                            seed=seed,
                        )
                        record = _record_for_horizon(
                            config=config,
                            method_name=method_name,
                            seed=seed,
                            horizon=horizon,
                            horizon_idx=horizon_idx,
                            bundle=bundle,
                            manifest=manifest,
                            meter_id=meter_id,
                            coverage=float(np.mean(result.covered)),
                            mean_interval_length=float(result.mean_interval_length),
                            divergence=divergence,
                            latency=latency,
                            base_model_id=base_model_id,
                            architecture_family=architecture_family,
                            temporal_update_cadence=update_cadence,
                            temporal_state_reset=state_reset_by_method.get(
                                method_name, "declared"
                            ),
                            forecast_request_id=forecast_request_id,
                            horizon_tensor_id=horizon_tensor_id,
                            latency_wrapper_id=latency_wrapper_id,
                        )
                        records.append(record)
                        write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
                    continue

                result = _run_multihorizon_method(
                    method_name,
                    bundle=bundle,
                    alpha=alpha,
                    method_params=method_params,
                )
                for horizon_idx, horizon in enumerate(horizons):
                    record = _record_for_horizon(
                        config=config,
                        method_name=method_name,
                        seed=seed,
                        horizon=horizon,
                        horizon_idx=horizon_idx,
                        bundle=bundle,
                        manifest=manifest,
                        meter_id=meter_id,
                        coverage=float(result.covered[:, horizon_idx].mean()),
                        mean_interval_length=float(
                            np.mean(result.upper[:, horizon_idx] - result.lower[:, horizon_idx])
                        ),
                        divergence=divergence,
                        latency=latency,
                        base_model_id=base_model_id,
                        architecture_family=architecture_family,
                        temporal_update_cadence=update_cadence,
                        temporal_state_reset=state_reset_by_method.get(method_name, "declared"),
                        forecast_request_id=forecast_request_id,
                        horizon_tensor_id=horizon_tensor_id,
                        latency_wrapper_id=latency_wrapper_id,
                    )
                    records.append(record)
                    write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
    return records
