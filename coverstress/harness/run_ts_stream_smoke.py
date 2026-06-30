"""Controlled ts_stream smoke harness with real forecast tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from coverstress.datasets.forecasting import ForecastTensorBundle, make_direct_forecast_tensors
from coverstress.datasets.splits import SplitManifest
from coverstress.datasets.ts_stream import (
    build_ts_stream_rolling_manifest,
    generate_controlled_ar_stream,
)
from coverstress.harness.run_electricity_smoke import (
    _latency_fields,
    _manifest_role_id,
    _run_cptc_horizon,
    _run_multihorizon_method,
)
from coverstress.methods.time_series import DEFAULT_HORIZONS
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


def _record_for_horizon(
    *,
    config: dict[str, Any],
    method_name: str,
    seed: int,
    rho: float,
    horizon: int,
    horizon_idx: int,
    bundle: ForecastTensorBundle,
    manifest: SplitManifest,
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
    dataset = str(config.get("dataset", "ts_stream"))
    shift = str(config.get("shift", "temporal"))
    alpha = float(config.get("alpha", 0.1))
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
        realized_intensity=rho,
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


def run_ts_stream_smoke(config: dict[str, Any], *, output: str | Path) -> list[ResultRecord]:
    """Run controlled AR stream forecast records for RQ4 smoke/pilot manifests."""

    dataset = str(config.get("dataset", "ts_stream"))
    if dataset != "ts_stream":
        raise ValueError("ts_stream smoke requires dataset='ts_stream'")
    alpha = float(config.get("alpha", 0.1))
    methods = [str(method) for method in config.get("methods", ["mscp", "aci", "agaci", "enbpi"])]
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    rhos = [float(rho) for rho in config.get("rhos", [0.0])]
    horizons = tuple(int(horizon) for horizon in config.get("horizons", DEFAULT_HORIZONS))
    if horizons != DEFAULT_HORIZONS:
        raise ValueError("ts_stream smoke requires horizons [1, 3, 6, 12]")
    lags = tuple(int(lag) for lag in config.get("lags", [1, 4, 24]))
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
    default_model_kwargs = dict(config.get("model_kwargs", {}))
    raw_model_kwargs_by_base_model = dict(config.get("model_kwargs_by_base_model", {}))
    model_kwargs_by_base_model = {
        str(key): dict(value) for key, value in raw_model_kwargs_by_base_model.items()
    }
    method_params_by_name = dict(config.get("method_params", {}))
    ensemble_size = int(config.get("ensemble_size", 5))
    divergence_sample_n = int(config.get("c2st_sample_n", 256))
    n_train = int(config.get("n_train", 240))
    n_tune = int(config.get("n_tune", 120))
    n_cal = int(config.get("n_cal", 96))
    n_adapt = int(config.get("n_adapt", 96))
    n_c2st = int(config.get("n_c2st", 96))
    n_test = int(config.get("n_test", 72))
    drift_type = str(config.get("drift_type", "gradual_concept"))
    t_star = float(config.get("t_star", 0.5))
    noise_scale = float(config.get("noise_scale", 0.25))
    output_path = Path(output)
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
        manifest = build_ts_stream_rolling_manifest(
            n_train=n_train,
            n_tune=n_tune,
            n_cal=n_cal,
            n_adapt=n_adapt,
            n_c2st=n_c2st,
            n_test=n_test,
            lags=lags,
            horizons=horizons,
            metadata={"seed": seed, "manifest_family": "ts_stream_smoke"},
        )
        for rho in rhos:
            stream = generate_controlled_ar_stream(
                n_total=sum(len(indices) for indices in manifest.splits.values()),
                rho=rho,
                seed=seed,
                t_star=t_star,
                drift_type=drift_type,
                noise_scale=noise_scale,
            )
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
                    stream.series,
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
                        "dataset": dataset,
                        "kind": "ts_stream_direct_forecast_tensor",
                        "seed": seed,
                        "rho": rho,
                        "split_manifest_id": manifest.split_manifest_id,
                        "stream_metadata": stream.metadata,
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
                    feature_map="ts_stream_lag_features",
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
                                rho=rho,
                                horizon=horizon,
                                horizon_idx=horizon_idx,
                                bundle=bundle,
                                manifest=manifest,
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

                    adapter_name = "mscp" if method_name == "split" else method_name
                    result = _run_multihorizon_method(
                        adapter_name,
                        bundle=bundle,
                        alpha=alpha,
                        method_params=method_params,
                    )
                    for horizon_idx, horizon in enumerate(horizons):
                        record = _record_for_horizon(
                            config=config,
                            method_name=method_name,
                            seed=seed,
                            rho=rho,
                            horizon=horizon,
                            horizon_idx=horizon_idx,
                            bundle=bundle,
                            manifest=manifest,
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
