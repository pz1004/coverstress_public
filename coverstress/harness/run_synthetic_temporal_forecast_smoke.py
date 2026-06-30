"""Synthetic temporal smoke harness with real forecast tensors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from coverstress.datasets.forecasting import (
    ForecastTensorBundle,
    build_rolling_forecast_manifest,
    make_direct_forecast_tensors,
)
from coverstress.datasets.splits import SplitManifest
from coverstress.generators.temporal import TemporalDriftGenerator
from coverstress.harness.run_electricity_smoke import (
    _latency_fields,
    _run_cptc_horizon,
    _run_multihorizon_method,
)
from coverstress.harness.run_ts_stream_smoke import _record_for_horizon
from coverstress.methods.time_series import DEFAULT_HORIZONS
from coverstress.metrics.divergence import c2st_auc
from coverstress.types import ResultRecord
from coverstress.utils import stable_hash, to_builtin, write_json


def _series_from_generator(
    *,
    n_total: int,
    rho: float,
    seed: int,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    generator = TemporalDriftGenerator(
        t_star=float(config.get("t_star", 0.5)),
        drift_type=str(config.get("drift_type", "gradual_concept")),
        allow_covariate_diagnostic=bool(config.get("allow_covariate_diagnostic", False)),
        random_state=int(config.get("generator_random_state", 29)),
    )
    batch = generator.target(n_total, rho=float(rho), seed=int(seed))
    series = np.asarray(batch.y, dtype=float)
    if len(series) != n_total:
        raise ValueError("temporal generator returned an unexpected series length")
    if not np.isfinite(series).all():
        raise ValueError("temporal generator returned non-finite values")
    metadata = {
        **batch.metadata,
        "dataset": "synthetic_temporal",
        "seed": int(seed),
        "n_total": int(n_total),
        "realized_intensity": generator.realized_intensity(float(rho)),
    }
    return series, metadata


def _forecast_request_id(
    *,
    dataset: str,
    seed: int,
    rho: float,
    manifest: SplitManifest,
    generator_metadata: dict[str, Any],
    bundle: ForecastTensorBundle,
    base_model_id: str,
    ensemble_size: int,
    model_kwargs: dict[str, Any],
) -> str:
    return stable_hash(
        {
            "dataset": dataset,
            "kind": "synthetic_temporal_direct_forecast_tensor",
            "seed": seed,
            "rho": rho,
            "split_manifest_id": manifest.split_manifest_id,
            "generator_metadata": generator_metadata,
            "base_model_id": base_model_id,
            "lags": list(bundle.lags),
            "horizons": list(bundle.horizons),
            "ensemble_size": ensemble_size,
            "model_kwargs": model_kwargs,
        },
        length=20,
    )


def run_synthetic_temporal_forecast_smoke(
    config: dict[str, Any],
    *,
    output: str | Path,
) -> list[ResultRecord]:
    """Run synthetic temporal forecast records using registered base models."""

    dataset = str(config.get("dataset", "synthetic_temporal"))
    if dataset != "synthetic_temporal":
        raise ValueError("synthetic temporal forecast smoke requires dataset='synthetic_temporal'")
    alpha = float(config.get("alpha", 0.1))
    methods = [str(method) for method in config.get("methods", ["mscp", "aci", "agaci", "enbpi"])]
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    rhos = [float(rho) for rho in config.get("rhos", [0.0])]
    horizons = tuple(int(horizon) for horizon in config.get("horizons", DEFAULT_HORIZONS))
    if horizons != DEFAULT_HORIZONS:
        raise ValueError("synthetic temporal forecast smoke requires horizons [1, 3, 6, 12]")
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
        manifest = build_rolling_forecast_manifest(
            dataset=dataset,
            n_train=n_train,
            n_tune=n_tune,
            n_cal=n_cal,
            n_adapt=n_adapt,
            n_c2st=n_c2st,
            n_test=n_test,
            lags=lags,
            horizons=horizons,
            metadata={"seed": seed, "manifest_family": "synthetic_temporal_forecast_smoke"},
        )
        n_total = sum(len(indices) for indices in manifest.splits.values())
        for rho in rhos:
            series, generator_metadata = _series_from_generator(
                n_total=n_total,
                rho=rho,
                seed=seed,
                config=config,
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
                    series,
                    split_manifest=manifest,
                    lags=lags,
                    horizons=horizons,
                    seed=seed,
                    base_model_id=base_model_id,
                    ensemble_size=ensemble_size,
                    model_kwargs=model_kwargs,
                )
                forecast_request_id = _forecast_request_id(
                    dataset=dataset,
                    seed=seed,
                    rho=rho,
                    manifest=manifest,
                    generator_metadata=generator_metadata,
                    bundle=bundle,
                    base_model_id=base_model_id,
                    ensemble_size=ensemble_size,
                    model_kwargs=model_kwargs,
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
                    feature_map="synthetic_temporal_lag_features",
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
