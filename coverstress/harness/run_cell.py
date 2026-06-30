"""Run one synthetic Core MVP experiment cell."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from coverstress.basemodels import get_base_model
from coverstress.generators import build_generator
from coverstress.methods import get_method
from coverstress.metrics.coverage import empirical_coverage, signed_gap, worst_slice_coverage
from coverstress.metrics.divergence import c2st_auc
from coverstress.slices.structural import class_slicer
from coverstress.types import ResultRecord
from coverstress.utils import cell_id, config_hash, lib_versions, split_id, to_builtin, write_json


def _latency_fields(config: dict[str, Any]) -> dict[str, float | int | str]:
    latency = config.get("latency", {})
    batch_size = int(latency.get("batch_size", 0))
    hardware_id = str(latency.get("hardware_id", "local-unknown"))
    cache_policy = str(latency.get("cache_policy", "not_measured"))
    warmup = int(latency.get("warmup", 0))
    repeats = int(latency.get("repeats", 0))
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
        "hardware_id": hardware_id,
        "batch_size": batch_size,
        "cache_policy": cache_policy,
        "latency_warmup": warmup,
        "latency_repeats": repeats,
    }


def run_cell(
    config: dict[str, Any],
    *,
    method_name: str,
    rho: float,
    seed: int,
    output: str | Path,
) -> ResultRecord:
    if config.get("tier", "synthetic") != "synthetic":
        raise NotImplementedError("Core MVP harness supports synthetic tier only")

    dataset = str(config.get("dataset", "synthetic_covariate"))
    alpha = float(config.get("alpha", 0.1))
    base_model_id = str(config.get("base_model_id", "sklearn_logistic"))
    n_train = int(config.get("n_train", 300))
    n_tune = int(config.get("n_tune", 200))
    n_cal = int(config.get("n_cal", 200))
    n_adapt = int(config.get("n_adapt", 200))
    n_c2st = int(config.get("n_c2st", 220))
    n_test = int(config.get("n_test", 500))
    tier = str(config.get("tier", "synthetic"))

    generator = build_generator(dict(config.get("generator", {"type": "covariate"})))
    source_train = generator.source(n_train, seed).with_role("source_train")
    source_tune = generator.source(n_tune, seed + 1_000).with_role("source_tune")
    source_cal = generator.source(n_cal, seed + 2_000).with_role("source_cal")
    target_adapt = generator.target(n_adapt, rho, seed + 3_000).with_role("target_adapt_unlabeled")
    target_test = generator.target(n_test, rho, seed + 4_000).with_role("target_test")
    source_c2st = generator.source(n_c2st, seed + 5_000).with_role("c2st_pool_source")
    target_c2st = generator.target(n_c2st, rho, seed + 6_000).with_role("c2st_pool_target")

    model = get_base_model(base_model_id, random_state=seed).fit(
        source_train.X,
        source_train.y,
        train_indices=np.arange(source_train.n, dtype=np.int64),
    )
    proba_source_tune = model.predict_proba(source_tune.X)
    proba_target_adapt = model.predict_proba(target_adapt.X)
    proba_cal = model.predict_proba(source_cal.X)
    proba_test = model.predict_proba(target_test.X)

    method = get_method(method_name)
    result = method.run(
        proba_cal,
        source_cal.y,
        proba_test,
        target_test.y,
        alpha=alpha,
        generator=generator,
        X_cal=source_cal.X,
        rho=rho,
        X_source_tune=source_tune.X,
        X_target_adapt_unlabeled=target_adapt.X,
        tier=tier,
        seed=seed,
        proba_source_adapt=proba_source_tune,
        y_source_adapt=source_tune.y,
        proba_target_adapt_unlabeled=proba_target_adapt,
    )

    cov = empirical_coverage(result.covered)
    slice_stats = worst_slice_coverage(
        result.covered,
        class_slicer(target_test.y),
        min_slice_n=int(config.get("min_slice_n", 50)),
    )
    divergence = c2st_auc(
        source_c2st.X,
        target_c2st.X,
        seed=seed,
        feature_map="raw",
        sample_n=min(2 * n_c2st, int(config.get("c2st_sample_n", 512))),
    )
    per_cell_config = {
        "experiment_id": config.get("experiment_id"),
        "dataset": dataset,
        "method": method_name,
        "shift": config.get("shift", "covariate"),
        "rho": rho,
        "seed": seed,
        "n_cal": n_cal,
        "alpha": alpha,
        "base_model_id": base_model_id,
        "horizon": None,
        "generator": config.get("generator", {}),
    }
    cfg_hash = config_hash(per_cell_config)
    cid = cell_id(
        {
            "method": method_name,
            "dataset": dataset,
            "base_model_id": base_model_id,
            "shift": config.get("shift", "covariate"),
            "rho": rho,
            "seed": seed,
            "n_cal": n_cal,
            "horizon": None,
            "config_hash": cfg_hash,
        }
    )
    latency = _latency_fields(config)
    metadata = result.metadata
    record = ResultRecord(
        cell_id=cid,
        config_hash=cfg_hash,
        method=method_name,
        dataset=dataset,
        split_manifest_id="synthetic_generated",
        source_train_id=split_id("source_train", seed=seed, n=n_train, dataset=dataset),
        source_tune_id=split_id("source_tune", seed=seed + 1_000, n=n_tune, dataset=dataset),
        source_cal_id=split_id("source_cal", seed=seed + 2_000, n=n_cal, dataset=dataset),
        target_adapt_unlabeled_id=split_id(
            "target_adapt_unlabeled", seed=seed + 3_000, n=n_adapt, dataset=dataset, rho=rho
        ),
        c2st_pool_id=split_id("c2st_pool", seed=seed + 5_000, n=n_c2st, dataset=dataset, rho=rho),
        target_test_id=split_id(
            "target_test", seed=seed + 4_000, n=n_test, dataset=dataset, rho=rho
        ),
        shift=str(config.get("shift", "covariate")),
        rho=float(rho),
        native_intensity=float(rho),
        realized_intensity=generator.realized_intensity(rho),
        realized_c2st_auc=float(divergence["realized_c2st_auc"]),
        divergence_estimator_id=str(divergence["divergence_estimator_id"]),
        divergence_feature_map=str(divergence["divergence_feature_map"]),
        divergence_sample_n=int(divergence["divergence_sample_n"]),
        divergence_heldout=bool(divergence.get("heldout", False)),
        divergence_heldout_eval_n=int(divergence.get("heldout_eval_n", 0)),
        seed=int(seed),
        n_cal=n_cal,
        alpha=alpha,
        base_model_id=base_model_id,
        architecture_family=str(model.architecture_family),
        horizon=None,
        cov=cov,
        signed_gap=signed_gap(cov, alpha=alpha),
        worst_slice_cov=slice_stats["worst_slice_cov"],
        slice_def=slice_stats["slice_def"],
        slice_n=slice_stats["slice_n"],
        eligible_slice_count=int(slice_stats["eligible_slice_count"]),
        worst_slice_ci_lo=slice_stats["worst_slice_ci_lo"],
        worst_slice_ci_hi=slice_stats["worst_slice_ci_hi"],
        mean_set_size=float(result.mean_set_size),
        mean_interval_length=None,
        effective_sample_size_ratio=metadata.get("effective_sample_size_ratio"),
        bbse_condition_number=metadata.get("bbse_condition_number"),
        bbse_clipping_rate=metadata.get("bbse_clipping_rate"),
        bbse_failure_flag=metadata.get("bbse_failure_flag"),
        bbse_failure_reason=metadata.get("bbse_failure_reason"),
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
        base_model_fingerprint=model.fingerprint(),
        runtime=0.0,
    )
    write_json(Path(output) / f"{record.cell_id}.json", to_builtin(record))
    return record
