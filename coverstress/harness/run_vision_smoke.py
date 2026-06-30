"""Vision smoke harness over cached logits/features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from coverstress.basemodels import get_base_model
from coverstress.datasets.splits import SplitManifest, load_split_manifest
from coverstress.datasets.vision import VisionCache, load_vision_cache
from coverstress.methods import get_method
from coverstress.metrics.coverage import empirical_coverage, signed_gap, worst_slice_coverage
from coverstress.metrics.divergence import c2st_auc
from coverstress.slices.structural import class_slicer, domain_slicer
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


def _role_indices_id(
    *,
    manifest: SplitManifest,
    role: str,
    indices: np.ndarray,
) -> str:
    return stable_hash(
        {
            "split_manifest_id": manifest.split_manifest_id,
            "role": role,
            "indices": np.asarray(indices, dtype=np.int64).tolist(),
        },
        length=20,
    )


def _manifest_role_id(manifest: SplitManifest, role: str) -> str:
    return _role_indices_id(manifest=manifest, role=role, indices=manifest.role(role))


def _calibration_indices(
    manifest: SplitManifest,
    *,
    n_cal_override: int | None,
) -> np.ndarray:
    indices = manifest.role("source_cal")
    if n_cal_override is None:
        return indices
    n_cal = int(n_cal_override)
    if n_cal <= 0:
        raise ValueError("n_cal_override must be positive")
    if n_cal > len(indices):
        raise ValueError(
            f"n_cal_override={n_cal} exceeds source_cal capacity={len(indices)}"
        )
    return indices[:n_cal]


def _domains(cache: VisionCache, default: str) -> np.ndarray:
    return np.asarray(cache.groups.get("domain", np.full(cache.n, default)))


def _worst_slice(
    *,
    covered: np.ndarray,
    target_cache: VisionCache,
    min_slice_n: int,
) -> dict[str, float | int | str | None]:
    domain_values = _domains(target_cache, "target")
    if len(np.unique(domain_values)) > 1:
        return worst_slice_coverage(covered, domain_slicer(domain_values), min_slice_n=min_slice_n)
    return worst_slice_coverage(covered, class_slicer(target_cache.y), min_slice_n=min_slice_n)


def _record(
    *,
    config: dict[str, Any],
    method_name: str,
    seed: int,
    source_manifest: SplitManifest,
    target_manifest: SplitManifest,
    model,
    result,
    divergence: dict[str, Any],
    slice_stats: dict[str, float | int | str | None],
    latency: dict[str, float | int | str],
    n_cal: int,
    source_cal_indices: np.ndarray,
) -> ResultRecord:
    alpha = float(config.get("alpha", 0.1))
    rho = float(config.get("rho", config.get("severity", 1.0)))
    dataset = str(config.get("dataset", "vision_smoke"))
    shift = str(config.get("shift", "covariate"))
    per_cell_config = {
        "experiment_id": config.get("experiment_id"),
        "dataset": dataset,
        "domain_detail": str(config.get("domain_detail", "")),
        "method": method_name,
        "shift": shift,
        "rho": rho,
        "seed": seed,
        "n_cal": n_cal,
        "alpha": alpha,
        "base_model_id": model.base_model_id,
    }
    cfg_hash = config_hash(per_cell_config)
    cid = cell_id({**per_cell_config, "config_hash": cfg_hash})
    metadata = result.metadata
    coverage = empirical_coverage(result.covered)
    split_manifest_id = f"{source_manifest.split_manifest_id}:{target_manifest.split_manifest_id}"
    return ResultRecord(
        cell_id=cid,
        config_hash=cfg_hash,
        method=method_name,
        dataset=dataset,
        split_manifest_id=split_manifest_id,
        source_train_id=_manifest_role_id(source_manifest, "source_train"),
        source_tune_id=_manifest_role_id(source_manifest, "source_tune"),
        source_cal_id=_role_indices_id(
            manifest=source_manifest,
            role="source_cal",
            indices=source_cal_indices,
        ),
        target_adapt_unlabeled_id=_manifest_role_id(target_manifest, "target_adapt_unlabeled"),
        c2st_pool_id=split_manifest_id + ":c2st_pool",
        target_test_id=_manifest_role_id(target_manifest, "target_test"),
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
        base_model_id=model.base_model_id,
        architecture_family=model.architecture_family,
        horizon=None,
        cov=coverage,
        signed_gap=signed_gap(coverage, alpha=alpha),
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
        domain_detail=config.get("domain_detail"),
    )


def run_vision_smoke(config: dict[str, Any], *, output: str | Path) -> list[ResultRecord]:
    """Run a cached-feature vision smoke manifest."""

    methods = [str(method) for method in config.get("methods", ["split", "lr_qr"])]
    forbidden = {"weighted_estimated_logistic", "weighted_oracle"}.intersection(methods)
    if forbidden:
        raise ValueError(
            f"vision tier forbids logistic/oracle density-ratio methods: {sorted(forbidden)}"
        )
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    alpha = float(config.get("alpha", 0.1))
    raw_base_model_ids = config.get(
        "base_model_ids",
        [config.get("base_model_id", "vision_resnet50")],
    )
    base_model_ids = [str(item) for item in raw_base_model_ids]
    source_cache = load_vision_cache(config["source_cache"])
    target_cache = load_vision_cache(config["target_cache"])
    source_manifest = load_split_manifest(config["source_split_manifest"])
    target_manifest = load_split_manifest(config["target_split_manifest"])
    min_slice_n = int(config.get("min_slice_n", 10))
    c2st_sample_n = int(config.get("c2st_sample_n", 128))
    method_params = dict(config.get("method_params", {}))
    output_path = Path(output)
    latency = _latency_fields(config)
    n_cal_override = (
        int(config["n_cal_override"]) if config.get("n_cal_override") is not None else None
    )

    source_train = source_cache.take(source_manifest.role("source_train"))
    source_tune = source_cache.take(source_manifest.role("source_tune"))
    source_cal_indices = _calibration_indices(
        source_manifest,
        n_cal_override=n_cal_override,
    )
    source_cal = source_cache.take(source_cal_indices)
    source_c2st = source_cache.take(source_manifest.role("c2st_pool"))
    target_adapt = target_cache.take(target_manifest.role("target_adapt_unlabeled"))
    target_c2st = target_cache.take(target_manifest.role("c2st_pool"))
    target_test = target_cache.take(target_manifest.role("target_test"))

    records: list[ResultRecord] = []
    for seed in seeds:
        divergence = c2st_auc(
            source_c2st.features,
            target_c2st.features,
            seed=seed,
            feature_map="cached_vision_features",
            sample_n=min(len(source_c2st.y) + len(target_c2st.y), c2st_sample_n),
        )
        for base_model_id in base_model_ids:
            model = get_base_model(base_model_id, random_state=seed).fit(
                source_train.logits,
                source_train.y,
                train_indices=source_manifest.role("source_train"),
            )
            proba_cal = model.predict_proba(source_cal.logits)
            proba_test = model.predict_proba(target_test.logits)
            for method_name in methods:
                method = get_method(method_name)
                if method_name == "lr_qr":
                    result = method.run(
                        proba_cal,
                        source_cal.y,
                        proba_test,
                        target_test.y,
                        alpha=alpha,
                        X_cal=source_cal.features,
                        X_source_unlabeled=source_tune.features,
                        X_target_unlabeled=target_adapt.features,
                        X_test=target_test.features,
                        tier="vision",
                        seed=seed,
                        **dict(method_params.get(method_name, {})),
                    )
                else:
                    result = method.run(
                        proba_cal,
                        source_cal.y,
                        proba_test,
                        target_test.y,
                        alpha=alpha,
                        seed=seed,
                        tier="vision",
                    )
                slice_stats = _worst_slice(
                    covered=result.covered,
                    target_cache=target_test,
                    min_slice_n=min_slice_n,
                )
                record = _record(
                    config=config,
                    method_name=method_name,
                    seed=seed,
                    source_manifest=source_manifest,
                    target_manifest=target_manifest,
                    model=model,
                    result=result,
                    divergence=divergence,
                    slice_stats=slice_stats,
                    latency=latency,
                    n_cal=len(source_cal.y),
                    source_cal_indices=source_cal_indices,
                )
                records.append(record)
                write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
    return records
