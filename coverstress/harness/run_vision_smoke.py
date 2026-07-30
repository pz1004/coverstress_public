"""Vision smoke harness over cached logits/features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from coverstress.basemodels import get_base_model
from coverstress.datasets.splits import SplitManifest, load_split_manifest
from coverstress.datasets.vision import (
    VisionCache,
    load_vision_cache,
    validate_vision_extraction_policy,
    vision_extraction_policy_fingerprint,
)
from coverstress.datasets.vision_splits import (
    assert_source_target_identity_disjoint,
    build_identity_aware_target_manifest,
    build_joint_imagenet_identity_manifests,
    build_seeded_source_manifest,
    cache_identities,
)
from coverstress.methods import get_method
from coverstress.methods.external import tune_raps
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
    class_count: int,
    method_selection_provenance: dict[str, Any] | None,
    identity_policy: str,
    extraction_policy: dict[str, Any] | None,
    extraction_policy_fingerprint: str | None,
    source_cache_fingerprint: str,
    target_cache_fingerprint: str,
    probability_diagnostics: dict[str, float | bool],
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
        class_count=int(class_count),
        normalized_set_size=float(result.mean_set_size) / float(class_count),
        method_selection_provenance=method_selection_provenance,
        split_fingerprint=stable_hash(
            {
                "source": source_manifest.fingerprint(),
                "target": target_manifest.fingerprint(),
            },
            length=20,
        ),
        task_head_identifier=model.task_head_identifier,
        source_target_identity_policy=identity_policy,
        vision_extraction_policy=extraction_policy,
        vision_extraction_policy_fingerprint=extraction_policy_fingerprint,
        source_cache_fingerprint=source_cache_fingerprint,
        target_cache_fingerprint=target_cache_fingerprint,
        probability_all_finite=bool(probability_diagnostics["all_finite"]),
        probability_min=float(probability_diagnostics["minimum"]),
        probability_max=float(probability_diagnostics["maximum"]),
        probability_row_sum_max_error=float(
            probability_diagnostics["row_sum_max_error"]
        ),
    )


def _target_identity_counts(
    config: dict[str, Any],
    *,
    template: SplitManifest,
    target_cache: VisionCache,
) -> dict[str, int]:
    configured = config.get("target_identity_counts")
    if configured is not None:
        counts = {role: int(configured.get(role, 0)) for role in template.splits}
    else:
        raw = {role: len(template.role(role)) for role in template.splits}
        total = sum(raw.values())
        unique_capacity = len(
            np.unique(
                cache_identities(
                    target_cache,
                    dataset=str(config.get("dataset", "cifar10c")),
                )
            )
        )
        if total <= unique_capacity:
            counts = raw
        else:
            counts = {
                "source_train": 0,
                "source_tune": 0,
                "source_cal": 0,
                "target_adapt_unlabeled": int(unique_capacity * 0.2),
                "c2st_pool": int(unique_capacity * 0.2),
                "target_test": unique_capacity - int(unique_capacity * 0.4),
            }
    for role in ("source_train", "source_tune", "source_cal"):
        if counts.get(role, 0) != 0:
            raise ValueError(f"target identity counts must set {role}=0")
    return counts


def _validate_classification_result(
    *,
    result: Any,
    y_test: np.ndarray,
    class_count: int,
) -> None:
    sets = np.asarray(result.prediction_sets, dtype=bool)
    labels = np.asarray(y_test, dtype=np.int64)
    if np.any((labels < 0) | (labels >= int(class_count))):
        raise ValueError("target labels exceed the declared class space")
    if sets.shape != (len(labels), int(class_count)):
        raise ValueError(
            f"prediction-set shape={sets.shape} does not equal ({len(labels)}, {class_count})"
        )
    sizes = sets.sum(axis=1)
    if np.any((sizes < 1) | (sizes > int(class_count))):
        raise ValueError("prediction-set size must be in [1, class_count]")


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
    require_extraction_policy = bool(config.get("require_extraction_policy", False))
    extraction_policy: dict[str, Any] | None = None
    extraction_policy_fingerprint: str | None = None
    if require_extraction_policy:
        source_policy = validate_vision_extraction_policy(
            source_cache.metadata.get("extraction_policy")
        )
        target_policy = validate_vision_extraction_policy(
            target_cache.metadata.get("extraction_policy")
        )
        source_policy_fingerprint = vision_extraction_policy_fingerprint(source_policy)
        target_policy_fingerprint = vision_extraction_policy_fingerprint(target_policy)
        if source_policy_fingerprint != target_policy_fingerprint:
            raise ValueError("extraction_policy_mismatch")
        stored_source = source_cache.metadata.get("extraction_policy_fingerprint")
        stored_target = target_cache.metadata.get("extraction_policy_fingerprint")
        if stored_source != source_policy_fingerprint or stored_target != target_policy_fingerprint:
            raise ValueError("extraction_policy_fingerprint_mismatch")
        extraction_policy = source_policy
        extraction_policy_fingerprint = source_policy_fingerprint
    source_cache_fingerprint = source_cache.scientific_fingerprint()
    target_cache_fingerprint = target_cache.scientific_fingerprint()
    source_template = load_split_manifest(config["source_split_manifest"])
    target_template = load_split_manifest(config["target_split_manifest"])
    min_slice_n = int(config.get("min_slice_n", 10))
    c2st_sample_n = int(config.get("c2st_sample_n", 128))
    method_params = dict(config.get("method_params", {}))
    output_path = Path(output)
    latency = _latency_fields(config)
    n_cal_override = (
        int(config["n_cal_override"]) if config.get("n_cal_override") is not None else None
    )

    if config.get("class_count") is not None:
        class_count = int(config["class_count"])
    elif str(config.get("task_head_policy", "native")) == "linear_probe":
        class_count = int(
            source_cache.metadata.get(
                "task_class_count",
                source_cache.metadata.get(
                    "class_count",
                    int(np.max(source_cache.y)) + 1,
                ),
            )
        )
    else:
        class_count = int(source_cache.logits.shape[1])
    if np.any((source_cache.y < 0) | (source_cache.y >= class_count)):
        raise ValueError("source labels exceed the declared class space")
    if np.any((target_cache.y < 0) | (target_cache.y >= class_count)):
        raise ValueError("target labels exceed the declared class space")
    default_head_policy = (
        "linear_probe"
        if class_count == 10 and source_cache.logits.shape[1] != class_count
        else "native"
    )
    head_policy = str(config.get("task_head_policy", default_head_policy))
    head_fit_seed = int(config.get("head_fit_seed", 0))
    source_train = source_cache.take(source_template.role("source_train"))
    source_tune = source_cache.take(source_template.role("source_tune"))
    model_input_train = (
        source_train.features if head_policy == "linear_probe" else source_train.logits
    )
    model_input_tune = (
        source_tune.features if head_policy == "linear_probe" else source_tune.logits
    )
    fitted_models: dict[str, Any] = {}
    raps_selections: dict[str, Any] = {}
    for base_model_id in base_model_ids:
        model = get_base_model(
            base_model_id,
            random_state=head_fit_seed,
            head_policy=head_policy,
            class_count=class_count,
            regularization_grid=tuple(
                float(value)
                for value in config.get(
                    "linear_probe_regularization_grid", (1e-5, 1e-4, 1e-3)
                )
            ),
            max_iter=int(config.get("linear_probe_max_iter", 5000)),
            tolerance=float(config.get("linear_probe_tolerance", 1e-6)),
        ).fit(
            model_input_train,
            source_train.y,
            train_indices=source_template.role("source_train"),
            X_tune=model_input_tune,
            y_tune=source_tune.y,
        )
        fitted_models[base_model_id] = model
        if "raps" in methods:
            tune_proba = model.predict_proba(model_input_tune)
            raps_params = dict(method_params.get("raps", {}))
            raps_selections[base_model_id] = tune_raps(
                tune_proba,
                source_tune.y,
                alpha=alpha,
                penalty_grid=tuple(
                    float(value)
                    for value in raps_params.get(
                        "lambda_grid",
                        raps_params.get("penalty_grid", (0.001, 0.01, 0.1)),
                    )
                ),
                k_reg_grid=tuple(
                    int(value) for value in raps_params.get("k_reg_grid", (1, 3, 5))
                ),
                seed=int(raps_params.get("selection_seed", 0)),
                coverage_tolerance=float(
                    raps_params.get("coverage_tolerance", 0.02)
                ),
            )

    records: list[ResultRecord] = []
    for seed in seeds:
        identity_aware = bool(config.get("identity_aware_splits", False))
        if identity_aware and str(config.get("dataset", "")).lower() == "imagenetc":
            configured_source_counts = config.get("joint_source_identity_counts")
            source_counts = (
                {
                    role: int(configured_source_counts.get(role, 0))
                    for role in source_template.splits
                }
                if configured_source_counts is not None
                else {
                    role: len(source_template.role(role))
                    for role in source_template.splits
                }
            )
            target_counts = _target_identity_counts(
                config, template=target_template, target_cache=target_cache
            )
            source_manifest, target_manifest = build_joint_imagenet_identity_manifests(
                source_cache,
                target_cache,
                seed=seed,
                source_counts=source_counts,
                target_counts=target_counts,
                fixed_fit_seed=head_fit_seed,
            )
            identity_policy = "joint_imagenet_validation_identity_partition"
        elif identity_aware:
            source_manifest = build_seeded_source_manifest(
                source_template,
                seed=seed,
                fixed_roles=("source_train", "source_tune"),
            )
            target_manifest = build_identity_aware_target_manifest(
                target_cache,
                dataset=str(config.get("dataset", "cifar10c")),
                seed=seed,
                counts=_target_identity_counts(
                    config, template=target_template, target_cache=target_cache
                ),
            )
            assert_source_target_identity_disjoint(
                source_cache,
                source_manifest,
                target_cache,
                target_manifest,
                source_dataset="cifar10",
                target_dataset=str(config.get("dataset", "cifar10c")),
            )
            identity_policy = "cifar_train_source_cifar_test_target_identity_disjoint"
        else:
            source_manifest = source_template
            target_manifest = target_template
            identity_policy = "fixture_or_legacy_manifest_indices"
        source_cal_indices = _calibration_indices(
            source_manifest,
            n_cal_override=n_cal_override,
        )
        source_cal = source_cache.take(source_cal_indices)
        source_c2st = source_cache.take(source_manifest.role("c2st_pool"))
        target_adapt = target_cache.take(
            target_manifest.role("target_adapt_unlabeled")
        )
        target_c2st = target_cache.take(target_manifest.role("c2st_pool"))
        target_test = target_cache.take(target_manifest.role("target_test"))
        divergence = c2st_auc(
            source_c2st.features,
            target_c2st.features,
            seed=seed,
            feature_map="cached_vision_features",
            sample_n=min(len(source_c2st.y) + len(target_c2st.y), c2st_sample_n),
        )
        for base_model_id in base_model_ids:
            model = fitted_models[base_model_id]
            source_cal_input = (
                source_cal.features if head_policy == "linear_probe" else source_cal.logits
            )
            target_test_input = (
                target_test.features if head_policy == "linear_probe" else target_test.logits
            )
            proba_cal = model.predict_proba(source_cal_input)
            proba_test = model.predict_proba(target_test_input)
            if proba_cal.shape[1] != class_count or proba_test.shape[1] != class_count:
                raise ValueError("probability width must equal class_count")
            probability_values = np.concatenate(
                [proba_cal.reshape(-1), proba_test.reshape(-1)]
            )
            probability_diagnostics: dict[str, float | bool] = {
                "all_finite": bool(np.isfinite(probability_values).all()),
                "minimum": float(np.min(probability_values)),
                "maximum": float(np.max(probability_values)),
                "row_sum_max_error": float(
                    max(
                        np.max(np.abs(proba_cal.sum(axis=1) - 1.0)),
                        np.max(np.abs(proba_test.sum(axis=1) - 1.0)),
                    )
                ),
            }
            if (
                not probability_diagnostics["all_finite"]
                or float(probability_diagnostics["minimum"]) < 0.0
                or float(probability_diagnostics["maximum"]) > 1.0
                or float(probability_diagnostics["row_sum_max_error"]) > 1e-12
            ):
                raise ValueError("invalid_probability_values")
            for method_name in methods:
                method_selection_provenance = None
                if method_name == "raps":
                    selected = raps_selections[base_model_id]
                    method = get_method(
                        method_name,
                        penalty=selected.penalty,
                        k_reg=selected.k_reg,
                    )
                    method_selection_provenance = selected.provenance
                else:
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
                _validate_classification_result(
                    result=result,
                    y_test=target_test.y,
                    class_count=class_count,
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
                    class_count=class_count,
                    method_selection_provenance=method_selection_provenance,
                    identity_policy=identity_policy,
                    extraction_policy=extraction_policy,
                    extraction_policy_fingerprint=extraction_policy_fingerprint,
                    source_cache_fingerprint=source_cache_fingerprint,
                    target_cache_fingerprint=target_cache_fingerprint,
                    probability_diagnostics=probability_diagnostics,
                )
                records.append(record)
                write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
    return records
