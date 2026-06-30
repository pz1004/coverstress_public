"""OpenML temporal smoke harness over a single ordered split manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.basemodels import get_base_model
from coverstress.datasets.openml_temporal import load_openml_temporal_batches
from coverstress.datasets.splits import load_split_manifest
from coverstress.harness.run_tabular_smoke import (
    _calibration_positions,
    _fill_with_source_train_medians,
    _latency_fields,
    _requested_n_cal,
    _source_cal_subset_id,
)
from coverstress.methods import get_method
from coverstress.metrics.coverage import empirical_coverage, signed_gap, worst_slice_coverage
from coverstress.metrics.divergence import c2st_auc
from coverstress.slices.structural import class_slicer
from coverstress.types import ResultRecord
from coverstress.utils import cell_id, config_hash, lib_versions, to_builtin, write_json


def _binary_labels(values: NDArray[Any], positive_label_values: list[Any]) -> NDArray[np.int64]:
    positives = set(positive_label_values)
    positive_strings = {str(value) for value in positive_label_values}
    return np.asarray(
        [value in positives or str(value) in positive_strings for value in values],
        dtype=np.int64,
    )


def run_openml_temporal_smoke(config: dict[str, Any], *, output: str | Path) -> list[ResultRecord]:
    """Run a small OpenML ordered-split tabular temporal smoke group."""

    dataset = str(config.get("dataset", "openml_temporal"))
    shift = str(config.get("shift", "temporal"))
    alpha = float(config.get("alpha", 0.1))
    base_model_id = str(config.get("base_model_id", "sklearn_logistic"))
    architecture_family = str(config.get("architecture_family", "tabular_linear"))
    methods = [str(method) for method in config.get("methods", ["split"])]
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    rho = float(config.get("rho", 1.0))
    min_slice_n = int(config.get("min_slice_n", 50))
    positive_label_values = list(config.get("positive_label_values", [1]))
    task_id = config.get("task_id")
    output_path = Path(output)

    split_manifest = load_split_manifest(config["split_manifest"])
    if split_manifest.dataset != dataset and not split_manifest.dataset.startswith(f"{dataset}_"):
        raise ValueError(
            f"split manifest dataset '{split_manifest.dataset}' does not match config dataset "
            f"'{dataset}'"
        )
    batches = load_openml_temporal_batches(
        config["manifest_path"],
        split_manifest=split_manifest,
        task_id=task_id,
    )

    source_train = batches["source_train"]
    source_tune = batches["source_tune"]
    source_cal = batches["source_cal"]
    target_adapt = batches["target_adapt_unlabeled"]
    c2st_pool = batches["c2st_pool"]
    target_test = batches["target_test"]

    (
        X_source_train,
        X_source_tune,
        X_source_cal_all,
        X_target_adapt,
        X_c2st_pool,
        X_target_test,
    ) = _fill_with_source_train_medians(
        source_train.X,
        source_tune.X,
        source_cal.X,
        target_adapt.X,
        c2st_pool.X,
        target_test.X,
    )
    y_source_train = _binary_labels(source_train.y, positive_label_values)
    y_source_tune = _binary_labels(source_tune.y, positive_label_values)
    y_source_cal_all = _binary_labels(source_cal.y, positive_label_values)
    y_target_test = _binary_labels(target_test.y, positive_label_values)

    requested_n_cal = _requested_n_cal(config, available=len(y_source_cal_all))
    latency = _latency_fields(config)
    records: list[ResultRecord] = []
    for seed in seeds:
        cal_positions = _calibration_positions(
            available=len(y_source_cal_all),
            n_cal=requested_n_cal,
            seed=seed,
        )
        X_source_cal = X_source_cal_all[cal_positions]
        y_source_cal = y_source_cal_all[cal_positions]
        source_cal_subset_id = _source_cal_subset_id(
            split_manifest.split_manifest_id,
            n_cal=requested_n_cal,
            available=len(y_source_cal_all),
            seed=seed,
        )
        model = get_base_model(base_model_id, random_state=seed).fit(
            X_source_train,
            y_source_train,
            train_indices=split_manifest.role("source_train"),
        )
        proba_source_tune = model.predict_proba(X_source_tune)
        proba_target_adapt = model.predict_proba(X_target_adapt)
        proba_cal = model.predict_proba(X_source_cal)
        proba_test = model.predict_proba(X_target_test)
        divergence = c2st_auc(
            X_source_tune,
            X_c2st_pool,
            seed=seed,
            feature_map="openml_temporal_source_tune_vs_c2st_pool",
            sample_n=min(
                len(X_source_tune) + len(X_c2st_pool),
                int(config.get("c2st_sample_n", 512)),
            ),
        )

        for method_name in methods:
            if method_name == "weighted_oracle":
                raise ValueError("weighted_oracle requires a generator density ratio")
            method = get_method(method_name)
            result = method.run(
                proba_cal,
                y_source_cal,
                proba_test,
                y_target_test,
                alpha=alpha,
                X_cal=X_source_cal,
                X_source_tune=X_source_tune,
                X_target_adapt_unlabeled=X_target_adapt,
                tier="tabular",
                seed=seed,
                proba_source_adapt=proba_source_tune,
                y_source_adapt=y_source_tune,
                proba_target_adapt_unlabeled=proba_target_adapt,
            )
            cov = empirical_coverage(result.covered)
            slice_stats = worst_slice_coverage(
                result.covered,
                class_slicer(y_target_test),
                min_slice_n=min_slice_n,
            )
            per_cell_config = {
                "experiment_id": config.get("experiment_id"),
                "dataset": dataset,
                "method": method_name,
                "shift": shift,
                "rho": rho,
                "seed": seed,
                "n_cal": len(y_source_cal),
                "alpha": alpha,
                "base_model_id": base_model_id,
                "task_id": task_id,
                "domain_detail": f"task_id={task_id}" if task_id is not None else "",
                "split_manifest_id": split_manifest.split_manifest_id,
                "source_cal_id": source_cal_subset_id,
            }
            cfg_hash = config_hash(per_cell_config)
            cid = cell_id({**per_cell_config, "config_hash": cfg_hash})
            metadata = result.metadata
            record = ResultRecord(
                cell_id=cid,
                config_hash=cfg_hash,
                method=method_name,
                dataset=dataset,
                split_manifest_id=split_manifest.split_manifest_id,
                source_train_id=f"{split_manifest.split_manifest_id}:source_train",
                source_tune_id=f"{split_manifest.split_manifest_id}:source_tune",
                source_cal_id=source_cal_subset_id,
                target_adapt_unlabeled_id=(
                    f"{split_manifest.split_manifest_id}:target_adapt_unlabeled"
                ),
                c2st_pool_id=f"{split_manifest.split_manifest_id}:c2st_pool",
                target_test_id=f"{split_manifest.split_manifest_id}:target_test",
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
                n_cal=int(len(y_source_cal)),
                alpha=alpha,
                base_model_id=base_model_id,
                architecture_family=architecture_family,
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
                domain_detail=f"task_id={task_id}" if task_id is not None else "",
            )
            records.append(record)
            write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
    return records
