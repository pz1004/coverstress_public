"""Tabular smoke harness for local real-tier snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from coverstress.basemodels import get_base_model
from coverstress.datasets.splits import load_split_manifest
from coverstress.datasets.tabular import read_table
from coverstress.methods import get_method
from coverstress.methods.external import tune_raps
from coverstress.metrics.coverage import empirical_coverage, signed_gap, worst_slice_coverage
from coverstress.metrics.divergence import c2st_auc
from coverstress.slices.structural import class_slicer
from coverstress.types import ResultRecord
from coverstress.utils import cell_id, config_hash, lib_versions, to_builtin, write_json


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


def _binary_label(
    frame: pd.DataFrame,
    *,
    label_column: str,
    positive_label_values: list[Any],
) -> NDArray[np.int64]:
    values = frame[label_column]
    positive = set(positive_label_values)
    return values.map(lambda value: value in positive).to_numpy(dtype=np.int64)


def _numeric_features(frame: pd.DataFrame, feature_columns: list[str]) -> NDArray[np.float64]:
    return (
        frame.loc[:, feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )


def _fill_with_source_train_medians(
    source_train: NDArray[np.float64],
    *arrays: NDArray[np.float64],
) -> tuple[NDArray[np.float64], ...]:
    medians = np.nanmedian(source_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled: list[NDArray[np.float64]] = []
    for array in (source_train, *arrays):
        values = np.asarray(array, dtype=float).copy()
        row_idx, col_idx = np.where(~np.isfinite(values))
        if len(row_idx):
            values[row_idx, col_idx] = medians[col_idx]
        filled.append(values)
    return tuple(filled)


def _requested_n_cal(config: dict[str, Any], *, available: int) -> int:
    raw_value = config.get("n_cal_override", config.get("n_cal"))
    if raw_value is None:
        return int(available)
    requested = int(raw_value)
    if requested <= 0:
        raise ValueError("requested calibration size must be positive")
    if requested > available:
        raise ValueError(
            f"requested n_cal={requested} exceeds available source_cal={available}"
        )
    return requested


def _calibration_positions(*, available: int, n_cal: int, seed: int) -> NDArray[np.int64]:
    if n_cal == available:
        return np.arange(available, dtype=np.int64)
    rng = np.random.default_rng(seed + 17_000)
    positions = rng.choice(available, size=n_cal, replace=False)
    return np.sort(positions.astype(np.int64))


def _source_cal_subset_id(split_manifest_id: str, *, n_cal: int, available: int, seed: int) -> str:
    base = f"{split_manifest_id}:source_cal"
    if n_cal == available:
        return base
    return f"{base}:n_cal={n_cal}:subsample_seed={seed}"


def _take_features(
    frame: pd.DataFrame,
    indices: NDArray[np.int64],
    feature_columns: list[str],
) -> NDArray[np.float64]:
    return _numeric_features(frame.iloc[np.asarray(indices, dtype=np.int64)], feature_columns)


def _take_labels(
    frame: pd.DataFrame,
    indices: NDArray[np.int64],
    *,
    label_column: str,
    positive_label_values: list[Any],
) -> NDArray[np.int64]:
    return _binary_label(
        frame.iloc[np.asarray(indices, dtype=np.int64)],
        label_column=label_column,
        positive_label_values=positive_label_values,
    )


def run_tabular_smoke(config: dict[str, Any], *, output: str | Path) -> list[ResultRecord]:
    """Run one local-source/local-target tabular smoke group."""

    dataset = str(config.get("dataset", "tabular_smoke"))
    shift = str(config.get("shift", "covariate"))
    alpha = float(config.get("alpha", 0.1))
    base_model_id = str(config.get("base_model_id", "sklearn_logistic"))
    architecture_family = str(config.get("architecture_family", "tabular_linear"))
    feature_columns = [str(column) for column in config["feature_columns"]]
    label_column = str(config["label_column"])
    positive_label_values = list(config.get("positive_label_values", [1]))
    methods = [str(method) for method in config.get("methods", ["split"])]
    seeds = [int(seed) for seed in config.get("seeds", [0])]
    rho = float(config.get("rho", 1.0))
    min_slice_n = int(config.get("min_slice_n", 50))
    output_path = Path(output)

    source_frame = read_table(config["source_path"])
    target_frame = read_table(config["target_path"])
    source_manifest = load_split_manifest(config["source_split_manifest"])
    target_manifest = load_split_manifest(config["target_split_manifest"])
    split_manifest_id = f"{source_manifest.split_manifest_id}:{target_manifest.split_manifest_id}"

    source_train_idx = source_manifest.role("source_train")
    source_tune_idx = source_manifest.role("source_tune")
    source_cal_idx = source_manifest.role("source_cal")
    source_c2st_idx = source_manifest.role("c2st_pool")
    target_adapt_idx = target_manifest.role("target_adapt_unlabeled")
    target_test_idx = target_manifest.role("target_test")
    target_c2st_idx = target_manifest.role("c2st_pool")

    X_source_train_raw = _take_features(source_frame, source_train_idx, feature_columns)
    X_source_tune_raw = _take_features(source_frame, source_tune_idx, feature_columns)
    X_source_cal_raw = _take_features(source_frame, source_cal_idx, feature_columns)
    X_source_c2st_raw = _take_features(source_frame, source_c2st_idx, feature_columns)
    X_target_adapt_raw = _take_features(target_frame, target_adapt_idx, feature_columns)
    X_target_test_raw = _take_features(target_frame, target_test_idx, feature_columns)
    X_target_c2st_raw = _take_features(target_frame, target_c2st_idx, feature_columns)

    (
        X_source_train,
        X_source_tune,
        X_source_cal_all,
        X_source_c2st,
        X_target_adapt,
        X_target_test,
        X_target_c2st,
    ) = _fill_with_source_train_medians(
        X_source_train_raw,
        X_source_tune_raw,
        X_source_cal_raw,
        X_source_c2st_raw,
        X_target_adapt_raw,
        X_target_test_raw,
        X_target_c2st_raw,
    )
    y_source_train = _take_labels(
        source_frame,
        source_train_idx,
        label_column=label_column,
        positive_label_values=positive_label_values,
    )
    y_source_tune = _take_labels(
        source_frame,
        source_tune_idx,
        label_column=label_column,
        positive_label_values=positive_label_values,
    )
    y_source_cal_all = _take_labels(
        source_frame,
        source_cal_idx,
        label_column=label_column,
        positive_label_values=positive_label_values,
    )
    y_target_test = _take_labels(
        target_frame,
        target_test_idx,
        label_column=label_column,
        positive_label_values=positive_label_values,
    )

    requested_n_cal = _requested_n_cal(config, available=len(source_cal_idx))
    latency = _latency_fields(config)
    records: list[ResultRecord] = []
    for seed in seeds:
        cal_positions = _calibration_positions(
            available=len(source_cal_idx),
            n_cal=requested_n_cal,
            seed=seed,
        )
        X_source_cal = X_source_cal_all[cal_positions]
        y_source_cal = y_source_cal_all[cal_positions]
        source_cal_subset_id = _source_cal_subset_id(
            source_manifest.split_manifest_id,
            n_cal=requested_n_cal,
            available=len(source_cal_idx),
            seed=seed,
        )
        model = get_base_model(base_model_id, random_state=seed).fit(
            X_source_train,
            y_source_train,
            train_indices=source_train_idx,
        )
        proba_source_tune = model.predict_proba(X_source_tune)
        proba_target_adapt = model.predict_proba(X_target_adapt)
        proba_cal = model.predict_proba(X_source_cal)
        proba_test = model.predict_proba(X_target_test)
        divergence = c2st_auc(
            X_source_c2st,
            X_target_c2st,
            seed=seed,
            feature_map="selected_tabular_features",
            sample_n=min(
                len(X_source_c2st) + len(X_target_c2st),
                int(config.get("c2st_sample_n", 512)),
            ),
        )
        for method_name in methods:
            if method_name == "weighted_oracle":
                raise ValueError("weighted_oracle requires a generator density ratio")
            selection_provenance = None
            if method_name == "raps":
                raps_params = dict(config.get("method_params", {}).get("raps", {}))
                selection = tune_raps(
                    proba_source_tune,
                    y_source_tune,
                    alpha=alpha,
                    penalty_grid=tuple(
                        float(value)
                        for value in raps_params.get(
                            "lambda_grid",
                            raps_params.get("penalty_grid", (0.001, 0.01, 0.1)),
                        )
                    ),
                    k_reg_grid=tuple(
                        int(value)
                        for value in raps_params.get("k_reg_grid", (1, 3, 5))
                    ),
                    seed=int(raps_params.get("selection_seed", 0)),
                    coverage_tolerance=float(
                        raps_params.get("coverage_tolerance", 0.02)
                    ),
                )
                method = get_method(
                    method_name,
                    penalty=selection.penalty,
                    k_reg=selection.k_reg,
                )
                selection_provenance = selection.provenance
            else:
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
                "feature_columns": feature_columns,
                "label_column": label_column,
                "split_manifest_id": split_manifest_id,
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
                split_manifest_id=split_manifest_id,
                source_train_id=f"{source_manifest.split_manifest_id}:source_train",
                source_tune_id=f"{source_manifest.split_manifest_id}:source_tune",
                source_cal_id=source_cal_subset_id,
                target_adapt_unlabeled_id=(
                    f"{target_manifest.split_manifest_id}:target_adapt_unlabeled"
                ),
                c2st_pool_id=split_manifest_id + ":c2st_pool",
                target_test_id=f"{target_manifest.split_manifest_id}:target_test",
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
                class_count=int(proba_test.shape[1]),
                normalized_set_size=float(result.mean_set_size)
                / float(proba_test.shape[1]),
                method_selection_provenance=selection_provenance,
                split_fingerprint=split_manifest_id,
                task_head_identifier=f"{base_model_id}:binary_head",
                source_target_identity_policy="declared_source_target_snapshot_manifests",
            )
            records.append(record)
            write_json(output_path / f"{record.cell_id}.json", to_builtin(record))
    return records
