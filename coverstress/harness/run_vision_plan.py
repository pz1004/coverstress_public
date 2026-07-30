"""Execute supported cached-vision classification cells from a cell-plan CSV."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.datasets.vision import load_vision_cache_metadata
from coverstress.harness.run_vision_smoke import run_vision_smoke
from coverstress.harness.seed_window import (
    planned_seeds,
    seed_window_empty_report,
    validate_seed_window,
)
from coverstress.types import ResultRecord
from coverstress.utils import ensure_dir, load_yaml

SUPPORTED_BASE_MODELS = {"vision_resnet50", "vision_vit_b16"}
FIXTURE_ONLY_BACKENDS = {"pixel_stats"}
UNTRAINED_WEIGHT_VALUES = {"none", "random", "random_init", "untrained"}
SUPPORTED_METHODS_BY_EXPERIMENT = {
    "rq1": {"split"},
    "rq1b": {"split", "aps", "raps"},
    "rq2": {"split", "aps", "raps"},
    "rq3": {"split", "lr_qr"},
}
RUNNERS: dict[str, Callable[[dict[str, Any], Path], list[ResultRecord]]] = {
    "vision_smoke": run_vision_smoke,
}

REQUIRED_PATH_KEYS = (
    "source_cache",
    "target_cache",
    "source_split_manifest",
    "target_split_manifest",
)


@dataclass(frozen=True)
class _PendingVisionCell:
    report_index: int
    config: dict[str, Any]
    method: str
    seed: int


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _as_filter(values: Iterable[str] | None) -> set[str] | None:
    if values is None:
        return None
    selected = {str(value) for value in values}
    return selected or None


def _float_filter(values: Iterable[float] | None) -> set[float] | None:
    if values is None:
        return None
    selected = {round(float(value), 12) for value in values}
    return selected or None


def _normalise_horizon(value: Any) -> str:
    if pd.isna(value) or value == "":
        return ""
    return str(int(float(value)))


def _normalise_intensity(value: Any) -> float:
    return round(float(value), 12)


def _apply_filters(
    frame: pd.DataFrame,
    *,
    experiments: Iterable[str] | None,
    datasets: Iterable[str] | None,
    domain_details: Iterable[str] | None,
    methods: Iterable[str] | None,
    intensities: Iterable[float] | None,
    base_models: Iterable[str] | None,
) -> pd.DataFrame:
    filtered = frame.copy()
    experiment_filter = _as_filter(experiments)
    if experiment_filter is not None:
        filtered = filtered.loc[filtered["experiment_id"].astype(str).isin(experiment_filter)]
    dataset_filter = _as_filter(datasets)
    if dataset_filter is not None:
        filtered = filtered.loc[filtered["dataset"].astype(str).isin(dataset_filter)]
    domain_filter = _as_filter(domain_details)
    if domain_filter is not None:
        filtered = filtered.loc[filtered["domain_detail"].astype(str).isin(domain_filter)]
    method_filter = _as_filter(methods)
    if method_filter is not None:
        filtered = filtered.loc[filtered["method"].astype(str).isin(method_filter)]
    base_model_filter = _as_filter(base_models)
    if base_model_filter is not None:
        filtered = filtered.loc[filtered["base_model_id"].astype(str).isin(base_model_filter)]
    intensity_filter = _float_filter(intensities)
    if intensity_filter is not None:
        rounded = filtered["native_intensity"].astype(float).round(12)
        filtered = filtered.loc[rounded.isin(intensity_filter)]
    return filtered.reset_index(drop=True)


def _source_config_paths(row: pd.Series) -> list[Path]:
    raw = str(row.get("source_config", "") or "")
    return [Path(part) for part in raw.split(";") if part.strip()]


def _dataset_config(row: pd.Series) -> dict[str, Any]:
    for path in _source_config_paths(row):
        if path.exists():
            config = load_yaml(path)
            if isinstance(config.get("vision_plan"), dict):
                merged = dict(config)
                merged.update(config["vision_plan"])
                return merged
            return config
    return {}


def _template_context(row: pd.Series) -> dict[str, Any]:
    native_intensity = float(row.get("native_intensity"))
    return {
        "experiment_id": str(row.get("experiment_id")),
        "method": str(row.get("method")),
        "dataset": str(row.get("dataset")),
        "shift": str(row.get("shift")),
        "native_intensity": native_intensity,
        "native_intensity_int": int(native_intensity),
        "intensity_label": str(row.get("intensity_label", "")),
        "domain_detail": str(row.get("domain_detail", "")),
        "base_model_id": str(row.get("base_model_id")),
        "n_cal": int(row.get("n_cal")),
    }


def _format_template(value: Any, *, row: pd.Series) -> Path:
    return Path(str(value).format(**_template_context(row)))


def _path_from_config(config: dict[str, Any], key: str, *, row: pd.Series) -> Path | None:
    value = config.get(key)
    if value is None:
        value = config.get(f"{key}_template")
    if value in (None, ""):
        return None
    return _format_template(value, row=row)


def _resolved_paths(
    row: pd.Series,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Path | None]:
    config = _dataset_config(row) if config is None else config
    return {key: _path_from_config(config, key, row=row) for key in REQUIRED_PATH_KEYS}


def _paths_ready(row: pd.Series) -> tuple[bool, str, dict[str, Path | None]]:
    config = _dataset_config(row)
    paths = _resolved_paths(row, config=config)
    undeclared = [key for key, path in paths.items() if path is None]
    if undeclared:
        return False, "missing_declared_cache_or_split", paths
    missing = [str(path) for path in paths.values() if path is not None and not path.exists()]
    if missing:
        return False, "missing_cache_or_split", paths
    cache_metadata: dict[str, dict[str, Any]] = {}
    for key in ("source_cache", "target_cache"):
        path = paths[key]
        if path is not None:
            cache_metadata[key] = load_vision_cache_metadata(path)
    if not bool(config.get("allow_fixture_vision_backend", False)):
        fixture_paths = []
        for key, metadata in cache_metadata.items():
            path = paths[key]
            backend = str(metadata.get("backend", ""))
            if backend in FIXTURE_ONLY_BACKENDS:
                fixture_paths.append(f"{key}={path}:{backend}")
        if fixture_paths:
            return False, "fixture_backend_not_allowed", paths
    if not bool(config.get("allow_incomplete_vision_cache", False)):
        incomplete_paths = []
        for key, metadata in cache_metadata.items():
            path = paths[key]
            if metadata.get("plan_cache_complete") is not True:
                scope = metadata.get("plan_cache_scope", "unknown")
                reason = metadata.get("cache_scope_reason", "missing_plan_cache_complete")
                incomplete_paths.append(f"{key}={path}:{scope}:{reason}")
        if incomplete_paths:
            return False, "incomplete_cache_not_allowed", paths
    if not bool(config.get("allow_untrained_vision_weights", False)):
        untrained_paths = []
        for key, metadata in cache_metadata.items():
            path = paths[key]
            backend = str(metadata.get("backend", ""))
            weights = str(metadata.get("weights", "")).strip().lower()
            if backend == "torchvision" and weights in UNTRAINED_WEIGHT_VALUES:
                untrained_paths.append(f"{key}={path}:{weights}")
        if untrained_paths:
            return False, "untrained_vision_weights_not_allowed", paths
    return True, "ok", paths


def _is_supported(row: pd.Series) -> tuple[bool, str]:
    experiment_id = str(row.get("experiment_id"))
    if experiment_id not in SUPPORTED_METHODS_BY_EXPERIMENT:
        return False, "experiment_not_supported"
    if str(row.get("tier")) != "vision":
        return False, "tier_not_vision"
    if str(row.get("task_family")) != "classification":
        return False, "task_family_not_classification"
    if _normalise_horizon(row.get("horizon")) != "":
        return False, "horizon_not_empty"
    if int(row.get("n_cal")) <= 0:
        return False, "n_cal_not_positive"
    if str(row.get("base_model_id")) not in SUPPORTED_BASE_MODELS:
        return False, "base_model_not_supported"
    method = str(row.get("method"))
    if method not in SUPPORTED_METHODS_BY_EXPERIMENT[experiment_id]:
        return False, "method_not_supported_for_experiment"
    return True, "supported"


def _execution_key(row: pd.Series, seed: int) -> tuple[Any, ...]:
    return (
        str(row["method"]),
        str(row["dataset"]),
        str(row.get("domain_detail", "")),
        str(row["shift"]),
        _normalise_intensity(row["native_intensity"]),
        int(row["n_cal"]),
        str(row["base_model_id"]),
        int(seed),
    )


def _cell_config(row: pd.Series, *, seed: int, paths: dict[str, Path | None]) -> dict[str, Any]:
    dataset = str(row["dataset"])
    base_model_id = str(row["base_model_id"])
    dataset_config = _dataset_config(row)
    latency = {
        "hardware_id": "local-unknown",
        "batch_size": 0,
        "cache_policy": "cached_logits_features",
        "warmup": 0,
        "repeats": 0,
    }
    latency.update(dict(dataset_config.get("latency", {})))
    config = {
        "experiment_id": f"planned_vision_{dataset}_{base_model_id}",
        "experiment_type": "vision_smoke",
        "dataset": dataset,
        "domain_detail": str(row.get("domain_detail", "")),
        "shift": str(row["shift"]),
        "rho": float(row["native_intensity"]),
        "alpha": float(dataset_config.get("alpha", 0.1)),
        "seeds": [int(seed)],
        "methods": [str(row["method"])],
        "base_model_ids": [base_model_id],
        "source_cache": str(paths["source_cache"]),
        "target_cache": str(paths["target_cache"]),
        "source_split_manifest": str(paths["source_split_manifest"]),
        "target_split_manifest": str(paths["target_split_manifest"]),
        "n_cal_override": int(row["n_cal"]),
        "min_slice_n": int(dataset_config.get("min_slice_n", 50)),
        "c2st_sample_n": int(dataset_config.get("c2st_sample_n", 256)),
        "method_params": dict(dataset_config.get("method_params", {})),
        "latency": latency,
    }
    for key in (
        "class_count",
        "task_head_policy",
        "identity_aware_splits",
        "head_fit_seed",
        "linear_probe_regularization_grid",
        "target_identity_counts",
        "joint_source_identity_counts",
    ):
        if key in dataset_config:
            config[key] = dataset_config[key]
    return config


def _freeze_for_key(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze_for_key(val)) for key, val in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_freeze_for_key(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    return value


def _batch_key(config: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        sorted(
            (str(key), _freeze_for_key(value))
            for key, value in config.items()
            if key not in {"methods", "seeds"}
        )
    )


def _report_base(row: pd.Series, *, seed: int | str = "") -> dict[str, Any]:
    return {
        "cell_plan_id": row.get("cell_plan_id", ""),
        "experiment_id": row.get("experiment_id", ""),
        "output_artifact": row.get("output_artifact", ""),
        "method": row.get("method", ""),
        "dataset": row.get("dataset", ""),
        "shift": row.get("shift", ""),
        "native_intensity": row.get("native_intensity", ""),
        "seed": seed,
        "n_cal": row.get("n_cal", ""),
        "base_model_id": row.get("base_model_id", ""),
        "horizon": _normalise_horizon(row.get("horizon")),
        "domain_detail": row.get("domain_detail", ""),
    }


def _record_by_method_seed(records: list[ResultRecord]) -> dict[tuple[str, int], ResultRecord]:
    indexed = {}
    for record in records:
        indexed[(str(record.method), int(record.seed))] = record
    return indexed


def _run_pending_batches(
    pending: list[_PendingVisionCell],
    *,
    output_path: Path,
    report_rows: list[dict[str, Any]],
) -> list[ResultRecord]:
    grouped: dict[tuple[Any, ...], list[_PendingVisionCell]] = {}
    for cell in pending:
        grouped.setdefault(_batch_key(cell.config), []).append(cell)

    records: list[ResultRecord] = []
    for cells in grouped.values():
        template = dict(cells[0].config)
        method_to_cells: dict[str, list[_PendingVisionCell]] = {}
        for cell in cells:
            method_to_cells.setdefault(cell.method, []).append(cell)

        seed_groups: dict[tuple[int, ...], list[str]] = {}
        for method, method_cells in method_to_cells.items():
            seeds = tuple(cell.seed for cell in method_cells)
            seed_groups.setdefault(seeds, []).append(method)

        for seeds, methods in seed_groups.items():
            batch_config = dict(template)
            batch_config["methods"] = methods
            batch_config["seeds"] = list(seeds)
            runner = RUNNERS[str(batch_config["experiment_type"])]
            batch_records = runner(batch_config, output=output_path)
            records.extend(batch_records)
            indexed = _record_by_method_seed(batch_records)
            for method in methods:
                for cell in method_to_cells[method]:
                    record = indexed.get((cell.method, int(cell.seed)))
                    if record is None:
                        raise ValueError(
                            "vision runner did not emit the planned record: "
                            f"method={cell.method}, seed={cell.seed}"
                        )
                    report_rows[cell.report_index]["record_cell_id"] = record.cell_id
                    report_rows[cell.report_index]["record_path"] = str(
                        output_path / f"{record.cell_id}.json"
                    )
    return records


def _path_report(paths: dict[str, Path | None]) -> str:
    return ";".join(
        f"{key}={'' if path is None else path}" for key, path in sorted(paths.items())
    )


def run_vision_plan(
    plan: pd.DataFrame | str | Path,
    *,
    output: str | Path,
    report_output: str | Path | None = None,
    experiments: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    domain_details: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    intensities: Iterable[float] | None = None,
    base_models: Iterable[str] | None = None,
    seed_limit: int | None = None,
    seed_start: int | None = None,
    seed_stop: int | None = None,
    max_cells: int | None = None,
) -> tuple[list[ResultRecord], pd.DataFrame]:
    """Run supported vision cells when the required cached artifacts exist."""

    validate_seed_window(seed_limit=seed_limit, seed_start=seed_start, seed_stop=seed_stop)
    if max_cells is not None and max_cells < 1:
        raise ValueError("max_cells must be positive")

    frame = pd.read_csv(plan) if isinstance(plan, str | Path) else plan.copy()
    frame = _apply_filters(
        frame,
        experiments=experiments,
        datasets=datasets,
        domain_details=domain_details,
        methods=methods,
        intensities=intensities,
        base_models=base_models,
    )

    records: list[ResultRecord] = []
    report_rows: list[dict[str, Any]] = []
    pending: list[_PendingVisionCell] = []
    seen: set[tuple[Any, ...]] = set()
    executed_count = 0
    output_path = Path(output)

    for _, row in frame.iterrows():
        supported, reason = _is_supported(row)
        if not supported:
            report_rows.append(
                {
                    **_report_base(row),
                    "status": "skipped",
                    "reason": reason,
                    "record_cell_id": "",
                    "record_path": "",
                    "resolved_paths": "",
                }
            )
            continue

        ready, path_reason, paths = _paths_ready(row)
        if not ready:
            report_rows.append(
                {
                    **_report_base(row),
                    "status": "skipped",
                    "reason": path_reason,
                    "record_cell_id": "",
                    "record_path": "",
                    "resolved_paths": _path_report(paths),
                }
            )
            continue

        seeds = planned_seeds(
            row,
            seed_limit=seed_limit,
            seed_start=seed_start,
            seed_stop=seed_stop,
        )
        if not seeds:
            empty = seed_window_empty_report(_report_base(row))
            empty["resolved_paths"] = _path_report(paths)
            report_rows.append(empty)
            continue
        for seed in seeds:
            key = _execution_key(row, seed)
            if key in seen:
                report_rows.append(
                    {
                        **_report_base(row, seed=seed),
                        "status": "skipped",
                        "reason": "duplicate_scientific_cell",
                        "record_cell_id": "",
                        "record_path": "",
                        "resolved_paths": _path_report(paths),
                    }
                )
                continue
            if max_cells is not None and executed_count >= max_cells:
                report_rows.append(
                    {
                        **_report_base(row, seed=seed),
                        "status": "skipped",
                        "reason": "max_cells_reached",
                        "record_cell_id": "",
                        "record_path": "",
                        "resolved_paths": _path_report(paths),
                    }
                )
                continue

            config = _cell_config(row, seed=seed, paths=paths)
            seen.add(key)
            executed_count += 1
            method = str(row["method"])
            report_index = len(report_rows)
            pending.append(
                _PendingVisionCell(
                    report_index=report_index,
                    config=config,
                    method=method,
                    seed=int(seed),
                )
            )
            report_rows.append(
                {
                    **_report_base(row, seed=seed),
                    "status": "ran",
                    "reason": "ok",
                    "record_cell_id": "",
                    "record_path": "",
                    "resolved_paths": _path_report(paths),
                }
            )

    if pending:
        records.extend(
            _run_pending_batches(pending, output_path=output_path, report_rows=report_rows)
        )

    report = pd.DataFrame(report_rows)
    if report_output is not None:
        _write_csv(report, report_output)
    return records, report
