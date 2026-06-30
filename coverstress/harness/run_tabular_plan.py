"""Execute supported tabular classification cells from a cell-plan CSV."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.datasets.splits import load_split_manifest
from coverstress.harness.run_openml_temporal_smoke import run_openml_temporal_smoke
from coverstress.harness.run_tabular_smoke import run_tabular_smoke
from coverstress.harness.seed_window import (
    planned_seeds,
    seed_window_empty_report,
    validate_seed_window,
)
from coverstress.types import ResultRecord
from coverstress.utils import ensure_dir, load_yaml

SUPPORTED_BASE_MODELS = {
    "tabular_mlp": "tabular_mlp",
    "tabular_xgboost": "tabular_tree",
}
SUPPORTED_METHODS_BY_CONTEXT = {
    ("folktables", "covariate"): {
        "split",
        "aps",
        "raps",
        "weighted_estimated_logistic",
    },
    ("folktables", "label"): {"split", "aps", "raps", "bbse_label_shift"},
    ("openml_temporal", "temporal"): {"split", "aps", "raps"},
}
TEMPLATE_CONFIGS: dict[tuple[str, str], Path] = {
    ("folktables", "covariate"): Path(
        "configs/experiments/pilot_rq_tabular_folktables_calgrid_covariate.yaml"
    ),
    ("folktables", "label"): Path(
        "configs/experiments/pilot_rq_tabular_folktables_calgrid_label.yaml"
    ),
    ("openml_temporal", "temporal"): Path(
        "configs/experiments/pilot_rq_tabular_openml_xgboost_temporal.yaml"
    ),
}
OPENML_TASK_TEMPLATE_CONFIGS: dict[str, Path] = {
    "31": Path("configs/experiments/pilot_rq_tabular_openml_xgboost_temporal.yaml"),
    "7592": Path("configs/experiments/pilot_rq_tabular_openml_calgrid_temporal.yaml"),
}
RUNNERS: dict[str, Callable[[dict[str, Any]], list[ResultRecord]]] = {
    "tabular_smoke": run_tabular_smoke,
    "openml_temporal_smoke": run_openml_temporal_smoke,
}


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


def _openml_task_id(row: pd.Series) -> str | None:
    if str(row.get("dataset")) != "openml_temporal":
        return None
    domain_detail = str(row.get("domain_detail", ""))
    prefix = "task_id="
    if domain_detail.startswith(prefix):
        return domain_detail[len(prefix) :]
    return None


def _template_path(row: pd.Series) -> Path:
    dataset = str(row.get("dataset"))
    shift = str(row.get("shift"))
    if dataset == "openml_temporal":
        task_id = _openml_task_id(row)
        if task_id in OPENML_TASK_TEMPLATE_CONFIGS:
            return OPENML_TASK_TEMPLATE_CONFIGS[str(task_id)]
    return TEMPLATE_CONFIGS[(dataset, shift)]


def _template_config(row: pd.Series) -> dict[str, Any]:
    return load_yaml(_template_path(row))


def _template_source_cal_capacity(row: pd.Series) -> int:
    config = _template_config(row)
    manifest_path = config.get("source_split_manifest", config.get("split_manifest"))
    if manifest_path is None:
        raise ValueError(
            f"template for {row.get('dataset')}/{row.get('shift')} does not declare "
            "a split manifest"
        )
    manifest = load_split_manifest(manifest_path)
    return int(len(manifest.role("source_cal")))


def _apply_filters(
    frame: pd.DataFrame,
    *,
    experiments: Iterable[str] | None,
    datasets: Iterable[str] | None,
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


def _is_supported(row: pd.Series) -> tuple[bool, str]:
    if str(row.get("tier")) != "tabular":
        return False, "tier_not_tabular"
    if str(row.get("task_family")) != "classification":
        return False, "task_family_not_classification"
    if _normalise_horizon(row.get("horizon")) != "":
        return False, "horizon_not_empty"
    n_cal = int(row.get("n_cal"))
    if n_cal <= 0:
        return False, "n_cal_not_positive"
    dataset = str(row.get("dataset"))
    shift = str(row.get("shift"))
    methods = SUPPORTED_METHODS_BY_CONTEXT.get((dataset, shift))
    if methods is None:
        return False, "dataset_shift_not_supported"
    if str(row.get("base_model_id")) not in SUPPORTED_BASE_MODELS:
        return False, "base_model_not_supported"
    if str(row.get("method")) not in methods:
        return False, "method_not_supported_for_dataset_shift"
    if n_cal > _template_source_cal_capacity(row):
        return False, "n_cal_exceeds_template_capacity"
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


def _cell_config(row: pd.Series, *, seed: int) -> dict[str, Any]:
    dataset = str(row["dataset"])
    shift = str(row["shift"])
    base_model_id = str(row["base_model_id"])
    config = _template_config(row)
    config.update(
        {
            "experiment_id": f"planned_tabular_{dataset}_{shift}_{base_model_id}",
            "dataset": dataset,
            "shift": shift,
            "rho": float(row["native_intensity"]),
            "n_cal_override": int(row["n_cal"]),
            "base_model_id": base_model_id,
            "architecture_family": SUPPORTED_BASE_MODELS[base_model_id],
            "seeds": [int(seed)],
            "methods": [str(row["method"])],
        }
    )
    return config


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


def run_tabular_plan(
    plan: pd.DataFrame | str | Path,
    *,
    output: str | Path,
    report_output: str | Path | None = None,
    experiments: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    intensities: Iterable[float] | None = None,
    base_models: Iterable[str] | None = None,
    seed_limit: int | None = None,
    seed_start: int | None = None,
    seed_stop: int | None = None,
    max_cells: int | None = None,
) -> tuple[list[ResultRecord], pd.DataFrame]:
    """Run the supported tabular subset of a seed-compressed cell plan."""

    validate_seed_window(seed_limit=seed_limit, seed_start=seed_start, seed_stop=seed_stop)
    if max_cells is not None and max_cells < 1:
        raise ValueError("max_cells must be positive")

    frame = pd.read_csv(plan) if isinstance(plan, str | Path) else plan.copy()
    frame = _apply_filters(
        frame,
        experiments=experiments,
        datasets=datasets,
        methods=methods,
        intensities=intensities,
        base_models=base_models,
    )

    records: list[ResultRecord] = []
    report_rows: list[dict[str, Any]] = []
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
            report_rows.append(seed_window_empty_report(_report_base(row)))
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
                    }
                )
                continue

            config = _cell_config(row, seed=seed)
            runner = RUNNERS[str(config["experiment_type"])]
            cell_records = runner(config, output=output_path)
            records.extend(cell_records)
            seen.add(key)
            executed_count += 1
            indexed = _record_by_method_seed(cell_records)
            method = str(row["method"])
            record = indexed.get((method, int(seed)))
            if record is None:
                raise ValueError(
                    "tabular runner did not emit the planned record: "
                    f"method={method}, seed={seed}"
                )
            report_rows.append(
                {
                    **_report_base(row, seed=seed),
                    "status": "ran",
                    "reason": "ok",
                    "record_cell_id": record.cell_id,
                    "record_path": str(output_path / f"{record.cell_id}.json"),
                }
            )

    report = pd.DataFrame(report_rows)
    if report_output is not None:
        _write_csv(report, report_output)
    return records, report
