"""Execute planned synthetic classification cells from a cell-plan CSV."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.harness.run_cell import run_cell
from coverstress.harness.seed_window import (
    planned_seeds,
    seed_window_empty_report,
    validate_seed_window,
)
from coverstress.types import ResultRecord
from coverstress.utils import ensure_dir, load_yaml

SUPPORTED_METHODS_BY_DATASET = {
    "synthetic_covariate": {
        "split",
        "aps",
        "raps",
        "weighted_oracle",
        "weighted_estimated_logistic",
    },
    "synthetic_label": {"split", "aps", "raps", "bbse_label_shift"},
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
    selected = {float(value) for value in values}
    return selected or None


def _normalise_horizon(value: Any) -> str:
    if pd.isna(value) or value == "":
        return ""
    return str(int(float(value)))


def _generator_config(dataset: str, shift_configs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if dataset == "synthetic_covariate":
        config = dict(shift_configs["covariate"])
        config["type"] = "covariate"
        return config
    if dataset == "synthetic_label":
        config = dict(shift_configs["label"])
        config["type"] = "label"
        return config
    raise ValueError(f"unsupported synthetic dataset: {dataset}")


def _cell_config(
    row: pd.Series,
    *,
    base_config: dict[str, Any],
    dataset_config: dict[str, Any],
    shift_configs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    dataset = str(row["dataset"])
    default_n = dataset_config.get("default_n", {})
    return {
        "experiment_id": "planned_synthetic_classification",
        "dataset": dataset,
        "tier": "synthetic",
        "shift": str(row["shift"]),
        "base_model_id": str(row["base_model_id"]),
        "alpha": float(base_config.get("alpha", 0.1)),
        "n_train": int(default_n.get("source_train", 1000)),
        "n_tune": int(default_n.get("source_tune", 500)),
        "n_cal": int(row["n_cal"]),
        "n_adapt": int(default_n.get("target_adapt_unlabeled", 500)),
        "n_c2st": int(default_n.get("c2st_pool", 500)),
        "n_test": int(default_n.get("target_test", 1000)),
        "min_slice_n": int(base_config.get("min_slice_n", 50)),
        "generator": _generator_config(dataset, shift_configs),
        "latency": dict(base_config.get("latency", {})),
    }


def _is_supported(row: pd.Series) -> tuple[bool, str]:
    if str(row.get("tier")) != "synthetic":
        return False, "tier_not_synthetic"
    if str(row.get("task_family")) != "classification":
        return False, "task_family_not_classification"
    if _normalise_horizon(row.get("horizon")) != "":
        return False, "horizon_not_empty"
    dataset = str(row.get("dataset"))
    methods = SUPPORTED_METHODS_BY_DATASET.get(dataset)
    if methods is None:
        return False, "dataset_not_supported"
    if str(row.get("base_model_id")) != "sklearn_logistic":
        return False, "base_model_not_supported"
    method = str(row.get("method"))
    if method not in methods:
        return False, "method_not_supported_for_dataset"
    return True, "supported"


def _report_base(row: pd.Series, *, seed: int | str = "") -> dict[str, Any]:
    return {
        "cell_plan_id": row.get("cell_plan_id", ""),
        "experiment_id": row.get("experiment_id", ""),
        "method": row.get("method", ""),
        "dataset": row.get("dataset", ""),
        "native_intensity": row.get("native_intensity", ""),
        "seed": seed,
        "n_cal": row.get("n_cal", ""),
    }


def _apply_filters(
    frame: pd.DataFrame,
    *,
    experiments: Iterable[str] | None,
    datasets: Iterable[str] | None,
    methods: Iterable[str] | None,
    intensities: Iterable[float] | None,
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
    intensity_filter = _float_filter(intensities)
    if intensity_filter is not None:
        rounded = filtered["native_intensity"].astype(float).round(12)
        selected = {round(value, 12) for value in intensity_filter}
        filtered = filtered.loc[rounded.isin(selected)]
    return filtered.reset_index(drop=True)


def run_synthetic_plan(
    plan: pd.DataFrame | str | Path,
    *,
    output: str | Path,
    report_output: str | Path | None = None,
    base_config: str | Path = "configs/base.yaml",
    dataset_config: str | Path = "configs/datasets/synthetic.yaml",
    shift_config_dir: str | Path = "configs/shifts",
    experiments: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    intensities: Iterable[float] | None = None,
    seed_limit: int | None = None,
    seed_start: int | None = None,
    seed_stop: int | None = None,
    max_cells: int | None = None,
) -> tuple[list[ResultRecord], pd.DataFrame]:
    """Run the supported synthetic classification subset of a cell plan."""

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
    )
    base = load_yaml(base_config)
    dataset_cfg = load_yaml(dataset_config)
    shift_root = Path(shift_config_dir)
    shifts = {path.stem: load_yaml(path) for path in sorted(shift_root.glob("*.yaml"))}

    records: list[ResultRecord] = []
    report_rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    executed_count = 0

    for _, row in frame.iterrows():
        supported, reason = _is_supported(row)
        if not supported:
            report_rows.append(
                {
                    **_report_base(row, seed=row.get("seed", "")),
                    "status": "skipped",
                    "reason": reason,
                    "record_cell_id": "",
                    "record_path": "",
                }
            )
            continue

        config = _cell_config(
            row,
            base_config=base,
            dataset_config=dataset_cfg,
            shift_configs=shifts,
        )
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
            key = (
                str(row["method"]),
                str(row["dataset"]),
                str(row["shift"]),
                float(row["native_intensity"]),
                int(row["n_cal"]),
                str(row["base_model_id"]),
                seed,
            )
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

            record = run_cell(
                config,
                method_name=str(row["method"]),
                rho=float(row["native_intensity"]),
                seed=seed,
                output=output,
            )
            records.append(record)
            seen.add(key)
            executed_count += 1
            report_rows.append(
                {
                    **_report_base(row, seed=seed),
                    "status": "ran",
                    "reason": "ok",
                    "record_cell_id": record.cell_id,
                    "record_path": str(Path(output) / f"{record.cell_id}.json"),
                }
            )

    report = pd.DataFrame(report_rows)
    if report_output is not None:
        _write_csv(report, report_output)
    return records, report
