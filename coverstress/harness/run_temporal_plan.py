"""Execute supported temporal forecast cells from a cell-plan CSV."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.harness.run_electricity_smoke import run_electricity_smoke
from coverstress.harness.run_synthetic_temporal_forecast_smoke import (
    run_synthetic_temporal_forecast_smoke,
)
from coverstress.harness.run_ts_stream_smoke import run_ts_stream_smoke
from coverstress.harness.seed_window import (
    planned_seeds,
    seed_window_empty_report,
    validate_seed_window,
)
from coverstress.methods.time_series import DEFAULT_HORIZONS
from coverstress.types import ResultRecord
from coverstress.utils import ensure_dir, load_yaml

SUPPORTED_METHODS_BY_EXPERIMENT = {
    "rq1b": {"split", "cqr"},
    "rq4": {"split", "enbpi", "aci", "agaci", "cptc", "mscp"},
}
TEMPLATE_CONFIGS: dict[tuple[str, str], Path] = {
    ("synthetic_temporal", "ts_xgboost_direct"): Path(
        "configs/experiments/pilot_rq4_synthetic_temporal_forecast_xgboost.yaml"
    ),
    ("synthetic_temporal", "ts_autoarima"): Path(
        "configs/experiments/pilot_rq4_synthetic_temporal_forecast_autoarima.yaml"
    ),
    ("ts_stream", "ts_xgboost_direct"): Path(
        "configs/experiments/pilot_rq4_ts_stream_xgboost.yaml"
    ),
    ("ts_stream", "ts_autoarima"): Path(
        "configs/experiments/pilot_rq4_ts_stream_autoarima.yaml"
    ),
    ("electricity_load", "ts_xgboost_direct"): Path(
        "configs/experiments/pilot_rq4_electricity_xgboost.yaml"
    ),
    ("electricity_load", "ts_autoarima"): Path(
        "configs/experiments/pilot_rq4_electricity_autoarima.yaml"
    ),
}
RUNNERS: dict[str, Callable[[dict[str, Any]], list[ResultRecord]]] = {
    "synthetic_temporal_forecast_smoke": run_synthetic_temporal_forecast_smoke,
    "ts_stream_smoke": run_ts_stream_smoke,
    "electricity_smoke": run_electricity_smoke,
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
    experiment_id = str(row.get("experiment_id"))
    if experiment_id not in SUPPORTED_METHODS_BY_EXPERIMENT:
        return False, "experiment_not_supported"
    if str(row.get("task_family")) != "forecasting":
        return False, "task_family_not_forecasting"
    if str(row.get("shift")) != "temporal":
        return False, "shift_not_temporal"
    if str(row.get("method")) not in SUPPORTED_METHODS_BY_EXPERIMENT[experiment_id]:
        return False, "method_not_supported"
    horizon = _normalise_horizon(row.get("horizon"))
    if horizon not in {str(value) for value in DEFAULT_HORIZONS}:
        return False, "horizon_not_supported"
    key = (str(row.get("dataset")), str(row.get("base_model_id")))
    if key not in TEMPLATE_CONFIGS:
        return False, "dataset_base_model_not_supported"
    return True, "supported"


def _execution_key(row: pd.Series, seed: int) -> tuple[Any, ...]:
    return (
        str(row["experiment_id"]),
        str(row["method"]),
        str(row["dataset"]),
        str(row["shift"]),
        _normalise_intensity(row["native_intensity"]),
        int(row["n_cal"]),
        str(row["base_model_id"]),
        int(seed),
    )


def _cell_config(row: pd.Series, *, seed: int) -> dict[str, Any]:
    experiment_id = str(row["experiment_id"])
    dataset = str(row["dataset"])
    base_model_id = str(row["base_model_id"])
    template = TEMPLATE_CONFIGS[(dataset, base_model_id)]
    config = load_yaml(template)
    method = str(row["method"])
    intensity = float(row["native_intensity"])
    config.update(
        {
            "experiment_id": f"planned_{experiment_id}_{dataset}_{base_model_id}",
            "dataset": dataset,
            "shift": str(row["shift"]),
            "base_model_id": base_model_id,
            "n_cal": int(row["n_cal"]),
            "seeds": [int(seed)],
            "methods": [method],
            "horizons": list(DEFAULT_HORIZONS),
        }
    )
    if dataset in {"synthetic_temporal", "ts_stream"}:
        config["rhos"] = [intensity]
    else:
        config["rho"] = intensity
    return config


def _report_base(row: pd.Series, *, seed: int | str = "") -> dict[str, Any]:
    return {
        "cell_plan_id": row.get("cell_plan_id", ""),
        "experiment_id": row.get("experiment_id", ""),
        "method": row.get("method", ""),
        "dataset": row.get("dataset", ""),
        "native_intensity": row.get("native_intensity", ""),
        "seed": seed,
        "n_cal": row.get("n_cal", ""),
        "base_model_id": row.get("base_model_id", ""),
        "horizon": _normalise_horizon(row.get("horizon")),
    }


def _record_by_horizon(records: list[ResultRecord]) -> dict[tuple[str, int, int], ResultRecord]:
    indexed = {}
    for record in records:
        if record.horizon is None:
            continue
        indexed[(str(record.method), int(record.horizon), int(record.seed))] = record
    return indexed


def run_temporal_plan(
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
    """Run supported temporal forecast bundles from the seed-compressed cell plan.

    One execution bundle is method/dataset/intensity/base-model/seed specific and
    emits the full required horizon set `{1, 3, 6, 12}`.
    """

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

    report_rows: list[dict[str, Any]] = []
    grouped: OrderedDict[tuple[Any, ...], list[tuple[pd.Series, int]]] = OrderedDict()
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
            grouped.setdefault(key, []).append((row, seed))

    records: list[ResultRecord] = []
    executed_count = 0
    output_path = Path(output)
    for rows in grouped.values():
        first_row, seed = rows[0]
        if max_cells is not None and executed_count >= max_cells:
            for row, row_seed in rows:
                report_rows.append(
                    {
                        **_report_base(row, seed=row_seed),
                        "status": "skipped",
                        "reason": "max_cells_reached",
                        "record_cell_id": "",
                        "record_path": "",
                    }
                )
            continue

        config = _cell_config(first_row, seed=seed)
        experiment_type = str(config.get("experiment_type"))
        runner = RUNNERS[experiment_type]
        bundle_records = runner(config, output=output_path)
        records.extend(bundle_records)
        executed_count += 1
        indexed_records = _record_by_horizon(bundle_records)
        for row, row_seed in rows:
            method = str(row["method"])
            horizon = int(float(row["horizon"]))
            record = indexed_records.get((method, horizon, int(row_seed)))
            if record is None:
                raise ValueError(
                    "temporal runner did not emit the planned record: "
                    f"method={method}, horizon={horizon}, seed={row_seed}"
                )
            report_rows.append(
                {
                    **_report_base(row, seed=row_seed),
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
