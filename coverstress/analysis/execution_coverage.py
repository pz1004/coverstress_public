"""Execution coverage reporting for planned cells versus raw result records."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.harness.guards import assert_required_result_fields
from coverstress.utils import ensure_dir, read_json

MATCH_COLUMNS = (
    "method",
    "dataset",
    "shift",
    "native_intensity",
    "n_cal",
    "base_model_id",
    "horizon",
)
DOMAIN_SENSITIVE_DATASETS = {"imagenetc", "openml_temporal"}


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _format_intensity(value: Any) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.12g}"


def _format_horizon(value: Any) -> str:
    if pd.isna(value) or value == "":
        return ""
    return str(int(float(value)))


def _normalise_key_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalised = frame.copy()
    normalised["native_intensity_key"] = normalised["native_intensity"].map(_format_intensity)
    normalised["horizon_key"] = normalised["horizon"].map(_format_horizon)
    for column in ("method", "dataset", "shift", "base_model_id"):
        normalised[f"{column}_key"] = normalised[column].astype(str)
    if "domain_detail" not in normalised.columns:
        normalised["domain_detail"] = ""
    normalised["domain_detail_key"] = [
        str(domain_detail) if str(dataset) in DOMAIN_SENSITIVE_DATASETS else ""
        for dataset, domain_detail in zip(
            normalised["dataset"].astype(str),
            normalised["domain_detail"].fillna("").astype(str),
            strict=True,
        )
    ]
    normalised["n_cal_key"] = pd.to_numeric(normalised["n_cal"], errors="raise").astype(int)
    normalised["seed_key"] = (
        pd.to_numeric(normalised["seed"], errors="coerce").fillna(-1).astype(int)
    )
    return normalised


def _load_one_result_dir(path: str | Path) -> list[dict[str, Any]]:
    result_dir = Path(path)
    records = []
    for record_path in sorted(result_dir.glob("*.json")):
        record = read_json(record_path)
        record["result_dir"] = str(result_dir)
        record["record_path"] = str(record_path)
        records.append(record)
    if not records:
        raise ValueError(f"no JSON result records found under {result_dir}")
    return records


def load_result_records(results: str | Path | Sequence[str | Path]) -> pd.DataFrame:
    """Load result JSON records from one or more directories."""

    if isinstance(results, str | Path):
        records = _load_one_result_dir(results)
    else:
        records = []
        for result_dir in results:
            records.extend(_load_one_result_dir(result_dir))
        if not records:
            raise ValueError("at least one result directory is required")
    frame = pd.DataFrame.from_records(records)
    assert_required_result_fields(frame)
    missing = sorted(set(MATCH_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"result records missing execution-coverage fields: {missing}")
    return frame


def _matching_seed_count(plan_row: pd.Series, result_index: dict[tuple[Any, ...], set[int]]) -> int:
    key = (
        str(plan_row["method_key"]),
        str(plan_row["dataset_key"]),
        str(plan_row["domain_detail_key"]),
        str(plan_row["shift_key"]),
        str(plan_row["native_intensity_key"]),
        int(plan_row["n_cal_key"]),
        str(plan_row["base_model_id_key"]),
        str(plan_row["horizon_key"]),
    )
    observed = result_index.get(key, set())
    if not observed:
        return 0
    seed_value = plan_row["seed"]
    if str(seed_value) != "*":
        return int(int(plan_row["seed_key"]) in observed)
    start = int(plan_row["seed_start"])
    stop = int(plan_row["seed_stop"])
    return sum(1 for seed in observed if start <= int(seed) <= stop)


def execution_coverage_report(
    plan: pd.DataFrame | str | Path,
    results: pd.DataFrame | str | Path | Sequence[str | Path],
    output: str | Path | None = None,
) -> pd.DataFrame:
    """Compare planned cells against result records.

    The report is row-aligned to the input plan. For seed-compressed plans,
    ``observed_cell_count`` is the number of planned seeds with at least one
    matching record.
    """

    plan_frame = pd.read_csv(plan) if isinstance(plan, str | Path) else plan.copy()
    result_frame = (
        results.copy() if isinstance(results, pd.DataFrame) else load_result_records(results)
    )
    if plan_frame.empty:
        report = plan_frame.copy()
        report["observed_cell_count"] = []
        report["coverage_fraction"] = []
        report["execution_status"] = []
        return _write_csv(report, output) if output is not None else report

    missing_plan = sorted(
        set(MATCH_COLUMNS + ("seed", "seed_start", "seed_stop", "cell_count")).difference(
            plan_frame.columns
        )
    )
    if missing_plan:
        raise ValueError(f"cell plan missing execution-coverage fields: {missing_plan}")

    plan_norm = _normalise_key_frame(plan_frame)
    result_norm = _normalise_key_frame(result_frame)
    result_index: dict[tuple[Any, ...], set[int]] = {}
    for row in result_norm.itertuples(index=False):
        key = (
            str(row.method_key),
            str(row.dataset_key),
            str(row.domain_detail_key),
            str(row.shift_key),
            str(row.native_intensity_key),
            int(row.n_cal_key),
            str(row.base_model_id_key),
            str(row.horizon_key),
        )
        result_index.setdefault(key, set()).add(int(row.seed_key))

    observed = [
        _matching_seed_count(row, result_index) for _, row in plan_norm.iterrows()
    ]
    report = plan_frame.copy()
    report["observed_cell_count"] = observed
    planned_counts = pd.to_numeric(report["cell_count"], errors="raise").astype(int)
    report["coverage_fraction"] = [
        0.0 if planned == 0 else float(min(count, planned) / planned)
        for count, planned in zip(observed, planned_counts, strict=True)
    ]
    report["execution_status"] = [
        "complete"
        if observed_count >= planned_count
        else "partial"
        if observed_count
        else "missing"
        for observed_count, planned_count in zip(observed, planned_counts, strict=True)
    ]
    return _write_csv(report, output) if output is not None else report


def summarize_execution_coverage(
    coverage: pd.DataFrame,
    output: str | Path | None = None,
) -> pd.DataFrame:
    """Summarize execution coverage by RQ output target."""

    if coverage.empty:
        summary = pd.DataFrame(
            columns=[
                "experiment_id",
                "output_artifact",
                "planned_cell_count",
                "observed_cell_count",
                "coverage_fraction",
                "complete_row_count",
                "partial_row_count",
                "missing_row_count",
            ]
        )
    else:
        grouped = coverage.groupby(["experiment_id", "output_artifact"], dropna=False)
        summary = grouped.agg(
            planned_cell_count=("cell_count", "sum"),
            observed_cell_count=("observed_cell_count", "sum"),
            complete_row_count=("execution_status", lambda x: int((x == "complete").sum())),
            partial_row_count=("execution_status", lambda x: int((x == "partial").sum())),
            missing_row_count=("execution_status", lambda x: int((x == "missing").sum())),
        ).reset_index()
        summary["coverage_fraction"] = summary.apply(
            lambda row: 0.0
            if int(row["planned_cell_count"]) == 0
            else float(row["observed_cell_count"] / row["planned_cell_count"]),
            axis=1,
        )
    summary = summary.sort_values(["experiment_id", "output_artifact"]).reset_index(drop=True)
    return _write_csv(summary, output) if output is not None else summary
