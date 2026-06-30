"""Temporal fairness guards for RQ4-style result records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.harness.guards import assert_required_result_fields
from coverstress.methods.time_series import DEFAULT_HORIZONS
from coverstress.utils import ensure_dir, read_json, stable_hash

FAIRNESS_GROUP_COLUMNS = (
    "dataset",
    "shift",
    "rho",
    "seed",
    "base_model_id",
    "alpha",
    "n_cal",
)

SHARED_PROTOCOL_COLUMNS = (
    "split_manifest_id",
    "source_train_id",
    "source_tune_id",
    "source_cal_id",
    "target_adapt_unlabeled_id",
    "c2st_pool_id",
    "target_test_id",
    "temporal_update_cadence",
    "forecast_request_id",
    "horizon_tensor_id",
    "latency_wrapper_id",
)

DECLARED_PROTOCOL_COLUMNS = ("temporal_state_reset",)


def _load_result_records(results: str | Path) -> pd.DataFrame:
    result_dir = Path(results)
    records = [read_json(path) for path in sorted(result_dir.glob("*.json"))]
    if not records:
        raise ValueError(f"no JSON result records found under {result_dir}")
    frame = pd.DataFrame.from_records(records)
    assert_required_result_fields(frame)
    return frame


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _truthy_unique_count(series: pd.Series) -> int:
    clean = series.dropna().astype(str).map(str.strip)
    clean = clean.loc[clean != ""]
    return int(clean.nunique())


def _method_horizon_sets(group: pd.DataFrame) -> dict[str, tuple[int, ...]]:
    result: dict[str, tuple[int, ...]] = {}
    for method, method_group in group.groupby("method", dropna=False):
        horizons = pd.to_numeric(method_group["horizon"], errors="coerce").dropna().astype(int)
        result[str(method)] = tuple(sorted(horizons.unique().tolist()))
    return result


def _serialise_horizon_sets(horizon_sets: dict[str, tuple[int, ...]]) -> str:
    return ";".join(
        f"{method}:{','.join(str(horizon) for horizon in horizons)}"
        for method, horizons in sorted(horizon_sets.items())
    )


def _group_key(group_values: tuple[Any, ...]) -> dict[str, Any]:
    return dict(zip(FAIRNESS_GROUP_COLUMNS, group_values, strict=True))


def _failure_reasons(
    group: pd.DataFrame,
    *,
    expected_horizons: tuple[int, ...],
) -> list[str]:
    reasons: list[str] = []
    for column in SHARED_PROTOCOL_COLUMNS:
        unique_count = _truthy_unique_count(group[column])
        if unique_count != 1:
            reasons.append(f"{column}:not_shared")
    for column in DECLARED_PROTOCOL_COLUMNS:
        if column not in group:
            reasons.append(f"{column}:missing_column")
            continue
        missing = group[column].isna() | group[column].astype(str).str.strip().eq("")
        if missing.any():
            reasons.append(f"{column}:missing_declaration")
    horizon_sets = _method_horizon_sets(group)
    for method, horizons in horizon_sets.items():
        if horizons != expected_horizons:
            reasons.append(f"{method}:horizon_set={horizons}")
    return reasons


def temporal_fairness_report(
    records: pd.DataFrame | str | Path,
    output: str | Path | None = None,
    *,
    expected_horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Build an RQ4 fairness report from raw result records.

    The guard is intentionally evidence-based: temporal records must carry
    explicit protocol identifiers for the split, update cadence, forecast
    request, horizon tensor, and latency wrapper.
    """

    frame = records.copy() if isinstance(records, pd.DataFrame) else _load_result_records(records)
    assert_required_result_fields(frame)
    expected_horizons = tuple(int(horizon) for horizon in expected_horizons)
    shift_mask = (
        frame["shift"].astype(str).eq("temporal")
        if "shift" in frame
        else pd.Series(False, index=frame.index)
    )
    horizon_mask = (
        frame["horizon"].notna()
        if "horizon" in frame
        else pd.Series(False, index=frame.index)
    )
    temporal = frame.loc[shift_mask | horizon_mask].copy()
    if temporal.empty:
        report = pd.DataFrame(
            [
                {
                    "group_id": "no_temporal_records",
                    "passed": False,
                    "status": "fail",
                    "reason": "no_temporal_records",
                    "method_count": 0,
                    "methods": "",
                    "expected_horizons": ",".join(str(horizon) for horizon in expected_horizons),
                    "observed_horizons_by_method": "",
                }
            ]
        )
        return _write_csv(report, output) if output is not None else report

    required_columns = set(FAIRNESS_GROUP_COLUMNS) | set(SHARED_PROTOCOL_COLUMNS) | {
        "method",
        "horizon",
    }
    missing = sorted(required_columns - set(temporal.columns))
    if missing:
        report = pd.DataFrame(
            [
                {
                    "group_id": "missing_protocol_columns",
                    "passed": False,
                    "status": "fail",
                    "reason": "missing_columns:" + ",".join(missing),
                    "method_count": int(temporal["method"].nunique())
                    if "method" in temporal
                    else 0,
                    "methods": ";".join(sorted(temporal.get("method", pd.Series()).astype(str))),
                    "expected_horizons": ",".join(str(horizon) for horizon in expected_horizons),
                    "observed_horizons_by_method": "",
                }
            ]
        )
        return _write_csv(report, output) if output is not None else report

    rows: list[dict[str, Any]] = []
    for group_values, group in temporal.groupby(list(FAIRNESS_GROUP_COLUMNS), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        group_metadata = _group_key(group_values)
        reasons = _failure_reasons(group, expected_horizons=expected_horizons)
        horizon_sets = _method_horizon_sets(group)
        passed = not reasons
        row = {
            "group_id": stable_hash(group_metadata, length=20),
            "passed": passed,
            "status": "pass" if passed else "fail",
            "reason": "ok" if passed else ";".join(reasons),
            "method_count": int(group["method"].nunique()),
            "methods": ";".join(sorted(group["method"].astype(str).unique())),
            "expected_horizons": ",".join(str(horizon) for horizon in expected_horizons),
            "observed_horizons_by_method": _serialise_horizon_sets(horizon_sets),
        }
        for column, value in group_metadata.items():
            row[column] = value
        for column in SHARED_PROTOCOL_COLUMNS:
            values = group[column].dropna().astype(str).map(str.strip)
            row[column] = values.iloc[0] if len(values) else ""
        rows.append(row)
    report = pd.DataFrame(rows).sort_values(["dataset", "seed", "base_model_id"]).reset_index(
        drop=True
    )
    return _write_csv(report, output) if output is not None else report


def assert_temporal_fairness_pass(
    records: pd.DataFrame | str | Path,
    output: str | Path | None = None,
    *,
    expected_horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Raise if any RQ4 temporal fairness row fails."""

    report = temporal_fairness_report(records, output, expected_horizons=expected_horizons)
    failures = report.loc[~report["passed"].astype(bool)]
    if not failures.empty:
        reasons = "; ".join(failures["reason"].astype(str).head(5).tolist())
        raise ValueError(f"temporal fairness guard failed: {reasons}")
    return report
