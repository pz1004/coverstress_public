"""Base-model reuse guards for real-tier conformal comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.harness.guards import assert_required_result_fields
from coverstress.utils import ensure_dir, read_json, stable_hash

BASE_REUSE_GROUP_COLUMNS = (
    "dataset",
    "shift",
    "native_intensity",
    "n_cal",
    "source_train_id",
    "source_tune_id",
    "base_model_id",
    "seed",
)

OPTIONAL_REUSE_GROUP_COLUMNS = (
    "domain_detail",
    "forecast_request_id",
    "horizon_tensor_id",
    "latency_wrapper_id",
    "temporal_update_cadence",
)

REUSE_GROUP_COLUMNS = (*BASE_REUSE_GROUP_COLUMNS, *OPTIONAL_REUSE_GROUP_COLUMNS)

REUSE_REQUIRED_COLUMNS = (
    "method",
    "base_model_fingerprint",
    *BASE_REUSE_GROUP_COLUMNS,
)


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _load_one_result_dir(path: str | Path) -> list[dict[str, Any]]:
    result_dir = Path(path)
    records = []
    for record_path in sorted(result_dir.glob("*.json")):
        record = read_json(record_path)
        record["result_dir"] = str(result_dir)
        records.append(record)
    if not records:
        raise ValueError(f"no JSON result records found under {result_dir}")
    return records


def _load_result_records(results: str | Path | Sequence[str | Path]) -> pd.DataFrame:
    if isinstance(results, str | Path):
        records = _load_one_result_dir(results)
    else:
        records = []
        for path in results:
            records.extend(_load_one_result_dir(path))
        if not records:
            raise ValueError("at least one result directory is required")
    frame = pd.DataFrame.from_records(records)
    assert_required_result_fields(frame)
    return frame


def _clean_fingerprints(series: pd.Series) -> pd.Series:
    values = series.dropna().astype(str).map(str.strip)
    return values.loc[(values != "") & (values != "unfit")]


def _failure_reasons(group: pd.DataFrame, *, min_methods: int) -> list[str]:
    reasons: list[str] = []
    method_count = int(group["method"].nunique(dropna=True))
    if method_count < min_methods:
        reasons.append(f"method_count<{min_methods}")
    fingerprints = _clean_fingerprints(group["base_model_fingerprint"])
    if len(fingerprints) != len(group):
        reasons.append("missing_or_unfit_fingerprint")
    if int(fingerprints.nunique()) != 1:
        reasons.append("fingerprint_not_shared")
    return reasons


def _normalise_optional_group_columns(frame: pd.DataFrame) -> pd.DataFrame:
    normalised = frame.copy()
    for column in OPTIONAL_REUSE_GROUP_COLUMNS:
        if column not in normalised.columns:
            normalised[column] = ""
        else:
            normalised[column] = normalised[column].fillna("").astype(str)
    return normalised


def base_model_reuse_report(
    records: pd.DataFrame | str | Path | Sequence[str | Path],
    output: str | Path | None = None,
    *,
    min_methods: int = 2,
) -> pd.DataFrame:
    """Build a report that proves base predictors are not retrained per method."""

    if min_methods < 1:
        raise ValueError("min_methods must be positive")
    frame = records.copy() if isinstance(records, pd.DataFrame) else _load_result_records(records)
    assert_required_result_fields(frame)
    missing = sorted(set(REUSE_REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        report = pd.DataFrame(
            [
                {
                    "group_id": "missing_reuse_columns",
                    "passed": False,
                    "status": "fail",
                    "reason": "missing_columns:" + ",".join(missing),
                    "record_count": int(len(frame)),
                    "method_count": int(frame["method"].nunique()) if "method" in frame else 0,
                    "methods": "",
                    "fingerprint_count": 0,
                    "fingerprints": "",
                }
            ]
        )
        return _write_csv(report, output) if output is not None else report

    frame = _normalise_optional_group_columns(frame)
    rows: list[dict[str, Any]] = []
    for group_values, group in frame.groupby(list(REUSE_GROUP_COLUMNS), dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        metadata = dict(zip(REUSE_GROUP_COLUMNS, group_values, strict=True))
        fingerprints = _clean_fingerprints(group["base_model_fingerprint"])
        unique_fingerprints = sorted(fingerprints.unique().tolist())
        reasons = _failure_reasons(group, min_methods=min_methods)
        passed = not reasons
        row: dict[str, Any] = {
            "group_id": stable_hash(metadata, length=20),
            "passed": passed,
            "status": "pass" if passed else "fail",
            "reason": "ok" if passed else ";".join(reasons),
            "record_count": int(len(group)),
            "method_count": int(group["method"].nunique(dropna=True)),
            "methods": ";".join(sorted(group["method"].dropna().astype(str).unique())),
            "fingerprint_count": int(len(unique_fingerprints)),
            "fingerprints": ";".join(unique_fingerprints),
        }
        row.update(metadata)
        rows.append(row)
    report = pd.DataFrame(rows).sort_values(
        ["dataset", "domain_detail", "seed", "base_model_id", "native_intensity"]
    ).reset_index(drop=True)
    return _write_csv(report, output) if output is not None else report


def assert_base_model_reuse_pass(
    records: pd.DataFrame | str | Path | Sequence[str | Path],
    output: str | Path | None = None,
    *,
    min_methods: int = 2,
) -> pd.DataFrame:
    """Raise if any base-model reuse group has method-specific fingerprints."""

    report = base_model_reuse_report(records, output, min_methods=min_methods)
    failures = report.loc[~report["passed"].astype(bool)]
    if not failures.empty:
        reasons = "; ".join(failures["reason"].astype(str).head(5).tolist())
        raise ValueError(f"base-model reuse guard failed: {reasons}")
    return report
