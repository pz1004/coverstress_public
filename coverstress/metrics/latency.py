"""Latency measurement helpers."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

LATENCY_GROUP_COLUMNS = [
    "method",
    "dataset",
    "base_model_id",
    "batch_size",
    "hardware_id",
    "cache_policy",
]

LATENCY_REPEATABILITY_COLUMNS = [
    "wrapper_latency_p50_ms",
    "wrapper_latency_p95_ms",
    "total_latency_p50_ms",
    "total_latency_p95_ms",
]


def summarize_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(values, dtype=float)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def time_call(
    fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 3
) -> tuple[Any, dict[str, float]]:
    result: Any = None
    for _ in range(warmup):
        result = fn()
    durations: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        durations.append((time.perf_counter() - start) * 1000.0)
    return result, summarize_ms(durations)


def latency_repeatability_report(
    frame: pd.DataFrame,
    *,
    group_columns: list[str] | None = None,
    value_columns: list[str] | None = None,
    relative_tolerance: float = 0.25,
    absolute_tolerance_ms: float = 1.0,
    min_repeats: int = 2,
    require_measured: bool = False,
) -> pd.DataFrame:
    """Summarize latency stability for repeated measurements."""

    groupby = group_columns or LATENCY_GROUP_COLUMNS
    values = value_columns or LATENCY_REPEATABILITY_COLUMNS
    missing = [column for column in [*groupby, *values] if column not in frame.columns]
    if missing:
        raise ValueError(f"latency repeatability input missing columns: {missing}")
    if relative_tolerance < 0 or absolute_tolerance_ms < 0:
        raise ValueError("latency tolerances must be non-negative")
    if min_repeats < 1:
        raise ValueError("min_repeats must be positive")

    measured = frame.copy()
    if not require_measured and "cache_policy" in measured.columns:
        measured = measured.loc[measured["cache_policy"] != "not_measured"].copy()
    if not require_measured:
        positive_any = measured[values].fillna(0.0).gt(0.0).any(axis=1)
        measured = measured.loc[positive_any].copy()
    if measured.empty:
        return pd.DataFrame(
            columns=[
                *groupby,
                "repeat_count",
                "max_relative_range",
                "max_absolute_range_ms",
                "latency_repeatability_pass",
                "latency_repeatability_reason",
            ]
        )

    rows: list[dict[str, Any]] = []
    for keys, group in measured.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groupby, keys, strict=True))
        row["repeat_count"] = int(len(group))
        max_relative = 0.0
        max_absolute = 0.0
        for column in values:
            series = group[column].dropna().astype(float)
            if series.empty:
                continue
            absolute_range = float(series.max() - series.min())
            median = float(series.median())
            relative_range = absolute_range / max(abs(median), 1e-12)
            max_absolute = max(max_absolute, absolute_range)
            max_relative = max(max_relative, relative_range)
        enough_repeats = row["repeat_count"] >= min_repeats
        stable = enough_repeats and (
            max_relative <= relative_tolerance or max_absolute <= absolute_tolerance_ms
        )
        row["max_relative_range"] = max_relative
        row["max_absolute_range_ms"] = max_absolute
        row["latency_repeatability_pass"] = bool(stable)
        if not enough_repeats:
            row["latency_repeatability_reason"] = "insufficient_repeats"
        elif not stable:
            row["latency_repeatability_reason"] = "tolerance_exceeded"
        else:
            row["latency_repeatability_reason"] = "ok"
        rows.append(row)
    return pd.DataFrame(rows).sort_values(groupby).reset_index(drop=True)


def assert_latency_repeatability(
    frame: pd.DataFrame,
    *,
    group_columns: list[str] | None = None,
    value_columns: list[str] | None = None,
    relative_tolerance: float = 0.25,
    absolute_tolerance_ms: float = 1.0,
    min_repeats: int = 2,
    require_measured: bool = False,
) -> pd.DataFrame:
    values = value_columns or LATENCY_REPEATABILITY_COLUMNS
    if require_measured:
        if "cache_policy" in frame.columns and (frame["cache_policy"] == "not_measured").any():
            raise ValueError("latency repeatability requires measured latency records")
        if not frame[values].fillna(0.0).gt(0.0).all(axis=None):
            raise ValueError("latency repeatability requires measured positive latency values")
    report = latency_repeatability_report(
        frame,
        group_columns=group_columns,
        value_columns=value_columns,
        relative_tolerance=relative_tolerance,
        absolute_tolerance_ms=absolute_tolerance_ms,
        min_repeats=min_repeats,
        require_measured=require_measured,
    )
    if report.empty and require_measured:
        raise ValueError("latency repeatability requires measured latency records")
    if not report.empty and not report["latency_repeatability_pass"].all():
        bad = report.loc[~report["latency_repeatability_pass"]].head(5).to_dict("records")
        raise ValueError(f"latency repeatability check failed: {bad}")
    return report
