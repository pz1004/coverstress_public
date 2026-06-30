"""Aggregation and result-schema guards."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import pandas as pd

REQUIRED_RESULT_FIELDS = {
    "cell_id",
    "config_hash",
    "method",
    "dataset",
    "shift",
    "rho",
    "seed",
    "n_cal",
    "alpha",
    "base_model_id",
    "cov",
    "signed_gap",
    "base_model_fingerprint",
    "lib_versions",
}


def assert_required_result_fields(frame: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_RESULT_FIELDS.difference(frame.columns))
    if missing:
        raise ValueError(f"result records missing required fields: {missing}")


def assert_no_architecture_pooling(frame: pd.DataFrame, *, groupby: Iterable[str]) -> None:
    groupby_set = set(groupby)
    if "base_model_id" in groupby_set:
        return
    if "base_model_id" not in frame.columns:
        raise ValueError("base_model_id is required before aggregation")
    if frame["base_model_id"].nunique(dropna=False) > 1:
        raise ValueError(
            "aggregation would pool multiple base_model_id values without grouping by base_model_id"
        )


def assert_worst_slice_min_n(frame: pd.DataFrame, *, min_slice_n: int = 50) -> None:
    if "worst_slice_cov" not in frame.columns or "slice_n" not in frame.columns:
        return
    reported = frame["worst_slice_cov"].notna()
    slice_n = pd.to_numeric(frame["slice_n"], errors="coerce").fillna(0).astype(int)
    too_small = reported & (slice_n < min_slice_n)
    if too_small.any():
        bad = frame.loc[too_small, ["cell_id", "slice_n"]].head(5).to_dict("records")
        raise ValueError(f"primary worst-slice minimum below min_slice_n={min_slice_n}: {bad}")


def filter_bbse_failures_for_primary(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    if "bbse_failure_flag" not in frame.columns:
        return frame.copy(), {}
    mask = frame["bbse_failure_flag"].map(lambda value: bool(value) if pd.notna(value) else False)
    excluded = frame.loc[mask]
    reason_series = excluded.get("bbse_failure_reason", pd.Series(dtype=object)).fillna("unknown")
    reasons = Counter(str(reason) for reason in reason_series)
    return frame.loc[~mask].copy(), dict(sorted(reasons.items()))
