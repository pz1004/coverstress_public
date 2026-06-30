"""Figure-data building entrypoints.

These functions build deterministic CSV inputs for Figures 2/4/5 from raw JSON
records. Plot styling can be layered on top without changing the statistical
rebuild path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from coverstress.harness.aggregate import ResultRoots, load_records_from_results
from coverstress.utils import ensure_dir

FIGURE5_TABULAR_DATASET_PREFIXES = ("folktables", "openml")
FIGURE5_SYNTHETIC_DATASETS = {"synthetic_covariate", "synthetic_label"}
SMOKE_DATASET_ALIASES = {"cifar10c_smoke", "folktables_acs_ca_mi", "openml_temporal_task31"}


def load_aggregate_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"aggregate table not found: {source}")
    return pd.read_csv(source)


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _load_records(results: ResultRoots) -> pd.DataFrame:
    return load_records_from_results(results)


def _non_smoke_records(frame: pd.DataFrame) -> pd.DataFrame:
    if "dataset" not in frame.columns:
        return frame.copy()
    dataset = frame["dataset"].astype(str)
    filtered = frame.loc[
        ~dataset.isin(SMOKE_DATASET_ALIASES) & ~dataset.str.contains("smoke", case=False, na=False)
    ].copy()
    return filtered if not filtered.empty else frame.copy()


def _has_nonempty_domain_detail(frame: pd.DataFrame) -> bool:
    if "domain_detail" not in frame.columns:
        return False
    return bool(frame["domain_detail"].fillna("").astype(str).ne("").any())


def _with_domain_detail(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    after: str = "dataset",
) -> list[str]:
    if not _has_nonempty_domain_detail(frame):
        return columns
    extended = list(columns)
    extended.insert(extended.index(after) + 1, "domain_detail")
    return extended


def make_figure2_data(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    """Build predictive/computational efficiency ranking data for Figure 2."""

    frame = _load_records(results)
    if "horizon" in frame.columns:
        frame = frame.loc[frame["horizon"].isna()].copy()
    methods = {"split", "aps", "raps", "mapie_aps", "mapie_raps", "torchcp_split"}
    frame = frame.loc[frame["method"].isin(methods)].copy()
    if frame.empty:
        raise ValueError("Figure 2 requires classification records for split/APS/RAPS methods")
    groupby = _with_domain_detail(
        frame,
        ["dataset", "shift", "rho", "base_model_id", "alpha", "method"],
    )
    aggregate = (
        frame.groupby(groupby, dropna=False)
        .agg(
            seed_count=("seed", "nunique"),
            cov_mean=("cov", "mean"),
            signed_gap_mean=("signed_gap", "mean"),
            mean_set_size=("mean_set_size", "mean"),
            wrapper_latency_p50_ms=("wrapper_latency_p50_ms", "mean"),
            wrapper_latency_p95_ms=("wrapper_latency_p95_ms", "mean"),
            latency_overhead_ratio=("latency_overhead_ratio", "mean"),
        )
        .reset_index()
    )
    rank_group = _with_domain_detail(
        frame,
        ["dataset", "shift", "rho", "base_model_id", "alpha"],
    )
    aggregate["set_size_rank"] = aggregate.groupby(rank_group, dropna=False)["mean_set_size"].rank(
        method="dense",
        ascending=True,
    )
    aggregate["signed_gap_abs"] = aggregate["signed_gap_mean"].abs()
    aggregate["signed_gap_abs_rank"] = aggregate.groupby(rank_group, dropna=False)[
        "signed_gap_abs"
    ].rank(method="dense", ascending=True)
    aggregate["rank_delta"] = aggregate["signed_gap_abs_rank"] - aggregate["set_size_rank"]
    aggregate["rank_reversal_candidate"] = aggregate["rank_delta"].abs() > 0
    aggregate["rank_reversal_supported"] = False
    return _write_csv(aggregate.sort_values(groupby).reset_index(drop=True), output)


def make_figure4_data(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    """Build temporal/change-point recovery data for Figure 4."""

    frame = _load_records(results)
    temporal_methods = {"split", "enbpi", "aci", "agaci", "cptc", "mscp"}
    frame = frame.loc[frame["method"].isin(temporal_methods)].copy()
    if "horizon" not in frame.columns or frame["horizon"].isna().all():
        raise ValueError("Figure 4 requires time-series records with non-null horizon")
    frame = frame.loc[frame["horizon"].notna()]
    groupby = ["dataset", "shift", "rho", "base_model_id", "horizon", "alpha", "method"]
    optional_aggs = {}
    for column in ["temporal_update_count", "recovery_time_steps", "mean_interval_length"]:
        if column in frame.columns:
            optional_aggs[column] = (column, "mean")
    aggregate = (
        frame.groupby(groupby, dropna=False)
        .agg(
            seed_count=("seed", "nunique"),
            cov_mean=("cov", "mean"),
            signed_gap_mean=("signed_gap", "mean"),
            **optional_aggs,
        )
        .reset_index()
        .sort_values(groupby)
        .reset_index(drop=True)
    )
    aggregate["absolute_gap_mean"] = aggregate["signed_gap_mean"].abs()
    return _write_csv(aggregate, output)


def _linear_slope(x: pd.Series, y: pd.Series) -> float:
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if data["x"].nunique() < 2 or len(data) < 2:
        return float("nan")
    return float(
        np.polyfit(data["x"].to_numpy(dtype=float), data["y"].to_numpy(dtype=float), deg=1)[0]
    )


def make_figure5_data(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    """Build calibration-size by shift data for Figure 5."""

    frame = _non_smoke_records(_load_records(results))
    dataset = frame["dataset"].astype(str)
    tabular = pd.Series(False, index=frame.index)
    for prefix in FIGURE5_TABULAR_DATASET_PREFIXES:
        tabular |= dataset.str.startswith(prefix)
    synthetic = dataset.isin(FIGURE5_SYNTHETIC_DATASETS)
    horizonless = (
        frame["horizon"].isna()
        if "horizon" in frame.columns
        else pd.Series(True, index=frame.index)
    )
    scoped = frame.loc[
        frame["method"].astype(str).eq("split") & horizonless & (synthetic | tabular)
    ].copy()
    if scoped.empty:
        raise ValueError("Figure 5 requires split-method synthetic/tabular calibration records")
    frame = scoped
    groupby = _with_domain_detail(
        frame,
        ["dataset", "shift", "rho", "base_model_id", "n_cal", "alpha", "method"],
    )
    aggregate = (
        frame.groupby(groupby, dropna=False)
        .agg(
            seed_count=("seed", "nunique"),
            cov_mean=("cov", "mean"),
            signed_gap_mean=("signed_gap", "mean"),
            realized_c2st_auc_mean=("realized_c2st_auc", "mean"),
            mean_set_size=("mean_set_size", "mean"),
        )
        .reset_index()
    )
    slope_group = _with_domain_detail(
        frame,
        ["dataset", "shift", "rho", "base_model_id", "alpha", "method"],
    )
    aggregate["signed_gap_vs_n_cal_slope"] = np.nan
    for _, indices in aggregate.groupby(slope_group, dropna=False).groups.items():
        group = aggregate.loc[indices]
        aggregate.loc[indices, "signed_gap_vs_n_cal_slope"] = _linear_slope(
            group["n_cal"], group["signed_gap_mean"]
        )
    return _write_csv(aggregate.sort_values(groupby).reset_index(drop=True), output)
