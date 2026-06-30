"""Table-building wrappers for CoverStress result records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from coverstress.harness.aggregate import (
    GROUP_COLUMNS,
    ResultRoots,
    aggregate_results,
    load_records_from_results,
)
from coverstress.harness.guards import (
    assert_no_architecture_pooling,
    assert_worst_slice_min_n,
    filter_bbse_failures_for_primary,
)
from coverstress.metrics.recovery_stats import paired_sign_test
from coverstress.utils import ensure_dir

PRIMARY_N_CAL = 500
TABLE2_METHODS = {"split", "aps", "raps", "mapie_aps", "mapie_raps", "cqr", "temporal_cqr"}
TABLE3_METHODS = {
    "split",
    "weighted_oracle",
    "weighted_estimated_logistic",
    "bbse_label_shift",
    "lr_qr",
}
TABLE3_DATASET_PREFIXES = (
    "synthetic_covariate",
    "synthetic_label",
    "folktables",
    "cifar10c",
    "imagenet",
)
SMOKE_DATASET_ALIASES = {"cifar10c_smoke", "folktables_acs_ca_mi", "openml_temporal_task31"}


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


def _primary_n_cal_records(frame: pd.DataFrame) -> pd.DataFrame:
    if "n_cal" not in frame.columns:
        return frame.copy()
    n_cal = pd.to_numeric(frame["n_cal"], errors="coerce")
    filtered = frame.loc[n_cal == PRIMARY_N_CAL].copy()
    return filtered if not filtered.empty else frame.copy()


def _method_records(frame: pd.DataFrame, methods: set[str]) -> pd.DataFrame:
    filtered = frame.loc[frame["method"].astype(str).isin(methods)].copy()
    return filtered if not filtered.empty else frame.copy()


def _real_tier_records(frame: pd.DataFrame) -> pd.DataFrame:
    if "dataset" not in frame.columns:
        return frame.copy()
    dataset = frame["dataset"].astype(str)
    synthetic = dataset.str.startswith("synthetic")
    filtered = frame.loc[~synthetic].copy()
    return filtered if not filtered.empty else frame.copy()


def _table3_scope_records(frame: pd.DataFrame) -> pd.DataFrame:
    dataset = frame["dataset"].astype(str)
    dataset_scope = pd.Series(False, index=frame.index)
    for prefix in TABLE3_DATASET_PREFIXES:
        dataset_scope |= dataset.str.startswith(prefix)
    filtered = frame.loc[
        dataset_scope
        & frame["method"].astype(str).isin(TABLE3_METHODS)
        & frame["shift"].astype(str).isin({"covariate", "label"})
    ].copy()
    return filtered if not filtered.empty else frame.copy()


def _linear_slope(x: pd.Series, y: pd.Series) -> float:
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if data["x"].nunique() < 2 or len(data) < 2:
        return float("nan")
    return float(
        np.polyfit(data["x"].to_numpy(dtype=float), data["y"].to_numpy(dtype=float), deg=1)[0]
    )


def _add_degradation_slopes(frame: pd.DataFrame) -> pd.DataFrame:
    slope_group = [
        column for column in GROUP_COLUMNS if column not in {"rho"} and column in frame.columns
    ]
    slope_group = [column for column in slope_group if column != "method"] + ["method"]
    out = frame.copy()
    out["native_axis_signed_gap_slope"] = np.nan
    out["c2st_axis_signed_gap_slope"] = np.nan
    for _, indices in out.groupby(slope_group, dropna=False).groups.items():
        group = out.loc[indices]
        native_slope = _linear_slope(group["rho"], group["signed_gap_mean"])
        c2st_slope = _linear_slope(group["realized_c2st_auc_mean"], group["signed_gap_mean"])
        out.loc[indices, "native_axis_signed_gap_slope"] = native_slope
        out.loc[indices, "c2st_axis_signed_gap_slope"] = c2st_slope
    return out


def make_smoke_summary(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    return aggregate_results(results, output=output)


def make_table1(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    """Build RQ1 degradation-curve summary data."""

    frame = _primary_n_cal_records(
        _method_records(_non_smoke_records(_load_records(results)), {"split"})
    )
    aggregate = aggregate_results(frame, output=output, tau_grid=[0.02])
    table = _add_degradation_slopes(aggregate)
    ordered = [
        column
        for column in [
            "dataset",
            "shift",
            "method",
            "base_model_id",
            "rho",
            "realized_c2st_auc_mean",
            "seed_count",
            "cov_mean",
            "signed_gap_mean",
            "signed_gap_sd",
            "native_axis_signed_gap_slope",
            "c2st_axis_signed_gap_slope",
            "vr_0p02",
            "vr_0p02_ci_lo",
            "vr_0p02_ci_hi",
        ]
        if column in table.columns
    ]
    return _write_csv(table[ordered], output)


def make_table2(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    """Build RQ1b base-model sensitivity summary data."""

    frame = _primary_n_cal_records(
        _real_tier_records(
            _method_records(_non_smoke_records(_load_records(results)), TABLE2_METHODS)
        )
    )
    aggregate = aggregate_results(frame, output=output, tau_grid=[0.02])
    rows: list[dict] = []
    slope_group = ["dataset", "shift", "method", "base_model_id", "alpha", "n_cal"]
    for keys, group in aggregate.groupby(slope_group, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(slope_group, keys, strict=True))
        row["seed_count_total"] = int(group["seed_count"].sum())
        row["coverage_vs_native_slope"] = _linear_slope(group["rho"], group["cov_mean"])
        row["signed_gap_vs_native_slope"] = _linear_slope(group["rho"], group["signed_gap_mean"])
        row["coverage_vs_c2st_slope"] = _linear_slope(
            group["realized_c2st_auc_mean"], group["cov_mean"]
        )
        row["mean_set_size_mean"] = float(group["mean_set_size"].mean())
        rows.append(row)
    table = pd.DataFrame(rows)
    spread_group = ["dataset", "shift", "method", "alpha", "n_cal"]
    if not table.empty:
        table["within_task_slope_spread"] = np.nan
        for _, indices in table.groupby(spread_group, dropna=False).groups.items():
            slopes = table.loc[indices, "coverage_vs_native_slope"].dropna()
            spread = float(slopes.max() - slopes.min()) if len(slopes) else float("nan")
            table.loc[indices, "within_task_slope_spread"] = spread
        table = table.sort_values(spread_group + ["base_model_id"]).reset_index(drop=True)
    return _write_csv(table, output)


def make_table3(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    """Build RQ3 recovery summary data with BBSE-failure exclusion accounting."""

    frame = _primary_n_cal_records(
        _table3_scope_records(_non_smoke_records(_load_records(results)))
    )
    assert_no_architecture_pooling(frame, groupby=GROUP_COLUMNS)
    assert_worst_slice_min_n(frame, min_slice_n=50)
    filtered, bbse_reasons = filter_bbse_failures_for_primary(frame)
    rows: list[dict] = []
    recovery_group = ["dataset", "shift", "rho", "base_model_id", "alpha", "n_cal"]
    for keys, group in filtered.groupby(recovery_group, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(recovery_group, keys, strict=True))
        for method, method_group in group.groupby("method", dropna=False):
            prefix = str(method)
            row[f"{prefix}_cov_mean"] = float(method_group["cov"].mean())
            row[f"{prefix}_signed_gap_mean"] = float(method_group["signed_gap"].mean())
            if "effective_sample_size_ratio" in method_group:
                row[f"{prefix}_ess_mean"] = float(
                    method_group["effective_sample_size_ratio"].dropna().mean()
                )
        if {"weighted_oracle", "weighted_estimated_logistic"}.issubset(set(group["method"])):
            oracle = group.loc[group["method"] == "weighted_oracle"].sort_values("seed")
            estimated = group.loc[group["method"] == "weighted_estimated_logistic"].sort_values(
                "seed"
            )
            common = sorted(set(oracle["seed"]).intersection(set(estimated["seed"])))
            if common:
                left = oracle.set_index("seed").loc[common, "signed_gap"].to_numpy(dtype=float)
                right = estimated.set_index("seed").loc[common, "signed_gap"].to_numpy(dtype=float)
                row["oracle_vs_estimated_paired_p"] = paired_sign_test(np.abs(left), np.abs(right))
        row["bbse_excluded_count"] = int(sum(bbse_reasons.values()))
        row["bbse_exclusion_reasons"] = ";".join(
            f"{reason}:{count}" for reason, count in bbse_reasons.items()
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values(recovery_group).reset_index(drop=True)
    return _write_csv(table, output)


def make_table_a1(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    return aggregate_results(results, output=output, tau_grid=[0.01, 0.02, 0.05])


def make_table_s1(results: ResultRoots, output: str | Path) -> pd.DataFrame:
    frame = _load_records(results)
    assert_no_architecture_pooling(frame, groupby=GROUP_COLUMNS)
    assert_worst_slice_min_n(frame, min_slice_n=50)
    required_slice_columns = {"worst_slice_cov", "slice_def", "slice_n"}
    if not required_slice_columns.issubset(frame.columns):
        raise ValueError("Table S1 requires structural worst-slice fields")
    slice_n = pd.to_numeric(frame["slice_n"], errors="coerce")
    frame = frame.loc[
        frame["worst_slice_cov"].notna() & frame["slice_def"].notna() & slice_n.notna()
    ].copy()
    if frame.empty:
        raise ValueError("Table S1 requires at least one structural worst-slice record")
    frame["slice_n"] = pd.to_numeric(frame["slice_n"], errors="raise").astype(int)
    groupby = GROUP_COLUMNS + ["slice_def"]
    rows: list[dict] = []
    for keys, group in frame.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groupby, keys, strict=True))
        row["seed_count"] = int(group["seed"].nunique())
        row["worst_slice_cov_mean"] = float(group["worst_slice_cov"].mean())
        row["worst_slice_ci_lo_mean"] = float(group["worst_slice_ci_lo"].mean())
        row["worst_slice_ci_hi_mean"] = float(group["worst_slice_ci_hi"].mean())
        row["slice_n_min"] = int(group["slice_n"].min())
        row["eligible_slice_count_mean"] = float(group["eligible_slice_count"].mean())
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(groupby).reset_index(drop=True)
    return _write_csv(table, output)
