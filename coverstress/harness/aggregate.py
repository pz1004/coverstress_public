"""Aggregate per-cell JSON records."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from coverstress.harness.guards import (
    assert_no_architecture_pooling,
    assert_required_result_fields,
    assert_worst_slice_min_n,
    filter_bbse_failures_for_primary,
)
from coverstress.metrics.violation import violation_rate
from coverstress.utils import ensure_dir, read_json

GROUP_COLUMNS = ["method", "dataset", "shift", "rho", "base_model_id", "alpha", "n_cal"]
ResultRoots = str | Path | Sequence[str | Path] | pd.DataFrame


def _has_nonempty_domain_detail(frame: pd.DataFrame) -> bool:
    if "domain_detail" not in frame.columns:
        return False
    return bool(frame["domain_detail"].fillna("").astype(str).ne("").any())


def _default_group_columns(frame: pd.DataFrame) -> list[str]:
    columns = list(GROUP_COLUMNS)
    if _has_nonempty_domain_detail(frame):
        columns.insert(columns.index("shift"), "domain_detail")
    return columns


def _result_dirs(results: ResultRoots) -> list[Path]:
    if isinstance(results, str | Path):
        return [Path(results)]
    return [Path(result) for result in results]


def _source_priority(root: Path) -> int:
    name = root.name
    if name.startswith("plan_"):
        return 3
    if name.startswith("pilot_"):
        return 2
    if name.startswith("smoke"):
        return 1
    return 0


def load_records_from_results(
    results: ResultRoots, *, deduplicate_cell_ids: bool = True
) -> pd.DataFrame:
    """Load JSON result records from one or more roots with deterministic cell de-duplication."""

    if isinstance(results, pd.DataFrame):
        frame = results.copy()
        assert_required_result_fields(frame)
        if deduplicate_cell_ids and "cell_id" in frame.columns:
            frame = frame.drop_duplicates(subset=["cell_id"], keep="last").reset_index(drop=True)
        return frame.drop(columns=["_source_priority", "_source_path"], errors="ignore")

    records: list[dict] = []
    for root in _result_dirs(results):
        for path in sorted(root.glob("*.json")):
            record = read_json(path)
            record["_source_priority"] = _source_priority(root)
            record["_source_path"] = str(path)
            records.append(record)
    if not records:
        roots = ", ".join(str(root) for root in _result_dirs(results))
        raise ValueError(f"no JSON result records found under {roots}")
    frame = pd.DataFrame.from_records(records)
    assert_required_result_fields(frame)
    if deduplicate_cell_ids and "cell_id" in frame.columns:
        frame = (
            frame.sort_values(["cell_id", "_source_priority", "_source_path"])
            .drop_duplicates(subset=["cell_id"], keep="last")
            .reset_index(drop=True)
        )
    return frame.drop(columns=["_source_priority", "_source_path"], errors="ignore")


def aggregate_results(
    results: ResultRoots,
    *,
    output: str | Path,
    tau_grid: list[float] | None = None,
    group_columns: list[str] | None = None,
    min_slice_n: int = 50,
    exclude_bbse_failures: bool = True,
) -> pd.DataFrame:
    frame = load_records_from_results(results)
    groupby = group_columns or _default_group_columns(frame)
    assert_no_architecture_pooling(frame, groupby=groupby)
    assert_worst_slice_min_n(frame, min_slice_n=min_slice_n)
    bbse_exclusion_reasons: dict[str, int] = {}
    if exclude_bbse_failures:
        frame, bbse_exclusion_reasons = filter_bbse_failures_for_primary(frame)
        if frame.empty:
            raise ValueError("all records were excluded by bbse_failure_flag")
    rows: list[dict] = []
    tau_values = tau_grid or [0.01, 0.02, 0.05]
    for keys, group in frame.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groupby, keys, strict=True))
        row["seed_count"] = int(group["seed"].nunique())
        row["cov_mean"] = float(group["cov"].mean())
        row["signed_gap_mean"] = float(group["signed_gap"].mean())
        row["signed_gap_sd"] = float(group["signed_gap"].std(ddof=0))
        row["mean_set_size"] = float(group["mean_set_size"].mean())
        row["realized_c2st_auc_mean"] = float(group["realized_c2st_auc"].mean())
        row["bbse_excluded_count"] = int(sum(bbse_exclusion_reasons.values()))
        row["bbse_exclusion_reasons"] = ";".join(
            f"{reason}:{count}" for reason, count in bbse_exclusion_reasons.items()
        )
        for tau in tau_values:
            vr = violation_rate(
                group["cov"].to_numpy(dtype=float), alpha=float(row["alpha"]), tau=float(tau)
            )
            suffix = str(tau).replace(".", "p")
            row[f"vr_{suffix}"] = vr["vr_tau"]
            row[f"vr_{suffix}_ci_lo"] = vr["vr_ci_lo"]
            row[f"vr_{suffix}_ci_hi"] = vr["vr_ci_hi"]
        rows.append(row)
    aggregate = pd.DataFrame(rows).sort_values(groupby).reset_index(drop=True)
    target = Path(output)
    ensure_dir(target.parent)
    aggregate.to_csv(target, index=False)
    return aggregate
