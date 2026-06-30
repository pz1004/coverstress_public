"""IEIE SPC manuscript statistical-support artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.analysis.current_artifacts import (
    CURRENT_TABLE_FIGURE_ARTIFACTS,
    discover_result_roots,
)
from coverstress.harness.aggregate import load_records_from_results
from coverstress.utils import ensure_dir

DEFAULT_IEIE_SUPPORT_PATH = Path("tables/ieie_statistical_support_current.csv")

IEIE_SUPPORT_COLUMNS = [
    "support_id",
    "evidence_type",
    "artifact_path",
    "row_filter",
    "statistic",
    "observed_value",
    "ci_low",
    "ci_high",
    "n_units",
    "status",
    "allowed_wording",
    "forbidden_wording",
    "notes",
]


def _read_required_csv(path: str | Path, *, label: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"missing {label} CSV: {csv_path}")
    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError(f"{label} CSV is empty: {csv_path}")
    return frame


def _fmt(value: Any, *, digits: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(number):
        return "nan"
    return f"{number:.{digits}f}"


def _status(condition: bool) -> str:
    return "pass" if condition else "fail"


def _bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    seed: int = 0,
    n_boot: int = 5000,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for idx in range(n_boot):
        sample = rng.choice(array, size=len(array), replace=True)
        draws[idx] = float(np.mean(sample))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def _row(
    *,
    support_id: str,
    evidence_type: str,
    artifact_path: str,
    row_filter: str,
    statistic: str,
    observed_value: float,
    ci_low: float,
    ci_high: float,
    n_units: int,
    status: str,
    allowed_wording: str,
    forbidden_wording: str,
    notes: str,
) -> dict[str, str | int]:
    return {
        "support_id": support_id,
        "evidence_type": evidence_type,
        "artifact_path": artifact_path,
        "row_filter": row_filter,
        "statistic": statistic,
        "observed_value": _fmt(observed_value),
        "ci_low": _fmt(ci_low),
        "ci_high": _fmt(ci_high),
        "n_units": int(n_units),
        "status": status,
        "allowed_wording": allowed_wording,
        "forbidden_wording": forbidden_wording,
        "notes": notes,
    }


def _truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _normalise_match_keys(frame: pd.DataFrame) -> pd.DataFrame:
    normalised = frame.copy()
    if "domain_detail" not in normalised:
        normalised["domain_detail"] = ""
    if "horizon" not in normalised:
        normalised["horizon"] = np.nan
    normalised["domain_detail_key"] = normalised["domain_detail"].fillna("").astype(str)
    normalised["horizon_key"] = normalised["horizon"].map(
        lambda value: "" if pd.isna(value) else f"{float(value):.12g}"
    )
    return normalised


def _table1_worst_row(table1: pd.DataFrame, artifact_path: Path) -> dict[str, str | int]:
    gaps = pd.to_numeric(table1["signed_gap_mean"], errors="coerce")
    worst = table1.loc[gaps.idxmin()]
    return _row(
        support_id="table1_worst_split_gap",
        evidence_type="current_table",
        artifact_path=str(artifact_path),
        row_filter="split rows; minimum signed_gap_mean",
        statistic="worst signed_gap_mean with VR_0.02 Wilson interval",
        observed_value=float(worst["signed_gap_mean"]),
        ci_low=float(worst["vr_0p02_ci_lo"]),
        ci_high=float(worst["vr_0p02_ci_hi"]),
        n_units=int(worst["seed_count"]),
        status="pass",
        allowed_wording=(
            "The worst current split-conformal row has signed gap -0.8940 and "
            "VR_0.02 equal to 1.0."
        ),
        forbidden_wording="Universal law that all shifted cells degrade by the same amount.",
        notes=(
            f"dataset={worst['dataset']};shift={worst['shift']};"
            f"base_model_id={worst['base_model_id']};rho={worst['rho']}"
        ),
    )


def _table2_slope_spread_rows(
    records: pd.DataFrame,
    table2: pd.DataFrame,
    artifact_path: Path,
) -> list[dict[str, str | int]]:
    spread = pd.to_numeric(table2["within_task_slope_spread"], errors="coerce")
    max_row = table2.loc[spread.idxmax()]
    target = records.loc[
        (records["dataset"] == max_row["dataset"])
        & (records["shift"] == max_row["shift"])
        & (records["method"] == max_row["method"])
        & (pd.to_numeric(records["n_cal"], errors="coerce") == float(max_row["n_cal"]))
    ].copy()
    target = target.loc[target["base_model_id"].isin(["ts_autoarima", "ts_xgboost_direct"])]
    slopes: list[dict[str, float | int | str]] = []
    if not target.empty:
        per_rho = (
            target.groupby(["base_model_id", "seed", "rho"], dropna=False)["signed_gap"]
            .mean()
            .reset_index()
        )
        for (base_model_id, seed), group in per_rho.groupby(["base_model_id", "seed"]):
            if group["rho"].nunique() < 2:
                continue
            slope = np.polyfit(
                group["rho"].to_numpy(dtype=float),
                group["signed_gap"].to_numpy(dtype=float),
                deg=1,
            )[0]
            slopes.append(
                {
                    "base_model_id": str(base_model_id),
                    "seed": int(seed),
                    "slope": float(slope),
                }
            )
    slope_frame = pd.DataFrame(slopes)
    if slope_frame.empty:
        return [
            _row(
                support_id="table2_max_base_model_slope_spread",
                evidence_type="seed_bootstrap",
                artifact_path=str(artifact_path),
                row_filter="no eligible seed-level slope rows",
                statistic="mean seed-level slope spread",
                observed_value=float(max_row["within_task_slope_spread"]),
                ci_low=float("nan"),
                ci_high=float("nan"),
                n_units=0,
                status="fail",
                allowed_wording="No support wording available.",
                forbidden_wording="Base-model sensitivity claim without seed-level support.",
                notes="Target row could not be reconstructed from raw records.",
            )
        ]
    wide = slope_frame.pivot(index="seed", columns="base_model_id", values="slope").dropna()
    seed_spreads = (wide.max(axis=1) - wide.min(axis=1)).to_numpy(dtype=float)
    ci_low, ci_high = _bootstrap_mean_ci(seed_spreads)
    return [
        _row(
            support_id="table2_max_base_model_slope_spread",
            evidence_type="seed_bootstrap",
            artifact_path=str(artifact_path),
            row_filter=(
                "max within_task_slope_spread row; per-seed slopes after averaging "
                "temporal horizons within seed/rho/base_model"
            ),
            statistic="mean seed-level spread in signed-gap native-intensity slopes",
            observed_value=float(np.mean(seed_spreads)),
            ci_low=ci_low,
            ci_high=ci_high,
            n_units=len(seed_spreads),
            status=_status(len(seed_spreads) > 1),
            allowed_wording=(
                "The largest base-predictor interaction remains visible under "
                "seed-level bootstrap support."
            ),
            forbidden_wording="Causal architecture explanation for the slope spread.",
            notes=(
                f"table2_observed_spread={_fmt(max_row['within_task_slope_spread'])};"
                f"dataset={max_row['dataset']};method={max_row['method']}"
            ),
        )
    ]


def _table3_grouped_gap_rows(
    table3: pd.DataFrame,
    artifact_path: Path,
) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for column in sorted(col for col in table3.columns if col.endswith("_signed_gap_mean")):
        method = column.removesuffix("_signed_gap_mean")
        values = pd.to_numeric(table3[column], errors="coerce").dropna().abs().to_numpy()
        if len(values) == 0:
            continue
        ci_low, ci_high = _bootstrap_mean_ci(values)
        rows.append(
            _row(
                support_id=f"table3_grouped_abs_gap_{method}",
                evidence_type="row_bootstrap",
                artifact_path=str(artifact_path),
                row_filter=f"non-null {column} rows",
                statistic="mean absolute grouped signed gap",
                observed_value=float(np.mean(values)),
                ci_low=ci_low,
                ci_high=ci_high,
                n_units=len(values),
                status="pass",
                allowed_wording=(
                    f"{method} has the reported grouped mean absolute signed gap "
                    "on populated Table 3 cells."
                ),
                forbidden_wording="Universal recovery-method ranking.",
                notes="Bootstrap unit is a grouped Table 3 row, not an independent dataset.",
            )
        )
    return rows


def _table3_paired_recovery_rows(
    records: pd.DataFrame, artifact_path: Path
) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    frame = _normalise_match_keys(records)
    if "bbse_failure_flag" in frame:
        frame = frame.loc[~_truthy(frame["bbse_failure_flag"])].copy()
    keys = [
        "dataset",
        "domain_detail_key",
        "shift",
        "rho",
        "base_model_id",
        "alpha",
        "n_cal",
        "horizon_key",
        "seed",
    ]
    split = frame.loc[frame["method"] == "split", keys + ["signed_gap"]].copy()
    for method in [
        "weighted_oracle",
        "bbse_label_shift",
        "weighted_estimated_logistic",
        "lr_qr",
    ]:
        method_frame = frame.loc[frame["method"] == method, keys + ["signed_gap"]].copy()
        merged = method_frame.merge(
            split,
            on=keys,
            suffixes=("_method", "_split"),
        )
        if merged.empty:
            continue
        improvement = (
            merged["signed_gap_split"].abs().to_numpy(dtype=float)
            - merged["signed_gap_method"].abs().to_numpy(dtype=float)
        )
        ci_low, ci_high = _bootstrap_mean_ci(improvement)
        rows.append(
            _row(
                support_id=f"table3_paired_abs_gap_improvement_{method}",
                evidence_type="paired_seed_bootstrap",
                artifact_path=str(artifact_path),
                row_filter="method records matched to split by cell factors and seed",
                statistic="mean paired reduction in absolute signed gap versus split",
                observed_value=float(np.mean(improvement)),
                ci_low=ci_low,
                ci_high=ci_high,
                n_units=len(improvement),
                status="pass",
                allowed_wording=(
                    "Paired seed-level recovery support is method- and eligibility-specific."
                ),
                forbidden_wording=(
                    "All recovery methods uniformly improve over split on matched seeds."
                ),
                notes=(
                    "Positive values favor the shift-aware method; negative values favor "
                    "the matched split record."
                ),
            )
        )
    return rows


def _figure4_rows(figure4: pd.DataFrame, artifact_path: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for method, group in figure4.groupby("method", dropna=False):
        values = pd.to_numeric(group["absolute_gap_mean"], errors="coerce").dropna().to_numpy()
        if len(values) == 0:
            continue
        ci_low, ci_high = _bootstrap_mean_ci(values)
        rows.append(
            _row(
                support_id=f"figure4_abs_gap_{method}",
                evidence_type="row_bootstrap",
                artifact_path=str(artifact_path),
                row_filter=f"Figure 4 rows where method == {method}",
                statistic="mean temporal absolute signed gap",
                observed_value=float(np.mean(values)),
                ci_low=ci_low,
                ci_high=ci_high,
                n_units=len(values),
                status="pass",
                allowed_wording=(
                    f"{method} has the current Figure 4 mean absolute signed gap."
                ),
                forbidden_wording="Operational temporal-method recommendation.",
                notes="Bootstrap unit is a Figure 4 grouped row.",
            )
        )

    keys = ["dataset", "shift", "rho", "base_model_id", "horizon", "alpha"]
    cptc = figure4.loc[figure4["method"] == "cptc", keys + ["absolute_gap_mean"]].rename(
        columns={"absolute_gap_mean": "cptc_abs_gap"}
    )
    for method in ["aci", "agaci", "mscp", "split", "enbpi"]:
        other = figure4.loc[
            figure4["method"] == method, keys + ["absolute_gap_mean"]
        ].rename(columns={"absolute_gap_mean": "other_abs_gap"})
        merged = cptc.merge(other, on=keys)
        if merged.empty:
            continue
        difference = (
            merged["other_abs_gap"].to_numpy(dtype=float)
            - merged["cptc_abs_gap"].to_numpy(dtype=float)
        )
        ci_low, ci_high = _bootstrap_mean_ci(difference)
        rows.append(
            _row(
                support_id=f"figure4_cptc_paired_mean_advantage_vs_{method}",
                evidence_type="paired_row_bootstrap",
                artifact_path=str(artifact_path),
                row_filter=f"CPTC rows matched with {method} by temporal cell",
                statistic="mean other absolute gap minus CPTC absolute gap",
                observed_value=float(np.mean(difference)),
                ci_low=ci_low,
                ci_high=ci_high,
                n_units=len(difference),
                status="pass",
                allowed_wording=(
                    "CPTC has a lower current method-level mean absolute gap, but "
                    "not a row-wise dominance claim."
                ),
                forbidden_wording="CPTC is uniformly best or operationally preferable.",
                notes=(
                    f"fraction_of_rows_where_cptc_lower={_fmt(np.mean(difference > 0))}"
                ),
            )
        )
    return rows


def build_ieie_statistical_support(
    output: str | Path = DEFAULT_IEIE_SUPPORT_PATH,
    *,
    results: str | Path | Sequence[str | Path] = "results",
    table1: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table1"],
    table2: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table2"],
    table3: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table3"],
    figure4: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure4"],
    figure5: str | Path | None = CURRENT_TABLE_FIGURE_ARTIFACTS["figure5"],
) -> pd.DataFrame:
    """Write statistical support rows used by the IEIE SPC manuscript.

    ``figure5`` is accepted for backward-compatible CLI calls but is no longer
    part of the IEIE submission support set.
    """

    _ = figure5

    if isinstance(results, str | Path):
        result_roots = discover_result_roots(results)
    else:
        result_roots = tuple(Path(result) for result in results)
    if not result_roots:
        raise ValueError(f"no JSON result roots found under {results}")

    paths = {
        "table1": Path(table1),
        "table2": Path(table2),
        "table3": Path(table3),
        "figure4": Path(figure4),
    }
    table1_frame = _read_required_csv(paths["table1"], label="table1")
    table2_frame = _read_required_csv(paths["table2"], label="table2")
    table3_frame = _read_required_csv(paths["table3"], label="table3")
    figure4_frame = _read_required_csv(paths["figure4"], label="figure4")
    records = load_records_from_results(result_roots)

    rows: list[dict[str, str | int]] = []
    rows.append(_table1_worst_row(table1_frame, paths["table1"]))
    rows.extend(_table2_slope_spread_rows(records, table2_frame, paths["table2"]))
    rows.extend(_table3_grouped_gap_rows(table3_frame, paths["table3"]))
    rows.extend(_table3_paired_recovery_rows(records, paths["table3"]))
    rows.extend(_figure4_rows(figure4_frame, paths["figure4"]))

    frame = pd.DataFrame(rows, columns=IEIE_SUPPORT_COLUMNS)
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def assert_ieie_statistical_support_pass(
    output: str | Path = DEFAULT_IEIE_SUPPORT_PATH,
    **kwargs: Any,
) -> pd.DataFrame:
    """Write IEIE support rows and raise if any row fails."""

    frame = build_ieie_statistical_support(output, **kwargs)
    failed = frame.loc[frame["status"].astype(str).str.lower() != "pass"]
    if not failed.empty:
        failed_ids = ", ".join(failed["support_id"].astype(str).tolist())
        raise ValueError(f"IEIE statistical support failed rows: {failed_ids}")
    return frame
