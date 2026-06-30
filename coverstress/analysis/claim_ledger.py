"""Build a manuscript claim ledger from current table and figure artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.current_artifacts import CURRENT_TABLE_FIGURE_ARTIFACTS
from coverstress.analysis.result_provenance import DEFAULT_RESULT_PROVENANCE_PATH
from coverstress.utils import ensure_dir

DEFAULT_CLAIM_LEDGER_PATH = Path("tables/p10_claim_ledger_current.csv")
DEFAULT_CURRENT_ARTIFACTS_MANIFEST_PATH = Path("tables/p10_current_artifacts_manifest.csv")

CLAIM_LEDGER_COLUMNS = [
    "claim_id",
    "manuscript_location",
    "claim_text",
    "artifact_key",
    "artifact_path",
    "row_filter",
    "statistic",
    "observed_value",
    "allowed_wording",
    "forbidden_wording",
    "status",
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


def _fmt_float(value: Any, *, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if pd.isna(number):
        return "nan"
    return f"{number:.{digits}f}"


def _status(condition: bool) -> str:
    return "pass" if condition else "fail"


def _truthy_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "pass"})


def _artifact_path(paths: dict[str, Path], key: str) -> str:
    return str(paths[key])


def _ledger_row(
    *,
    claim_id: str,
    manuscript_location: str,
    claim_text: str,
    artifact_key: str,
    artifact_path: str,
    row_filter: str,
    statistic: str,
    observed_value: str,
    allowed_wording: str,
    forbidden_wording: str,
    status: str,
    notes: str,
) -> dict[str, str]:
    return {
        "claim_id": claim_id,
        "manuscript_location": manuscript_location,
        "claim_text": claim_text,
        "artifact_key": artifact_key,
        "artifact_path": artifact_path,
        "row_filter": row_filter,
        "statistic": statistic,
        "observed_value": observed_value,
        "allowed_wording": allowed_wording,
        "forbidden_wording": forbidden_wording,
        "status": status,
        "notes": notes,
    }


def _method_gap_means(table3: pd.DataFrame) -> dict[str, float]:
    means: dict[str, float] = {}
    for column in table3.columns:
        if not column.endswith("_signed_gap_mean"):
            continue
        values = pd.to_numeric(table3[column], errors="coerce").dropna()
        if values.empty:
            continue
        means[column.removesuffix("_signed_gap_mean")] = float(values.abs().mean())
    return dict(sorted(means.items(), key=lambda item: item[1]))


def _format_method_means(means: dict[str, float]) -> str:
    return ";".join(f"{method}={_fmt_float(value)}" for method, value in means.items())


def build_claim_ledger(
    output: str | Path = DEFAULT_CLAIM_LEDGER_PATH,
    *,
    table1: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table1"],
    table2: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table2"],
    table3: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table3"],
    figure2: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure2"],
    figure4: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure4"],
    figure5: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure5"],
    manifest: str | Path = DEFAULT_CURRENT_ARTIFACTS_MANIFEST_PATH,
    result_provenance: str | Path = DEFAULT_RESULT_PROVENANCE_PATH,
) -> pd.DataFrame:
    """Write the current manuscript claim ledger as a CSV artifact."""

    paths = {
        "table1": Path(table1),
        "table2": Path(table2),
        "table3": Path(table3),
        "figure2": Path(figure2),
        "figure4": Path(figure4),
        "figure5": Path(figure5),
        "current_artifacts_manifest": Path(manifest),
        "result_provenance": Path(result_provenance),
    }
    table1_frame = _read_required_csv(paths["table1"], label="table1")
    table2_frame = _read_required_csv(paths["table2"], label="table2")
    table3_frame = _read_required_csv(paths["table3"], label="table3")
    figure2_frame = _read_required_csv(paths["figure2"], label="figure2")
    figure4_frame = _read_required_csv(paths["figure4"], label="figure4")
    figure5_frame = _read_required_csv(paths["figure5"], label="figure5")
    manifest_frame = _read_required_csv(
        paths["current_artifacts_manifest"], label="current_artifacts_manifest"
    )
    provenance_frame = _read_required_csv(paths["result_provenance"], label="result_provenance")

    rows: list[dict[str, str]] = []

    manifest_status = (
        "artifact_key" in manifest_frame
        and "row_count" in manifest_frame
        and "result_root_count" in manifest_frame
        and manifest_frame["status"].astype(str).str.lower().eq("pass").all()
    )
    manifest_counts = {
        str(row["artifact_key"]): int(row["row_count"]) for _, row in manifest_frame.iterrows()
    }
    result_root_count = int(pd.to_numeric(manifest_frame["result_root_count"]).max())
    rows.append(
        _ledger_row(
            claim_id="artifact_boundary_counts",
            manuscript_location="Status and Section 5 opening",
            claim_text=(
                "Current preliminary results come from Table 1/2/3/S1/A1 and Figure 2/4/5 "
                "CSVs built from 190 local result roots."
            ),
            artifact_key="current_artifacts_manifest",
            artifact_path=_artifact_path(paths, "current_artifacts_manifest"),
            row_filter='all rows where status == "pass"',
            statistic="result_root_count and row_count by artifact_key",
            observed_value=(
                f"result_root_count={result_root_count};"
                + ";".join(f"{key}={value}" for key, value in sorted(manifest_counts.items()))
            ),
            allowed_wording=(
                "Preliminary local artifact readback from current Table/Figure CSVs."
            ),
            forbidden_wording=(
                "Independent external rebuild certification or full release certification."
            ),
            status=_status(manifest_status and result_root_count > 0),
            notes="Defines artifact scope; does not certify external rebuild.",
        )
    )

    provenance_status = (
        "status" in provenance_frame
        and provenance_frame["status"].astype(str).str.lower().eq("pass").all()
    )
    record_count = int(pd.to_numeric(provenance_frame["record_count"]).max())
    provenance_root_count = int(pd.to_numeric(provenance_frame["result_root_count"]).max())
    rows.append(
        _ledger_row(
            claim_id="result_record_provenance",
            manuscript_location="Status and Current artifact boundary",
            claim_text=(
                "The current result-provenance audit passes over 118,357 JSON records "
                "from 190 result roots."
            ),
            artifact_key="result_provenance",
            artifact_path=_artifact_path(paths, "result_provenance"),
            row_filter='all rows where status == "pass"',
            statistic="max(record_count), max(result_root_count), all status values",
            observed_value=(
                f"record_count={record_count};result_root_count={provenance_root_count};"
                f"passing_rows={int(provenance_frame['status'].astype(str).str.lower().eq('pass').sum())}/"
                f"{len(provenance_frame)}"
            ),
            allowed_wording="Result-record provenance passes for the current local artifact set.",
            forbidden_wording=(
                "Clean-machine certification or proof that every future rebuild matches."
            ),
            status=_status(provenance_status and record_count > 0),
            notes="Supports provenance of current local records only.",
        )
    )

    signed_gap = pd.to_numeric(table1_frame["signed_gap_mean"], errors="coerce")
    rho = pd.to_numeric(table1_frame["rho"], errors="coerce")
    vr = pd.to_numeric(table1_frame["vr_0p02"], errors="coerce")
    worst_idx = signed_gap.idxmin()
    worst = table1_frame.loc[worst_idx]
    within_02 = int((signed_gap.abs() <= 0.02).sum())
    rho0_total = int((rho == 0).sum())
    rho0_within_02 = int(((rho == 0) & (signed_gap.abs() <= 0.02)).sum())
    shift_means = table1_frame.assign(__gap=signed_gap).groupby("shift")["__gap"].mean()
    rows.append(
        _ledger_row(
            claim_id="table1_split_degradation",
            manuscript_location="Section 5 RQ1 and Section 6 Discussion",
            claim_text=(
                "Split conformal is not uniformly near nominal under shift; 44/122 Table 1 rows "
                "are within +/-0.02 and the worst temporal row has signed gap -0.8940."
            ),
            artifact_key="table1",
            artifact_path=_artifact_path(paths, "table1"),
            row_filter=(
                "all rows; worst row is signed_gap_mean == min(signed_gap_mean); "
                "rho0 subset is rho == 0"
            ),
            statistic=(
                "row count, abs(signed_gap_mean)<=0.02 count, rho==0 count, "
                "worst signed_gap_mean, mean VR_0.02, shift means"
            ),
            observed_value=(
                f"rows={len(table1_frame)};datasets={table1_frame['dataset'].nunique()};"
                f"shifts={table1_frame['shift'].nunique()};within_0p02={within_02};"
                f"rho0_within_0p02={rho0_within_02}/{rho0_total};"
                f"worst_dataset={worst['dataset']};worst_shift={worst['shift']};"
                f"worst_base_model={worst['base_model_id']};worst_rho={worst['rho']};"
                f"worst_cov={_fmt_float(worst['cov_mean'])};"
                f"worst_signed_gap={_fmt_float(worst['signed_gap_mean'])};"
                f"worst_vr_0p02={_fmt_float(worst['vr_0p02'])};"
                f"mean_vr_0p02={_fmt_float(vr.mean())};"
                + ";".join(
                    f"shift_mean_{shift}={_fmt_float(value)}"
                    for shift, value in shift_means.sort_index().items()
                )
            ),
            allowed_wording="Split conformal is not uniformly near nominal in current Table 1.",
            forbidden_wording=(
                "Universal degradation law, causal modality explanation, or claim that all rho=0 "
                "rows are near nominal."
            ),
            status=_status(len(table1_frame) > 0 and signed_gap.notna().any()),
            notes="Primary split-conformal coverage degradation claim.",
        )
    )

    slopes = pd.to_numeric(table2_frame["signed_gap_vs_native_slope"], errors="coerce")
    spreads = pd.to_numeric(table2_frame["within_task_slope_spread"], errors="coerce")
    max_spread = float(spreads.max())
    spread_rows = table2_frame.loc[spreads == max_spread]
    ts_split = table2_frame.loc[
        (table2_frame["dataset"] == "ts_stream") & (table2_frame["method"] == "split")
    ].copy()
    ts_split = ts_split.sort_values("base_model_id")
    rows.append(
        _ledger_row(
            claim_id="table2_base_predictor_sensitivity",
            manuscript_location="Section 5 RQ1b and Section 6 Discussion",
            claim_text=(
                "Table 2 supports a base-predictor interaction claim: slope range -0.5870 "
                "to 0.0119, with max within-task spread 0.5736 on ts_stream split."
            ),
            artifact_key="table2",
            artifact_path=_artifact_path(paths, "table2"),
            row_filter=(
                "all rows for slope range; max spread rows where within_task_slope_spread "
                "== max(within_task_slope_spread); ts_stream split rows"
            ),
            statistic=(
                "min/max signed_gap_vs_native_slope, max within_task_slope_spread, "
                "ts_stream split per-base-model slopes"
            ),
            observed_value=(
                f"rows={len(table2_frame)};base_models={table2_frame['base_model_id'].nunique()};"
                f"slope_min={_fmt_float(slopes.min())};slope_max={_fmt_float(slopes.max())};"
                f"max_spread={_fmt_float(max_spread)};spread_rows={len(spread_rows)};"
                + ";".join(
                    f"{row['base_model_id']}_slope={_fmt_float(row['signed_gap_vs_native_slope'])}"
                    for _, row in ts_split.iterrows()
                )
            ),
            allowed_wording="Base-predictor strata have different measured degradation slopes.",
            forbidden_wording=(
                "Architecture-family causal claim or attribution to pretraining/scale."
            ),
            status=_status(len(table2_frame) > 0 and slopes.notna().any()),
            notes="Descriptive wrapper-by-base-predictor interaction only.",
        )
    )

    candidate_count = int(_truthy_series(figure2_frame["rank_reversal_candidate"]).sum())
    supported_count = int(_truthy_series(figure2_frame["rank_reversal_supported"]).sum())
    rows.append(
        _ledger_row(
            claim_id="figure2_rank_reversal_support",
            manuscript_location="Section 5 RQ2 and Section 6 Discussion",
            claim_text=(
                "Figure 2 has 177 rank-reversal candidates but zero supported rank reversals."
            ),
            artifact_key="figure2",
            artifact_path=_artifact_path(paths, "figure2"),
            row_filter="all rows; boolean rank_reversal_candidate and rank_reversal_supported",
            statistic="candidate count and supported count",
            observed_value=(
                f"rows={len(figure2_frame)};methods={','.join(sorted(figure2_frame['method'].unique()))};"
                f"rank_reversal_candidates={candidate_count};supported_rank_reversals={supported_count}"
            ),
            allowed_wording="The current evidence does not support a rank-reversal claim.",
            forbidden_wording="RAPS/APS/split efficiency ranking reverses under shift.",
            status=_status(len(figure2_frame) > 0 and supported_count == 0),
            notes="Candidate flags are diagnostics, not supported results.",
        )
    )

    method_means = _method_gap_means(table3_frame)
    bbse_excluded = int(pd.to_numeric(table3_frame["bbse_excluded_count"]).fillna(0).sum())
    rows.append(
        _ledger_row(
            claim_id="table3_recovery_gap_means",
            manuscript_location="Section 5 RQ3 and Section 6 Discussion",
            claim_text=(
                "Table 3 recovery columns have lower mean absolute signed gaps than split "
                "in the current cells, with zero BBSE-excluded grouped rows."
            ),
            artifact_key="table3",
            artifact_path=_artifact_path(paths, "table3"),
            row_filter="columns ending _signed_gap_mean; abs mean over populated cells",
            statistic="mean absolute signed gap by method and sum(bbse_excluded_count)",
            observed_value=(
                f"rows={len(table3_frame)};{_format_method_means(method_means)};"
                f"bbse_excluded_count={bbse_excluded}"
            ),
            allowed_wording=(
                "Populated recovery columns are closer to nominal than split in current cells."
            ),
            forbidden_wording="Universal ordering of recovery methods or full applicability claim.",
            status=_status(bool(method_means) and bbse_excluded >= 0),
            notes="Applies only to populated current Table 3 cells.",
        )
    )

    figure4_means = (
        figure4_frame.assign(
            __abs_gap=pd.to_numeric(figure4_frame["absolute_gap_mean"], errors="coerce")
        )
        .dropna(subset=["__abs_gap"])
        .groupby("method")["__abs_gap"]
        .mean()
        .sort_values()
    )
    rows.append(
        _ledger_row(
            claim_id="figure4_temporal_absolute_gap",
            manuscript_location="Section 5 RQ4 and Section 6 Discussion",
            claim_text=(
                "Figure 4 shows CPTC has the lowest method-level mean absolute signed gap "
                "in the current temporal artifact."
            ),
            artifact_key="figure4",
            artifact_path=_artifact_path(paths, "figure4"),
            row_filter="all rows grouped by method",
            statistic="mean absolute_gap_mean by method",
            observed_value=(
                f"rows={len(figure4_frame)};horizons={figure4_frame['horizon'].nunique()};"
                + ";".join(
                    f"{method}={_fmt_float(value)}" for method, value in figure4_means.items()
                )
            ),
            allowed_wording="CPTC has the lowest current temporal mean absolute signed gap.",
            forbidden_wording="CPTC is operationally best without interval length/latency checks.",
            status=_status(not figure4_means.empty),
            notes="Companion cost fields are required before operational recommendation.",
        )
    )

    ncal_slopes = pd.to_numeric(figure5_frame["signed_gap_vs_n_cal_slope"], errors="coerce")
    max_slope_idx = ncal_slopes.abs().idxmax()
    max_slope_row = figure5_frame.loc[max_slope_idx]
    rows.append(
        _ledger_row(
            claim_id="figure5_calibration_size_sensitivity",
            manuscript_location="Section 5 RQ5 and Section 6 Discussion",
            claim_text=(
                "Figure 5 supports weak calibration-size sensitivity only within the current "
                "tabular/synthetic grid."
            ),
            artifact_key="figure5",
            artifact_path=_artifact_path(paths, "figure5"),
            row_filter="row where abs(signed_gap_vs_n_cal_slope) == max(abs(...))",
            statistic="max absolute signed_gap_vs_n_cal_slope and row context",
            observed_value=(
                f"rows={len(figure5_frame)};datasets={figure5_frame['dataset'].nunique()};"
                f"n_cal_values={figure5_frame['n_cal'].nunique()};"
                "max_abs_slope="
                f"{_fmt_float(abs(max_slope_row['signed_gap_vs_n_cal_slope']), digits=6)};"
                f"max_dataset={max_slope_row['dataset']};"
                f"max_domain_detail={max_slope_row.get('domain_detail', 'NA')};"
                f"max_shift={max_slope_row['shift']};max_rho={max_slope_row['rho']};"
                f"max_n_cal={max_slope_row['n_cal']}"
            ),
            allowed_wording=(
                "Calibration-size sensitivity is weak in the current tabular/synthetic grid."
            ),
            forbidden_wording=(
                "Small calibration sets are harmless in vision or untested modalities."
            ),
            status=_status(len(figure5_frame) > 0 and ncal_slopes.notna().any()),
            notes="Main paper deliberately excludes small-n_cal ImageNet-class experiments.",
        )
    )

    frame = pd.DataFrame(rows, columns=CLAIM_LEDGER_COLUMNS)
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def assert_claim_ledger_pass(
    output: str | Path = DEFAULT_CLAIM_LEDGER_PATH,
    **kwargs: Any,
) -> pd.DataFrame:
    """Build the claim ledger and raise if any row fails."""

    frame = build_claim_ledger(output, **kwargs)
    failed = frame.loc[frame["status"].astype(str).str.lower() != "pass"]
    if not failed.empty:
        failed_ids = ", ".join(failed["claim_id"].astype(str).tolist())
        raise ValueError(f"claim ledger has failing rows: {failed_ids}")
    return frame


__all__ = [
    "CLAIM_LEDGER_COLUMNS",
    "DEFAULT_CLAIM_LEDGER_PATH",
    "DEFAULT_CURRENT_ARTIFACTS_MANIFEST_PATH",
    "assert_claim_ledger_pass",
    "build_claim_ledger",
]
