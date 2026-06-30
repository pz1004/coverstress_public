"""Build conservative manuscript-facing summaries from current artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.current_artifacts import CURRENT_TABLE_FIGURE_ARTIFACTS
from coverstress.utils import ensure_dir

DEFAULT_MANUSCRIPT_SUMMARY_PATH = Path("manuscript_summary.md")

_RELEASE_QA_ONLY_BLOCKER_PREFIXES = (
    "clean_rebuild:",
    "clean_machine_evidence:",
    "clean_machine_source_manifest:",
    "implementation_checklist:failed_rows",
)


def _read_required_csv(path: str | Path, *, label: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"missing {label} CSV: {csv_path}")
    frame = pd.read_csv(csv_path)
    if frame.empty:
        raise ValueError(f"{label} CSV is empty: {csv_path}")
    return frame


def _truthy_series(series: pd.Series) -> pd.Series:
    return series.map(lambda value: str(value).strip().lower() in {"true", "1", "yes", "pass"})


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _fmt_float(value: Any, *, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if pd.isna(number):
        return "nan"
    return f"{number:.{digits}f}"


def _fmt_cell(value: Any) -> str:
    if pd.isna(value):
        return "NA"
    return str(value)


def _release_qa_only_blockers(blockers: list[str]) -> bool:
    if not blockers:
        return False
    return all(
        any(blocker.startswith(prefix) for prefix in _RELEASE_QA_ONLY_BLOCKER_PREFIXES)
        for blocker in blockers
    )


def _artifact_count_lines(manifest: pd.DataFrame | None, paths: dict[str, Path]) -> list[str]:
    lines: list[str] = []
    if manifest is not None and {"artifact_key", "row_count"}.issubset(manifest.columns):
        for _, row in manifest.sort_values("artifact_key").iterrows():
            key = str(row["artifact_key"])
            path = str(row.get("path", paths.get(key, "")))
            lines.append(f"- {key}: {int(row['row_count'])} rows from `{path}`.")
        return lines
    for key, path in sorted(paths.items()):
        lines.append(f"- {key}: {len(_read_required_csv(path, label=key))} rows from `{path}`.")
    return lines


def _table1_readback(table1: pd.DataFrame) -> str:
    gaps = _numeric(table1, "signed_gap_mean")
    worst_idx = gaps.idxmin()
    worst = table1.loc[worst_idx]
    datasets = int(table1["dataset"].nunique()) if "dataset" in table1 else 0
    shifts = int(table1["shift"].nunique()) if "shift" in table1 else 0
    min_gap = float(gaps.min())
    max_gap = float(gaps.max())
    vr = _numeric(table1, "vr_0p02")
    vr_mean = float(vr.mean()) if not vr.empty else float("nan")
    return (
        f"- Table 1 has {len(table1)} split-only rows over {datasets} dataset(s) "
        f"and {shifts} shift type(s). Mean signed gaps range from {_fmt_float(min_gap)} "
        f"to {_fmt_float(max_gap)}. The most negative mean gap is "
        f"{_fmt_float(worst.get('signed_gap_mean'))} for dataset="
        f"{_fmt_cell(worst.get('dataset'))}, shift={_fmt_cell(worst.get('shift'))}, "
        f"rho={_fmt_cell(worst.get('rho'))}, base_model={_fmt_cell(worst.get('base_model_id'))}. "
        f"The mean VR_0.02 across rows is {_fmt_float(vr_mean)}."
    )


def _table2_readback(table2: pd.DataFrame) -> str:
    slope = _numeric(table2, "signed_gap_vs_native_slope")
    spread = _numeric(table2, "within_task_slope_spread")
    methods = sorted(table2["method"].dropna().astype(str).unique()) if "method" in table2 else []
    base_models = int(table2["base_model_id"].nunique()) if "base_model_id" in table2 else 0
    return (
        f"- Table 2 has {len(table2)} base-model/method sensitivity rows for "
        f"{base_models} base model(s). Methods represented: {', '.join(methods) or 'none'}. "
        f"Signed-gap native-slope values range from {_fmt_float(slope.min())} "
        f"to {_fmt_float(slope.max())}; the maximum within-task slope spread is "
        f"{_fmt_float(spread.max())}."
    )


def _table3_readback(table3: pd.DataFrame) -> str:
    gap_columns = [column for column in table3.columns if column.endswith("_signed_gap_mean")]
    method_gaps: list[tuple[str, float]] = []
    for column in gap_columns:
        values = pd.to_numeric(table3[column], errors="coerce").dropna()
        if values.empty:
            continue
        method = column.removesuffix("_signed_gap_mean")
        method_gaps.append((method, float(values.abs().mean())))
    method_gaps.sort(key=lambda item: item[1])
    best = method_gaps[0] if method_gaps else ("none", float("nan"))
    bbse_excluded = int(
        pd.to_numeric(table3.get("bbse_excluded_count", 0), errors="coerce")
        .fillna(0)
        .sum()
    )
    ranked = ", ".join(f"{method}={_fmt_float(value)}" for method, value in method_gaps[:4])
    return (
        f"- Table 3 has {len(table3)} recovery-method comparison rows. "
        f"The lowest mean absolute signed gap among populated method columns is "
        f"{best[0]}={_fmt_float(best[1])}. Populated method-gap means: {ranked or 'none'}. "
        f"BBSE excluded-row count across grouped rows is {bbse_excluded}."
    )


def _figure2_readback(figure2: pd.DataFrame) -> str:
    candidate_count = int(_truthy_series(figure2.get("rank_reversal_candidate", pd.Series())).sum())
    supported_count = int(_truthy_series(figure2.get("rank_reversal_supported", pd.Series())).sum())
    methods = sorted(figure2["method"].dropna().astype(str).unique()) if "method" in figure2 else []
    return (
        f"- Figure 2 data has {len(figure2)} rows and {len(methods)} method(s). "
        f"Rank-reversal candidates: {candidate_count}; supported rank reversals: {supported_count}."
    )


def _figure4_readback(figure4: pd.DataFrame) -> str:
    horizon_count = int(figure4["horizon"].dropna().nunique()) if "horizon" in figure4 else 0
    abs_gap = _numeric(figure4, "absolute_gap_mean")
    grouped = (
        figure4.assign(__abs_gap=abs_gap)
        .dropna(subset=["__abs_gap"])
        .groupby("method", dropna=False)["__abs_gap"]
        .mean()
        .sort_values()
    )
    if grouped.empty:
        best = "none"
    else:
        best = f"{grouped.index[0]}={_fmt_float(grouped.iloc[0])}"
    return (
        f"- Figure 4 data has {len(figure4)} temporal rows across {horizon_count} horizon(s). "
        f"The lowest method-level mean absolute gap is {best}."
    )


def _figure5_readback(figure5: pd.DataFrame) -> str:
    n_cal_count = int(figure5["n_cal"].dropna().nunique()) if "n_cal" in figure5 else 0
    slopes = _numeric(figure5, "signed_gap_vs_n_cal_slope").abs()
    max_slope = float(slopes.max()) if not slopes.empty else float("nan")
    datasets = int(figure5["dataset"].nunique()) if "dataset" in figure5 else 0
    return (
        f"- Figure 5 data has {len(figure5)} calibration-size rows over {datasets} dataset(s) "
        f"and {n_cal_count} distinct n_cal value(s). The largest absolute signed-gap "
        f"vs n_cal slope is {_fmt_float(max_slope, digits=6)}."
    )


def _claim_gate_lines(claim_gate: pd.DataFrame) -> list[str]:
    if "passed" not in claim_gate:
        raise ValueError("claim-gate CSV must include a passed column")
    effective_gate = claim_gate
    if "artifact_key" in claim_gate:
        effective_gate = claim_gate.loc[claim_gate["artifact_key"] != "manuscript_summary"].copy()
    passed = _truthy_series(effective_gate["passed"])
    failed = effective_gate.loc[~passed].copy()
    blockers = []
    for _, row in failed.iterrows():
        key = _fmt_cell(row.get("artifact_key"))
        reason = _fmt_cell(row.get("reason"))
        blockers.append(reason if reason.startswith(f"{key}:") else f"{key}:{reason}")
    release_qa_only = _release_qa_only_blockers(blockers)
    if failed.empty:
        status = "pass"
    elif release_qa_only:
        status = "preliminary-results-ready; strict-release-qa-incomplete"
    else:
        status = "blocked"
    lines = [
        f"- Submission claim status: {status}.",
        (
            "- Preliminary result status: current local CSV artifacts are usable as "
            "preliminary manuscript evidence; they are not independently "
            "clean-machine-certified."
            if release_qa_only
            else "- Preliminary result status: blocked by non-release-QA claim-gate failures."
            if not failed.empty
            else "- Preliminary result status: pass."
        ),
        (
            f"- Claim-gate rows excluding this summary: {len(effective_gate)}; "
            f"passing rows: {int(passed.sum())}; "
            f"failing rows: {len(failed)}."
        ),
    ]
    if failed.empty:
        lines.append("- Claim-gate blockers: none.")
        return lines
    lines.append(f"- Claim-gate blockers: {'; '.join(blockers)}.")
    return lines


def build_manuscript_summary(
    output: str | Path = DEFAULT_MANUSCRIPT_SUMMARY_PATH,
    *,
    table1: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table1"],
    table2: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table2"],
    table3: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table3"],
    table_s1: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table_s1"],
    table_a1: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["table_a1"],
    figure2: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure2"],
    figure4: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure4"],
    figure5: str | Path = CURRENT_TABLE_FIGURE_ARTIFACTS["figure5"],
    claim_gate: str | Path = Path("tables/p10_claim_gate_current.csv"),
    manifest: str | Path | None = Path("tables/p10_current_artifacts_manifest.csv"),
) -> Path:
    """Write a conservative Markdown summary of current manuscript artifacts."""

    paths = {
        "table1": Path(table1),
        "table2": Path(table2),
        "table3": Path(table3),
        "table_s1": Path(table_s1),
        "table_a1": Path(table_a1),
        "figure2": Path(figure2),
        "figure4": Path(figure4),
        "figure5": Path(figure5),
    }
    frames = {key: _read_required_csv(path, label=key) for key, path in paths.items()}
    gate = _read_required_csv(claim_gate, label="claim_gate")
    manifest_frame = None
    if manifest is not None and Path(manifest).exists():
        manifest_frame = _read_required_csv(manifest, label="manifest")

    lines: list[str] = [
        "# CoverStress Manuscript Artifact Summary",
        "",
        (
            "This note is generated from current local CSV artifacts backed by the "
            "current-artifact manifest and result-provenance audit. It is preliminary "
            "empirical evidence with local artifact provenance, not independent "
            "external rebuild certification."
        ),
        "",
        "## Submission Status",
        *_claim_gate_lines(gate),
        "",
        "## Current Artifact Counts",
        *_artifact_count_lines(manifest_frame, paths),
        "",
        "## Conservative Empirical Readback",
        _table1_readback(frames["table1"]),
        _table2_readback(frames["table2"]),
        _table3_readback(frames["table3"]),
        _figure2_readback(frames["figure2"]),
        _figure4_readback(frames["figure4"]),
        _figure5_readback(frames["figure5"]),
        "",
        "## Claim Boundary",
        (
            "- The current summary may support preliminary manuscript results only "
            "when each result sentence is traceable to an artifact path, row filter, "
            "and statistic."
        ),
        (
            "- Clean-machine-only release-QA blockers do not invalidate the preliminary "
            "artifact readback, but they do prevent full-release certification."
        ),
        (
            "- Do not describe the package as independently clean-machine-certified "
            "or full-release-ready while strict release QA blockers remain."
        ),
        (
            "- Refresh the prior-art sweep, provenance checks, and final prose before "
            "submission."
        ),
    ]
    target = Path(output)
    ensure_dir(target.parent)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


__all__ = [
    "DEFAULT_MANUSCRIPT_SUMMARY_PATH",
    "build_manuscript_summary",
]
