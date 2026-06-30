"""Audit manuscript prose for unsupported empirical claims."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.utils import ensure_dir

DEFAULT_MANUSCRIPT_DRAFT_PATH = Path("coverstress_paper_draft.md")
DEFAULT_MANUSCRIPT_CLAIM_AUDIT_PATH = Path(
    "tables/p10_manuscript_claim_audit_current.csv"
)
DEFAULT_MANUSCRIPT_CLAIM_GATE_PATH = Path("tables/p10_claim_gate_current.csv")

_TBD_MARKER = "[TBD]"
_BLOCKED_MARKERS = (
    "full tmlr submission is blocked",
    "submission is blocked",
    "full submission is blocked",
)
_HYPOTHESIS_MARKERS = (
    "hypotheses, not findings",
    "not findings",
    "planned claims, not findings",
)
_LOCAL_READBACK_MARKERS = (
    "local artifact readback",
    "local csv readback",
    "current local readback",
    "current local artifacts",
)
_PRELIMINARY_RESULT_MARKERS = (
    "preliminary empirical results",
    "preliminary local artifact",
    "preliminary results",
    "preliminary manuscript evidence",
)
_PROVENANCE_LIMIT_MARKERS = (
    "not independently clean-machine-certified",
    "local artifact provenance",
    "provenance limits",
    "strict release qa",
    "strict release/full-reproduction",
)
_NOT_SUBMISSION_CLAIM_MARKERS = (
    "not submission claims",
    "not a submission claim",
    "not yet submission claims",
    "not full-submission claims",
)
_UNSUPPORTED_RESULT_PATTERN = re.compile(
    r"\b("
    r"improves?|improved|restores?|maintains?|achieves?|outperforms?|beats?|reaches?"
    r")\b[^.\n]{0,100}\bcoverage\b"
    r"|\bcoverage\b[^.\n]{0,100}\b("
    r"improves?|improved|restores?|maintains?|achieves?|outperforms?|beats?|reaches?"
    r")\b",
    flags=re.IGNORECASE,
)
_ALLOWED_CLAIM_CONTEXT_MARKERS = (
    _TBD_MARKER.lower(),
    "hypothes",
    "pre-register",
    "not findings",
    "not a finding",
    "preliminary",
    "local artifact",
    "current artifact",
    "local readback",
    "planned",
    "deliverable",
    "unless",
    "no prose claim",
    "claim boundary",
    "once tables",
    "populated",
    "?",  # research questions and pre-registered contrasts.
    "does a shift-aware method",
    "method that",  # generic example, not a reported result.
    "measured conditions",
    "fail to improve",
)

_RELEASE_QA_ONLY_BLOCKER_PREFIXES = (
    "clean_rebuild:",
    "clean_machine_evidence:",
    "clean_machine_source_manifest:",
    "implementation_checklist:failed_rows",
)


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _status_is_pass(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"pass", "true", "1", "yes"})


def _claim_gate_blocked(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return True, "claim_gate_missing"
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return True, "claim_gate_unreadable"
    if frame.empty:
        return True, "claim_gate_empty"

    blockers: list[str] = []
    if "passed" in frame.columns:
        failed = frame.loc[~_status_is_pass(frame["passed"])]
        if not failed.empty:
            if "artifact_key" in failed.columns and "reason" in failed.columns:
                blockers = [
                    str(row.reason)
                    if str(row.reason).startswith(f"{row.artifact_key}:")
                    else f"{row.artifact_key}:{row.reason}"
                    for row in failed.itertuples()
                    if str(row.artifact_key) != "manuscript_claim_audit"
                ]
            else:
                blockers = ["failed_rows"]
    if not blockers and "status" in frame.columns:
        failed_status = frame.loc[~frame["status"].astype(str).str.lower().eq("pass")]
        if not failed_status.empty:
            blockers = ["nonpass_status"]
    if blockers:
        return True, ";".join(blockers)
    return False, "claim_gate_passes"


def _claim_gate_blockers_are_release_qa_only(evidence: str) -> bool:
    blockers = [item.strip() for item in evidence.split(";") if item.strip()]
    if not blockers:
        return False
    return all(
        any(blocker.startswith(prefix) for prefix in _RELEASE_QA_ONLY_BLOCKER_PREFIXES)
        for blocker in blockers
    )


def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def _table_figure_tbd_line_count(text: str) -> int:
    count = 0
    for line in text.splitlines():
        lowered = line.lower()
        if _TBD_MARKER.lower() in lowered and ("table" in lowered or "figure" in lowered):
            count += 1
    return count


def _table_figure_local_readback_line_count(text: str) -> int:
    count = 0
    for line in text.splitlines():
        lowered = line.lower()
        if (
            "local readback" not in lowered
            and "current local" not in lowered
            and "preliminary" not in lowered
        ):
            continue
        if "table" in lowered or "figure" in lowered:
            count += 1
    return count


def _unsupported_claim_lines(text: str) -> list[str]:
    offending: list[str] = []
    for line in text.splitlines():
        if not _UNSUPPORTED_RESULT_PATTERN.search(line):
            continue
        lowered = line.lower()
        if any(marker in lowered for marker in _ALLOWED_CLAIM_CONTEXT_MARKERS):
            continue
        offending.append(line.strip())
    return offending


def _row(
    *,
    check_id: str,
    passed: bool,
    reason: str,
    evidence: str,
    observed: str | int,
    expected: str | int,
    path: Path,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "reason": reason,
        "evidence": evidence,
        "observed": observed,
        "expected": expected,
        "path": str(path),
    }


def build_manuscript_claim_audit_report(
    output: str | Path | None = None,
    *,
    draft: str | Path = DEFAULT_MANUSCRIPT_DRAFT_PATH,
    claim_gate: str | Path = DEFAULT_MANUSCRIPT_CLAIM_GATE_PATH,
) -> pd.DataFrame:
    """Build a conservative prose-claim audit for a blocked manuscript draft."""

    draft_path = Path(draft)
    claim_gate_path = Path(claim_gate)
    if not draft_path.exists():
        raise FileNotFoundError(f"manuscript draft not found: {draft_path}")
    text = draft_path.read_text(encoding="utf-8")
    claim_gate_is_blocked, claim_gate_evidence = _claim_gate_blocked(claim_gate_path)
    release_qa_only_blocked = (
        claim_gate_is_blocked
        and _claim_gate_blockers_are_release_qa_only(claim_gate_evidence)
    )

    tbd_count = text.count(_TBD_MARKER)
    table_figure_tbd_count = _table_figure_tbd_line_count(text)
    table_figure_local_readback_count = _table_figure_local_readback_line_count(text)
    unsupported_lines = _unsupported_claim_lines(text)
    has_blocked_marker = _has_marker(text, _BLOCKED_MARKERS)
    has_hypothesis_marker = _has_marker(text, _HYPOTHESIS_MARKERS)
    has_local_readback_marker = _has_marker(text, _LOCAL_READBACK_MARKERS)
    has_preliminary_result_marker = _has_marker(text, _PRELIMINARY_RESULT_MARKERS)
    has_provenance_limit_marker = _has_marker(text, _PROVENANCE_LIMIT_MARKERS)
    has_not_submission_claim_marker = _has_marker(text, _NOT_SUBMISSION_CLAIM_MARKERS)
    has_bounded_local_readback = has_local_readback_marker and has_not_submission_claim_marker
    has_preliminary_local_results = (
        has_preliminary_result_marker
        and has_local_readback_marker
        and has_provenance_limit_marker
    )

    rows = [
        _row(
            check_id="submission_status_boundary",
            passed=(not claim_gate_is_blocked)
            or (release_qa_only_blocked and has_preliminary_local_results)
            or (has_blocked_marker and (tbd_count > 0 or has_bounded_local_readback)),
            reason=(
                "preliminary_result_boundary_present"
                if release_qa_only_blocked and has_preliminary_local_results
                else "blocked_submission_boundary_present"
                if has_blocked_marker and (tbd_count > 0 or has_bounded_local_readback)
                else "claim_gate_passes"
                if not claim_gate_is_blocked
                else "missing_blocked_submission_boundary"
            ),
            evidence="draft status line and bounded result prose",
            observed=(
                f"blocked_marker={has_blocked_marker};tbd_count={tbd_count};"
                f"bounded_local_readback={has_bounded_local_readback};"
                f"preliminary_local_results={has_preliminary_local_results};"
                f"release_qa_only_blocked={release_qa_only_blocked}"
            ),
            expected=(
                "preliminary_local_results=true for release-QA-only blockers, or "
                "blocked_marker=true with either tbd_count>0 or bounded_local_readback=true "
                "while broader claim gate blockers remain"
            ),
            path=draft_path,
        ),
        _row(
            check_id="results_placeholders_retained",
            passed=(not claim_gate_is_blocked)
            or (tbd_count > 0 and table_figure_tbd_count > 0)
            or has_bounded_local_readback
            or (release_qa_only_blocked and has_preliminary_local_results),
            # Preliminary local artifacts are result values, not placeholders.
            # They are allowed only when the remaining gate blockers are release QA.
            # Keep this check strict for broader claim-gate failures.
            reason=(
                "table_figure_placeholders_present"
                if tbd_count > 0 and table_figure_tbd_count > 0
                else "bounded_local_readback_present"
                if has_bounded_local_readback
                else "preliminary_local_results_present"
                if release_qa_only_blocked and has_preliminary_local_results
                else "claim_gate_passes"
                if not claim_gate_is_blocked
                else "missing_bounded_result_boundary"
            ),
            evidence="Table/Figure [TBD] markers or bounded local readback in draft",
            observed=(
                f"tbd_count={tbd_count};table_figure_tbd_lines={table_figure_tbd_count};"
                f"bounded_local_readback={has_bounded_local_readback};"
                f"preliminary_local_results={has_preliminary_local_results}"
            ),
            expected=(
                "Table/Figure [TBD] lines, explicit local-readback-not-submission "
                "boundary, or preliminary local result boundary for release-QA-only blockers"
            ),
            path=draft_path,
        ),
        _row(
            check_id="hypotheses_not_findings_boundary",
            passed=(not claim_gate_is_blocked) or has_hypothesis_marker,
            reason=(
                "hypothesis_boundary_present"
                if has_hypothesis_marker
                else "claim_gate_passes"
                if not claim_gate_is_blocked
                else "missing_hypothesis_boundary"
            ),
            evidence="draft marks planned contrasts as hypotheses/not findings",
            observed=f"hypothesis_marker={has_hypothesis_marker}",
            expected="hypothesis_marker=true while claim gate is blocked",
            path=draft_path,
        ),
        _row(
            check_id="unsupported_improvement_claim_guard",
            passed=len(unsupported_lines) == 0,
            reason=(
                "no_unbounded_improvement_claims"
                if not unsupported_lines
                else "unbounded_improvement_claims_present"
            ),
            evidence="high-risk improvement/restoration/outperformance prose scan",
            observed=" | ".join(unsupported_lines[:3]) if unsupported_lines else "0",
            expected="0 unsupported empirical coverage-improvement claims",
            path=draft_path,
        ),
        _row(
            check_id="claim_gate_blocker_disclosure",
            passed=(not claim_gate_is_blocked)
            or has_blocked_marker
            or (release_qa_only_blocked and has_preliminary_local_results),
            reason=(
                "release_qa_boundary_disclosed"
                if release_qa_only_blocked and has_preliminary_local_results
                else "claim_gate_blockers_disclosed"
                if claim_gate_is_blocked and has_blocked_marker
                else "claim_gate_passes"
                if not claim_gate_is_blocked
                else "claim_gate_blocked_without_draft_disclosure"
            ),
            evidence=str(claim_gate_path),
            observed=claim_gate_evidence,
            expected=(
                "blocked claim gate is disclosed, or release-QA-only blockers are "
                "separated from preliminary manuscript evidence"
            ),
            path=draft_path,
        ),
        _row(
            check_id="table_figure_tbd_boundary",
            passed=(not claim_gate_is_blocked)
            or table_figure_tbd_count >= 5
            or (has_bounded_local_readback and table_figure_local_readback_count >= 5)
            or (
                release_qa_only_blocked
                and has_preliminary_local_results
                and table_figure_local_readback_count >= 5
            ),
            # Accept preliminary table/figure readbacks only for clean-machine/release-QA blockers.
            reason=(
                "major_result_artifacts_marked_tbd"
                if table_figure_tbd_count >= 5
                else "major_result_artifacts_marked_local_readback"
                if has_bounded_local_readback and table_figure_local_readback_count >= 5
                else "major_result_artifacts_marked_preliminary"
                if release_qa_only_blocked
                and has_preliminary_local_results
                and table_figure_local_readback_count >= 5
                else "claim_gate_passes"
                if not claim_gate_is_blocked
                else "insufficient_table_figure_result_boundary"
            ),
            evidence="Table 1-3/S1 and Figure 2/4/5 result boundaries",
            observed=(
                f"table_figure_tbd_lines={table_figure_tbd_count};"
                f"table_figure_local_readback_lines={table_figure_local_readback_count}"
            ),
            expected=(
                ">=5 Table/Figure [TBD] lines, >=5 bounded local-readback lines, "
                "or >=5 preliminary result lines for release-QA-only blockers"
            ),
            path=draft_path,
        ),
    ]
    frame = pd.DataFrame(rows)
    if output is not None:
        return _write_csv(frame, output)
    return frame


def assert_manuscript_claim_audit_pass(
    output: str | Path | None = None,
    *,
    draft: str | Path = DEFAULT_MANUSCRIPT_DRAFT_PATH,
    claim_gate: str | Path = DEFAULT_MANUSCRIPT_CLAIM_GATE_PATH,
) -> pd.DataFrame:
    """Build the audit report and raise if unsupported manuscript prose is present."""

    frame = build_manuscript_claim_audit_report(output, draft=draft, claim_gate=claim_gate)
    failed = frame.loc[~frame["passed"].astype(bool)]
    if not failed.empty:
        details = ";".join(f"{row.check_id}:{row.reason}" for row in failed.itertuples())
        raise ValueError(f"manuscript claim audit failed: {details}")
    return frame


__all__ = [
    "DEFAULT_MANUSCRIPT_CLAIM_AUDIT_PATH",
    "DEFAULT_MANUSCRIPT_CLAIM_GATE_PATH",
    "DEFAULT_MANUSCRIPT_DRAFT_PATH",
    "assert_manuscript_claim_audit_pass",
    "build_manuscript_claim_audit_report",
]
