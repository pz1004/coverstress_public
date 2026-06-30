"""Audit source-paper headline reproduction boundaries for method adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.method_source_audit import DEFAULT_METHOD_SOURCE_AUDIT_PATH
from coverstress.utils import ensure_dir

DEFAULT_METHOD_HEADLINE_AUDIT_PATH = Path(
    "tables/p10_method_headline_reproduction_current.csv"
)

ACCEPTED_BOUNDARY_STATUSES = frozenset(
    {
        "not_reproduced_full_headline_table",
        "not_primary_claim",
        "guide_level_sanity_only",
    }
)


@dataclass(frozen=True)
class MethodHeadlineRequirement:
    """One explicit boundary around source-paper headline reproduction."""

    check_id: str
    method: str
    source_reference: str
    supporting_check_ids: tuple[str, ...]
    headline_reproduction_status: str
    claim_boundary: str
    required_before_headline_claim: str
    details: str
    primary_claim_allowed: bool = False
    required_for_submission: bool = True


METHOD_HEADLINE_REQUIREMENTS: tuple[MethodHeadlineRequirement, ...] = (
    MethodHeadlineRequirement(
        check_id="mscp_source_paper_headline_boundary",
        method="mscp",
        source_reference="implementation_plan_gate_11:MSCP",
        supporting_check_ids=(
            "mscp_source_formula_quantile_reproduction",
            "mscp_source_paper_numeric_sanity",
        ),
        headline_reproduction_status="not_reproduced_full_headline_table",
        claim_boundary="guide_level_sanity_only",
        required_before_headline_claim=(
            "Reproduce the source-paper headline experimental table or figure from "
            "source-compatible data, seeds, and hyperparameters."
        ),
        details=(
            "Current evidence is formula and deterministic numerical sanity, "
            "not a headline table."
        ),
    ),
    MethodHeadlineRequirement(
        check_id="enbpi_source_paper_headline_boundary",
        method="enbpi",
        source_reference="Xu_and_Xie_2021:EnbPI",
        supporting_check_ids=(
            "enbpi_source_formula_quantile_reproduction",
            "enbpi_source_paper_numeric_sanity",
        ),
        headline_reproduction_status="not_reproduced_full_headline_table",
        claim_boundary="guide_level_sanity_only",
        required_before_headline_claim=(
            "Reproduce the EnbPI source-paper headline empirical result under the "
            "paper's dataset, split, and ensemble settings."
        ),
        details=(
            "Current evidence is ensemble residual-quantile sanity, "
            "not full headline reproduction."
        ),
    ),
    MethodHeadlineRequirement(
        check_id="agaci_source_paper_headline_boundary",
        method="agaci",
        source_reference="Zaffran_et_al_2022:AgACI",
        supporting_check_ids=(
            "agaci_source_formula_union_envelope",
            "agaci_source_paper_numeric_sanity",
        ),
        headline_reproduction_status="not_reproduced_full_headline_table",
        claim_boundary="guide_level_sanity_only",
        required_before_headline_claim=(
            "Reproduce the AgACI source-paper headline empirical result with the "
            "published grid, data, and evaluation protocol."
        ),
        details="Current evidence is union-envelope sanity, not full headline reproduction.",
    ),
    MethodHeadlineRequirement(
        check_id="cptc_released_code_headline_boundary",
        method="cptc",
        source_reference="Rose-STL-Lab/CPTC@f6925bf42ba38d239bb2f207594b27c4b8ba4b5b",
        supporting_check_ids=(
            "cptc_official_boundary_and_state_sanity",
            "cptc_released_code_boundary_numeric_sanity",
        ),
        headline_reproduction_status="not_reproduced_full_headline_table",
        claim_boundary="released_code_boundary_sanity_only",
        required_before_headline_claim=(
            "Run the released CPTC code path on its published headline benchmark "
            "configuration and compare the reported headline metric."
        ),
        details="Current evidence records callable provenance and state sanity only.",
    ),
    MethodHeadlineRequirement(
        check_id="lr_qr_source_paper_headline_boundary",
        method="lr_qr",
        source_reference="arxiv:2502.13030",
        supporting_check_ids=(
            "lr_qr_source_paper_scope_sanity",
            "lr_qr_source_paper_numeric_sanity",
        ),
        headline_reproduction_status="not_reproduced_full_headline_table",
        claim_boundary="guide_level_sanity_only",
        required_before_headline_claim=(
            "Reproduce the LR-QR source-paper headline empirical result with the "
            "published high-dimensional covariate-shift protocol."
        ),
        details="Current evidence is scope and objective sanity, not full headline reproduction.",
    ),
)


def _read_method_source_audit(path: str | Path) -> pd.DataFrame:
    source_path = Path(path)
    if not source_path.exists():
        return pd.DataFrame(columns=["check_id", "passed", "status"])
    return pd.read_csv(source_path)


def _pass_map(frame: pd.DataFrame) -> dict[str, bool]:
    if "check_id" not in frame.columns or "passed" not in frame.columns:
        return {}
    return {
        str(row["check_id"]): str(row["passed"]).strip().lower()
        in {"true", "1", "yes", "pass"}
        for _, row in frame.iterrows()
    }


def _requirement_row(
    requirement: MethodHeadlineRequirement,
    *,
    source_passed: dict[str, bool],
    method_source_audit_path: Path,
) -> dict[str, Any]:
    reason = "ok"
    passed = True
    missing_checks = [
        check_id
        for check_id in requirement.supporting_check_ids
        if check_id not in source_passed
    ]
    failed_checks = [
        check_id
        for check_id in requirement.supporting_check_ids
        if check_id in source_passed and not source_passed[check_id]
    ]
    if missing_checks:
        passed = False
        reason = "missing_method_source_checks:" + "|".join(missing_checks)
    elif failed_checks:
        passed = False
        reason = "failed_method_source_checks:" + "|".join(failed_checks)
    elif not requirement.required_before_headline_claim.strip():
        passed = False
        reason = "missing_required_before_headline_claim"
    elif (
        requirement.primary_claim_allowed
        and requirement.headline_reproduction_status != "full_headline_reproduced"
    ):
        passed = False
        reason = "headline_claim_allowed_without_full_reproduction"
    elif (
        not requirement.primary_claim_allowed
        and requirement.headline_reproduction_status not in ACCEPTED_BOUNDARY_STATUSES
    ):
        passed = False
        reason = "unrecognized_headline_boundary_status"

    return {
        "check_id": requirement.check_id,
        "method": requirement.method,
        "source_reference": requirement.source_reference,
        "headline_reproduction_status": requirement.headline_reproduction_status,
        "primary_claim_allowed": requirement.primary_claim_allowed,
        "required_for_submission": requirement.required_for_submission,
        "passed": passed,
        "status": "pass" if passed else "fail",
        "reason": reason,
        "method_source_audit_path": str(method_source_audit_path),
        "supporting_check_ids": ";".join(requirement.supporting_check_ids),
        "claim_boundary": requirement.claim_boundary,
        "required_before_headline_claim": requirement.required_before_headline_claim,
        "details": requirement.details,
    }


def build_method_headline_audit_report(
    output: str | Path,
    *,
    method_source_audit: str | Path = DEFAULT_METHOD_SOURCE_AUDIT_PATH,
    requirements: Sequence[MethodHeadlineRequirement] = METHOD_HEADLINE_REQUIREMENTS,
) -> pd.DataFrame:
    """Build a CSV that separates adapter sanity evidence from headline reproduction."""

    method_source_audit_path = Path(method_source_audit)
    source = _read_method_source_audit(method_source_audit_path)
    source_passed = _pass_map(source)
    rows = [
        _requirement_row(
            requirement,
            source_passed=source_passed,
            method_source_audit_path=method_source_audit_path,
        )
        for requirement in requirements
    ]
    frame = pd.DataFrame(rows)
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def assert_method_headline_audit_pass(
    output: str | Path,
    *,
    method_source_audit: str | Path = DEFAULT_METHOD_SOURCE_AUDIT_PATH,
) -> pd.DataFrame:
    """Build the report and raise if any method-headline boundary row fails."""

    report = build_method_headline_audit_report(
        output,
        method_source_audit=method_source_audit,
    )
    required = report.loc[report["required_for_submission"].astype(bool)]
    failures = required.loc[~required["passed"].astype(bool)]
    if not failures.empty:
        failed = ", ".join(failures["check_id"].astype(str).tolist())
        raise ValueError(f"method-headline audit failed: {failed}")
    return report
