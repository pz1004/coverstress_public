"""Audit source-paper and released-code evidence for shift-aware adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.method_numerical_reproduction import (
    DEFAULT_METHOD_NUMERICAL_REPRODUCTION_PATH,
)
from coverstress.utils import ensure_dir

DEFAULT_METHOD_SOURCE_AUDIT_PATH = Path("tables/p10_method_source_audit_current.csv")
DEFAULT_ADAPTER_PARITY_PATH = Path("tables/p10_adapter_parity_smoke.csv")


@dataclass(frozen=True)
class MethodSourceRequirement:
    """One guide-level source-evidence requirement."""

    check_id: str
    method: str
    evidence_kind: str
    adapter_check_ids: tuple[str, ...]
    numeric_check_id: str | None
    source_reference: str
    details: str
    missing_reason: str = "missing_source_or_released_numeric_reproduction"
    required_for_submission: bool = True


METHOD_SOURCE_REQUIREMENTS: tuple[MethodSourceRequirement, ...] = (
    MethodSourceRequirement(
        check_id="mscp_source_formula_quantile_reproduction",
        method="mscp",
        evidence_kind="source_formula_sanity",
        adapter_check_ids=("mscp_horizon_quantile_reproduction",),
        numeric_check_id=None,
        source_reference="implementation_plan_gate_11:MSCP",
        details="MSCP horizonwise residual quantiles are reproduced from source-formula scores.",
    ),
    MethodSourceRequirement(
        check_id="mscp_source_paper_numeric_sanity",
        method="mscp",
        evidence_kind="source_paper_numeric_sanity",
        adapter_check_ids=(),
        numeric_check_id="mscp_source_paper_numeric_sanity",
        source_reference="implementation_plan_gate_11:MSCP",
        details="MSCP has a deterministic source/paper numeric sanity fixture recorded.",
    ),
    MethodSourceRequirement(
        check_id="enbpi_source_formula_quantile_reproduction",
        method="enbpi",
        evidence_kind="source_formula_sanity",
        adapter_check_ids=("enbpi_ensemble_mean_residual_quantile_reproduction",),
        numeric_check_id=None,
        source_reference="Xu_and_Xie_2021:EnbPI",
        details="EnbPI intervals are reproduced from ensemble-mean residual quantiles.",
    ),
    MethodSourceRequirement(
        check_id="enbpi_source_paper_numeric_sanity",
        method="enbpi",
        evidence_kind="source_paper_numeric_sanity",
        adapter_check_ids=(),
        numeric_check_id="enbpi_source_paper_numeric_sanity",
        source_reference="Xu_and_Xie_2021:EnbPI",
        details="EnbPI has a deterministic source/paper numeric sanity fixture recorded.",
    ),
    MethodSourceRequirement(
        check_id="agaci_source_formula_union_envelope",
        method="agaci",
        evidence_kind="source_formula_sanity",
        adapter_check_ids=("agaci_exact_union_envelope",),
        numeric_check_id=None,
        source_reference="Zaffran_et_al_2022:AgACI",
        details="AgACI intervals are reproduced as the min/max envelope over the ACI grid.",
    ),
    MethodSourceRequirement(
        check_id="agaci_source_paper_numeric_sanity",
        method="agaci",
        evidence_kind="source_paper_numeric_sanity",
        adapter_check_ids=(),
        numeric_check_id="agaci_source_paper_numeric_sanity",
        source_reference="Zaffran_et_al_2022:AgACI",
        details="AgACI has a deterministic source/paper numeric sanity fixture recorded.",
    ),
    MethodSourceRequirement(
        check_id="cptc_official_boundary_and_state_sanity",
        method="cptc",
        evidence_kind="released_code_boundary_sanity",
        adapter_check_ids=(
            "cptc_official_boundary_provenance",
            "cptc_online_state_alpha_updates",
        ),
        numeric_check_id=None,
        source_reference="Rose-STL-Lab/CPTC@f6925bf42ba38d239bb2f207594b27c4b8ba4b5b",
        details="CPTC records official-source provenance and statewise online alpha updates.",
    ),
    MethodSourceRequirement(
        check_id="cptc_released_code_boundary_numeric_sanity",
        method="cptc",
        evidence_kind="released_code_boundary_numeric_sanity",
        adapter_check_ids=(),
        numeric_check_id="cptc_released_code_boundary_numeric_sanity",
        source_reference="Rose-STL-Lab/CPTC@f6925bf42ba38d239bb2f207594b27c4b8ba4b5b",
        details="CPTC has a deterministic released-code boundary numeric sanity fixture recorded.",
    ),
    MethodSourceRequirement(
        check_id="lr_qr_source_paper_scope_sanity",
        method="lr_qr",
        evidence_kind="source_paper_scope_sanity",
        adapter_check_ids=("lr_qr_high_dimensional_scope",),
        numeric_check_id=None,
        source_reference="arxiv:2502.13030",
        details="LR-QR runs only as the high-dimensional covariate-shift adapter.",
    ),
    MethodSourceRequirement(
        check_id="lr_qr_source_paper_numeric_sanity",
        method="lr_qr",
        evidence_kind="source_paper_numeric_sanity",
        adapter_check_ids=(),
        numeric_check_id="lr_qr_source_paper_numeric_sanity",
        source_reference="arxiv:2502.13030",
        details="LR-QR has a deterministic source-paper numeric sanity fixture recorded.",
    ),
)


def _read_evidence(path: str | Path) -> pd.DataFrame:
    evidence_path = Path(path)
    if not evidence_path.exists():
        return pd.DataFrame(columns=["check_id", "passed", "status"])
    return pd.read_csv(evidence_path)


def _pass_map(frame: pd.DataFrame) -> dict[str, bool]:
    if "check_id" not in frame or "passed" not in frame:
        return {}
    return {
        str(row["check_id"]): str(row["passed"]).strip().lower()
        in {"true", "1", "yes", "pass"}
        for _, row in frame.iterrows()
    }


def _requirement_row(
    requirement: MethodSourceRequirement,
    *,
    adapter_passed: dict[str, bool],
    numeric_passed: dict[str, bool],
    adapter_parity_path: Path,
    numerical_reproduction_path: Path,
) -> dict[str, Any]:
    reason = "ok"
    passed = True
    if requirement.adapter_check_ids:
        missing_checks = [
            check_id
            for check_id in requirement.adapter_check_ids
            if check_id not in adapter_passed
        ]
        failed_checks = [
            check_id
            for check_id in requirement.adapter_check_ids
            if check_id in adapter_passed and not adapter_passed[check_id]
        ]
        if missing_checks:
            passed = False
            reason = "missing_adapter_parity_checks:" + "|".join(missing_checks)
        elif failed_checks:
            passed = False
            reason = "failed_adapter_parity_checks:" + "|".join(failed_checks)

    if passed and requirement.numeric_check_id:
        if requirement.numeric_check_id not in numeric_passed:
            passed = False
            reason = "missing_numerical_reproduction_check:" + requirement.numeric_check_id
        elif not numeric_passed[requirement.numeric_check_id]:
            passed = False
            reason = "failed_numerical_reproduction_check:" + requirement.numeric_check_id

    if passed and not requirement.adapter_check_ids and not requirement.numeric_check_id:
        passed = False
        reason = requirement.missing_reason

    evidence_check_ids = list(requirement.adapter_check_ids)
    if requirement.numeric_check_id:
        evidence_check_ids.append(requirement.numeric_check_id)
    return {
        "check_id": requirement.check_id,
        "method": requirement.method,
        "evidence_kind": requirement.evidence_kind,
        "required_for_submission": requirement.required_for_submission,
        "passed": passed,
        "status": "pass" if passed else "fail",
        "reason": reason,
        "adapter_parity_path": str(adapter_parity_path),
        "numeric_evidence_path": str(numerical_reproduction_path),
        "adapter_check_ids": ";".join(requirement.adapter_check_ids),
        "numeric_check_id": requirement.numeric_check_id or "",
        "evidence_check_ids": ";".join(evidence_check_ids),
        "source_reference": requirement.source_reference,
        "details": requirement.details,
    }


def build_method_source_audit_report(
    output: str | Path,
    *,
    adapter_parity: str | Path = DEFAULT_ADAPTER_PARITY_PATH,
    numerical_reproduction: str | Path = DEFAULT_METHOD_NUMERICAL_REPRODUCTION_PATH,
    requirements: Sequence[MethodSourceRequirement] = METHOD_SOURCE_REQUIREMENTS,
) -> pd.DataFrame:
    """Build guide gate #11 evidence rows for method-source reproduction."""

    adapter_parity_path = Path(adapter_parity)
    numerical_reproduction_path = Path(numerical_reproduction)
    parity = _read_evidence(adapter_parity_path)
    numeric = _read_evidence(numerical_reproduction_path)
    adapter_passed = _pass_map(parity)
    numeric_passed = _pass_map(numeric)
    rows = [
        _requirement_row(
            requirement,
            adapter_passed=adapter_passed,
            numeric_passed=numeric_passed,
            adapter_parity_path=adapter_parity_path,
            numerical_reproduction_path=numerical_reproduction_path,
        )
        for requirement in requirements
    ]
    frame = pd.DataFrame(rows)
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def assert_method_source_audit_pass(
    output: str | Path,
    *,
    adapter_parity: str | Path = DEFAULT_ADAPTER_PARITY_PATH,
    numerical_reproduction: str | Path = DEFAULT_METHOD_NUMERICAL_REPRODUCTION_PATH,
) -> pd.DataFrame:
    """Build the report and raise if any required source-evidence row fails."""

    report = build_method_source_audit_report(
        output,
        adapter_parity=adapter_parity,
        numerical_reproduction=numerical_reproduction,
    )
    required = report.loc[report["required_for_submission"].astype(bool)]
    failures = required.loc[~required["passed"].astype(bool)]
    if not failures.empty:
        failed = ", ".join(failures["check_id"].astype(str).tolist())
        raise ValueError(f"method-source audit failed: {failed}")
    return report


__all__ = [
    "DEFAULT_ADAPTER_PARITY_PATH",
    "DEFAULT_METHOD_SOURCE_AUDIT_PATH",
    "DEFAULT_METHOD_NUMERICAL_REPRODUCTION_PATH",
    "METHOD_SOURCE_REQUIREMENTS",
    "MethodSourceRequirement",
    "assert_method_source_audit_pass",
    "build_method_source_audit_report",
]
