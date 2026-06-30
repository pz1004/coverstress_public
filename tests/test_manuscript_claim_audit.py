from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from coverstress.analysis.manuscript_claim_audit import (
    assert_manuscript_claim_audit_pass,
    build_manuscript_claim_audit_report,
)
from coverstress.cli import main


def _release_qa_only_claim_gate(path: Path) -> Path:
    path.write_text(
        "artifact_key,passed,status,reason\n"
        "implementation_checklist,false,fail,implementation_checklist:failed_rows\n"
        "clean_rebuild,false,fail,clean_rebuild:missing_pass_status\n",
        encoding="utf-8",
    )
    return path


def _blocked_claim_gate(path: Path) -> Path:
    path.write_text(
        "artifact_key,passed,status,reason\n"
        "environment_audit,false,fail,environment_audit:failed_rows\n",
        encoding="utf-8",
    )
    return path


def _bounded_draft(path: Path) -> Path:
    path.write_text(
        "# Draft\n\n"
        "Status: Full TMLR submission is blocked until empirical tables populate. "
        "All result values remain [TBD].\n\n"
        "These are hypotheses, not findings.\n\n"
        "*Table 1 [TBD].*\n"
        "*Table 2 [TBD].*\n"
        "*Table 3 [TBD].*\n"
        "*Figure 2 [TBD].*\n"
        "*Figure 4 [TBD].*\n"
        "No prose claim such as \"method improves coverage\" is allowed unless the "
        "corresponding table supports it.\n",
        encoding="utf-8",
    )
    return path


def _bounded_local_readback_draft(path: Path) -> Path:
    path.write_text(
        "# Draft\n\n"
        "Status: Preliminary empirical results from current local artifacts are available. "
        "They have local artifact provenance and are not independently clean-machine-certified. "
        "Strict release QA remains separate.\n\n"
        "These are hypotheses, not findings.\n\n"
        "- Table 1 preliminary local readback: 122 rows.\n"
        "- Table 2 preliminary local readback: 44 rows.\n"
        "- Table 3 preliminary local readback: 42 rows.\n"
        "- Table S1 preliminary local readback: 467 rows.\n"
        "- Figure 2 preliminary local readback: 292 rows.\n"
        "- Figure 4 preliminary local readback: 624 rows.\n"
        "- Figure 5 preliminary local readback: 125 rows.\n"
        "No prose claim such as \"method improves coverage\" is allowed unless the "
        "corresponding preliminary artifact supports it.\n",
        encoding="utf-8",
    )
    return path


def test_current_draft_passes_preliminary_manuscript_claim_audit(tmp_path: Path) -> None:
    output = tmp_path / "manuscript_claim_audit.csv"
    claim_gate = _release_qa_only_claim_gate(tmp_path / "claim_gate.csv")

    frame = assert_manuscript_claim_audit_pass(
        output,
        draft=Path("coverstress_paper_draft.md"),
        claim_gate=claim_gate,
    )

    assert output.exists()
    assert len(frame) == 6
    assert frame["passed"].all()
    assert "unsupported_improvement_claim_guard" in set(frame["check_id"])


def test_manuscript_claim_audit_accepts_bounded_local_readback_without_tbd(
    tmp_path: Path,
) -> None:
    draft = _bounded_local_readback_draft(tmp_path / "draft.md")
    claim_gate = _release_qa_only_claim_gate(tmp_path / "claim_gate.csv")

    frame = assert_manuscript_claim_audit_pass(
        tmp_path / "audit.csv",
        draft=draft,
        claim_gate=claim_gate,
    )

    assert frame["passed"].all()
    reason_by_check = dict(zip(frame["check_id"], frame["reason"], strict=True))
    assert (
        reason_by_check["table_figure_tbd_boundary"]
        == "major_result_artifacts_marked_preliminary"
    )


def test_manuscript_claim_audit_rejects_unbounded_improvement_claim(
    tmp_path: Path,
) -> None:
    draft = tmp_path / "bad_draft.md"
    draft.write_text(
        "# Draft\n\nMethod X improves coverage under covariate shift.\n",
        encoding="utf-8",
    )
    claim_gate = _blocked_claim_gate(tmp_path / "claim_gate.csv")

    report = build_manuscript_claim_audit_report(
        tmp_path / "audit.csv",
        draft=draft,
        claim_gate=claim_gate,
    )

    failed_ids = set(report.loc[~report["passed"], "check_id"])
    assert "unsupported_improvement_claim_guard" in failed_ids
    assert "submission_status_boundary" in failed_ids
    with pytest.raises(ValueError, match="manuscript claim audit failed"):
        assert_manuscript_claim_audit_pass(
            tmp_path / "assert_audit.csv",
            draft=draft,
            claim_gate=claim_gate,
        )


def test_manuscript_claim_audit_cli_writes_csv(tmp_path: Path) -> None:
    draft = _bounded_draft(tmp_path / "draft.md")
    claim_gate = _blocked_claim_gate(tmp_path / "claim_gate.csv")
    output = tmp_path / "audit.csv"

    assert (
        main(
            [
                "manuscript-claim-audit",
                "--draft",
                str(draft),
                "--claim-gate",
                str(claim_gate),
                "--output",
                str(output),
                "--assert-pass",
            ]
        )
        == 0
    )

    frame = pd.read_csv(output)
    assert len(frame) == 6
    assert frame["passed"].all()
