from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import coverstress.analysis.fault_injection as fault_injection
from coverstress.analysis.fault_injection import (
    FAULT_REPORT_COLUMNS,
    infrastructure_validation_passed,
    validate_infrastructure,
)

FAULT_SPEC = (
    Path(__file__).resolve().parents[1]
    / "configs/validation/fault_injection_v1.yaml"
)


def test_executable_fault_injection_detects_all_registered_faults(
    tmp_path: Path,
) -> None:
    output = tmp_path / "faults.csv"
    report = validate_infrastructure(FAULT_SPEC, output=output)
    assert output.exists()
    assert list(report.columns) == FAULT_REPORT_COLUMNS
    assert len(report) == 28
    assert report.iloc[0]["fault_id"] == "valid_manifest"
    assert int((report["case_type"] == "control").sum()) == 4
    assert int((report["case_type"] == "fault").sum()) == 24
    assert int(report["detection_status"].astype(bool).sum()) == 28
    assert report["valid_control_status"].astype(bool).all()
    assert infrastructure_validation_passed(report)
    reloaded = pd.read_csv(output)
    assert len(reloaded) == 28


def test_fault_spec_fails_closed_on_duplicate_fault_ids(tmp_path: Path) -> None:
    specification = tmp_path / "faults.yaml"
    specification.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "faults:",
                "  - fault_id: missing_cell",
                "    detection_layer: universe",
                "    expected_reason: missing_scientific_cells",
                "  - fault_id: missing_cell",
                "    detection_layer: universe",
                "    expected_reason: missing_scientific_cells",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate fault_id"):
        validate_infrastructure(specification, output=tmp_path / "report.csv")


def test_validation_report_schema_is_fail_closed() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        infrastructure_validation_passed(pd.DataFrame([{"detection_status": True}]))


def test_relocation_control_reports_manifest_build_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args, **kwargs):
        raise ValueError("fixture failure")

    monkeypatch.setattr(fault_injection, "load_frozen_evidence_manifest", fail)
    passed, reason = fault_injection._run_relocated_bundle_control(tmp_path)
    assert not passed
    assert reason == "fixture failure"
