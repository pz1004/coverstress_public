from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from coverstress.analysis.manifest_audit import (
    assert_manifest_audit_pass,
    build_manifest_audit_report,
)
from coverstress.cli import main


def test_manifest_audit_passes_repo_declarations(tmp_path: Path) -> None:
    report = assert_manifest_audit_pass(output=tmp_path / "manifest_audit.csv")
    assert report["passed"].all()
    assert set(report["status"]) == {"pass"}
    assert set(report["scope"]) == {"manifest_declaration"}
    assert {"rq1", "rq3", "rq4", "rq5", "table_s1_worst_slice"}.issubset(
        set(report["manifest"])
    )
    assert {"base", "shift_covariate", "shift_label", "shift_temporal"}.issubset(
        set(report["manifest"])
    )
    base_n_cal = report.loc[
        (report["manifest"] == "base") & (report["check_id"] == "base_n_cal_grid")
    ].iloc[0]
    assert base_n_cal["observed"] == "50,100,200,500,1000,2000"
    assert pd.read_csv(tmp_path / "manifest_audit.csv").shape[0] == len(report)


def test_manifest_audit_rejects_mutated_rq4_horizons(tmp_path: Path) -> None:
    config_dir = tmp_path / "experiments"
    shutil.copytree("configs/experiments", config_dir)
    rq4_path = config_dir / "rq4.yaml"
    data = yaml.safe_load(rq4_path.read_text(encoding="utf-8"))
    data["horizons"] = [1, 3, 12]
    rq4_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    report = build_manifest_audit_report(config_dir, base_config="configs/base.yaml")
    row = report.loc[
        (report["manifest"] == "rq4") & (report["check_id"] == "horizons_exact")
    ].iloc[0]
    assert not bool(row["passed"])
    assert row["observed"] == "1,3,12"

    with pytest.raises(ValueError, match="manifest audit failed"):
        assert_manifest_audit_pass(config_dir, base_config="configs/base.yaml")


def test_manifest_audit_rejects_mutated_shift_rho_grid(tmp_path: Path) -> None:
    shift_dir = tmp_path / "shifts"
    shutil.copytree("configs/shifts", shift_dir)
    covariate_path = shift_dir / "covariate.yaml"
    data = yaml.safe_load(covariate_path.read_text(encoding="utf-8"))
    data["rho_grid"] = [0.0, 0.5, 1.0]
    covariate_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    report = build_manifest_audit_report(
        "configs/experiments",
        base_config="configs/base.yaml",
        shift_config_dir=shift_dir,
    )
    row = report.loc[
        (report["manifest"] == "shift_covariate") & (report["check_id"] == "rho_grid_exact")
    ].iloc[0]
    assert not bool(row["passed"])
    assert row["expected"] == "0.0,0.1,0.25,0.5,0.75,1.0"


def test_manifest_audit_cli_writes_csv(tmp_path: Path) -> None:
    output = tmp_path / "manifest_audit.csv"
    exit_code = main(["manifest-audit", "--output", str(output), "--assert-pass"])
    assert exit_code == 0
    frame = pd.read_csv(output)
    assert not frame.empty
    assert frame["passed"].all()
