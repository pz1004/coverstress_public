from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from coverstress.analysis.environment_audit import (
    assert_environment_audit_pass,
    build_environment_audit_report,
)
from coverstress.analysis.environment_remediation import (
    EnvironmentBackupArtifact,
    _json_from_conda_output,
    build_environment_remediation_markdown,
    parse_conda_dry_run_json,
    python_spec_from_history_text,
    write_environment_backup_exports,
)
from coverstress.cli import main


def _current_major_minor() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def test_environment_audit_records_python_mismatch() -> None:
    report = build_environment_audit_report(
        expected_python="0.0",
        pyproject_path=None,
        lock_path=None,
        core_deps=(),
        planned_deps=(),
    )
    row = report.loc[report["check_id"] == "python_version_exact"].iloc[0]
    assert not bool(row["passed"])
    assert row["status"] == "fail"
    assert row["reason"] == "runtime_python_mismatch"


def test_environment_audit_python_row_passes_for_current_runtime() -> None:
    report = assert_environment_audit_pass(
        expected_python=_current_major_minor(),
        pyproject_path=None,
        lock_path=None,
        core_deps=(),
        planned_deps=(),
    )
    row = report.loc[report["check_id"] == "python_version_exact"].iloc[0]
    assert bool(row["passed"])
    assert row["observed"].startswith(_current_major_minor())


def test_environment_audit_checks_repo_dependency_declarations() -> None:
    report = build_environment_audit_report(
        expected_python="3.12",
        core_deps=("numpy", "sklearn", "yaml"),
        planned_deps=("torch", "ruff"),
    )
    checks = {
        "core_dependency_pyproject:numpy",
        "core_dependency_pyproject:sklearn",
        "core_dependency_pyproject:yaml",
        "planned_dependency_pyproject:torch",
        "planned_dependency_pyproject:ruff",
        "core_dependency_lock:numpy",
        "core_dependency_lock:sklearn",
        "core_dependency_lock:yaml",
        "planned_dependency_lock:torch",
        "planned_dependency_lock:ruff",
    }
    subset = report.loc[report["check_id"].isin(checks)]
    assert set(subset["check_id"]) == checks
    assert subset["passed"].all()


def test_environment_audit_cli_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "environment_audit.csv"
    exit_code = main(["environment-audit", "--output", str(output)])
    assert exit_code == 0
    frame = pd.read_csv(output)
    assert "python_version_exact" in set(frame["check_id"])
    assert {"check_id", "scope", "expected", "observed", "passed", "status", "reason"}.issubset(
        frame.columns
    )


def test_environment_audit_assert_raises_on_wrong_python() -> None:
    with pytest.raises(ValueError, match="environment audit failed"):
        assert_environment_audit_pass(
            expected_python="0.0",
            pyproject_path=None,
            lock_path=None,
            core_deps=(),
            planned_deps=(),
        )


def _dry_run_payload() -> dict:
    return {
        "success": True,
        "dry_run": True,
        "actions": {
            "UNLINK": [
                {"name": "python", "version": "3.12.12", "build_string": "h1"},
                {"name": "pip", "version": "25.2", "build_string": "py312h"},
            ],
            "LINK": [
                {"name": "python", "version": "3.11.14", "build_string": "h2"},
                {"name": "pip", "version": "25.3", "build_string": "pyh"},
            ],
            "FETCH": [{"name": "python", "version": "3.11.14", "build_string": "h2"}],
        },
    }


def test_conda_dry_run_parser_extracts_target_python() -> None:
    evidence = parse_conda_dry_run_json(_dry_run_payload(), command=("conda", "install"))
    assert evidence.success is True
    assert evidence.target_python is not None
    assert evidence.target_python.version == "3.11.14"
    assert len(evidence.unlink) == 2
    assert len(evidence.link) == 2


def test_conda_dry_run_output_parser_tolerates_warning_preamble() -> None:
    text = "\n==> WARNING: a newer conda exists <==\n" + json.dumps(_dry_run_payload())
    payload = _json_from_conda_output(text)
    evidence = parse_conda_dry_run_json(payload)
    assert evidence.success is True
    assert evidence.target_python is not None
    assert evidence.target_python.version == "3.11.14"


def test_environment_remediation_markdown_keeps_gate_blocked() -> None:
    history = "dependencies:\n  - python=3.12\n"
    evidence = parse_conda_dry_run_json(_dry_run_payload())
    text = build_environment_remediation_markdown(
        env_name="des_knn",
        expected_python="3.11",
        active_python="3.12.12",
        history_text=history,
        dry_run=evidence,
    )
    assert "Active Python: `3.12.12`" in text
    assert "Conda history Python spec: `python=3.12`" in text
    assert "Target Python package: `python 3.11.14 h2`" in text
    assert "environment-audit --assert-pass` must keep failing" in text
    assert "This report does not mutate the environment" in text


def test_environment_remediation_without_solver_evidence_is_not_failed() -> None:
    text = build_environment_remediation_markdown(
        env_name="des_knn",
        expected_python="3.11",
        active_python="3.12.12",
        history_text="dependencies:\n  - python=3.12\n",
        dry_run=None,
    )
    assert "Dry-run solve status: `not_run`" in text
    assert "Target Python package: `not evaluated`" in text
    assert "Remediation status: `needs_solver_evidence`" in text
    assert "No read-only conda solve evidence was provided" in text


def test_environment_remediation_for_matching_runtime_is_not_required() -> None:
    text = build_environment_remediation_markdown(
        env_name="des_knn",
        expected_python="3.12",
        active_python="3.12.12",
        history_text="dependencies:\n  - python=3.12\n",
        dry_run=None,
    )
    assert "Target Python package: `not required`" in text
    assert "Remediation status: `not_required`" in text
    assert "No Python-version remediation is required" in text


def test_environment_remediation_markdown_lists_backup_artifacts() -> None:
    artifact = EnvironmentBackupArtifact(
        label="conda_explicit",
        path="environment_backups/des_knn_explicit_before_python_change.txt",
        command=("conda", "list", "-n", "des_knn", "--explicit"),
        exit_code=0,
        status="pass",
        line_count=12,
        byte_count=345,
    )
    text = build_environment_remediation_markdown(
        env_name="des_knn",
        expected_python="3.11",
        active_python="3.12.12",
        backup_artifacts=(artifact,),
    )
    assert "## Pre-Mutation Backup Exports" in text
    assert "`conda_explicit`: `pass`" in text
    assert "environment_backups/des_knn_explicit_before_python_change.txt" in text
    assert "command `conda list -n des_knn --explicit`" in text


def test_write_environment_backup_exports_writes_expected_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Completed:
        returncode = 0
        stdout = "line one\nline two\n"
        stderr = ""

    calls: list[tuple[str, ...]] = []

    def fake_run(command, **kwargs):  # noqa: ANN001, ANN202
        calls.append(tuple(command))
        assert kwargs["check"] is False
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        return Completed()

    monkeypatch.setattr(
        "coverstress.analysis.environment_remediation.subprocess.run",
        fake_run,
    )
    artifacts = write_environment_backup_exports(
        tmp_path,
        env_name="des_knn",
        conda_executable="conda",
        timeout_s=12,
    )

    assert len(artifacts) == 3
    assert [artifact.label for artifact in artifacts] == [
        "conda_history",
        "conda_explicit",
        "pip_freeze",
    ]
    assert all(artifact.status == "pass" for artifact in artifacts)
    assert all(Path(artifact.path).exists() for artifact in artifacts)
    assert (tmp_path / "des_knn_history_before_python_change.yml").read_text() == (
        "line one\nline two\n"
    )
    assert calls == [
        ("conda", "env", "export", "-n", "des_knn", "--from-history"),
        ("conda", "list", "-n", "des_knn", "--explicit"),
        ("conda", "run", "-n", "des_knn", "python", "-m", "pip", "freeze"),
    ]


def test_environment_remediation_cli_writes_fixture_report(tmp_path: Path) -> None:
    dry_run_json = tmp_path / "dry_run.json"
    history = tmp_path / "history.yml"
    output = tmp_path / "environment_remediation.md"
    dry_run_json.write_text(json.dumps(_dry_run_payload()), encoding="utf-8")
    history.write_text("dependencies:\n  - python=3.12\n", encoding="utf-8")

    assert (
        main(
            [
                "environment-remediation",
                "--output",
                str(output),
                "--dry-run-json",
                str(dry_run_json),
                "--history-text",
                str(history),
                "--expected-python",
                "3.11",
                "--current-python",
                "3.12.12",
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "Dry-run solve status: `success`" in text
    assert "Remediation status: `ready_for_human_approval`" in text
    assert "conda install -n des_knn python=3.11" in text


def test_python_spec_from_history_text() -> None:
    assert python_spec_from_history_text("dependencies:\n  - python=3.12\n") == "python=3.12"
    assert python_spec_from_history_text("dependencies:\n  - numpy\n") is None
