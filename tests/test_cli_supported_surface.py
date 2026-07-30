from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from coverstress import cli


def test_doctor_reports_broken_dependency(
    monkeypatch,
    capsys,
) -> None:
    real_import = cli.importlib.import_module

    def _import(name: str):
        if name == "scipy":
            raise ImportError("fixture")
        return real_import(name)

    monkeypatch.setattr(cli.importlib, "import_module", _import)
    assert cli.doctor() == 1
    assert "scipy: broken" in capsys.readouterr().out


def test_doctor_command_dispatches_successfully() -> None:
    assert cli.main(["doctor"]) == 0


def test_supported_execution_and_analysis_dispatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import coverstress.analysis.evaluation as evaluation
    import coverstress.analysis.evidence_manifest as evidence_manifest
    import coverstress.analysis.fault_injection as fault_injection
    import coverstress.analysis.method_fidelity as method_fidelity
    aggregate = importlib.import_module("coverstress.harness.aggregate")
    run_group = importlib.import_module("coverstress.harness.run_group")

    monkeypatch.setattr(run_group, "run_group", lambda *_args, **_kwargs: [object()])
    assert (
        cli.main(
            [
                "run-group",
                "--config",
                "fixture.yaml",
                "--output",
                str(tmp_path / "results"),
            ]
        )
        == 0
    )

    monkeypatch.setattr(
        aggregate,
        "aggregate_results",
        lambda *_args, **_kwargs: pd.DataFrame([{"row": 1}]),
    )
    assert (
        cli.main(
            [
                "aggregate",
                "--results",
                str(tmp_path / "results"),
                "--output",
                str(tmp_path / "aggregate.csv"),
            ]
        )
        == 0
    )

    monkeypatch.setattr(
        evidence_manifest,
        "build_evidence_manifest",
        lambda **_kwargs: {
            "inclusion_status": "excluded",
            "planned_to_observed_coverage": 0.5,
        },
    )
    assert (
        cli.main(
            [
                "evidence-manifest",
                "--result-root",
                "results",
                "--expected-cells",
                "expected.csv",
                "--source",
                "source.py",
                "--universe",
                "diagnostic",
                "--output",
                str(tmp_path / "manifest.json"),
                "--assert-pass",
            ]
        )
        == 1
    )

    monkeypatch.setattr(
        evaluation,
        "evaluate_gate",
        lambda *_args, **_kwargs: {
            "decision": "stop",
            "all_gates_pass": False,
        },
    )
    assert (
        cli.main(
            [
                "evaluation-gate",
                "--evidence-manifest",
                "manifest.json",
                "--gate-spec",
                "gate.yaml",
                "--fidelity-verified-method",
                "candidate",
                "--output",
                str(tmp_path / "gate.json"),
                "--assert-pass",
            ]
        )
        == 1
    )

    artifacts = {"summary": tmp_path / "summary.csv"}
    monkeypatch.setattr(evaluation, "build_analysis_bundle", lambda *_args, **_kwargs: artifacts)
    assert (
        cli.main(
            [
                "analyze-evidence",
                "--evidence-manifest",
                "manifest.json",
                "--output-dir",
                str(tmp_path / "analysis"),
            ]
        )
        == 0
    )

    monkeypatch.setattr(
        method_fidelity,
        "evaluate_method_fidelity",
        lambda *_args, **_kwargs: pd.DataFrame(
            {"primary_comparison_eligible": [True, False]}
        ),
    )
    assert (
        cli.main(
            [
                "method-fidelity",
                "--evidence",
                "fidelity.csv",
                "--output",
                str(tmp_path / "fidelity.csv"),
                "--assert-all",
            ]
        )
        == 1
    )

    report = pd.DataFrame(
        {
            "detection_status": [True],
            "valid_control_status": [True],
        }
    )
    monkeypatch.setattr(
        fault_injection,
        "validate_infrastructure",
        lambda *_args, **_kwargs: report,
    )
    monkeypatch.setattr(
        fault_injection,
        "infrastructure_validation_passed",
        lambda _report: True,
    )
    assert (
        cli.main(
            [
                "validate-infrastructure",
                "--fault-spec",
                "faults.yaml",
                "--output",
                str(tmp_path / "faults.csv"),
            ]
        )
        == 0
    )


def test_supported_cifar_materialization_dispatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import coverstress.datasets.vision_materialize as materialize

    bundle = SimpleNamespace(
        source_n=10,
        target_n=20,
        source_cache=tmp_path / "source.npz",
        target_cache=tmp_path / "target.npz",
        source_split_manifest=tmp_path / "source-split.npz",
        target_split_manifest=tmp_path / "target-split.npz",
    )
    monkeypatch.setattr(
        materialize,
        "materialize_cifar10_training_source",
        lambda **_kwargs: bundle,
    )
    monkeypatch.setattr(
        materialize,
        "materialize_cifar10c_bundle",
        lambda **_kwargs: bundle,
    )
    common = [
        "--base-model",
        "vision_resnet50",
        "--output-root",
        str(tmp_path / "data"),
        "--split-dir",
        str(tmp_path / "splits"),
        "--backend",
        "pixel_stats",
        "--weights",
        "none",
        "--source-count",
        "source_train=2",
        "--source-count",
        "source_tune=2",
        "--source-count",
        "source_cal=2",
        "--source-count",
        "target_adapt_unlabeled=0",
        "--source-count",
        "c2st_pool=2",
        "--source-count",
        "target_test=0",
    ]
    assert (
        cli.main(
            [
                "materialize-cifar10-source",
                "--clean-torchvision-root",
                str(tmp_path / "clean"),
                *common,
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "materialize-cifar10c",
                "--archive",
                str(tmp_path / "cifar.tar"),
                "--severity",
                "5",
                "--target-count",
                "source_train=0",
                "--target-count",
                "source_tune=0",
                "--target-count",
                "source_cal=0",
                "--target-count",
                "target_adapt_unlabeled=2",
                "--target-count",
                "c2st_pool=2",
                "--target-count",
                "target_test=2",
                *common,
            ]
        )
        == 0
    )
