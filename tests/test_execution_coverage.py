from __future__ import annotations

from pathlib import Path

import pandas as pd

from coverstress.analysis.execution_coverage import (
    execution_coverage_report,
    summarize_execution_coverage,
)
from coverstress.cli import main
from coverstress.utils import write_json


def _plan() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment_id": "rq1",
                "output_artifact": "table1",
                "method": "split",
                "dataset": "synthetic_covariate",
                "tier": "synthetic",
                "task_family": "classification",
                "shift": "covariate",
                "native_intensity": 0.0,
                "intensity_label": "rho_0",
                "intensity_source": "rho_grid",
                "seed": "*",
                "seed_start": 0,
                "seed_stop": 2,
                "seed_count": 3,
                "n_cal": 500,
                "base_model_id": "sklearn_logistic",
                "horizon": "",
                "cell_count": 3,
                "status": "planned_not_run",
                "requires_external_data": False,
                "domain_detail": "fixture",
                "source_config": "fixture.yaml",
                "cell_plan_id": "plan1",
            },
            {
                "experiment_id": "rq1",
                "output_artifact": "table1",
                "method": "split",
                "dataset": "synthetic_label",
                "tier": "synthetic",
                "task_family": "classification",
                "shift": "label",
                "native_intensity": 0.0,
                "intensity_label": "rho_0",
                "intensity_source": "rho_grid",
                "seed": "*",
                "seed_start": 0,
                "seed_stop": 2,
                "seed_count": 3,
                "n_cal": 500,
                "base_model_id": "sklearn_logistic",
                "horizon": "",
                "cell_count": 3,
                "status": "planned_not_run",
                "requires_external_data": False,
                "domain_detail": "fixture",
                "source_config": "fixture.yaml",
                "cell_plan_id": "plan2",
            },
        ]
    )


def _record(seed: int, *, dataset: str = "synthetic_covariate") -> dict:
    return {
        "cell_id": f"cell_{dataset}_{seed}",
        "config_hash": "cfg",
        "method": "split",
        "dataset": dataset,
        "split_manifest_id": "synthetic_generated",
        "source_train_id": "train",
        "source_tune_id": "tune",
        "source_cal_id": "cal",
        "target_adapt_unlabeled_id": "adapt",
        "c2st_pool_id": "c2st",
        "target_test_id": "test",
        "shift": "covariate" if dataset == "synthetic_covariate" else "label",
        "rho": 0.0,
        "native_intensity": 0.0,
        "realized_intensity": 0.0,
        "realized_c2st_auc": 0.5,
        "divergence_estimator_id": "fixture",
        "divergence_feature_map": "raw",
        "divergence_sample_n": 100,
        "seed": seed,
        "n_cal": 500,
        "alpha": 0.1,
        "base_model_id": "sklearn_logistic",
        "architecture_family": "linear",
        "horizon": None,
        "cov": 0.9,
        "signed_gap": 0.0,
        "base_model_fingerprint": "fp",
        "lib_versions": {"numpy": "fixture"},
    }


def _write_records(root: Path, records: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for idx, record in enumerate(records):
        write_json(root / f"{idx:03d}.json", record)


def test_execution_coverage_separates_openml_task_domains(tmp_path: Path) -> None:
    plan = pd.DataFrame(
        [
            {
                **_plan().iloc[0].to_dict(),
                "cell_plan_id": "task31",
                "dataset": "openml_temporal",
                "shift": "temporal",
                "native_intensity": 1.0,
                "domain_detail": "task_id=31",
            },
            {
                **_plan().iloc[0].to_dict(),
                "cell_plan_id": "task7592",
                "dataset": "openml_temporal",
                "shift": "temporal",
                "native_intensity": 1.0,
                "domain_detail": "task_id=7592",
            },
        ]
    )
    record = {
        **_record(0, dataset="openml_temporal"),
        "shift": "temporal",
        "rho": 1.0,
        "native_intensity": 1.0,
        "domain_detail": "task_id=7592",
    }
    results = tmp_path / "results"
    _write_records(results, [record])

    report = execution_coverage_report(plan, results)

    assert int(report.loc[report["cell_plan_id"] == "task31", "observed_cell_count"].iloc[0]) == 0
    assert int(report.loc[report["cell_plan_id"] == "task7592", "observed_cell_count"].iloc[0]) == 1


def test_execution_coverage_separates_imagenetc_archive_domains(tmp_path: Path) -> None:
    plan = pd.DataFrame(
        [
            {
                **_plan().iloc[0].to_dict(),
                "cell_plan_id": "imagenetc_noise",
                "dataset": "imagenetc",
                "tier": "vision",
                "native_intensity": 1.0,
                "domain_detail": "noise",
                "base_model_id": "vision_resnet50",
            },
            {
                **_plan().iloc[0].to_dict(),
                "cell_plan_id": "imagenetc_blur",
                "dataset": "imagenetc",
                "tier": "vision",
                "native_intensity": 1.0,
                "domain_detail": "blur",
                "base_model_id": "vision_resnet50",
            },
        ]
    )
    record = {
        **_record(0, dataset="imagenetc"),
        "shift": "covariate",
        "native_intensity": 1.0,
        "domain_detail": "blur",
        "base_model_id": "vision_resnet50",
    }
    results = tmp_path / "results"
    _write_records(results, [record])

    report = execution_coverage_report(plan, results)

    assert (
        int(report.loc[report["cell_plan_id"] == "imagenetc_noise", "observed_cell_count"].iloc[0])
        == 0
    )
    assert (
        int(report.loc[report["cell_plan_id"] == "imagenetc_blur", "observed_cell_count"].iloc[0])
        == 1
    )


def test_execution_coverage_reports_partial_and_missing_rows(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record(0), _record(2)])
    report = execution_coverage_report(_plan(), results)
    first = report.loc[report["cell_plan_id"] == "plan1"].iloc[0]
    second = report.loc[report["cell_plan_id"] == "plan2"].iloc[0]
    assert int(first["observed_cell_count"]) == 2
    assert first["execution_status"] == "partial"
    assert float(first["coverage_fraction"]) == 2 / 3
    assert int(second["observed_cell_count"]) == 0
    assert second["execution_status"] == "missing"


def test_execution_coverage_summary_counts_planned_and_observed(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record(0), _record(1), _record(2)])
    coverage = execution_coverage_report(_plan(), results)
    summary = summarize_execution_coverage(coverage, tmp_path / "coverage_summary.csv")
    row = summary.iloc[0]
    assert int(row["planned_cell_count"]) == 6
    assert int(row["observed_cell_count"]) == 3
    assert int(row["complete_row_count"]) == 1
    assert int(row["missing_row_count"]) == 1
    assert pd.read_csv(tmp_path / "coverage_summary.csv").shape[0] == 1


def test_execution_coverage_cli_writes_outputs(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.csv"
    output = tmp_path / "coverage.csv"
    summary_output = tmp_path / "coverage_summary.csv"
    _plan().to_csv(plan_path, index=False)
    results = tmp_path / "results"
    _write_records(results, [_record(0)])

    exit_code = main(
        [
            "execution-coverage",
            "--plan",
            str(plan_path),
            "--results",
            str(results),
            "--output",
            str(output),
            "--summary-output",
            str(summary_output),
        ]
    )
    assert exit_code == 0
    assert pd.read_csv(output).shape[0] == 2
    assert pd.read_csv(summary_output)["observed_cell_count"].iloc[0] == 1
