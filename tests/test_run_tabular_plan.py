from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from coverstress.cli import main
from coverstress.harness.run_tabular_plan import run_tabular_plan

run_tabular_plan_module = importlib.import_module("coverstress.harness.run_tabular_plan")


def _base_row() -> dict:
    return {
        "experiment_id": "rq1",
        "output_artifact": "table1",
        "tier": "tabular",
        "task_family": "classification",
        "shift": "covariate",
        "native_intensity": 1.0,
        "intensity_label": "configured_domain_shift",
        "intensity_source": "measured_domain_shift",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 2,
        "seed_count": 3,
        "n_cal": 500,
        "base_model_id": "tabular_xgboost",
        "horizon": "",
        "cell_count": 3,
        "status": "planned_not_run",
        "requires_external_data": True,
        "domain_detail": "fixture",
        "source_config": "fixture.yaml",
    }


def _tabular_plan() -> pd.DataFrame:
    base = _base_row()
    return pd.DataFrame(
        [
            {
                **base,
                "method": "split",
                "dataset": "folktables",
                "cell_plan_id": "rq1_split_cov",
            },
            {
                **base,
                "experiment_id": "rq2",
                "method": "split",
                "dataset": "folktables",
                "cell_plan_id": "rq2_split_cov_duplicate",
            },
            {
                **base,
                "method": "bbse_label_shift",
                "dataset": "folktables",
                "cell_plan_id": "unsupported_covariate_bbse",
            },
            {
                **base,
                "method": "split",
                "dataset": "folktables",
                "n_cal": 100,
                "cell_plan_id": "supported_smaller_n_cal",
            },
            {
                **base,
                "method": "split",
                "dataset": "folktables",
                "n_cal": 1000,
                "cell_plan_id": "supported_high_n_cal",
            },
            {
                **base,
                "method": "split",
                "dataset": "folktables",
                "n_cal": 3000,
                "cell_plan_id": "unsupported_n_cal_capacity",
            },
        ]
    )


def _openml_plan() -> pd.DataFrame:
    row = {
        **_base_row(),
        "experiment_id": "rq1b",
        "output_artifact": "table2",
        "method": "aps",
        "dataset": "openml_temporal",
        "shift": "temporal",
        "base_model_id": "tabular_mlp",
        "cell_plan_id": "openml_aps",
        "domain_detail": "task_id=31",
    }
    return pd.DataFrame([row])


def _openml_multitask_plan() -> pd.DataFrame:
    base = _openml_plan().iloc[0].to_dict()
    return pd.DataFrame(
        [
            {
                **base,
                "cell_plan_id": "openml_task31_split",
                "method": "split",
                "n_cal": 500,
                "domain_detail": "task_id=31",
            },
            {
                **base,
                "cell_plan_id": "openml_task7592_split",
                "method": "split",
                "n_cal": 1000,
                "domain_detail": "task_id=7592",
            },
        ]
    )


def _fake_runner(calls: list[dict]):
    def run(config, *, output):
        calls.append(config)
        method = config["methods"][0]
        seed = config["seeds"][0]
        return [
            SimpleNamespace(
                cell_id=f"{config['dataset']}_{method}_{seed}",
                method=method,
                seed=seed,
                dataset=config["dataset"],
                base_model_id=config["base_model_id"],
            )
        ]

    return run


def test_run_tabular_plan_executes_supported_cells_and_skips_duplicates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_tabular_plan_module.RUNNERS,
        "tabular_smoke",
        _fake_runner(calls),
    )

    records, report = run_tabular_plan(
        _tabular_plan(),
        output=tmp_path / "records",
        report_output=tmp_path / "report.csv",
        seed_limit=2,
    )

    assert len(records) == 6
    assert [call["seeds"][0] for call in calls] == [0, 1, 0, 1, 0, 1]
    assert [call["n_cal_override"] for call in calls] == [500, 500, 100, 100, 1000, 1000]
    assert "duplicate_scientific_cell" in set(report["reason"])
    assert "method_not_supported_for_dataset_shift" in set(report["reason"])
    assert "n_cal_exceeds_template_capacity" in set(report["reason"])
    assert pd.read_csv(tmp_path / "report.csv").shape[0] == len(report)


def test_run_tabular_plan_routes_openml_and_base_model(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_tabular_plan_module.RUNNERS,
        "openml_temporal_smoke",
        _fake_runner(calls),
    )

    records, report = run_tabular_plan(
        _openml_plan(),
        output=tmp_path / "records",
        base_models=["tabular_mlp"],
        methods=["aps"],
        seed_limit=1,
    )

    assert len(records) == 1
    assert len(calls) == 1
    assert calls[0]["experiment_type"] == "openml_temporal_smoke"
    assert calls[0]["base_model_id"] == "tabular_mlp"
    assert calls[0]["architecture_family"] == "tabular_mlp"
    assert calls[0]["methods"] == ["aps"]
    assert calls[0]["task_id"] == 31
    assert set(report["status"]) == {"ran"}


def test_run_tabular_plan_routes_openml_task_specific_templates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_tabular_plan_module.RUNNERS,
        "openml_temporal_smoke",
        _fake_runner(calls),
    )

    records, report = run_tabular_plan(
        _openml_multitask_plan(),
        output=tmp_path / "records",
        base_models=["tabular_mlp"],
        methods=["split"],
        seed_limit=1,
    )

    assert len(records) == 2
    assert [call["task_id"] for call in calls] == [31, 7592]
    assert [call["n_cal_override"] for call in calls] == [500, 1000]
    assert calls[1]["split_manifest"] == "configs/splits/openml_task7592_calgrid.npz"
    assert report["domain_detail"].tolist() == ["task_id=31", "task_id=7592"]
    assert set(report["status"]) == {"ran"}


def test_run_tabular_plan_accepts_seed_window(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_tabular_plan_module.RUNNERS,
        "tabular_smoke",
        _fake_runner(calls),
    )

    records, report = run_tabular_plan(
        _tabular_plan(),
        output=tmp_path / "records",
        methods=["split"],
        seed_start=1,
        seed_stop=1,
    )

    assert len(records) == 3
    assert [call["seeds"][0] for call in calls] == [1, 1, 1]
    assert [call["n_cal_override"] for call in calls] == [500, 100, 1000]
    assert "duplicate_scientific_cell" in set(report["reason"])


def test_run_tabular_plan_rejects_invalid_seed_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed_start"):
        run_tabular_plan(
            _tabular_plan(),
            output=tmp_path / "records",
            seed_start=2,
            seed_stop=1,
        )


def test_run_tabular_plan_cli_writes_report(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_tabular_plan_module.RUNNERS,
        "tabular_smoke",
        _fake_runner(calls),
    )
    plan_path = tmp_path / "plan.csv"
    report_path = tmp_path / "report.csv"
    _tabular_plan().to_csv(plan_path, index=False)

    exit_code = main(
        [
            "run-tabular-plan",
            "--plan",
            str(plan_path),
            "--output",
            str(tmp_path / "records"),
            "--report-output",
            str(report_path),
            "--dataset",
            "folktables",
            "--method",
            "split",
            "--seed-limit",
            "1",
            "--seed-start",
            "1",
            "--seed-stop",
            "1",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 3
    assert [call["seeds"][0] for call in calls] == [1, 1, 1]
    assert [call["n_cal_override"] for call in calls] == [500, 100, 1000]
    report = pd.read_csv(report_path)
    assert "ran" in set(report["status"])
