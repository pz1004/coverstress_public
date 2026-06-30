from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from coverstress.cli import main
from coverstress.harness import run_synthetic_plan as run_synthetic_plan_module
from coverstress.harness.run_synthetic_plan import run_synthetic_plan


def _plan() -> pd.DataFrame:
    base = {
        "output_artifact": "table1",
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
    }
    return pd.DataFrame(
        [
            {
                **base,
                "experiment_id": "rq1",
                "method": "split",
                "dataset": "synthetic_covariate",
                "cell_plan_id": "rq1_split_cov",
            },
            {
                **base,
                "experiment_id": "rq2",
                "method": "split",
                "dataset": "synthetic_covariate",
                "cell_plan_id": "rq2_split_cov_duplicate",
            },
            {
                **base,
                "experiment_id": "rq3",
                "method": "bbse_label_shift",
                "dataset": "synthetic_covariate",
                "cell_plan_id": "unsupported_method",
            },
        ]
    )


def test_run_synthetic_plan_executes_supported_cells_and_skips_duplicates(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict] = []

    def fake_run_cell(config, *, method_name, rho, seed, output):
        calls.append(
            {
                "dataset": config["dataset"],
                "method": method_name,
                "rho": rho,
                "seed": seed,
                "n_cal": config["n_cal"],
            }
        )
        return SimpleNamespace(cell_id=f"cell_{len(calls)}")

    monkeypatch.setattr(run_synthetic_plan_module, "run_cell", fake_run_cell)
    records, report = run_synthetic_plan(
        _plan(),
        output=tmp_path / "results",
        report_output=tmp_path / "run_report.csv",
        seed_limit=2,
    )

    assert len(records) == 2
    assert [call["seed"] for call in calls] == [0, 1]
    assert set(report["status"]) == {"ran", "skipped"}
    assert "duplicate_scientific_cell" in set(report["reason"])
    assert "method_not_supported_for_dataset" in set(report["reason"])
    assert pd.read_csv(tmp_path / "run_report.csv").shape[0] == len(report)


def test_run_synthetic_plan_filters_by_method_and_max_cells(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    def fake_run_cell(config, *, method_name, rho, seed, output):
        calls.append(seed)
        return SimpleNamespace(cell_id=f"cell_{seed}")

    monkeypatch.setattr(run_synthetic_plan_module, "run_cell", fake_run_cell)
    records, report = run_synthetic_plan(
        _plan(),
        output=tmp_path / "results",
        methods=["split"],
        seed_limit=3,
        max_cells=1,
    )
    assert len(records) == 1
    assert calls == [0]
    assert "max_cells_reached" in set(report["reason"])


def test_run_synthetic_plan_accepts_seed_window(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    def fake_run_cell(config, *, method_name, rho, seed, output):
        calls.append(seed)
        return SimpleNamespace(cell_id=f"cell_{seed}")

    monkeypatch.setattr(run_synthetic_plan_module, "run_cell", fake_run_cell)

    records, report = run_synthetic_plan(
        _plan(),
        output=tmp_path / "results",
        methods=["split"],
        seed_start=1,
        seed_stop=2,
        seed_limit=1,
    )

    assert len(records) == 1
    assert calls == [1]
    assert "duplicate_scientific_cell" in set(report["reason"])


def test_run_synthetic_plan_rejects_invalid_seed_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed_start"):
        run_synthetic_plan(
            _plan(),
            output=tmp_path / "results",
            seed_start=2,
            seed_stop=1,
        )


def test_run_synthetic_plan_cli_writes_report(tmp_path: Path, monkeypatch) -> None:
    def fake_run_cell(config, *, method_name, rho, seed, output):
        return SimpleNamespace(cell_id=f"cell_{seed}")

    monkeypatch.setattr(run_synthetic_plan_module, "run_cell", fake_run_cell)
    plan_path = tmp_path / "plan.csv"
    report_path = tmp_path / "report.csv"
    _plan().to_csv(plan_path, index=False)
    exit_code = main(
        [
            "run-synthetic-plan",
            "--plan",
            str(plan_path),
            "--output",
            str(tmp_path / "results"),
            "--report-output",
            str(report_path),
            "--seed-limit",
            "1",
            "--seed-start",
            "1",
            "--seed-stop",
            "1",
        ]
    )
    assert exit_code == 0
    report = pd.read_csv(report_path)
    assert "ran" in set(report["status"])
    assert 1 in set(report.loc[report["status"].eq("ran"), "seed"].astype(int))
