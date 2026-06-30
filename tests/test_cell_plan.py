from __future__ import annotations

from pathlib import Path

import pandas as pd

from coverstress.analysis.cell_plan import build_cell_plan, summarize_cell_plan
from coverstress.cli import main


def test_cell_plan_summary_declares_rq_outputs_and_counts(tmp_path: Path) -> None:
    plan = build_cell_plan(tmp_path / "cell_plan.csv")
    summary = summarize_cell_plan(plan, tmp_path / "cell_plan_summary.csv")

    assert set(summary["experiment_id"]) == {"rq1", "rq1b", "rq2", "rq3", "rq4", "rq5"}
    assert set(summary["output_artifact"]) == {
        "table1",
        "table2",
        "figure2",
        "table3",
        "figure4",
        "figure5",
    }
    assert int(summary["planned_cell_count"].sum()) == int(plan["cell_count"].sum())
    assert pd.read_csv(tmp_path / "cell_plan.csv").shape[0] == len(plan)


def test_cell_plan_includes_temporal_horizon_grid() -> None:
    plan = build_cell_plan(experiments=["rq4"])
    rq4 = plan.loc[plan["experiment_id"] == "rq4"]
    assert set(pd.to_numeric(rq4["horizon"], errors="coerce").dropna().astype(int)) == {
        1,
        3,
        6,
        12,
    }
    assert {"synthetic_temporal", "ts_stream", "electricity_load"}.issubset(
        set(rq4["dataset"])
    )
    assert {"split", "enbpi", "aci", "agaci", "cptc", "mscp"} == set(rq4["method"])


def test_cell_plan_keeps_logistic_weighting_out_of_vision() -> None:
    plan = build_cell_plan(experiments=["rq3"])
    vision_methods = set(plan.loc[plan["tier"] == "vision", "method"])
    assert vision_methods == {"split", "lr_qr"}
    assert "weighted_estimated_logistic" not in vision_methods
    assert not (
        (plan["tier"] == "vision") & (plan["method"] == "weighted_estimated_logistic")
    ).any()


def test_cell_plan_expanded_uses_concrete_seeds() -> None:
    plan = build_cell_plan(experiments=["rq5"], expand_seeds=True)
    assert set(plan["seed"].head(100).astype(int)).issubset(set(range(100)))
    assert set(plan["cell_count"]) == {1}
    assert set(plan["seed_count"]) == {1}
    assert plan["cell_plan_id"].is_unique


def test_cell_plan_filters_rq5_by_openml_task_calibration_capacity() -> None:
    plan = build_cell_plan(experiments=["rq5"])
    openml = plan.loc[plan["dataset"] == "openml_temporal"]
    task31 = openml.loc[openml["domain_detail"] == "task_id=31"]
    task7592 = openml.loc[openml["domain_detail"] == "task_id=7592"]

    assert set(task31["n_cal"].astype(int)) == {50, 100, 200, 500}
    assert set(task7592["n_cal"].astype(int)) == {50, 100, 200, 500, 1000, 2000}
    assert int(task31["cell_count"].sum()) == 800
    assert int(task7592["cell_count"].sum()) == 1200
    assert set(task31["max_n_cal"].astype(int)) == {500}
    assert task31["capacity_note"].str.contains("disjoint_split_roles").all()


def test_cell_plan_cli_writes_plan_and_summary(tmp_path: Path) -> None:
    plan_path = tmp_path / "cell_plan.csv"
    summary_path = tmp_path / "cell_plan_summary.csv"
    exit_code = main(
        [
            "cell-plan",
            "--experiment",
            "rq4",
            "--output",
            str(plan_path),
            "--summary-output",
            str(summary_path),
        ]
    )
    assert exit_code == 0
    plan = pd.read_csv(plan_path)
    summary = pd.read_csv(summary_path)
    assert set(plan["experiment_id"]) == {"rq4"}
    assert int(summary["planned_cell_count"].iloc[0]) == int(plan["cell_count"].sum())
