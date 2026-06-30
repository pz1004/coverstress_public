from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from coverstress.cli import main
from coverstress.harness.run_temporal_plan import run_temporal_plan

run_temporal_plan_module = importlib.import_module("coverstress.harness.run_temporal_plan")


def _rq4_plan() -> pd.DataFrame:
    base = {
        "experiment_id": "rq4",
        "output_artifact": "figure4",
        "tier": "time_series",
        "task_family": "forecasting",
        "shift": "temporal",
        "native_intensity": 0.1,
        "intensity_label": "rho_0.1",
        "intensity_source": "rho_grid",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 2,
        "seed_count": 3,
        "n_cal": 500,
        "base_model_id": "ts_xgboost_direct",
        "cell_count": 3,
        "status": "planned_not_run",
        "requires_external_data": False,
        "domain_detail": "fixture",
        "source_config": "fixture.yaml",
    }
    rows = [
        {
            **base,
            "method": "split",
            "dataset": "ts_stream",
            "horizon": horizon,
            "cell_plan_id": f"rq4_split_ts_h{horizon}",
        }
        for horizon in [1, 3, 6, 12]
    ]
    rows.append(
        {
            **base,
            "method": "split",
            "dataset": "synthetic_covariate",
            "horizon": 1,
            "cell_plan_id": "unsupported_dataset",
        }
    )
    return pd.DataFrame(rows)


def _rq1b_plan() -> pd.DataFrame:
    base = {
        "experiment_id": "rq1b",
        "output_artifact": "table2",
        "tier": "time_series",
        "task_family": "forecasting",
        "shift": "temporal",
        "native_intensity": 0.25,
        "intensity_label": "rho_0.25",
        "intensity_source": "rho_grid",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 1,
        "seed_count": 2,
        "n_cal": 500,
        "base_model_id": "ts_xgboost_direct",
        "cell_count": 2,
        "status": "planned_not_run",
        "requires_external_data": False,
        "domain_detail": "fixture",
        "source_config": "fixture.yaml",
    }
    return pd.DataFrame(
        [
            {
                **base,
                "method": "cqr",
                "dataset": "ts_stream",
                "horizon": horizon,
                "cell_plan_id": f"rq1b_cqr_ts_h{horizon}",
            }
            for horizon in [1, 3, 6, 12]
        ]
        + [
            {
                **base,
                "method": "mscp",
                "dataset": "ts_stream",
                "horizon": 1,
                "cell_plan_id": "rq1b_unsupported_method",
            }
        ]
    )


def _fake_temporal_runner(calls: list[dict]):
    def run(config, *, output):
        calls.append(config)
        method = config["methods"][0]
        seed = config["seeds"][0]
        intensity = config.get("rhos", [config.get("rho")])[0]
        return [
            SimpleNamespace(
                cell_id=f"{method}_{seed}_{horizon}",
                method=method,
                horizon=horizon,
                seed=seed,
                dataset=config["dataset"],
                base_model_id=config["base_model_id"],
                native_intensity=intensity,
            )
            for horizon in [1, 3, 6, 12]
        ]

    return run


def test_run_temporal_plan_accepts_rq1b_temporal_cqr(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_temporal_plan_module.RUNNERS,
        "ts_stream_smoke",
        _fake_temporal_runner(calls),
    )

    records, report = run_temporal_plan(
        _rq1b_plan(),
        output=tmp_path / "records",
        datasets=["ts_stream"],
        methods=["cqr", "mscp"],
        seed_limit=1,
    )

    assert len(calls) == 1
    assert calls[0]["experiment_id"] == "planned_rq1b_ts_stream_ts_xgboost_direct"
    assert calls[0]["methods"] == ["cqr"]
    assert calls[0]["rhos"] == [0.25]
    assert len(records) == 4
    assert len(report.loc[report["status"].eq("ran")]) == 4
    assert "method_not_supported" in set(report["reason"])


def test_run_temporal_plan_groups_horizons_and_reports_rows(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_temporal_plan_module.RUNNERS,
        "ts_stream_smoke",
        _fake_temporal_runner(calls),
    )

    records, report = run_temporal_plan(
        _rq4_plan(),
        output=tmp_path / "records",
        report_output=tmp_path / "report.csv",
        datasets=["ts_stream", "synthetic_covariate"],
        methods=["split"],
        seed_limit=2,
    )

    assert len(calls) == 2
    assert [call["seeds"][0] for call in calls] == [0, 1]
    assert {call["rhos"][0] for call in calls} == {0.1}
    assert len(records) == 8
    assert len(report.loc[report["status"].eq("ran")]) == 8
    assert "dataset_base_model_not_supported" in set(report["reason"])
    assert pd.read_csv(tmp_path / "report.csv").shape[0] == len(report)


def test_run_temporal_plan_max_cells_limits_execution_bundles(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_temporal_plan_module.RUNNERS,
        "ts_stream_smoke",
        _fake_temporal_runner(calls),
    )

    records, report = run_temporal_plan(
        _rq4_plan(),
        output=tmp_path / "records",
        datasets=["ts_stream"],
        methods=["split"],
        seed_limit=2,
        max_cells=1,
    )

    assert len(calls) == 1
    assert len(records) == 4
    assert "max_cells_reached" in set(report["reason"])


def test_run_temporal_plan_accepts_seed_window(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_temporal_plan_module.RUNNERS,
        "ts_stream_smoke",
        _fake_temporal_runner(calls),
    )

    records, report = run_temporal_plan(
        _rq4_plan(),
        output=tmp_path / "records",
        datasets=["ts_stream"],
        methods=["split"],
        seed_start=2,
        seed_stop=2,
    )

    assert len(calls) == 1
    assert calls[0]["seeds"] == [2]
    assert len(records) == 4
    assert set(report["status"]) == {"ran"}


def test_run_temporal_plan_rejects_invalid_seed_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed_start"):
        run_temporal_plan(
            _rq4_plan(),
            output=tmp_path / "records",
            seed_start=2,
            seed_stop=1,
        )


def test_run_temporal_plan_cli_writes_report(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setitem(
        run_temporal_plan_module.RUNNERS,
        "ts_stream_smoke",
        _fake_temporal_runner(calls),
    )
    plan_path = tmp_path / "plan.csv"
    report_path = tmp_path / "report.csv"
    _rq4_plan().to_csv(plan_path, index=False)

    exit_code = main(
        [
            "run-temporal-plan",
            "--plan",
            str(plan_path),
            "--output",
            str(tmp_path / "records"),
            "--report-output",
            str(report_path),
            "--dataset",
            "ts_stream",
            "--method",
            "split",
            "--seed-limit",
            "1",
            "--seed-start",
            "2",
            "--seed-stop",
            "2",
        ]
    )

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0]["seeds"] == [2]
    report = pd.read_csv(report_path)
    assert set(report["status"]) == {"ran"}
