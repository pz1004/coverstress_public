from __future__ import annotations

from pathlib import Path

import yaml

from coverstress.analysis.make_figures import make_figure4_data
from coverstress.harness.run_group import run_group
from coverstress.harness.run_temporal_smoke import run_temporal_smoke


def test_temporal_smoke_run_group_writes_horizon_records(tmp_path: Path) -> None:
    output = tmp_path / "records"
    records = run_group("configs/experiments/smoke_temporal.yaml", output=output)
    assert len(records) == 4 * 2 * 2 * 4
    assert sorted({record.horizon for record in records}) == [1, 3, 6, 12]
    assert sorted({record.method for record in records}) == ["aci", "agaci", "enbpi", "mscp"]
    assert {record.divergence_heldout for record in records} == {False}
    assert {record.divergence_heldout_eval_n for record in records} == {0}
    assert len(list(output.glob("*.json"))) == len(records)

    figure4 = make_figure4_data(output, tmp_path / "figure4.csv")
    assert sorted(figure4["horizon"].astype(int).unique()) == [1, 3, 6, 12]
    assert {"absolute_gap_mean", "mean_interval_length"}.issubset(figure4.columns)


def test_temporal_smoke_supports_plan_declared_split_and_cptc(tmp_path: Path) -> None:
    records = run_temporal_smoke(
        {
            "experiment_id": "test_plan_rq4_temporal",
            "dataset": "synthetic_temporal",
            "shift": "temporal",
            "base_model_id": "ts_xgboost_direct",
            "architecture_family": "tree_ensemble",
            "alpha": 0.1,
            "n_cal": 32,
            "n_test": 12,
            "seeds": [0],
            "rhos": [0.0],
            "horizons": [1, 3, 6, 12],
            "methods": ["split", "cptc"],
            "method_params": {"cptc": {"gamma": 0.02, "min_residuals": 3}},
        },
        output=tmp_path / "records",
    )

    assert len(records) == 2 * 4
    assert sorted({record.method for record in records}) == ["cptc", "split"]
    assert sorted({record.horizon for record in records}) == [1, 3, 6, 12]
    assert {record.n_cal for record in records} == {32}
    assert {record.temporal_state_reset for record in records if record.method == "split"} == {
        "none"
    }
    assert {record.temporal_state_reset for record in records if record.method == "cptc"} == {
        "warm_start"
    }
    assert {record.temporal_update_count for record in records if record.method == "split"} == {0}
    assert {record.temporal_update_count for record in records if record.method == "cptc"} == {12}


def test_synthetic_temporal_forecast_smoke_uses_registered_base_model(
    tmp_path: Path,
) -> None:
    config = {
        "experiment_id": "fixture_synthetic_temporal_forecast",
        "experiment_type": "synthetic_temporal_forecast_smoke",
        "dataset": "synthetic_temporal",
        "shift": "temporal",
        "base_model_id": "ts_autoarima",
        "architecture_family": "statistical_forecaster",
        "alpha": 0.1,
        "n_train": 32,
        "n_tune": 12,
        "n_cal": 16,
        "n_adapt": 12,
        "n_c2st": 12,
        "n_test": 14,
        "seeds": [0],
        "rhos": [0.0],
        "horizons": [1, 3, 6, 12],
        "lags": [1, 4, 8],
        "methods": ["split", "mscp"],
        "ensemble_size": 2,
        "c2st_sample_n": 24,
        "model_kwargs": {
            "seasonal": False,
            "d": 0,
            "start_p": 0,
            "start_q": 0,
            "max_p": 0,
            "max_q": 0,
            "stepwise": True,
        },
    }
    config_path = tmp_path / "synthetic_temporal_forecast.yaml"

    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records_forecast")

    assert len(records) == 2 * 4
    assert sorted({record.method for record in records}) == ["mscp", "split"]
    assert {record.base_model_id for record in records} == {"ts_autoarima"}
    assert {record.architecture_family for record in records} == {"statistical_forecaster"}
    assert {record.n_cal for record in records} == {16}
    assert {record.split_manifest_id for record in records} != {"synthetic_temporal_smoke"}
    assert all(record.base_model_fingerprint for record in records)
