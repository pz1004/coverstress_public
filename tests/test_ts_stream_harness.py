from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from coverstress.analysis.make_figures import make_figure4_data
from coverstress.datasets.forecasting import make_direct_forecast_tensors
from coverstress.datasets.ts_stream import (
    build_ts_stream_rolling_manifest,
    generate_controlled_ar_stream,
)
from coverstress.harness.run_group import run_group


def test_controlled_ar_stream_is_deterministic_and_manifest_yields_requested_n_cal() -> None:
    manifest = build_ts_stream_rolling_manifest(
        n_train=40,
        n_tune=16,
        n_cal=24,
        n_adapt=16,
        n_c2st=16,
        n_test=20,
        lags=[1, 4, 8],
        horizons=[1, 3, 6, 12],
    )
    first = generate_controlled_ar_stream(
        n_total=sum(len(indices) for indices in manifest.splits.values()),
        rho=0.25,
        seed=11,
    )
    second = generate_controlled_ar_stream(
        n_total=sum(len(indices) for indices in manifest.splits.values()),
        rho=0.25,
        seed=11,
    )
    np.testing.assert_allclose(first.series, second.series)

    bundle = make_direct_forecast_tensors(
        first.series,
        split_manifest=manifest,
        lags=[1, 4, 8],
        horizons=[1, 3, 6, 12],
        seed=0,
        ensemble_size=2,
        model_kwargs={"n_estimators": 5, "max_depth": 1, "learning_rate": 0.1},
    )
    assert bundle.y_cal.shape == (24, 4)
    assert bundle.y_test.shape == (20, 4)


def test_ts_stream_smoke_run_group_writes_plan_like_horizon_records(tmp_path: Path) -> None:
    config = {
        "experiment_id": "fixture_ts_stream",
        "experiment_type": "ts_stream_smoke",
        "dataset": "ts_stream",
        "shift": "temporal",
        "alpha": 0.1,
        "n_train": 40,
        "n_tune": 16,
        "n_cal": 24,
        "n_adapt": 16,
        "n_c2st": 16,
        "n_test": 20,
        "seeds": [0],
        "rhos": [0.0],
        "methods": ["split", "mscp", "cptc"],
        "horizons": [1, 3, 6, 12],
        "lags": [1, 4, 8],
        "base_model_id": "ts_xgboost_direct",
        "architecture_family": "tree_ensemble",
        "ensemble_size": 2,
        "c2st_sample_n": 32,
        "model_kwargs": {"n_estimators": 5, "max_depth": 1, "learning_rate": 0.1},
        "method_params": {"cptc": {"gamma": 0.02, "min_residuals": 3}},
    }
    config_path = tmp_path / "ts_stream.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records")

    assert len(records) == 3 * 4
    assert sorted({record.method for record in records}) == ["cptc", "mscp", "split"]
    assert sorted({record.horizon for record in records}) == [1, 3, 6, 12]
    assert {record.dataset for record in records} == {"ts_stream"}
    assert {record.n_cal for record in records} == {24}
    assert all(record.base_model_fingerprint for record in records)
    assert {record.temporal_update_count for record in records if record.method == "split"} == {0}
    assert {record.temporal_update_count for record in records if record.method == "cptc"} == {20}
    assert len(list((tmp_path / "records").glob("*.json"))) == len(records)

    figure4 = make_figure4_data(tmp_path / "records", tmp_path / "figure4.csv")
    assert sorted(figure4["horizon"].astype(int).unique()) == [1, 3, 6, 12]


def test_ts_stream_smoke_supports_autoarima_base_model(tmp_path: Path) -> None:
    config = {
        "experiment_id": "fixture_ts_stream_autoarima",
        "experiment_type": "ts_stream_smoke",
        "dataset": "ts_stream",
        "shift": "temporal",
        "alpha": 0.1,
        "n_train": 32,
        "n_tune": 12,
        "n_cal": 16,
        "n_adapt": 12,
        "n_c2st": 12,
        "n_test": 14,
        "seeds": [0],
        "rhos": [0.0],
        "methods": ["split", "mscp"],
        "horizons": [1, 3, 6, 12],
        "lags": [1, 4, 8],
        "base_model_id": "ts_autoarima",
        "architecture_family": "statistical_forecaster",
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
    config_path = tmp_path / "ts_stream_autoarima.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records_autoarima")

    assert len(records) == 2 * 4
    assert sorted({record.method for record in records}) == ["mscp", "split"]
    assert {record.base_model_id for record in records} == {"ts_autoarima"}
    assert {record.architecture_family for record in records} == {"statistical_forecaster"}
    assert {record.n_cal for record in records} == {16}
    assert all(record.base_model_fingerprint for record in records)
