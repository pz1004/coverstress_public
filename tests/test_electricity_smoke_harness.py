from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml

from coverstress.analysis.make_figures import make_figure4_data
from coverstress.datasets.electricity_load import select_active_electricity_meters
from coverstress.datasets.splits import build_ordered_split_manifest, save_split_manifest
from coverstress.harness.run_group import run_group


def _long_frame(path: Path) -> Path:
    t = np.arange(220, dtype=float)
    load = 50.0 + 4.0 * np.sin(t / 8.0) + 0.1 * t
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2011-01-01", periods=len(t), freq="15min"),
            "meter_id": "MT_ACTIVE",
            "load": load,
        }
    )
    frame.to_csv(path, index=False)
    return path


def _split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="electricity_load",
        n_total=220,
        counts={
            "source_train": 60,
            "source_tune": 30,
            "source_cal": 35,
            "target_adapt_unlabeled": 25,
            "c2st_pool": 35,
            "target_test": 35,
        },
        metadata={"index_unit": "per_meter_timestamp"},
    )
    return save_split_manifest(manifest, path)


def test_active_electricity_meter_selection_uses_nonzero_columns(tmp_path: Path) -> None:
    payload = "\n".join(
        [
            '"";"MT_ZERO";"MT_ACTIVE";"MT_SMALL"',
            '"2011-01-01 00:15:00";0;5,0;1,0',
            '"2011-01-01 00:30:00";0;7,0;0',
            '"2011-01-01 00:45:00";0;9,0;0',
        ]
    )
    archive = tmp_path / "electricity.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("LD2011_2014.txt", payload)
    assert select_active_electricity_meters(archive, nrows=3, max_meters=1) == ["MT_ACTIVE"]


def test_electricity_smoke_run_group_writes_figure4_records(tmp_path: Path) -> None:
    config = {
        "experiment_id": "fixture_electricity",
        "experiment_type": "electricity_smoke",
        "dataset": "electricity_load",
        "shift": "temporal",
        "rho": 1.0,
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["split", "mscp", "enbpi", "cptc"],
        "horizons": [1, 3, 6, 12],
        "long_path": str(_long_frame(tmp_path / "electricity.csv")),
        "split_manifest": str(_split(tmp_path / "electricity_split.npz")),
        "meter_id": "MT_ACTIVE",
        "base_model_id": "ts_xgboost_direct",
        "architecture_family": "tree_ensemble",
        "lags": [1, 4, 8],
        "ensemble_size": 2,
        "c2st_sample_n": 32,
        "model_kwargs": {"n_estimators": 5, "max_depth": 1, "learning_rate": 0.1},
        "method_params": {"cptc": {"gamma": 0.02}},
    }
    config_path = tmp_path / "smoke_electricity.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "records"

    records = run_group(config_path, output=output)
    assert len(records) == 4 * 4
    assert sorted({record.method for record in records}) == ["cptc", "enbpi", "mscp", "split"]
    assert sorted({record.horizon for record in records}) == [1, 3, 6, 12]
    assert {record.n_cal for record in records} == {24}
    assert all(record.base_model_fingerprint for record in records)
    assert len(list(output.glob("*.json"))) == len(records)

    figure4 = make_figure4_data(output, tmp_path / "figure4.csv")
    assert sorted(figure4["horizon"].astype(int).unique()) == [1, 3, 6, 12]
    assert {"absolute_gap_mean", "mean_interval_length"}.issubset(figure4.columns)


def test_electricity_smoke_supports_multiple_base_models(tmp_path: Path) -> None:
    config = {
        "experiment_id": "fixture_electricity_multi_base",
        "experiment_type": "electricity_smoke",
        "dataset": "electricity_load",
        "shift": "temporal",
        "rho": 1.0,
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["mscp"],
        "horizons": [1, 3, 6, 12],
        "long_path": str(_long_frame(tmp_path / "electricity.csv")),
        "split_manifest": str(_split(tmp_path / "electricity_split.npz")),
        "meter_id": "MT_ACTIVE",
        "base_model_ids": ["ts_xgboost_direct", "ts_autoarima"],
        "architecture_by_base_model": {
            "ts_xgboost_direct": "tree_ensemble",
            "ts_autoarima": "statistical_forecaster",
        },
        "lags": [1, 4, 8],
        "ensemble_size": 2,
        "c2st_sample_n": 32,
        "model_kwargs_by_base_model": {
            "ts_xgboost_direct": {"n_estimators": 5, "max_depth": 1, "learning_rate": 0.1},
            "ts_autoarima": {
                "seasonal": False,
                "d": 0,
                "start_p": 0,
                "start_q": 0,
                "max_p": 0,
                "max_q": 0,
                "stepwise": True,
            },
        },
    }
    config_path = tmp_path / "smoke_electricity_multi_base.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records_multi")
    assert len(records) == 2 * 4
    assert sorted({record.base_model_id for record in records}) == [
        "ts_autoarima",
        "ts_xgboost_direct",
    ]
    assert sorted({record.architecture_family for record in records}) == [
        "statistical_forecaster",
        "tree_ensemble",
    ]
