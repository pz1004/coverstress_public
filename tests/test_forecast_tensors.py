from __future__ import annotations

import numpy as np

from coverstress.datasets.forecasting import (
    build_lagged_forecast_frame,
    make_direct_forecast_tensors,
)
from coverstress.datasets.splits import build_ordered_split_manifest


def _manifest(n_total: int = 180):
    return build_ordered_split_manifest(
        dataset="electricity_load",
        n_total=n_total,
        counts={
            "source_train": 50,
            "source_tune": 20,
            "source_cal": 25,
            "target_adapt_unlabeled": 20,
            "c2st_pool": 25,
            "target_test": 40,
        },
        metadata={"index_unit": "per_meter_timestamp"},
    )


def test_lagged_forecast_frame_uses_available_history() -> None:
    series = np.arange(40, dtype=float)
    frame = build_lagged_forecast_frame(series, lags=[1, 4], horizons=[1, 3, 6, 12])
    assert frame.origin_indices[0] == 4
    assert frame.X[0].tolist() == [3.0, 0.0]
    assert frame.y[0].tolist() == [4.0, 6.0, 9.0, 15.0]


def test_direct_forecast_tensors_are_deterministic() -> None:
    t = np.arange(180, dtype=float)
    series = 10.0 + np.sin(t / 6.0) + 0.05 * t
    manifest = _manifest()
    kwargs = {"n_estimators": 5, "max_depth": 1, "learning_rate": 0.1}
    first = make_direct_forecast_tensors(
        series,
        split_manifest=manifest,
        lags=[1, 4, 8],
        seed=7,
        ensemble_size=2,
        model_kwargs=kwargs,
    )
    second = make_direct_forecast_tensors(
        series,
        split_manifest=manifest,
        lags=[1, 4, 8],
        seed=7,
        ensemble_size=2,
        model_kwargs=kwargs,
    )
    assert first.y_cal.shape[1] == 4
    assert first.y_pred_test.shape == first.y_test.shape
    assert first.ensemble_pred_test.shape[1] == 2
    assert first.base_model_fingerprint == second.base_model_fingerprint
    np.testing.assert_allclose(first.y_pred_cal, second.y_pred_cal)


def test_autoarima_forecast_tensors_execute_with_constrained_orders() -> None:
    t = np.arange(180, dtype=float)
    series = 10.0 + np.sin(t / 6.0) + 0.05 * t
    bundle = make_direct_forecast_tensors(
        series,
        split_manifest=_manifest(),
        lags=[1, 4, 8],
        seed=3,
        base_model_id="ts_autoarima",
        ensemble_size=2,
        model_kwargs={
            "seasonal": False,
            "d": 0,
            "start_p": 0,
            "start_q": 0,
            "max_p": 0,
            "max_q": 0,
            "stepwise": True,
        },
    )
    assert bundle.y_pred_cal.shape == bundle.y_cal.shape
    assert bundle.y_pred_test.shape == bundle.y_test.shape
    assert bundle.ensemble_pred_cal.shape[1] == 2
    assert bundle.base_model_fingerprint
