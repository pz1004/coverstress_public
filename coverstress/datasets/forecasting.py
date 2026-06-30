"""Forecast tensor builders for time-series conformal methods."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.datasets.splits import SplitManifest, build_ordered_split_manifest
from coverstress.methods.time_series import DEFAULT_HORIZONS, validate_horizons
from coverstress.utils import stable_hash


@dataclass(frozen=True)
class LaggedForecastFrame:
    """Supervised lag/target matrix for direct multi-horizon forecasting."""

    X: NDArray[np.float64]
    y: NDArray[np.float64]
    origin_indices: NDArray[np.int64]
    lags: tuple[int, ...]
    horizons: tuple[int, ...]


@dataclass(frozen=True)
class ForecastTensorBundle:
    """Leakage-controlled tensors consumed by temporal conformal adapters."""

    X_train: NDArray[np.float64]
    y_train: NDArray[np.float64]
    X_cal: NDArray[np.float64]
    y_cal: NDArray[np.float64]
    y_pred_cal: NDArray[np.float64]
    X_c2st_source: NDArray[np.float64]
    X_c2st_target: NDArray[np.float64]
    X_test: NDArray[np.float64]
    y_test: NDArray[np.float64]
    y_pred_test: NDArray[np.float64]
    ensemble_pred_cal: NDArray[np.float64]
    ensemble_pred_test: NDArray[np.float64]
    horizons: tuple[int, ...]
    lags: tuple[int, ...]
    role_origin_indices: dict[str, NDArray[np.int64]]
    base_model_fingerprint: str
    metadata: dict[str, Any] = field(default_factory=dict)


def forecast_role_counts(
    *,
    n_train: int,
    n_tune: int,
    n_cal: int,
    n_adapt: int,
    n_c2st: int,
    n_test: int,
    lags: list[int] | tuple[int, ...],
    horizons: list[int] | tuple[int, ...] = DEFAULT_HORIZONS,
) -> dict[str, int]:
    """Return contiguous role counts that yield requested forecast-window counts."""

    if any(value <= 0 for value in [n_train, n_tune, n_cal, n_adapt, n_c2st, n_test]):
        raise ValueError("requested role window counts must be positive")
    if not lags:
        raise ValueError("lags must be non-empty")
    max_lag = max(int(lag) for lag in lags)
    if max_lag <= 0:
        raise ValueError("lags must be positive")
    horizon_pad = max(validate_horizons(horizons)) - 1
    return {
        "source_train": int(n_train) + max_lag + horizon_pad,
        "source_tune": int(n_tune) + horizon_pad,
        "source_cal": int(n_cal) + horizon_pad,
        "target_adapt_unlabeled": int(n_adapt) + horizon_pad,
        "c2st_pool": int(n_c2st) + horizon_pad,
        "target_test": int(n_test) + horizon_pad,
    }


def build_rolling_forecast_manifest(
    *,
    dataset: str,
    n_train: int,
    n_tune: int,
    n_cal: int,
    n_adapt: int,
    n_c2st: int,
    n_test: int,
    lags: list[int] | tuple[int, ...],
    horizons: list[int] | tuple[int, ...] = DEFAULT_HORIZONS,
    metadata: dict[str, Any] | None = None,
) -> SplitManifest:
    """Build a rolling-origin split manifest for a univariate forecast stream."""

    counts = forecast_role_counts(
        n_train=n_train,
        n_tune=n_tune,
        n_cal=n_cal,
        n_adapt=n_adapt,
        n_c2st=n_c2st,
        n_test=n_test,
        lags=lags,
        horizons=horizons,
    )
    desired_counts = {
        "source_train": int(n_train),
        "source_tune": int(n_tune),
        "source_cal": int(n_cal),
        "target_adapt_unlabeled": int(n_adapt),
        "c2st_pool": int(n_c2st),
        "target_test": int(n_test),
    }
    return build_ordered_split_manifest(
        dataset=str(dataset),
        n_total=sum(counts.values()),
        counts=counts,
        metadata={
            "splitter": "rolling_origin",
            "index_unit": "time_step",
            "desired_forecast_window_counts": desired_counts,
            "lags": [int(lag) for lag in lags],
            "horizons": [int(horizon) for horizon in validate_horizons(horizons)],
            **(metadata or {}),
        },
    )


def build_lagged_forecast_frame(
    series: NDArray[np.float64] | list[float],
    *,
    lags: list[int] | tuple[int, ...],
    horizons: list[int] | tuple[int, ...] = DEFAULT_HORIZONS,
) -> LaggedForecastFrame:
    """Create direct-forecast samples with features available at forecast origin."""

    values = np.asarray(series, dtype=float)
    if values.ndim != 1:
        raise ValueError("series must be one-dimensional")
    lags_tuple = tuple(sorted({int(lag) for lag in lags}))
    horizons_tuple = validate_horizons(horizons)
    if not lags_tuple or any(lag <= 0 for lag in lags_tuple):
        raise ValueError("lags must contain positive integers")
    max_lag = max(lags_tuple)
    max_horizon = max(horizons_tuple)
    if len(values) <= max_lag + max_horizon:
        raise ValueError("series is too short for requested lags and horizons")

    origins = np.arange(max_lag, len(values) - max_horizon + 1, dtype=np.int64)
    X = np.asarray([[values[origin - lag] for lag in lags_tuple] for origin in origins])
    y = np.asarray(
        [[values[origin + horizon - 1] for horizon in horizons_tuple] for origin in origins],
        dtype=float,
    )
    return LaggedForecastFrame(
        X=X.astype(float),
        y=y,
        origin_indices=origins,
        lags=lags_tuple,
        horizons=horizons_tuple,
    )


def _role_window_mask(
    *,
    origins: NDArray[np.int64],
    role_indices: NDArray[np.int64],
    max_horizon: int,
) -> NDArray[np.bool_]:
    role_set = set(np.asarray(role_indices, dtype=np.int64).tolist())
    mask = [
        all(int(origin + offset) in role_set for offset in range(max_horizon))
        for origin in origins.tolist()
    ]
    return np.asarray(mask, dtype=bool)


def _role_indices(
    frame: LaggedForecastFrame,
    manifest: SplitManifest,
    role: str,
) -> NDArray[np.int64]:
    mask = _role_window_mask(
        origins=frame.origin_indices,
        role_indices=manifest.role(role),
        max_horizon=max(frame.horizons),
    )
    indices = np.flatnonzero(mask).astype(np.int64)
    if len(indices) == 0:
        raise ValueError(f"split role '{role}' has no valid forecast windows")
    return indices


def _fit_ensemble_predictions(
    *,
    X_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    X_cal: NDArray[np.float64],
    X_test: NDArray[np.float64],
    train_origin_indices: NDArray[np.int64],
    base_model_id: str,
    seed: int,
    ensemble_size: int,
    model_kwargs: dict[str, Any],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    from coverstress.basemodels import get_base_model

    if ensemble_size < 2:
        raise ValueError("ensemble_size must be at least 2")
    rng = np.random.default_rng(seed)
    cal_members: list[NDArray[np.float64]] = []
    test_members: list[NDArray[np.float64]] = []
    for member_idx in range(ensemble_size):
        member_seed = seed + 10_000 + member_idx
        sample_idx = rng.choice(len(X_train), size=len(X_train), replace=True)
        member = get_base_model(base_model_id, random_state=member_seed, **model_kwargs)
        member.fit(
            X_train[sample_idx],
            y_train[sample_idx],
            train_indices=train_origin_indices[sample_idx],
        )
        cal_members.append(member.predict(X_cal))
        test_members.append(member.predict(X_test))
    return (
        np.stack(cal_members, axis=1).astype(float),
        np.stack(test_members, axis=1).astype(float),
    )


def make_direct_forecast_tensors(
    series: NDArray[np.float64] | list[float],
    *,
    split_manifest: SplitManifest,
    lags: list[int] | tuple[int, ...],
    horizons: list[int] | tuple[int, ...] = DEFAULT_HORIZONS,
    seed: int = 0,
    base_model_id: str = "ts_xgboost_direct",
    ensemble_size: int = 5,
    model_kwargs: dict[str, Any] | None = None,
) -> ForecastTensorBundle:
    """Fit direct forecasters and return horizon tensors for cal/test roles."""

    from coverstress.basemodels import get_base_model

    model_kwargs = dict(model_kwargs or {})
    frame = build_lagged_forecast_frame(series, lags=lags, horizons=horizons)
    role_rows = {
        role: _role_indices(frame, split_manifest, role)
        for role in ["source_train", "source_tune", "source_cal", "c2st_pool", "target_test"]
    }
    train_rows = np.concatenate([role_rows["source_train"], role_rows["source_tune"]])
    cal_rows = role_rows["source_cal"]
    c2st_rows = role_rows["c2st_pool"]
    test_rows = role_rows["target_test"]

    model = get_base_model(base_model_id, random_state=seed, **model_kwargs)
    model.fit(
        frame.X[train_rows],
        frame.y[train_rows],
        train_indices=frame.origin_indices[train_rows],
    )
    y_pred_cal = model.predict(frame.X[cal_rows])
    y_pred_test = model.predict(frame.X[test_rows])
    ensemble_cal, ensemble_test = _fit_ensemble_predictions(
        X_train=frame.X[train_rows],
        y_train=frame.y[train_rows],
        X_cal=frame.X[cal_rows],
        X_test=frame.X[test_rows],
        train_origin_indices=frame.origin_indices[train_rows],
        base_model_id=base_model_id,
        seed=seed,
        ensemble_size=ensemble_size,
        model_kwargs=model_kwargs,
    )
    role_origins = {
        role: frame.origin_indices[rows].astype(np.int64) for role, rows in role_rows.items()
    }
    fingerprint = stable_hash(
        {
            "model_fingerprint": model.fingerprint(),
            "ensemble_size": ensemble_size,
            "lags": list(frame.lags),
            "horizons": list(frame.horizons),
            "split_manifest_id": split_manifest.split_manifest_id,
            "split_fingerprint": split_manifest.fingerprint(),
            "role_origins": {role: values.tolist() for role, values in role_origins.items()},
        },
        length=24,
    )
    return ForecastTensorBundle(
        X_train=frame.X[train_rows],
        y_train=frame.y[train_rows],
        X_cal=frame.X[cal_rows],
        y_cal=frame.y[cal_rows],
        y_pred_cal=np.asarray(y_pred_cal, dtype=float),
        X_c2st_source=frame.X[cal_rows],
        X_c2st_target=frame.X[c2st_rows],
        X_test=frame.X[test_rows],
        y_test=frame.y[test_rows],
        y_pred_test=np.asarray(y_pred_test, dtype=float),
        ensemble_pred_cal=ensemble_cal,
        ensemble_pred_test=ensemble_test,
        horizons=frame.horizons,
        lags=frame.lags,
        role_origin_indices=role_origins,
        base_model_fingerprint=fingerprint,
        metadata={
            "base_model_id": base_model_id,
            "base_model_fingerprint": model.fingerprint(),
            "tensor_fingerprint": fingerprint,
            "ensemble_size": ensemble_size,
            "model_kwargs": model_kwargs,
        },
    )
