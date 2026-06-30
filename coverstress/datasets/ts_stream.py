"""Controlled autoregressive stream for RQ4 forecasting pilots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.datasets.splits import SplitManifest, build_ordered_split_manifest
from coverstress.generators.temporal import TemporalDriftGenerator
from coverstress.methods.time_series import DEFAULT_HORIZONS, validate_horizons


@dataclass(frozen=True)
class ControlledARStream:
    """A deterministic univariate stream plus provenance metadata."""

    series: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)


def generate_controlled_ar_stream(
    *,
    n_total: int,
    rho: float,
    seed: int,
    t_star: float = 0.5,
    drift_type: str = "gradual_concept",
    noise_scale: float = 0.25,
) -> ControlledARStream:
    """Generate a bounded AR stream with controlled coefficient drift.

    The stream is univariate because the forecasting tensor builder supplies
    lagged features. Concept drift changes the data-generating coefficients;
    no target labels or test-window information are used to fit the forecaster.
    """

    if n_total <= 0:
        raise ValueError("n_total must be positive")
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    if not 0 < t_star < 1:
        raise ValueError("t_star must be in (0, 1)")
    if drift_type not in {"gradual_concept", "abrupt_concept"}:
        raise ValueError("drift_type must be 'gradual_concept' or 'abrupt_concept'")
    if noise_scale < 0:
        raise ValueError("noise_scale must be non-negative")

    rng = np.random.default_rng(seed)
    values = np.zeros(n_total, dtype=float)
    change_idx = int(t_star * n_total)
    for t in range(1, n_total):
        if drift_type == "abrupt_concept":
            progress = 0.0 if t < change_idx else 1.0
        else:
            progress = t / max(n_total - 1, 1)
        drift = float(rho) * progress
        ar_coef = 0.62 - 0.18 * drift
        seasonal_amp = 1.0 + 0.45 * drift
        trend_coef = 0.001 + 0.004 * drift
        daily = np.sin(2.0 * np.pi * t / 24.0)
        weekly = 0.35 * np.cos(2.0 * np.pi * t / 168.0)
        values[t] = (
            ar_coef * values[t - 1]
            + seasonal_amp * (daily + weekly)
            + trend_coef * t
            + rng.normal(scale=noise_scale)
        )
    metadata = {
        "dataset": "ts_stream",
        "generator": "controlled_ar_stream",
        "rho": float(rho),
        "seed": int(seed),
        "n_total": int(n_total),
        "t_star": float(t_star),
        "drift_type": drift_type,
        "noise_scale": float(noise_scale),
        "conditional_drift": True,
    }
    return ControlledARStream(series=values, metadata=metadata)


def ts_stream_role_counts(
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


def build_ts_stream_rolling_manifest(
    *,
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
    """Build a rolling-origin split manifest for the controlled AR stream."""

    counts = ts_stream_role_counts(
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
        dataset="ts_stream",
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


__all__ = [
    "ControlledARStream",
    "TemporalDriftGenerator",
    "build_ts_stream_rolling_manifest",
    "generate_controlled_ar_stream",
    "ts_stream_role_counts",
]
