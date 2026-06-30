"""Predictive efficiency metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def mean_set_size(prediction_sets: NDArray[np.bool_]) -> float:
    prediction_sets = np.asarray(prediction_sets, dtype=bool)
    if prediction_sets.ndim != 2:
        raise ValueError("prediction_sets must be a 2D boolean array")
    return float(prediction_sets.sum(axis=1).mean())


def mean_interval_length(lower: NDArray[np.float64], upper: NDArray[np.float64]) -> float:
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.shape != upper.shape:
        raise ValueError("lower and upper must have matching shapes")
    return float(np.mean(upper - lower))
