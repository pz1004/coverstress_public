"""Recovery diagnostics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest


def paired_sign_test(delta_a: NDArray[np.float64], delta_b: NDArray[np.float64]) -> float:
    diff = np.asarray(delta_a, dtype=float) - np.asarray(delta_b, dtype=float)
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return 1.0
    positives = int(np.sum(nonzero > 0))
    return float(binomtest(positives, len(nonzero), p=0.5).pvalue)


def effective_sample_size_ratio(weights: NDArray[np.float64]) -> float:
    weights = np.asarray(weights, dtype=float)
    denom = float(np.sum(weights**2))
    if denom <= 0:
        return 0.0
    return float((weights.sum() ** 2 / denom) / len(weights))
