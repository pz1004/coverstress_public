"""Violation-rate and Wilson interval metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm


def wilson_interval(successes: int, n: int, *, confidence: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be in [0, n]")
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    phat = successes / n
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((phat * (1.0 - phat) + z**2 / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def violation_rate(
    coverages: NDArray[np.float64],
    *,
    alpha: float,
    tau: float = 0.02,
    confidence: float = 0.95,
) -> dict[str, float]:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    coverages = np.asarray(coverages, dtype=float)
    threshold = (1.0 - alpha) - tau
    violations = int(np.sum(coverages < threshold))
    lo, hi = wilson_interval(violations, len(coverages), confidence=confidence)
    return {
        "tau": float(tau),
        "vr_tau": float(violations / len(coverages)),
        "vr_ci_lo": lo,
        "vr_ci_hi": hi,
    }
