"""Coverage metrics and structural worst-slice guard."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from coverstress.metrics.violation import wilson_interval
from coverstress.slices.structural import StructuralSlicer


def empirical_coverage(covered: NDArray[np.bool_]) -> float:
    covered = np.asarray(covered, dtype=bool)
    if len(covered) == 0:
        raise ValueError("covered must be non-empty")
    return float(np.mean(covered))


def signed_gap(coverage: float, *, alpha: float) -> float:
    return float(coverage - (1.0 - alpha))


def worst_slice_coverage(
    covered: NDArray[np.bool_],
    slicer: StructuralSlicer,
    *,
    min_slice_n: int = 50,
    confidence: float = 0.95,
) -> dict[str, float | int | str | None]:
    if not slicer.is_structural:
        raise ValueError(f"worst-slice coverage requires structural slicer, got {slicer.kind}")
    covered = np.asarray(covered, dtype=bool)
    values = np.asarray(slicer.values)
    if len(values) != len(covered):
        raise ValueError("slicer length must match covered length")

    best: dict[str, float | int | str | None] | None = None
    eligible = 0
    for value in np.unique(values):
        mask = values == value
        slice_n = int(mask.sum())
        if slice_n < min_slice_n:
            continue
        eligible += 1
        successes = int(covered[mask].sum())
        cov = successes / slice_n
        lo, hi = wilson_interval(successes, slice_n, confidence=confidence)
        candidate = {
            "worst_slice_cov": float(cov),
            "slice_def": f"{slicer.kind}:{slicer.name}={value}",
            "slice_n": slice_n,
            "eligible_slice_count": eligible,
            "worst_slice_ci_lo": lo,
            "worst_slice_ci_hi": hi,
        }
        if best is None or cov < float(best["worst_slice_cov"]):
            best = candidate

    if best is None:
        return {
            "worst_slice_cov": None,
            "slice_def": None,
            "slice_n": None,
            "eligible_slice_count": 0,
            "worst_slice_ci_lo": None,
            "worst_slice_ci_hi": None,
        }
    best["eligible_slice_count"] = eligible
    return best
