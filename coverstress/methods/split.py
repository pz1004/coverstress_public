"""Split conformal classification utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.methods.registry import register_method


@dataclass(frozen=True)
class ConformalPredictionResult:
    prediction_sets: NDArray[np.bool_]
    covered: NDArray[np.bool_]
    threshold: float
    scores: NDArray[np.float64]
    mean_set_size: float
    metadata: dict[str, Any] = field(default_factory=dict)


def classification_scores(proba: NDArray[np.float64], y: NDArray[np.int64]) -> NDArray[np.float64]:
    y_int = y.astype(int)
    return 1.0 - proba[np.arange(len(y_int)), y_int]


def conformal_quantile(
    scores: NDArray[np.float64],
    alpha: float,
    sample_weight: NDArray[np.float64] | None = None,
) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if len(scores) == 0:
        raise ValueError("scores must be non-empty")
    scores = np.asarray(scores, dtype=float)
    if sample_weight is None:
        level = np.ceil((len(scores) + 1) * (1.0 - alpha)) / len(scores)
        if level >= 1.0:
            return float(np.max(scores))
        return float(np.quantile(scores, level, method="higher"))

    weights = np.asarray(sample_weight, dtype=float)
    if weights.shape != scores.shape:
        raise ValueError("sample_weight must have the same shape as scores")
    if np.any(weights < 0):
        raise ValueError("sample_weight must be non-negative")
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("sample_weight must have positive sum")
    order = np.argsort(scores)
    sorted_scores = scores[order]
    sorted_weights = weights[order] / total
    cutoff = 1.0 - alpha
    idx = int(np.searchsorted(np.cumsum(sorted_weights), cutoff, side="left"))
    idx = min(idx, len(sorted_scores) - 1)
    return float(sorted_scores[idx])


def prediction_sets_from_threshold(
    proba: NDArray[np.float64], threshold: float
) -> NDArray[np.bool_]:
    prediction_sets = (1.0 - proba) <= threshold
    empty = ~prediction_sets.any(axis=1)
    if np.any(empty):
        prediction_sets[empty, np.argmax(proba[empty], axis=1)] = True
    return prediction_sets


def split_conformal_classification(
    proba_cal: NDArray[np.float64],
    y_cal: NDArray[np.int64],
    proba_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
    *,
    alpha: float,
    sample_weight: NDArray[np.float64] | None = None,
    method_name: str = "split",
) -> ConformalPredictionResult:
    scores = classification_scores(proba_cal, y_cal)
    threshold = conformal_quantile(scores, alpha=alpha, sample_weight=sample_weight)
    prediction_sets = prediction_sets_from_threshold(proba_test, threshold)
    covered = prediction_sets[np.arange(len(y_test)), y_test.astype(int)]
    return ConformalPredictionResult(
        prediction_sets=prediction_sets,
        covered=covered.astype(bool),
        threshold=threshold,
        scores=scores,
        mean_set_size=float(prediction_sets.sum(axis=1).mean()),
        metadata={"method": method_name, "weighted": sample_weight is not None},
    )


@register_method("split")
class SplitConformalMethod:
    name = "split"

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        **_: Any,
    ) -> ConformalPredictionResult:
        return split_conformal_classification(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=alpha,
            method_name=self.name,
        )
