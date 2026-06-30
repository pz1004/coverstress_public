"""BBSE-style label-shift weighting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.methods.registry import register_method
from coverstress.methods.split import ConformalPredictionResult, split_conformal_classification
from coverstress.methods.weighted import effective_sample_size_ratio


@dataclass(frozen=True)
class BBSEDiagnostics:
    condition_number: float
    clipping_rate: float
    effective_sample_size_ratio: float
    failure_flag: bool
    failure_reason: str | None
    estimated_target_priors: list[float]


def estimate_bbse_class_weights(
    source_probs: NDArray[np.float64],
    source_labels: NDArray[np.int64],
    target_unlabeled_probs: NDArray[np.float64],
    *,
    target_labels: NDArray[np.int64] | None = None,
    target_test_features: NDArray[np.float64] | None = None,
    clip_min: float = 0.05,
    clip_max: float = 20.0,
    condition_number_max: float = 1000.0,
    clipping_rate_max: float = 0.5,
) -> tuple[NDArray[np.float64], BBSEDiagnostics]:
    if target_labels is not None:
        raise ValueError("BBSE prior estimation must not receive target labels")
    if target_test_features is not None:
        raise ValueError("BBSE prior estimation must not receive target_test features")

    classes = np.arange(source_probs.shape[1])
    source_pred = np.argmax(source_probs, axis=1)
    target_pred = np.argmax(target_unlabeled_probs, axis=1)

    confusion = np.zeros((len(classes), len(classes)), dtype=float)
    for true_class in classes:
        mask = source_labels == true_class
        if not np.any(mask):
            continue
        counts = np.bincount(source_pred[mask], minlength=len(classes)).astype(float)
        confusion[:, true_class] = counts / counts.sum()

    target_pred_marginal = np.bincount(target_pred, minlength=len(classes)).astype(float)
    target_pred_marginal = target_pred_marginal / target_pred_marginal.sum()
    condition_number = float(np.linalg.cond(confusion))

    failure_reason: str | None = None
    try:
        estimated_priors = np.linalg.solve(confusion, target_pred_marginal)
    except np.linalg.LinAlgError:
        estimated_priors = np.ones(len(classes), dtype=float) / len(classes)
        failure_reason = "singular_confusion_matrix"

    estimated_priors = np.maximum(estimated_priors, 0.0)
    if estimated_priors.sum() <= 0:
        estimated_priors = np.ones(len(classes), dtype=float) / len(classes)
        failure_reason = failure_reason or "nonpositive_prior_estimate"
    estimated_priors = estimated_priors / estimated_priors.sum()

    source_priors = np.bincount(source_labels.astype(int), minlength=len(classes)).astype(float)
    source_priors = source_priors / source_priors.sum()
    raw_ratios = estimated_priors / np.clip(source_priors, 1e-8, None)
    clipped = np.clip(raw_ratios, clip_min, clip_max)
    clipping_rate = float(np.mean(raw_ratios != clipped))
    failure_flag = bool(
        failure_reason is not None
        or condition_number > condition_number_max
        or clipping_rate > clipping_rate_max
    )
    if failure_reason is None and condition_number > condition_number_max:
        failure_reason = "condition_number_exceeded"
    if failure_reason is None and clipping_rate > clipping_rate_max:
        failure_reason = "clipping_rate_exceeded"

    diagnostics = BBSEDiagnostics(
        condition_number=condition_number,
        clipping_rate=clipping_rate,
        effective_sample_size_ratio=effective_sample_size_ratio(clipped[source_labels.astype(int)]),
        failure_flag=failure_flag,
        failure_reason=failure_reason,
        estimated_target_priors=estimated_priors.tolist(),
    )
    return clipped.astype(float), diagnostics


def bbse_weighted_conformal_classification(
    proba_source_adapt: NDArray[np.float64],
    y_source_adapt: NDArray[np.int64],
    proba_target_adapt_unlabeled: NDArray[np.float64],
    proba_cal: NDArray[np.float64],
    y_cal: NDArray[np.int64],
    proba_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
    *,
    alpha: float,
    **kwargs: Any,
) -> tuple[ConformalPredictionResult, BBSEDiagnostics]:
    class_ratios, diagnostics = estimate_bbse_class_weights(
        proba_source_adapt,
        y_source_adapt,
        proba_target_adapt_unlabeled,
        **kwargs,
    )
    weights = class_ratios[y_cal.astype(int)]
    result = split_conformal_classification(
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        alpha=alpha,
        sample_weight=weights,
        method_name="bbse_label_shift",
    )
    result.metadata.update(
        {
            "bbse_condition_number": diagnostics.condition_number,
            "bbse_clipping_rate": diagnostics.clipping_rate,
            "bbse_failure_flag": diagnostics.failure_flag,
            "bbse_failure_reason": diagnostics.failure_reason,
            "effective_sample_size_ratio": diagnostics.effective_sample_size_ratio,
        }
    )
    return result, diagnostics


@register_method("bbse_label_shift")
class BBSELabelShiftConformalMethod:
    name = "bbse_label_shift"

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        proba_source_adapt: NDArray[np.float64],
        y_source_adapt: NDArray[np.int64],
        proba_target_adapt_unlabeled: NDArray[np.float64],
        **kwargs: Any,
    ) -> ConformalPredictionResult:
        allowed_keys = {
            "target_labels",
            "target_test_features",
            "clip_min",
            "clip_max",
            "condition_number_max",
            "clipping_rate_max",
        }
        estimator_kwargs = {key: value for key, value in kwargs.items() if key in allowed_keys}
        result, _diagnostics = bbse_weighted_conformal_classification(
            proba_source_adapt,
            y_source_adapt,
            proba_target_adapt_unlabeled,
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=alpha,
            **estimator_kwargs,
        )
        return result
