"""Weighted conformal utilities for synthetic/tabular covariate shift."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coverstress.generators.base import Generator
from coverstress.methods.registry import register_method
from coverstress.methods.split import ConformalPredictionResult, split_conformal_classification
from coverstress.utils import stable_hash


def effective_sample_size_ratio(weights: NDArray[np.float64]) -> float:
    weights = np.asarray(weights, dtype=float)
    denom = float(np.sum(weights**2))
    if denom <= 0:
        return 0.0
    ess = float(weights.sum() ** 2 / denom)
    return ess / len(weights)


def validate_density_ratio_scope(*, tier: str, feature_dim: int) -> None:
    if tier == "vision":
        raise ValueError("logistic estimated weights are forbidden for vision tiers")
    if tier not in {"synthetic", "tabular"}:
        raise ValueError(
            f"logistic estimated weights only support synthetic/tabular tiers, got {tier}"
        )
    if feature_dim > 256:
        raise ValueError(
            "logistic estimated weights are scoped away from high-dimensional features "
            f"(feature_dim={feature_dim})"
        )


def logistic_density_ratio_weights(
    X_source: NDArray[np.float64],
    X_target_unlabeled: NDArray[np.float64],
    X_eval: NDArray[np.float64],
    *,
    tier: str,
    clip_min: float = 0.05,
    clip_max: float = 20.0,
    random_state: int = 0,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    validate_density_ratio_scope(tier=tier, feature_dim=int(X_source.shape[1]))
    X_domain = np.vstack([X_source, X_target_unlabeled])
    y_domain = np.r_[
        np.zeros(len(X_source), dtype=int), np.ones(len(X_target_unlabeled), dtype=int)
    ]
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=random_state),
    )
    model.fit(X_domain, y_domain)
    proba_target = model.predict_proba(X_eval)[:, 1]
    eps = 1e-6
    odds = np.clip(proba_target, eps, 1.0 - eps) / np.clip(1.0 - proba_target, eps, 1.0)
    prior_correction = len(X_source) / len(X_target_unlabeled)
    raw = odds * prior_correction
    clipped = np.clip(raw, clip_min, clip_max)
    diagnostics = {
        "density_ratio_estimator_id": stable_hash(
            {
                "class": "LogisticRegression",
                "tier": tier,
                "n_source": len(X_source),
                "n_target": len(X_target_unlabeled),
                "random_state": random_state,
            },
            length=16,
        ),
        "clipping_rate": float(np.mean(raw != clipped)),
        "effective_sample_size_ratio": effective_sample_size_ratio(clipped),
    }
    return clipped.astype(float), diagnostics


@register_method("weighted_oracle")
class OracleWeightedConformalMethod:
    name = "weighted_oracle"

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        generator: Generator,
        X_cal: NDArray[np.float64],
        rho: float,
        **_: Any,
    ) -> ConformalPredictionResult:
        weights = generator.density_ratio(X_cal, rho)
        result = split_conformal_classification(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=alpha,
            sample_weight=weights,
            method_name=self.name,
        )
        result.metadata["effective_sample_size_ratio"] = effective_sample_size_ratio(weights)
        return result


@register_method("weighted_estimated_logistic")
class EstimatedLogisticWeightedConformalMethod:
    name = "weighted_estimated_logistic"

    def __init__(self, *, clip_min: float = 0.05, clip_max: float = 20.0) -> None:
        self.clip_min = clip_min
        self.clip_max = clip_max

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        X_source_tune: NDArray[np.float64],
        X_target_adapt_unlabeled: NDArray[np.float64],
        X_cal: NDArray[np.float64],
        tier: str,
        seed: int,
        **_: Any,
    ) -> ConformalPredictionResult:
        weights, diagnostics = logistic_density_ratio_weights(
            X_source_tune,
            X_target_adapt_unlabeled,
            X_cal,
            tier=tier,
            clip_min=self.clip_min,
            clip_max=self.clip_max,
            random_state=seed,
        )
        result = split_conformal_classification(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=alpha,
            sample_weight=weights,
            method_name=self.name,
        )
        result.metadata.update(diagnostics)
        return result
