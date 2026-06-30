"""Likelihood-ratio regularized quantile-regression adapter.

This is a thin implementation of the LR-QR empirical objective from
Joshi et al. (2025), scoped to high-dimensional covariate-shift settings.
It learns a feature-dependent nonconformity threshold without directly
estimating density ratios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from coverstress.methods.registry import register_method
from coverstress.methods.split import (
    ConformalPredictionResult,
    classification_scores,
    conformal_quantile,
)
from coverstress.methods.stubs import validate_lr_qr_scope
from coverstress.utils import stable_hash

LR_QR_SOURCE_ID = "arxiv:2502.13030"


@dataclass(frozen=True)
class LRQRFitDiagnostics:
    success: bool
    status: int
    message: str
    objective_value: float
    beta: float
    iterations: int


def _softplus(value: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.logaddexp(value, 0.0)


def _sigmoid(value: NDArray[np.float64]) -> NDArray[np.float64]:
    positive = value >= 0
    out = np.empty_like(value, dtype=float)
    out[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exp_value = np.exp(value[~positive])
    out[~positive] = exp_value / (1.0 + exp_value)
    return out


def _inverse_softplus(value: float) -> float:
    value = max(float(value), 1e-8)
    return float(np.log(np.expm1(value))) if value < 40 else value


def _pinball_loss(residual: NDArray[np.float64], quantile_level: float) -> NDArray[np.float64]:
    return np.maximum(quantile_level * residual, (quantile_level - 1.0) * residual)


def _check_feature_matrix(name: str, value: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D feature matrix")
    return array


def _standardize(
    *,
    X_labeled: NDArray[np.float64],
    X_source_unlabeled: NDArray[np.float64],
    X_target_unlabeled: NDArray[np.float64],
    X_test: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    fit_matrix = np.vstack([X_labeled, X_source_unlabeled, X_target_unlabeled])
    mean = fit_matrix.mean(axis=0)
    scale = fit_matrix.std(axis=0)
    scale = np.where(scale <= 1e-8, 1.0, scale)
    return (
        (X_labeled - mean) / scale,
        (X_source_unlabeled - mean) / scale,
        (X_target_unlabeled - mean) / scale,
        (X_test - mean) / scale,
    )


def _with_intercept(X: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.c_[np.ones(len(X), dtype=float), X]


def _threshold(params: NDArray[np.float64], X_aug: NDArray[np.float64]) -> NDArray[np.float64]:
    theta = params[:-1]
    return _softplus(X_aug @ theta) + 1e-8


def fit_lr_qr_threshold(
    *,
    X_labeled: NDArray[np.float64],
    scores_labeled: NDArray[np.float64],
    X_source_unlabeled: NDArray[np.float64],
    X_target_unlabeled: NDArray[np.float64],
    X_eval: NDArray[np.float64],
    alpha: float,
    lambda_reg: float = 0.1,
    l2_penalty: float = 1e-4,
    beta_bound: float = 20.0,
    max_iter: int = 200,
) -> tuple[NDArray[np.float64], LRQRFitDiagnostics]:
    """Fit LR-QR threshold values for evaluation features."""

    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if lambda_reg < 0:
        raise ValueError("lambda_reg must be non-negative")
    X_labeled = _check_feature_matrix("X_labeled", X_labeled)
    X_source_unlabeled = _check_feature_matrix("X_source_unlabeled", X_source_unlabeled)
    X_target_unlabeled = _check_feature_matrix("X_target_unlabeled", X_target_unlabeled)
    X_eval = _check_feature_matrix("X_eval", X_eval)
    if not (
        X_labeled.shape[1]
        == X_source_unlabeled.shape[1]
        == X_target_unlabeled.shape[1]
        == X_eval.shape[1]
    ):
        raise ValueError("LR-QR feature matrices must have the same feature dimension")
    scores_labeled = np.asarray(scores_labeled, dtype=float)
    if scores_labeled.shape != (len(X_labeled),):
        raise ValueError("scores_labeled must have one score per labeled source row")

    X_lab, X_src, X_tgt, X_eval_std = _standardize(
        X_labeled=X_labeled,
        X_source_unlabeled=X_source_unlabeled,
        X_target_unlabeled=X_target_unlabeled,
        X_test=X_eval,
    )
    X_lab_aug = _with_intercept(X_lab)
    X_src_aug = _with_intercept(X_src)
    X_tgt_aug = _with_intercept(X_tgt)
    X_eval_aug = _with_intercept(X_eval_std)

    base_threshold = conformal_quantile(scores_labeled, alpha=alpha)
    init = np.zeros(X_lab_aug.shape[1] + 1, dtype=float)
    init[0] = _inverse_softplus(base_threshold)
    init[-1] = 1.0
    quantile_level = 1.0 - alpha

    def objective_and_gradient(
        params: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        beta = float(params[-1])
        theta = params[:-1]
        z_labeled = X_lab_aug @ theta
        z_source = X_src_aug @ theta
        z_target = X_tgt_aug @ theta
        h_labeled = _softplus(z_labeled) + 1e-8
        h_source = _softplus(z_source) + 1e-8
        h_target = _softplus(z_target) + 1e-8
        residual = scores_labeled - h_labeled
        pinball_values = _pinball_loss(residual, quantile_level)
        pinball = float(np.mean(pinball_values))
        regularizer = float(
            np.mean((beta**2) * (h_source**2)) - np.mean(2.0 * beta * h_target)
        )
        l2 = float(l2_penalty * np.mean(params[1:-1] ** 2))
        objective = pinball + lambda_reg * regularizer + l2

        d_pinball_d_h = np.where(residual >= 0.0, -quantile_level, 1.0 - quantile_level)
        grad_theta = (
            X_lab_aug.T @ (d_pinball_d_h * _sigmoid(z_labeled)) / len(X_lab_aug)
        )
        grad_theta += lambda_reg * (
            X_src_aug.T @ (2.0 * (beta**2) * h_source * _sigmoid(z_source)) / len(X_src_aug)
            - X_tgt_aug.T @ (2.0 * beta * _sigmoid(z_target)) / len(X_tgt_aug)
        )
        if len(params[1:-1]) > 0:
            grad_theta[1:] += 2.0 * l2_penalty * params[1:-1] / len(params[1:-1])
        grad_beta = lambda_reg * float(2.0 * beta * np.mean(h_source**2) - 2.0 * np.mean(h_target))
        gradient = np.concatenate([grad_theta, np.asarray([grad_beta], dtype=float)])
        return objective, gradient

    bounds = [(-20.0, 20.0)] * (len(init) - 1) + [(-beta_bound, beta_bound)]
    result = minimize(
        objective_and_gradient,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": int(max_iter), "maxfun": max(1000, int(max_iter) * 50)},
    )
    params = np.asarray(result.x, dtype=float)
    diagnostics = LRQRFitDiagnostics(
        success=bool(result.success),
        status=int(result.status),
        message=str(result.message),
        objective_value=float(result.fun),
        beta=float(params[-1]),
        iterations=int(getattr(result, "nit", 0)),
    )
    return _threshold(params, X_eval_aug), diagnostics


@register_method("lr_qr")
class LRQRConformalMethod:
    """Classification prediction-set adapter using an LR-QR threshold function."""

    name = "lr_qr"

    def __init__(
        self,
        *,
        lambda_reg: float = 0.1,
        max_iter: int = 200,
        high_dim_threshold: int = 257,
    ) -> None:
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        self.high_dim_threshold = high_dim_threshold

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        X_cal: NDArray[np.float64],
        X_source_unlabeled: NDArray[np.float64],
        X_target_unlabeled: NDArray[np.float64],
        X_test: NDArray[np.float64],
        tier: str = "vision",
        seed: int | None = None,
        lambda_reg: float | None = None,
        max_iter: int | None = None,
        **_: Any,
    ) -> ConformalPredictionResult:
        del seed
        proba_cal = np.asarray(proba_cal, dtype=float)
        proba_test = np.asarray(proba_test, dtype=float)
        y_cal = np.asarray(y_cal, dtype=int)
        y_test = np.asarray(y_test, dtype=int)
        if proba_cal.ndim != 2 or proba_test.ndim != 2:
            raise ValueError("LR-QR requires 2D probability arrays")
        if proba_cal.shape[1] != proba_test.shape[1]:
            raise ValueError("calibration and test probabilities must have the same class count")
        X_cal = _check_feature_matrix("X_cal", X_cal)
        X_source_unlabeled = _check_feature_matrix("X_source_unlabeled", X_source_unlabeled)
        X_target_unlabeled = _check_feature_matrix("X_target_unlabeled", X_target_unlabeled)
        X_test = _check_feature_matrix("X_test", X_test)
        feature_dim = int(X_cal.shape[1])
        if feature_dim < self.high_dim_threshold:
            validate_lr_qr_scope(tier=tier, feature_dim=feature_dim)
        else:
            validate_lr_qr_scope(tier=tier, feature_dim=feature_dim)
        scores = classification_scores(proba_cal, y_cal)
        thresholds, diagnostics = fit_lr_qr_threshold(
            X_labeled=X_cal,
            scores_labeled=scores,
            X_source_unlabeled=X_source_unlabeled,
            X_target_unlabeled=X_target_unlabeled,
            X_eval=X_test,
            alpha=alpha,
            lambda_reg=self.lambda_reg if lambda_reg is None else float(lambda_reg),
            max_iter=self.max_iter if max_iter is None else int(max_iter),
        )
        score_matrix = 1.0 - proba_test
        prediction_sets = score_matrix <= thresholds[:, None]
        empty = ~prediction_sets.any(axis=1)
        if np.any(empty):
            prediction_sets[empty, np.argmax(proba_test[empty], axis=1)] = True
        covered = prediction_sets[np.arange(len(y_test)), y_test]
        metadata = {
            "adapter": self.name,
            "source_paper": LR_QR_SOURCE_ID,
            "rule": "empirical_likelihood_ratio_regularized_quantile_regression",
            "lambda_reg": self.lambda_reg if lambda_reg is None else float(lambda_reg),
            "feature_dim": feature_dim,
            "high_dim_threshold": self.high_dim_threshold,
            "uses_target_labels": False,
            "uses_target_test_for_training": False,
            "fit_success": diagnostics.success,
            "fit_status": diagnostics.status,
            "fit_message": diagnostics.message,
            "objective_value": diagnostics.objective_value,
            "beta": diagnostics.beta,
            "iterations": diagnostics.iterations,
        }
        metadata["adapter_provenance_id"] = stable_hash(metadata, length=16)
        return ConformalPredictionResult(
            prediction_sets=prediction_sets.astype(bool),
            covered=covered.astype(bool),
            threshold=float(np.mean(thresholds)),
            scores=scores,
            mean_set_size=float(prediction_sets.sum(axis=1).mean()),
            metadata=metadata,
        )
