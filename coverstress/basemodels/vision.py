"""Cached vision backbone predictors."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from coverstress.basemodels.cache import BaseModelProvenance, make_provenance
from coverstress.basemodels.registry import register_base_model
from coverstress.datasets.vision import load_vision_cache
from coverstress.utils import array_sha256, stable_hash


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(logits, dtype=float)
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class CachedVisionBackbone:
    """Precomputed-logit classifier for vision smoke and cached full runs."""

    base_model_id = "vision_cached"
    architecture_family = "vision"

    def __init__(
        self,
        *,
        feature_cache_path: str | Path | None = None,
        weights: str = "torchvision_default",
        random_state: int = 0,
        head_policy: str = "native",
        class_count: int | None = None,
        regularization_grid: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
        max_iter: int = 5000,
        tolerance: float = 1e-6,
    ) -> None:
        self.feature_cache_path = None if feature_cache_path is None else Path(feature_cache_path)
        self.weights = weights
        self.random_state = random_state
        self.head_policy = str(head_policy)
        self.class_count = None if class_count is None else int(class_count)
        self.regularization_grid = tuple(float(value) for value in regularization_grid)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.classes_: NDArray[np.int64] | None = None
        self._linear_probe: Pipeline | None = None
        self._selected_regularization: float | None = None
        self._task_head_identifier = "unfit"
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def fit(
        self,
        X: NDArray[np.float64] | None,
        y: NDArray[np.int64] | None,
        *,
        train_indices: NDArray[np.int64] | None = None,
        X_tune: NDArray[np.float64] | None = None,
        y_tune: NDArray[np.int64] | None = None,
    ) -> CachedVisionBackbone:
        if X is None or y is None:
            if self.feature_cache_path is None:
                raise ValueError("cached vision model requires logits/y or feature_cache_path")
            cache = load_vision_cache(self.feature_cache_path)
            X = cache.logits
            y = cache.y
        values = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=np.int64)
        if values.ndim != 2:
            raise ValueError("cached vision inputs must be a 2D array")
        if len(values) != len(labels):
            raise ValueError("vision inputs and labels must share the sample axis")
        classes = np.unique(labels)
        if len(classes) == 0 or int(classes.min()) < 0:
            raise ValueError("vision labels must be non-negative class indices")
        inferred_class_count = int(classes.max()) + 1
        class_count = self.class_count or inferred_class_count
        if np.any(labels >= class_count):
            raise ValueError("vision labels exceed the declared class space")
        self.classes_ = np.arange(class_count, dtype=np.int64)

        selected: dict[str, Any] = {}
        if self.head_policy == "linear_probe":
            if X_tune is None or y_tune is None:
                raise ValueError("linear_probe requires X_tune and y_tune")
            tune_values = np.asarray(X_tune, dtype=float)
            tune_labels = np.asarray(y_tune, dtype=np.int64)
            if tune_values.ndim != 2 or tune_values.shape[1] != values.shape[1]:
                raise ValueError("linear-probe train/tune features must share feature width")
            if len(tune_values) != len(tune_labels):
                raise ValueError("linear-probe tune features and labels must share sample axis")
            if np.any((tune_labels < 0) | (tune_labels >= class_count)):
                raise ValueError("linear-probe tune labels exceed the declared class space")
            if not self.regularization_grid or any(
                value <= 0 for value in self.regularization_grid
            ):
                raise ValueError("linear-probe regularization values must be positive")
            candidates: list[tuple[float, float, float, float, Pipeline]] = []
            for regularization in self.regularization_grid:
                c_value = 1.0 / (len(values) * float(regularization))
                estimator = Pipeline(
                    [
                        ("standardize", StandardScaler()),
                        (
                            "linear_probe",
                            LogisticRegression(
                                C=c_value,
                                solver="lbfgs",
                                max_iter=self.max_iter,
                                tol=self.tolerance,
                                random_state=self.random_state,
                            ),
                        ),
                    ]
                )
                with warnings.catch_warnings(), threadpool_limits(limits=1):
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(values, labels)
                    proba = _softmax(
                        np.asarray(estimator.decision_function(tune_values), dtype=float)
                    )
                if not np.isfinite(proba).all() or np.any(proba.sum(axis=1) <= 0):
                    raise ValueError("linear-probe candidate produced invalid probabilities")
                loss = float(log_loss(tune_labels, proba, labels=self.classes_))
                accuracy = float(np.mean(np.argmax(proba, axis=1) == tune_labels))
                candidates.append(
                    (loss, -accuracy, -float(regularization), c_value, estimator)
                )
            loss, negative_accuracy, negative_regularization, c_value, estimator = min(
                candidates, key=lambda item: (item[0], item[1], item[2])
            )
            regularization = -negative_regularization
            self._linear_probe = estimator
            self._selected_regularization = regularization
            scaler = estimator.named_steps["standardize"]
            probe = estimator.named_steps["linear_probe"]
            parameter_hash = stable_hash(
                {
                    "scaler_mean_sha256": array_sha256(scaler.mean_),
                    "scaler_scale_sha256": array_sha256(scaler.scale_),
                    "coefficient_sha256": array_sha256(probe.coef_),
                    "intercept_sha256": array_sha256(probe.intercept_),
                    "classes_sha256": array_sha256(probe.classes_),
                },
                length=24,
            )
            selected = {
                "selected_regularization": regularization,
                "selected_C": c_value,
                "source_tune_log_loss": loss,
                "source_tune_accuracy": -negative_accuracy,
                "regularization_grid": list(self.regularization_grid),
                "solver": "lbfgs",
                "solver_tolerance": self.tolerance,
                "solver_iterations": probe.n_iter_.tolist(),
                "thread_limit": 1,
                "parameter_hash": parameter_hash,
            }
        elif self.head_policy == "native":
            if values.shape[1] != class_count:
                raise ValueError(
                    f"native head width={values.shape[1]} does not equal class_count={class_count}"
                )
        else:
            raise ValueError("head_policy must be 'native' or 'linear_probe'")

        head_payload = {
            "base_model_id": self.base_model_id,
            "head_policy": self.head_policy,
            "class_count": class_count,
            **selected,
        }
        self._task_head_identifier = stable_hash(head_payload, length=20)
        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=values,
            y=labels,
            train_indices=train_indices,
            preprocessing_config={
                "input": (
                    "cached_features"
                    if self.head_policy == "linear_probe"
                    else "cached_logits"
                ),
                "weights": self.weights,
                "head_policy": self.head_policy,
                "class_count": class_count,
            },
            hyperparameters={
                "random_state": self.random_state,
                "max_iter": self.max_iter,
                "tolerance": self.tolerance,
                **selected,
            },
            seed=self.random_state,
            extra={
                "classes": self.classes_.tolist(),
                "input_shape": list(values.shape),
                "input_hash": stable_hash(
                    {
                        "shape": list(values.shape),
                        "sha256": array_sha256(values),
                    },
                    length=20,
                ),
                "task_head_identifier": self._task_head_identifier,
            },
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.classes_ is None:
            raise RuntimeError("model is not fit")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("cached vision inputs must be a 2D array")
        if self.head_policy == "linear_probe":
            if self._linear_probe is None:
                raise RuntimeError("linear probe is not fit")
            with threadpool_limits(limits=1):
                probabilities = _softmax(
                    np.asarray(self._linear_probe.decision_function(values), dtype=float)
                )
        else:
            probabilities = _softmax(values)
        if not np.isfinite(probabilities).all() or np.any(
            probabilities.sum(axis=1) <= 0
        ):
            raise ValueError("vision task head produced invalid probabilities")
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        if probabilities.shape[1] != len(self.classes_):
            raise ValueError(
                "probability width does not equal the fitted task class count"
            )
        return np.asarray(probabilities, dtype=float)

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def task_head_identifier(self) -> str:
        if self._task_head_identifier == "unfit":
            raise RuntimeError("model is not fit")
        return self._task_head_identifier

    @property
    def selected_regularization(self) -> float | None:
        return self._selected_regularization

    def provenance(self) -> BaseModelProvenance:
        if self._provenance is None:
            raise RuntimeError("model is not fit")
        return self._provenance


@register_base_model("vision_resnet50", architecture_family="cnn")
class CachedResNet50Backbone(CachedVisionBackbone):
    base_model_id = "vision_resnet50"
    architecture_family = "cnn"


@register_base_model("vision_vit_b16", architecture_family="transformer")
class CachedViTB16Backbone(CachedVisionBackbone):
    base_model_id = "vision_vit_b16"
    architecture_family = "transformer"
