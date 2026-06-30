"""Cached vision backbone predictors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from coverstress.basemodels.cache import BaseModelProvenance, make_provenance
from coverstress.basemodels.registry import register_base_model
from coverstress.datasets.vision import load_vision_cache
from coverstress.utils import stable_hash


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
    ) -> None:
        self.feature_cache_path = None if feature_cache_path is None else Path(feature_cache_path)
        self.weights = weights
        self.random_state = random_state
        self.classes_: NDArray[np.int64] | None = None
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def fit(
        self,
        X: NDArray[np.float64] | None,
        y: NDArray[np.int64] | None,
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> CachedVisionBackbone:
        if X is None or y is None:
            if self.feature_cache_path is None:
                raise ValueError("cached vision model requires logits/y or feature_cache_path")
            cache = load_vision_cache(self.feature_cache_path)
            X = cache.logits
            y = cache.y
        logits = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=np.int64)
        if logits.ndim != 2:
            raise ValueError("cached vision logits must be a 2D array")
        if len(logits) != len(labels):
            raise ValueError("logits and labels must share the sample axis")
        classes = np.unique(labels)
        if len(classes) == 0 or int(classes.max()) >= logits.shape[1]:
            raise ValueError("labels must be valid class indices for logits")
        self.classes_ = classes.astype(np.int64)
        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=logits,
            y=labels,
            train_indices=train_indices,
            preprocessing_config={
                "input": "cached_logits",
                "weights": self.weights,
                "feature_cache_path": None
                if self.feature_cache_path is None
                else str(self.feature_cache_path),
            },
            hyperparameters={"random_state": self.random_state},
            seed=self.random_state,
            extra={
                "classes": self.classes_.tolist(),
                "logit_shape": list(logits.shape),
                "logit_hash": stable_hash(
                    {
                        "shape": list(logits.shape),
                        "sum": float(logits.sum()),
                        "mean": float(logits.mean()),
                    },
                    length=20,
                ),
            },
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.classes_ is None:
            raise RuntimeError("model is not fit")
        logits = np.asarray(X, dtype=float)
        if logits.ndim != 2:
            raise ValueError("cached vision logits must be a 2D array")
        return _softmax(logits).astype(float)

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def fingerprint(self) -> str:
        return self._fingerprint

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
