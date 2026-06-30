"""Base-model cache provenance helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.utils import lib_versions, stable_hash


@dataclass(frozen=True)
class BaseModelProvenance:
    base_model_id: str
    train_indices: list[int]
    preprocessing_config: dict[str, Any]
    hyperparameters: dict[str, Any]
    library_versions: dict[str, str]
    seed: int
    fit_data_hash: str
    extra: dict[str, Any] = field(default_factory=dict)

    def fingerprint(self) -> str:
        return stable_hash(
            {
                "base_model_id": self.base_model_id,
                "train_indices": self.train_indices,
                "preprocessing_config": self.preprocessing_config,
                "hyperparameters": self.hyperparameters,
                "library_versions": self.library_versions,
                "seed": self.seed,
                "fit_data_hash": self.fit_data_hash,
                "extra": self.extra,
            },
            length=24,
        )


def fit_data_hash(X: NDArray[np.float64], y: NDArray) -> str:
    return stable_hash(
        {
            "X_shape": list(X.shape),
            "y_shape": list(y.shape),
            "X_sum": float(np.asarray(X, dtype=float).sum()),
            "X_mean": float(np.asarray(X, dtype=float).mean()),
            "y_sum": float(np.asarray(y, dtype=float).sum()),
        },
        length=20,
    )


def make_provenance(
    *,
    base_model_id: str,
    X: NDArray[np.float64],
    y: NDArray,
    train_indices: NDArray[np.int64] | None,
    preprocessing_config: dict[str, Any],
    hyperparameters: dict[str, Any],
    seed: int,
    extra: dict[str, Any] | None = None,
) -> BaseModelProvenance:
    if train_indices is None:
        train_indices_list = list(range(len(y)))
    else:
        train_indices_list = [
            int(item) for item in np.asarray(train_indices, dtype=np.int64).tolist()
        ]
    return BaseModelProvenance(
        base_model_id=base_model_id,
        train_indices=train_indices_list,
        preprocessing_config=preprocessing_config,
        hyperparameters=hyperparameters,
        library_versions=lib_versions(["numpy", "sklearn", "xgboost"]),
        seed=seed,
        fit_data_hash=fit_data_hash(X, y),
        extra=extra or {},
    )
