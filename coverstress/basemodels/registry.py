"""Registry for pre-registered base predictors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class BasePredictor(Protocol):
    base_model_id: str
    architecture_family: str

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.int64],
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> BasePredictor: ...

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]: ...

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...

    def fingerprint(self) -> str: ...


@dataclass(frozen=True)
class BaseModelSpec:
    name: str
    factory: type[BasePredictor]
    architecture_family: str


_BASE_MODELS: dict[str, BaseModelSpec] = {}


def register_base_model(name: str, *, architecture_family: str):
    def decorator(factory: type[BasePredictor]) -> type[BasePredictor]:
        if name in _BASE_MODELS:
            raise ValueError(f"base model already registered: {name}")
        _BASE_MODELS[name] = BaseModelSpec(
            name=name,
            factory=factory,
            architecture_family=architecture_family,
        )
        return factory

    return decorator


def get_base_model(name: str, **kwargs) -> BasePredictor:
    try:
        spec = _BASE_MODELS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_BASE_MODELS))
        raise KeyError(f"unknown base_model_id '{name}'. Known: {known}") from exc
    return spec.factory(**kwargs)


def list_base_models() -> list[str]:
    return sorted(_BASE_MODELS)
