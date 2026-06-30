"""Generator interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from coverstress.metrics.divergence import c2st_auc
from coverstress.types import SampleBatch


class Generator(ABC):
    """Synthetic data generator with source and shifted target draws."""

    name: str

    @abstractmethod
    def source(self, n: int, seed: int) -> SampleBatch:
        raise NotImplementedError

    @abstractmethod
    def target(self, n: int, rho: float, seed: int) -> SampleBatch:
        raise NotImplementedError

    @abstractmethod
    def realized_intensity(self, rho: float) -> float:
        raise NotImplementedError

    def realized_c2st_auc(
        self,
        source_split: SampleBatch,
        target_split: SampleBatch,
        *,
        seed: int,
        feature_map: str = "raw",
        sample_n: int | None = None,
        heldout_fraction: float = 0.5,
    ) -> dict:
        return c2st_auc(
            source_split.X,
            target_split.X,
            seed=seed,
            feature_map=feature_map,
            sample_n=sample_n,
            heldout_fraction=heldout_fraction,
        )

    def density_ratio(self, X: NDArray[np.float64], rho: float) -> NDArray[np.float64]:
        raise NotImplementedError(f"{self.name} does not expose a closed-form density ratio")
