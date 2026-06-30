"""Synthetic label-shift generator."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from coverstress.generators.base import Generator
from coverstress.types import SampleBatch


class LabelShiftGenerator(Generator):
    """Binary class-conditional Gaussian generator with shifted priors."""

    name = "synthetic_label"

    def __init__(
        self,
        *,
        n_features: int = 4,
        source_priors: tuple[float, float] = (0.6, 0.4),
        target_priors: tuple[float, float] = (0.25, 0.75),
        random_state: int = 23,
    ) -> None:
        if n_features < 2:
            raise ValueError("n_features must be at least 2")
        self.n_features = n_features
        self.source_priors = np.asarray(source_priors, dtype=float)
        self.target_priors = np.asarray(target_priors, dtype=float)
        self.source_priors = self.source_priors / self.source_priors.sum()
        self.target_priors = self.target_priors / self.target_priors.sum()
        self.random_state = random_state
        self.means = np.vstack(
            [
                np.r_[-1.0, np.zeros(n_features - 1)],
                np.r_[1.0, np.zeros(n_features - 1)],
            ]
        )

    def _sample(self, n: int, priors: NDArray[np.float64], seed: int, *, rho: float) -> SampleBatch:
        rng = np.random.default_rng(seed)
        y = rng.choice(np.array([0, 1], dtype=np.int64), size=n, p=priors)
        X = self.means[y] + rng.normal(scale=1.0, size=(n, self.n_features))
        domain = "source" if rho == 0 else "target"
        return SampleBatch(
            X=X.astype(float),
            y=y,
            groups={"class": y.copy(), "domain": np.array([domain] * n, dtype=object)},
            metadata={"generator": self.name, "rho": float(rho), "priors": priors.tolist()},
            split_role=domain,
        )

    def source(self, n: int, seed: int) -> SampleBatch:
        return self._sample(n, self.source_priors, seed, rho=0.0)

    def target(self, n: int, rho: float, seed: int) -> SampleBatch:
        priors = (1.0 - rho) * self.source_priors + rho * self.target_priors
        priors = priors / priors.sum()
        return self._sample(n, priors, seed, rho=rho)

    def realized_intensity(self, rho: float) -> float:
        priors = (1.0 - rho) * self.source_priors + rho * self.target_priors
        return float(0.5 * np.abs(self.source_priors - priors).sum())
