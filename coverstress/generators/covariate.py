"""Synthetic covariate-shift generator."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from coverstress.generators.base import Generator
from coverstress.types import SampleBatch


class CovariateShiftGenerator(Generator):
    """Gaussian source distribution with an exponential-tilted target.

    For a standard normal source, tilting by exp(rho * beta^T x) produces the
    exact target N(rho * beta, I). The normalized ratio is therefore
    exp(rho * beta^T x - 0.5 * rho^2 * ||beta||^2).
    """

    name = "synthetic_covariate"

    def __init__(
        self,
        *,
        n_features: int = 6,
        task: str = "classification",
        beta_mode: str = "aligned",
        random_state: int = 17,
    ) -> None:
        if task != "classification":
            raise NotImplementedError("Core MVP implements covariate classification only")
        if n_features < 2:
            raise ValueError("n_features must be at least 2")
        self.n_features = n_features
        self.task = task
        self.beta_mode = beta_mode
        self.random_state = random_state
        base = np.linspace(1.0, -0.4, n_features, dtype=float)
        self.coef = base / np.linalg.norm(base)
        self.beta = self._make_beta(beta_mode)

    def _make_beta(self, mode: str) -> NDArray[np.float64]:
        aligned = self.coef / np.linalg.norm(self.coef)
        rng = np.random.default_rng(self.random_state)
        if mode == "aligned":
            return aligned
        if mode == "random":
            vec = rng.normal(size=self.n_features)
            return vec / np.linalg.norm(vec)
        if mode == "orthogonal":
            vec = rng.normal(size=self.n_features)
            vec = vec - np.dot(vec, aligned) * aligned
            norm = np.linalg.norm(vec)
            if norm == 0:
                raise RuntimeError("failed to construct orthogonal beta")
            return vec / norm
        raise ValueError(f"unknown beta mode: {mode}")

    def _labels(self, X: NDArray[np.float64], seed: int) -> NDArray[np.int64]:
        rng = np.random.default_rng(seed)
        logits = X @ self.coef
        probs = expit(logits)
        return rng.binomial(1, probs).astype(np.int64)

    def source(self, n: int, seed: int) -> SampleBatch:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, self.n_features))
        y = self._labels(X, seed + 10_000)
        return SampleBatch(
            X=X.astype(float),
            y=y,
            groups={"class": y.copy(), "domain": np.array(["source"] * n, dtype=object)},
            metadata={"generator": self.name, "rho": 0.0, "beta_mode": self.beta_mode},
            split_role="source",
        )

    def target(self, n: int, rho: float, seed: int) -> SampleBatch:
        rng = np.random.default_rng(seed)
        mean = rho * self.beta
        X = rng.normal(loc=mean, scale=1.0, size=(n, self.n_features))
        y = self._labels(X, seed + 20_000)
        return SampleBatch(
            X=X.astype(float),
            y=y,
            groups={"class": y.copy(), "domain": np.array(["target"] * n, dtype=object)},
            metadata={"generator": self.name, "rho": float(rho), "beta_mode": self.beta_mode},
            split_role="target",
        )

    def density_ratio(self, X: NDArray[np.float64], rho: float) -> NDArray[np.float64]:
        log_w = rho * (X @ self.beta) - 0.5 * (rho**2) * float(np.dot(self.beta, self.beta))
        return np.exp(log_w)

    def realized_intensity(self, rho: float) -> float:
        return float(abs(rho) * np.linalg.norm(self.beta))
