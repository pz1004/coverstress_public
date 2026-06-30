"""Synthetic temporal concept-drift generator."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from coverstress.generators.base import Generator
from coverstress.types import SampleBatch


class TemporalDriftGenerator(Generator):
    """Simple autoregressive regression stream with concept-drift variants."""

    name = "synthetic_temporal"

    def __init__(
        self,
        *,
        n_features: int = 2,
        t_star: float = 0.5,
        drift_type: str = "gradual_concept",
        allow_covariate_diagnostic: bool = False,
        random_state: int = 29,
    ) -> None:
        if n_features != 2:
            raise NotImplementedError("Core MVP temporal generator uses two features")
        if not 0 < t_star < 1:
            raise ValueError("t_star must be in (0, 1)")
        allowed = {"gradual_concept", "abrupt_concept", "abrupt_covariate"}
        if drift_type not in allowed:
            raise ValueError(f"unknown drift_type: {drift_type}")
        if drift_type == "abrupt_covariate" and not allow_covariate_diagnostic:
            raise ValueError(
                "abrupt_covariate is allowed only with allow_covariate_diagnostic=True"
            )
        self.n_features = n_features
        self.t_star = t_star
        self.drift_type = drift_type
        self.allow_covariate_diagnostic = allow_covariate_diagnostic
        self.random_state = random_state
        self.base_coef = np.array([0.8, 0.3], dtype=float)
        self.drift_coef = np.array([-1.0, 0.7], dtype=float)

    def _stream(self, n: int, seed: int, *, rho: float, shifted: bool) -> SampleBatch:
        rng = np.random.default_rng(seed)
        state = np.zeros(n + 1, dtype=float)
        X = np.zeros((n, 2), dtype=float)
        y = np.zeros(n, dtype=float)
        t_star_idx = int(self.t_star * n)
        for t in range(n):
            seasonal = np.sin(2 * np.pi * t / 24.0)
            if shifted and self.drift_type == "abrupt_covariate" and t >= t_star_idx:
                seasonal = seasonal + rho
            X[t] = np.array([state[t], seasonal], dtype=float)
            coef = self._coef_at(t, n, rho=rho, shifted=shifted)
            y[t] = float(X[t] @ coef + rng.normal(scale=0.4))
            state[t + 1] = 0.7 * state[t] + 0.3 * y[t] + rng.normal(scale=0.2)
        domain = "target" if shifted else "source"
        phase = np.where(np.arange(n) >= t_star_idx, "late", "early")
        return SampleBatch(
            X=X,
            y=y,
            groups={"domain": np.array([domain] * n, dtype=object), "phase": phase.astype(object)},
            metadata={
                "generator": self.name,
                "rho": float(rho),
                "t_star": self.t_star,
                "drift_type": self.drift_type,
                "allow_covariate_diagnostic": self.allow_covariate_diagnostic,
            },
            split_role=domain,
        )

    def _coef_at(
        self,
        t: int,
        n: int,
        *,
        rho: float,
        shifted: bool,
    ) -> NDArray[np.float64]:
        if not shifted:
            return self.base_coef
        if self.drift_type == "abrupt_concept":
            return (
                self.base_coef
                if t < int(self.t_star * n)
                else self.base_coef + rho * self.drift_coef
            )
        if self.drift_type == "abrupt_covariate":
            return self.base_coef
        progress = t / max(n - 1, 1)
        return self.base_coef + (rho * progress) * self.drift_coef

    def source(self, n: int, seed: int) -> SampleBatch:
        return self._stream(n, seed, rho=0.0, shifted=False)

    def target(self, n: int, rho: float, seed: int) -> SampleBatch:
        return self._stream(n, seed, rho=rho, shifted=True)

    def realized_intensity(self, rho: float) -> float:
        if self.drift_type == "abrupt_covariate":
            return float(abs(rho))
        return float(abs(rho) * np.linalg.norm(self.drift_coef))
