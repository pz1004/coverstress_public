"""Synthetic generator registry for the Core MVP."""

from coverstress.generators.base import Generator
from coverstress.generators.covariate import CovariateShiftGenerator
from coverstress.generators.label import LabelShiftGenerator
from coverstress.generators.temporal import TemporalDriftGenerator

__all__ = [
    "CovariateShiftGenerator",
    "Generator",
    "LabelShiftGenerator",
    "TemporalDriftGenerator",
    "build_generator",
]


def build_generator(config: dict) -> Generator:
    kind = config.get("type", config.get("generator", "covariate"))
    if kind == "covariate":
        return CovariateShiftGenerator(
            n_features=int(config.get("n_features", 6)),
            task=str(config.get("task", "classification")),
            beta_mode=str(config.get("beta_mode", "aligned")),
            random_state=int(config.get("random_state", 17)),
        )
    if kind == "label":
        return LabelShiftGenerator(
            n_features=int(config.get("n_features", 4)),
            random_state=int(config.get("random_state", 23)),
        )
    if kind == "temporal":
        return TemporalDriftGenerator(
            n_features=int(config.get("n_features", 2)),
            t_star=float(config.get("t_star", 0.5)),
            drift_type=str(config.get("drift_type", "gradual_concept")),
            allow_covariate_diagnostic=bool(config.get("allow_covariate_diagnostic", False)),
            random_state=int(config.get("random_state", 29)),
        )
    raise ValueError(f"unknown generator type: {kind}")
