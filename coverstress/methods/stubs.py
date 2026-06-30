"""Shared scope guards for Wave 2 adapters."""

from __future__ import annotations


def validate_lr_qr_scope(*, tier: str, feature_dim: int | None = None) -> None:
    if tier != "vision":
        raise ValueError(f"LR-QR is scoped to vision/high-dimensional tiers, got {tier}")
    if feature_dim is not None and feature_dim < 257:
        raise ValueError(
            "LR-QR is reserved for high-dimensional covariate shift; "
            f"feature_dim={feature_dim} is below the configured high-dimensional threshold"
        )


def validate_temporal_adapter_scope(*, tier: str, horizons: list[int] | None = None) -> None:
    if tier != "time_series":
        raise ValueError(f"time-series adapter is scoped to tier='time_series', got {tier}")
    if horizons is not None and sorted(horizons) != [1, 3, 6, 12]:
        raise ValueError("time-series adapters require horizons [1, 3, 6, 12] unless overridden")
