"""Shared public types for the CoverStress Core MVP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

ArrayLike = NDArray[np.float64] | NDArray[np.int64] | NDArray[np.bool_]


@dataclass(frozen=True)
class SampleBatch:
    """A split-specific sample batch with optional structural groups."""

    X: NDArray[np.float64]
    y: NDArray[Any]
    groups: dict[str, NDArray[Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    split_role: str | None = None

    def __post_init__(self) -> None:
        if len(self.X) != len(self.y):
            raise ValueError(f"X and y length mismatch: {len(self.X)} != {len(self.y)}")
        for name, values in self.groups.items():
            if len(values) != len(self.y):
                raise ValueError(f"group '{name}' length mismatch: {len(values)} != {len(self.y)}")

    @property
    def n(self) -> int:
        return int(len(self.y))

    def with_role(self, role: str) -> SampleBatch:
        return SampleBatch(
            X=self.X,
            y=self.y,
            groups=self.groups,
            metadata=self.metadata,
            split_role=role,
        )


@dataclass(frozen=True)
class CellConfig:
    """A single conformal stress-test cell."""

    method: str
    dataset: str
    shift: str
    rho: float
    seed: int
    n_cal: int
    alpha: float
    base_model_id: str
    tier: str = "synthetic"
    horizon: int | None = None
    output_root: str = "results"
    config_hash: str = ""


@dataclass(frozen=True)
class ResultRecord:
    """JSON-serializable result schema subset used by the Core MVP."""

    cell_id: str
    config_hash: str
    method: str
    dataset: str
    split_manifest_id: str
    source_train_id: str
    source_tune_id: str
    source_cal_id: str
    target_adapt_unlabeled_id: str
    c2st_pool_id: str
    target_test_id: str
    shift: str
    rho: float
    native_intensity: float
    realized_intensity: float
    realized_c2st_auc: float
    divergence_estimator_id: str
    divergence_feature_map: str
    divergence_sample_n: int
    seed: int
    n_cal: int
    alpha: float
    base_model_id: str
    architecture_family: str
    horizon: int | None
    cov: float
    signed_gap: float
    worst_slice_cov: float | None
    slice_def: str | None
    slice_n: int | None
    eligible_slice_count: int
    worst_slice_ci_lo: float | None
    worst_slice_ci_hi: float | None
    mean_set_size: float | None
    mean_interval_length: float | None
    effective_sample_size_ratio: float | None
    bbse_condition_number: float | None
    bbse_clipping_rate: float | None
    bbse_failure_flag: bool | None
    bbse_failure_reason: str | None
    base_latency_ms: float
    wrapper_latency_ms: float
    total_latency_ms: float
    latency_overhead_ratio: float
    base_latency_p50_ms: float
    base_latency_p95_ms: float
    wrapper_latency_p50_ms: float
    wrapper_latency_p95_ms: float
    total_latency_p50_ms: float
    total_latency_p95_ms: float
    hardware_id: str
    batch_size: int
    cache_policy: str
    latency_warmup: int
    latency_repeats: int
    lib_versions: dict[str, str]
    base_model_fingerprint: str
    runtime: float
    tier: str | None = None
    peak_memory_mb: float | None = None
    cache_size_mb: float | None = None
    temporal_update_cadence: str | None = None
    temporal_state_reset: str | None = None
    forecast_request_id: str | None = None
    horizon_tensor_id: str | None = None
    latency_wrapper_id: str | None = None
    temporal_update_count: int | None = None
    recovery_time_steps: int | None = None
    domain_detail: str | None = None
    divergence_heldout: bool | None = None
    divergence_heldout_eval_n: int | None = None
    class_count: int | None = None
    normalized_set_size: float | None = None
    method_selection_provenance: dict[str, Any] | None = None
    split_fingerprint: str | None = None
    task_head_identifier: str | None = None
    source_target_identity_policy: str | None = None
    source_target_identity_overlap_count: int | None = None
    probability_width: int | None = None
    label_min: int | None = None
    label_max: int | None = None
    raps_aps_identical: bool | None = None
    vision_extraction_policy: dict[str, Any] | None = None
    vision_extraction_policy_fingerprint: str | None = None
    source_cache_fingerprint: str | None = None
    target_cache_fingerprint: str | None = None
    probability_all_finite: bool | None = None
    probability_min: float | None = None
    probability_max: float | None = None
    probability_row_sum_max_error: float | None = None
