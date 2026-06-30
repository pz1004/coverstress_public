import numpy as np
import pytest

from coverstress.metrics.coverage import worst_slice_coverage
from coverstress.metrics.divergence import c2st_auc
from coverstress.metrics.violation import violation_rate, wilson_interval
from coverstress.slices.structural import class_slicer, difficulty_slicer


def test_wilson_interval_known_value_and_violation_rate() -> None:
    lo, hi = wilson_interval(10, 100)
    assert 0.05 < lo < 0.07
    assert 0.16 < hi < 0.19
    vr = violation_rate(np.array([0.91, 0.88, 0.86, 0.93]), alpha=0.1, tau=0.02)
    assert vr["vr_tau"] == 0.25
    assert vr["tau"] == 0.02
    assert 0 <= vr["vr_ci_lo"] <= vr["vr_ci_hi"] <= 1


def test_worst_slice_structural_guard_and_min_slice() -> None:
    covered = np.array([True] * 60 + [False] * 40 + [True] * 20)
    labels = np.array([0] * 60 + [1] * 40 + [2] * 20)
    stats = worst_slice_coverage(covered, class_slicer(labels), min_slice_n=50)
    assert stats["eligible_slice_count"] == 1
    assert stats["slice_def"] == "class:class=0"
    with pytest.raises(ValueError, match="structural"):
        worst_slice_coverage(covered, difficulty_slicer(labels), min_slice_n=10)


def test_c2st_uses_heldout_eval_and_records_provenance() -> None:
    rng = np.random.default_rng(3)
    source = rng.normal(size=(120, 4))
    target = rng.normal(loc=0.6, size=(120, 4))
    result = c2st_auc(source, target, seed=5, sample_n=100, heldout_fraction=0.4)
    assert result["heldout"] is True
    assert result["divergence_feature_map"] == "raw"
    assert result["divergence_sample_n"] == 100
    assert result["heldout_eval_n"] == 40
    assert 0.5 <= result["realized_c2st_auc"] <= 1.0
