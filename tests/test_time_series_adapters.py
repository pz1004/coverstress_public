from __future__ import annotations

import numpy as np
import pytest

from coverstress.methods import get_method
from coverstress.methods.time_series import validate_horizons

HORIZONS = [1, 3, 6, 12]


def _forecast_fixture(seed: int = 0):
    rng = np.random.default_rng(seed)
    y_cal = rng.normal(size=(80, 4))
    y_pred_cal = y_cal + rng.normal(scale=0.5, size=(80, 4))
    y_test = rng.normal(size=(30, 4))
    y_pred_test = y_test + rng.normal(scale=0.6, size=(30, 4))
    return y_cal, y_pred_cal, y_test, y_pred_test


def test_mscp_horizon_shape_validation_and_smoke() -> None:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture()
    result = get_method("mscp").run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    assert result.covered.shape == y_test.shape
    assert set(result.horizon_coverage) == set(HORIZONS)
    assert result.mean_interval_length > 0
    assert result.metadata["horizons"] == HORIZONS

    with pytest.raises(ValueError, match="horizons"):
        validate_horizons([1, 2, 3])
    with pytest.raises(ValueError, match="horizon axis"):
        get_method("mscp").run(
            alpha=0.1,
            y_cal=y_cal[:, :3],
            y_pred_cal=y_pred_cal[:, :3],
            y_test=y_test[:, :3],
            y_pred_test=y_pred_test[:, :3],
            horizons=HORIZONS,
        )


def test_aci_alpha_decreases_and_intervals_widen_after_misses() -> None:
    base_scores = np.linspace(0.05, 2.0, 120)
    y_cal = np.tile(base_scores[:, None], (1, 4))
    y_pred_cal = np.zeros_like(y_cal)
    y_pred_test = np.zeros((40, 4))
    y_test = np.zeros((40, 4))
    y_test[20:] = 3.0

    static = get_method("mscp").run(
        alpha=0.2,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    adaptive = get_method("aci", gamma=0.05).run(
        alpha=0.2,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    alpha_path = np.asarray(adaptive.metadata["alpha_path"])
    assert np.all(alpha_path[-1] < alpha_path[0])
    post_static_width = np.mean(static.upper[20:] - static.lower[20:])
    post_adaptive_width = np.mean(adaptive.upper[20:] - adaptive.lower[20:])
    assert post_adaptive_width >= post_static_width
    assert adaptive.metadata["update_scores"] is True
    assert adaptive.metadata["final_score_count"] == len(y_cal) + len(y_test)


def test_aci_online_score_updates_can_be_disabled() -> None:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=8)
    adaptive = get_method("aci", gamma=0.05).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
        update_scores=False,
    )
    assert adaptive.metadata["update_scores"] is False
    assert adaptive.metadata["initial_score_count"] == len(y_cal)
    assert adaptive.metadata["final_score_count"] == len(y_cal)


def test_agaci_conservative_union_is_at_least_member_width() -> None:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=1)
    member = get_method("aci", gamma=0.01).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    aggregate = get_method("agaci", gamma_grid=[0.001, 0.01]).run(
        alpha=0.1,
        y_cal=y_cal,
        y_pred_cal=y_pred_cal,
        y_test=y_test,
        y_pred_test=y_pred_test,
        horizons=HORIZONS,
    )
    assert aggregate.mean_interval_length >= member.mean_interval_length
    assert aggregate.metadata["rule"] == "conservative_union_of_aci_grid"


def test_enbpi_requires_ensemble_axis_and_records_size() -> None:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=2)
    rng = np.random.default_rng(3)
    ensemble_cal = np.stack(
        [y_pred_cal + rng.normal(scale=0.1, size=y_pred_cal.shape) for _ in range(5)],
        axis=1,
    )
    ensemble_test = np.stack(
        [y_pred_test + rng.normal(scale=0.1, size=y_pred_test.shape) for _ in range(5)],
        axis=1,
    )
    result = get_method("enbpi").run(
        alpha=0.1,
        y_cal=y_cal,
        ensemble_pred_cal=ensemble_cal,
        y_test=y_test,
        ensemble_pred_test=ensemble_test,
        horizons=HORIZONS,
    )
    assert result.covered.shape == y_test.shape
    assert result.metadata["ensemble_size"] == 5
    assert result.mean_interval_length > 0

    with pytest.raises(ValueError, match="at least two ensemble"):
        get_method("enbpi").run(
            alpha=0.1,
            y_cal=y_cal,
            ensemble_pred_cal=ensemble_cal[:, :1],
            y_test=y_test,
            ensemble_pred_test=ensemble_test[:, :1],
            horizons=HORIZONS,
        )


def test_temporal_cqr_uses_ensemble_quantiles_and_records_provenance() -> None:
    y_cal, y_pred_cal, y_test, y_pred_test = _forecast_fixture(seed=5)
    rng = np.random.default_rng(6)
    ensemble_cal = np.stack(
        [y_pred_cal + rng.normal(scale=0.15, size=y_pred_cal.shape) for _ in range(7)],
        axis=1,
    )
    ensemble_test = np.stack(
        [y_pred_test + rng.normal(scale=0.15, size=y_pred_test.shape) for _ in range(7)],
        axis=1,
    )

    result = get_method("temporal_cqr").run(
        alpha=0.1,
        y_cal=y_cal,
        ensemble_pred_cal=ensemble_cal,
        y_test=y_test,
        ensemble_pred_test=ensemble_test,
        horizons=HORIZONS,
    )

    assert result.covered.shape == y_test.shape
    assert result.y_pred.shape == y_test.shape
    assert result.mean_interval_length > 0
    assert result.metadata["adapter"] == "temporal_cqr"
    assert result.metadata["public_method"] == "cqr"
    assert result.metadata["ensemble_size"] == 7
    assert len(result.metadata["horizon_quantiles"]) == len(HORIZONS)


def test_cptc_official_boundary_smoke_and_provenance() -> None:
    rng = np.random.default_rng(4)
    n_time = 64
    n_states = 3
    y = np.sin(np.linspace(0, 5, n_time)) + rng.normal(scale=0.1, size=n_time)
    y_pred = y + rng.normal(scale=0.2, size=n_time)
    z_prob = rng.dirichlet(np.ones(n_states), size=n_time)
    z_mean = np.stack(
        [y_pred + rng.normal(scale=0.05, size=n_time) for _ in range(n_states)],
        axis=1,
    )

    result = get_method("cptc", gamma=0.2, min_residuals=4).run(
        alpha=0.1,
        y=y,
        y_pred=y_pred,
        z_prob=z_prob,
        z_mean=z_mean,
        warm_start=20,
        seed=7,
        horizons=HORIZONS,
    )
    assert result.covered.shape == (n_time - 20,)
    assert result.lower.shape == result.upper.shape == (n_time - 20,)
    assert result.mean_interval_length > 0
    assert np.all(result.selected_state_count >= 1)
    assert result.metadata["source_repo"] == "https://github.com/Rose-STL-Lab/CPTC"
    assert result.metadata["source_commit"].startswith("f6925bf4")
    assert result.metadata["warm_start"] == 20

    with pytest.raises(ValueError, match="warm_start"):
        get_method("cptc").run(
            alpha=0.1,
            y=y,
            y_pred=y_pred,
            z_prob=z_prob,
            z_mean=z_mean,
            warm_start=n_time,
            horizons=HORIZONS,
        )
