import numpy as np
import pytest

from coverstress.basemodels import get_base_model
from coverstress.generators.covariate import CovariateShiftGenerator
from coverstress.methods.bbse_label_shift import estimate_bbse_class_weights
from coverstress.methods.split import split_conformal_classification
from coverstress.methods.weighted import (
    logistic_density_ratio_weights,
    validate_density_ratio_scope,
)


def _fit_probs(gen: CovariateShiftGenerator, *, rho: float, seed: int):
    train = gen.source(500, seed=seed)
    cal = gen.source(400, seed=seed + 1)
    test = gen.target(1200, rho=rho, seed=seed + 2)
    model = get_base_model("sklearn_logistic", random_state=seed).fit(train.X, train.y)
    return cal, test, model.predict_proba(cal.X), model.predict_proba(test.X)


def test_split_conformal_rho_zero_mean_coverage_smoke() -> None:
    gen = CovariateShiftGenerator(n_features=6, beta_mode="aligned")
    coverages = []
    for seed in range(6):
        cal, test, proba_cal, proba_test = _fit_probs(gen, rho=0.0, seed=seed)
        result = split_conformal_classification(
            proba_cal,
            cal.y,
            proba_test,
            test.y,
            alpha=0.1,
        )
        coverages.append(result.covered.mean())
    assert 0.86 <= float(np.mean(coverages)) <= 0.95


def test_oracle_weighted_conformal_shift_smoke() -> None:
    gen = CovariateShiftGenerator(n_features=6, beta_mode="aligned")
    rho = 1.25
    split_coverages = []
    weighted_coverages = []
    for seed in range(5):
        cal, test, proba_cal, proba_test = _fit_probs(gen, rho=rho, seed=10 + seed)
        split = split_conformal_classification(
            proba_cal,
            cal.y,
            proba_test,
            test.y,
            alpha=0.1,
        )
        weighted = split_conformal_classification(
            proba_cal,
            cal.y,
            proba_test,
            test.y,
            alpha=0.1,
            sample_weight=gen.density_ratio(cal.X, rho),
            method_name="weighted_oracle",
        )
        split_coverages.append(split.covered.mean())
        weighted_coverages.append(weighted.covered.mean())
    split_gap = abs(float(np.mean(split_coverages)) - 0.9)
    weighted_gap = abs(float(np.mean(weighted_coverages)) - 0.9)
    assert weighted_gap <= split_gap + 0.05
    assert float(np.mean(weighted_coverages)) >= 0.82


def test_oracle_weighted_conformal_configured_rho_grid_smoke() -> None:
    gen = CovariateShiftGenerator(n_features=6, beta_mode="aligned")
    for rho in [0.0, 0.5, 1.0]:
        coverages = []
        for seed in range(3):
            cal, test, proba_cal, proba_test = _fit_probs(gen, rho=rho, seed=100 + seed)
            result = split_conformal_classification(
                proba_cal,
                cal.y,
                proba_test,
                test.y,
                alpha=0.1,
                sample_weight=gen.density_ratio(cal.X, rho),
                method_name="weighted_oracle",
            )
            coverages.append(result.covered.mean())
        assert abs(float(np.mean(coverages)) - 0.9) <= 0.08


def test_logistic_density_ratio_scope_blocks_vision() -> None:
    with pytest.raises(ValueError, match="forbidden for vision"):
        validate_density_ratio_scope(tier="vision", feature_dim=64)
    with pytest.raises(ValueError, match="high-dimensional"):
        validate_density_ratio_scope(tier="tabular", feature_dim=300)


def test_logistic_density_ratio_weights_shape() -> None:
    rng = np.random.default_rng(0)
    source = rng.normal(size=(60, 3))
    target = rng.normal(loc=0.5, size=(60, 3))
    weights, diagnostics = logistic_density_ratio_weights(source, target, source, tier="synthetic")
    assert weights.shape == (60,)
    assert np.all(weights > 0)
    assert 0 <= diagnostics["effective_sample_size_ratio"] <= 1


def test_bbse_rejects_target_labels_and_target_test_features() -> None:
    probs = np.array([[0.8, 0.2], [0.3, 0.7], [0.7, 0.3], [0.2, 0.8]])
    labels = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="target labels"):
        estimate_bbse_class_weights(probs, labels, probs, target_labels=labels)
    with pytest.raises(ValueError, match="target_test features"):
        estimate_bbse_class_weights(probs, labels, probs, target_test_features=np.zeros((4, 2)))
