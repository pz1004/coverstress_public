import numpy as np

from coverstress.generators.covariate import CovariateShiftGenerator
from coverstress.generators.label import LabelShiftGenerator
from coverstress.generators.temporal import TemporalDriftGenerator


def test_covariate_generator_determinism_and_rho_zero_ratio() -> None:
    gen = CovariateShiftGenerator(n_features=5, beta_mode="aligned")
    a = gen.source(40, seed=3)
    b = gen.source(40, seed=3)
    np.testing.assert_allclose(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_allclose(gen.density_ratio(a.X, rho=0.0), np.ones(40))
    assert gen.realized_intensity(0.0) == 0.0


def test_label_generator_rho_zero_priors_match_source() -> None:
    gen = LabelShiftGenerator(n_features=4)
    assert gen.realized_intensity(0.0) == 0.0
    source = gen.source(2000, seed=5)
    target = gen.target(2000, rho=0.0, seed=6)
    assert abs(source.y.mean() - target.y.mean()) < 0.05


def test_temporal_generator_determinism_and_rho_zero() -> None:
    gen = TemporalDriftGenerator()
    source_a = gen.source(50, seed=7)
    source_b = gen.source(50, seed=7)
    target = gen.target(50, rho=0.0, seed=7)
    np.testing.assert_allclose(source_a.X, source_b.X)
    np.testing.assert_allclose(source_a.y, source_b.y)
    np.testing.assert_allclose(source_a.X, target.X)
    np.testing.assert_allclose(source_a.y, target.y)
    assert gen.realized_intensity(0.0) == 0.0


def test_generator_level_realized_c2st_auc_reports_provenance() -> None:
    gen = CovariateShiftGenerator(n_features=5, beta_mode="aligned")
    source = gen.source(120, seed=11)
    target = gen.target(120, rho=1.0, seed=12)
    result = gen.realized_c2st_auc(source, target, seed=13, sample_n=100)
    assert result["heldout"] is True
    assert result["divergence_feature_map"] == "raw"
    assert result["divergence_sample_n"] == 100
    assert 0.5 <= result["realized_c2st_auc"] <= 1.0


def test_temporal_abrupt_concept_changes_after_t_star() -> None:
    gen = TemporalDriftGenerator(drift_type="abrupt_concept", t_star=0.5)
    source = gen.source(80, seed=19)
    target = gen.target(80, rho=1.0, seed=19)
    np.testing.assert_allclose(source.y[:30], target.y[:30])
    assert np.mean(np.abs(source.y[50:] - target.y[50:])) > 0.1
    assert target.metadata["drift_type"] == "abrupt_concept"


def test_temporal_covariate_only_jump_requires_diagnostic_flag() -> None:
    try:
        TemporalDriftGenerator(drift_type="abrupt_covariate")
    except ValueError as exc:
        assert "allow_covariate_diagnostic" in str(exc)
    else:
        raise AssertionError("abrupt_covariate without diagnostic flag should fail")
    gen = TemporalDriftGenerator(drift_type="abrupt_covariate", allow_covariate_diagnostic=True)
    assert gen.target(20, rho=0.5, seed=2).metadata["allow_covariate_diagnostic"] is True
