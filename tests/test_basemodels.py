import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from coverstress.basemodels import get_base_model, list_base_models
from coverstress.generators.covariate import CovariateShiftGenerator


def test_tabular_mlp_registered() -> None:
    assert "tabular_mlp" in list_base_models()


def test_base_model_fingerprint_reproducible_with_same_train_indices() -> None:
    gen = CovariateShiftGenerator(n_features=4)
    batch = gen.source(80, seed=40)
    indices = np.arange(batch.n, dtype=np.int64)
    left = get_base_model("sklearn_logistic", random_state=4).fit(
        batch.X,
        batch.y,
        train_indices=indices,
    )
    right = get_base_model("sklearn_logistic", random_state=4).fit(
        batch.X,
        batch.y,
        train_indices=indices,
    )
    assert left.fingerprint() == right.fingerprint()
    assert left.provenance().train_indices == indices.tolist()


def test_base_model_fingerprint_changes_with_train_indices() -> None:
    gen = CovariateShiftGenerator(n_features=4)
    batch = gen.source(80, seed=41)
    left = get_base_model("sklearn_logistic", random_state=4).fit(
        batch.X,
        batch.y,
        train_indices=np.arange(batch.n, dtype=np.int64),
    )
    right = get_base_model("sklearn_logistic", random_state=4).fit(
        batch.X,
        batch.y,
        train_indices=np.arange(batch.n, dtype=np.int64) + 100,
    )
    assert left.fingerprint() != right.fingerprint()


def test_tabular_mlp_smoke_fit_predict_proba() -> None:
    gen = CovariateShiftGenerator(n_features=4)
    batch = gen.source(60, seed=42)
    with pytest.warns(ConvergenceWarning):
        model = get_base_model("tabular_mlp", random_state=1, max_iter=80).fit(
            batch.X,
            batch.y,
            train_indices=np.arange(batch.n, dtype=np.int64),
        )
    proba = model.predict_proba(batch.X[:5])
    assert proba.shape == (5, 2)
    assert model.fingerprint() == model.provenance().fingerprint()
