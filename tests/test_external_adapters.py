from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from coverstress.methods import get_method, list_methods
from coverstress.methods.split import split_conformal_classification


def _classification_fixture(
    *,
    n_cal: int = 260,
    n_test: int = 160,
    n_classes: int = 3,
    seed: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = rng.gamma(shape=2.0, scale=1.0, size=(n_cal + n_test, n_classes))
    proba = raw / raw.sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(n_classes, p=row) for row in proba], dtype=int)
    return proba[:n_cal], labels[:n_cal], proba[n_cal:], labels[n_cal:]


def test_method_configs_are_registered() -> None:
    registered = set(list_methods())
    for path in Path("configs/methods").glob("*.yaml"):
        name = yaml.safe_load(path.read_text(encoding="utf-8"))["name"]
        assert name in registered, f"{path} declares unregistered method {name}"


def test_split_adapters_agree_across_libraries() -> None:
    proba_cal, y_cal, proba_test, y_test = _classification_fixture()
    core = split_conformal_classification(proba_cal, y_cal, proba_test, y_test, alpha=0.1)
    for method_name in ["mapie_split", "crepes_split", "torchcp_split"]:
        result = get_method(method_name).run(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=0.1,
            seed=1,
        )
        assert result.prediction_sets.shape == (len(y_test), proba_test.shape[1])
        assert abs(float(result.covered.mean()) - float(core.covered.mean())) <= 0.02
        assert abs(result.mean_set_size - core.mean_set_size) <= 0.05
        assert result.metadata["library"] in {"mapie", "crepes", "torchcp"}
        assert "adapter_provenance_id" in result.metadata


def test_aps_and_raps_adapters_record_library_provenance() -> None:
    proba_cal, y_cal, proba_test, y_test = _classification_fixture()
    paired_results = {}
    for method_name in ["aps", "raps", "mapie_aps", "mapie_raps"]:
        result = get_method(method_name).run(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=0.1,
            seed=1,
        )
        assert result.prediction_sets.shape == (len(y_test), proba_test.shape[1])
        assert 0 <= float(result.covered.mean()) <= 1
        assert result.mean_set_size >= 1
        assert result.metadata["library"] in {"mapie", "torchcp"}
        assert result.metadata["adapter_provenance_id"]
        paired_results[method_name] = result

    for torchcp_name, mapie_name in [("aps", "mapie_aps"), ("raps", "mapie_raps")]:
        left = paired_results[torchcp_name]
        right = paired_results[mapie_name]
        assert abs(float(left.covered.mean()) - float(right.covered.mean())) <= 0.03
        assert abs(left.mean_set_size - right.mean_set_size) <= 0.20
        assert abs(left.threshold - right.threshold) <= 0.03

    with pytest.raises(ValueError, match="use mapie_aps"):
        get_method("aps", library="mapie")


def test_mondrian_adapter_requires_structural_slicer() -> None:
    proba_cal, y_cal, proba_test, y_test = _classification_fixture()
    result = get_method("mondrian").run(
        proba_cal,
        y_cal,
        proba_test,
        y_test,
        alpha=0.1,
        slice_bins_cal=y_cal,
        slice_bins_test=y_test,
        slicer_kind="class",
        seed=2,
    )
    assert result.metadata["slicer_kind"] == "class"
    with pytest.raises(ValueError, match="structural"):
        get_method("mondrian").run(
            proba_cal,
            y_cal,
            proba_test,
            y_test,
            alpha=0.1,
            slice_bins_cal=y_cal,
            slice_bins_test=y_test,
            slicer_kind="difficulty",
        )


def test_mapie_cvplus_and_cqr_regression_smoke() -> None:
    X, y = make_regression(n_samples=140, n_features=3, noise=5.0, random_state=0)

    cvplus = get_method("cvplus", folds=3).run(
        alpha=0.1,
        estimator=LinearRegression(),
        X_train=X[:90],
        y_train=y[:90],
        X_test=X[90:],
        y_test=y[90:],
        seed=0,
    )
    assert cvplus.covered.shape == (50,)
    assert cvplus.mean_interval_length > 0
    assert cvplus.metadata["adapter"] == "cvplus"

    cqr = get_method("cqr").run(
        alpha=0.1,
        estimator=GradientBoostingRegressor(
            loss="quantile",
            random_state=0,
            n_estimators=20,
            max_depth=2,
        ),
        X_train=X[:70],
        y_train=y[:70],
        X_cal=X[70:105],
        y_cal=y[70:105],
        X_test=X[105:],
        y_test=y[105:],
    )
    assert cqr.covered.shape == (35,)
    assert cqr.mean_interval_length > 0
    assert cqr.metadata["adapter"] == "cqr"


def test_lr_qr_scope_guard_and_high_dimensional_smoke() -> None:
    tiny_proba = np.array([[0.8, 0.2], [0.3, 0.7]])
    tiny_y = np.array([0, 1])
    tiny_x = np.zeros((2, 2))
    with pytest.raises(ValueError, match="scoped to vision"):
        get_method("lr_qr").run(
            tiny_proba,
            tiny_y,
            tiny_proba,
            tiny_y,
            alpha=0.1,
            X_cal=tiny_x,
            X_source_unlabeled=tiny_x,
            X_target_unlabeled=tiny_x,
            X_test=tiny_x,
            tier="tabular",
        )

    rng = np.random.default_rng(9)
    n_cal = 60
    n_test = 25
    n_features = 300
    n_classes = 3
    X_cal = rng.normal(size=(n_cal, n_features))
    X_source = rng.normal(size=(70, n_features))
    X_target = rng.normal(loc=0.08, size=(70, n_features))
    X_test = rng.normal(loc=0.08, size=(n_test, n_features))
    raw = rng.gamma(shape=2.0, scale=1.0, size=(n_cal + n_test, n_classes))
    proba = raw / raw.sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(n_classes, p=row) for row in proba], dtype=int)

    result = get_method("lr_qr", max_iter=25, lambda_reg=0.01).run(
        proba[:n_cal],
        labels[:n_cal],
        proba[n_cal:],
        labels[n_cal:],
        alpha=0.1,
        X_cal=X_cal,
        X_source_unlabeled=X_source,
        X_target_unlabeled=X_target,
        X_test=X_test,
        tier="vision",
    )
    assert result.covered.shape == (n_test,)
    assert result.prediction_sets.shape == (n_test, n_classes)
    assert result.mean_set_size >= 1
    assert result.metadata["source_paper"] == "arxiv:2502.13030"
    assert result.metadata["uses_target_labels"] is False
    assert result.metadata["uses_target_test_for_training"] is False
    assert result.metadata["adapter_provenance_id"]


def test_cptc_scope_guard() -> None:
    y = np.arange(4, dtype=float)
    z_prob = np.full((4, 2), 0.5)
    z_mean = np.stack([y, y], axis=1)
    with pytest.raises(ValueError, match="tier='time_series'"):
        get_method("cptc").run(
            alpha=0.1,
            y=y,
            y_pred=y,
            z_prob=z_prob,
            z_mean=z_mean,
            tier="tabular",
            horizons=[1, 3, 6, 12],
        )
