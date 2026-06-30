"""Tabular base predictors for synthetic smoke runs."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coverstress.basemodels.cache import BaseModelProvenance, make_provenance
from coverstress.basemodels.registry import register_base_model
from coverstress.utils import stable_hash


@register_base_model("sklearn_logistic", architecture_family="tabular_linear")
class SklearnLogisticBaseModel:
    base_model_id = "sklearn_logistic"
    architecture_family = "tabular_linear"

    def __init__(self, *, random_state: int = 0, max_iter: int = 1000) -> None:
        self.random_state = random_state
        self.max_iter = max_iter
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=max_iter, random_state=random_state),
        )
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.int64],
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> SklearnLogisticBaseModel:
        self.model.fit(X, y)
        logistic = self.model.named_steps["logisticregression"]
        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=X,
            y=y,
            train_indices=train_indices,
            preprocessing_config={"scaler": "StandardScaler"},
            hyperparameters={"random_state": self.random_state, "max_iter": self.max_iter},
            seed=self.random_state,
            extra={
                "classes": logistic.classes_.tolist(),
                "coef": np.round(logistic.coef_, 12).tolist(),
                "intercept": np.round(logistic.intercept_, 12).tolist(),
            },
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        return self.model.predict(X).astype(np.int64)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.model.predict_proba(X).astype(float)

    def fingerprint(self) -> str:
        return self._fingerprint

    def provenance(self) -> BaseModelProvenance:
        if self._provenance is None:
            raise RuntimeError("model is not fit")
        return self._provenance


@register_base_model("tabular_mlp", architecture_family="tabular_mlp")
class TabularMLPBaseModel:
    base_model_id = "tabular_mlp"
    architecture_family = "tabular_mlp"

    def __init__(
        self,
        *,
        random_state: int = 0,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        max_iter: int = 300,
    ) -> None:
        self.random_state = random_state
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=hidden_layer_sizes,
                max_iter=max_iter,
                random_state=random_state,
                early_stopping=False,
            ),
        )
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.int64],
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> TabularMLPBaseModel:
        self.model.fit(X, y)
        mlp = self.model.named_steps["mlpclassifier"]
        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=X,
            y=y,
            train_indices=train_indices,
            preprocessing_config={"scaler": "StandardScaler"},
            hyperparameters={
                "random_state": self.random_state,
                "hidden_layer_sizes": list(self.hidden_layer_sizes),
                "max_iter": self.max_iter,
            },
            seed=self.random_state,
            extra={
                "classes": mlp.classes_.tolist(),
                "n_iter": int(mlp.n_iter_),
                "loss": float(mlp.loss_),
            },
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        return self.model.predict(X).astype(np.int64)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.model.predict_proba(X).astype(float)

    def fingerprint(self) -> str:
        return self._fingerprint

    def provenance(self) -> BaseModelProvenance:
        if self._provenance is None:
            raise RuntimeError("model is not fit")
        return self._provenance


@register_base_model("tabular_xgboost", architecture_family="tabular_tree")
class XGBoostBaseModel:
    base_model_id = "tabular_xgboost"
    architecture_family = "tabular_tree"

    def __init__(
        self, *, random_state: int = 0, n_estimators: int = 50, max_depth: int = 3
    ) -> None:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError("xgboost is required for base_model_id='tabular_xgboost'") from exc
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            subsample=1.0,
            colsample_bytree=1.0,
            eval_metric="logloss",
            random_state=random_state,
        )
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.int64],
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> XGBoostBaseModel:
        self.model.fit(X, y)
        booster = self.model.get_booster()
        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=X,
            y=y,
            train_indices=train_indices,
            preprocessing_config={"scaler": None},
            hyperparameters={
                "random_state": self.random_state,
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
            },
            seed=self.random_state,
            extra={"booster_dump_hash": stable_hash(booster.get_dump(), length=20)},
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        return self.model.predict(X).astype(np.int64)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.model.predict_proba(X).astype(float)

    def fingerprint(self) -> str:
        return self._fingerprint

    def provenance(self) -> BaseModelProvenance:
        if self._provenance is None:
            raise RuntimeError("model is not fit")
        return self._provenance
