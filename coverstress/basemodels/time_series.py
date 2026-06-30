"""Time-series base predictors for smoke forecasting runs."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.basemodels.cache import BaseModelProvenance, make_provenance
from coverstress.basemodels.registry import register_base_model
from coverstress.utils import stable_hash


@register_base_model("ts_xgboost_direct", architecture_family="tree_ensemble")
class DirectXGBoostForecaster:
    """Direct multi-horizon XGBoost regressor, one model per horizon."""

    base_model_id = "ts_xgboost_direct"
    architecture_family = "tree_ensemble"

    def __init__(
        self,
        *,
        random_state: int = 0,
        n_estimators: int = 30,
        max_depth: int = 2,
        learning_rate: float = 0.05,
        subsample: float = 0.9,
        colsample_bytree: float = 1.0,
    ) -> None:
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:  # pragma: no cover - dependency doctor covers this.
            raise RuntimeError("xgboost is required for base_model_id='ts_xgboost_direct'") from exc
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self._regressor_cls = XGBRegressor
        self.models: list[Any] = []
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def _new_model(self, horizon_idx: int, *, seed_offset: int = 0) -> Any:
        return self._regressor_cls(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=self.random_state + seed_offset + horizon_idx,
            n_jobs=1,
            verbosity=0,
        )

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> DirectXGBoostForecaster:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        if len(X_arr) != len(y_arr):
            raise ValueError("X and y sample axes must match")
        self.models = []
        dump_hashes: list[str] = []
        for horizon_idx in range(y_arr.shape[1]):
            model = self._new_model(horizon_idx)
            model.fit(X_arr, y_arr[:, horizon_idx])
            self.models.append(model)
            dump_hashes.append(stable_hash(model.get_booster().get_dump(), length=20))
        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=X_arr,
            y=y_arr,
            train_indices=train_indices,
            preprocessing_config={"lag_features": "raw_load_values"},
            hyperparameters={
                "random_state": self.random_state,
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
            },
            seed=self.random_state,
            extra={"n_horizons": int(y_arr.shape[1]), "booster_dump_hashes": dump_hashes},
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.models:
            raise RuntimeError("model is not fit")
        X_arr = np.asarray(X, dtype=float)
        return np.column_stack([model.predict(X_arr) for model in self.models]).astype(float)

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        raise NotImplementedError("time-series forecasters do not expose class probabilities")

    def fingerprint(self) -> str:
        return self._fingerprint

    def provenance(self) -> BaseModelProvenance:
        if self._provenance is None:
            raise RuntimeError("model is not fit")
        return self._provenance


class _MeanResidualModel:
    """Tiny fallback model used only when pmdarima cannot fit a smoke sequence."""

    def __init__(self, residuals: NDArray[np.float64]) -> None:
        self.mean_ = float(np.mean(residuals))
        self.order = ("mean",)

    def predict(self, n_periods: int) -> NDArray[np.float64]:
        return np.full(n_periods, self.mean_, dtype=float)


@register_base_model("ts_autoarima", architecture_family="statistical_forecaster")
class AutoARIMAForecaster:
    """Constrained AutoARIMA residual forecaster for time-series smoke runs."""

    base_model_id = "ts_autoarima"
    architecture_family = "statistical_forecaster"

    def __init__(
        self,
        *,
        random_state: int = 0,
        seasonal: bool = False,
        d: int | None = 0,
        start_p: int = 0,
        start_q: int = 0,
        max_p: int = 1,
        max_q: int = 1,
        stepwise: bool = True,
        suppress_warnings: bool = True,
        error_action: str = "ignore",
    ) -> None:
        self.random_state = random_state
        self.seasonal = seasonal
        self.d = d
        self.start_p = start_p
        self.start_q = start_q
        self.max_p = max_p
        self.max_q = max_q
        self.stepwise = stepwise
        self.suppress_warnings = suppress_warnings
        self.error_action = error_action
        self.models: list[Any] = []
        self.orders: list[Any] = []
        self._fingerprint = "unfit"
        self._provenance: BaseModelProvenance | None = None

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        *,
        train_indices: NDArray[np.int64] | None = None,
    ) -> AutoARIMAForecaster:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        if X_arr.ndim != 2 or X_arr.shape[1] == 0:
            raise ValueError("X must have shape (n_samples, n_lags)")
        if len(X_arr) != len(y_arr):
            raise ValueError("X and y sample axes must match")
        try:
            import pmdarima as pm
        except ImportError as exc:  # pragma: no cover - dependency doctor covers this.
            raise RuntimeError("pmdarima is required for base_model_id='ts_autoarima'") from exc

        self.models = []
        self.orders = []
        residuals_by_horizon: list[list[float]] = []
        anchor = X_arr[:, 0]
        for horizon_idx in range(y_arr.shape[1]):
            residuals = np.asarray(y_arr[:, horizon_idx] - anchor, dtype=float)
            residuals_by_horizon.append(residuals.tolist())
            try:
                model = pm.auto_arima(
                    residuals,
                    seasonal=self.seasonal,
                    d=self.d,
                    start_p=self.start_p,
                    start_q=self.start_q,
                    max_p=self.max_p,
                    max_q=self.max_q,
                    stepwise=self.stepwise,
                    suppress_warnings=self.suppress_warnings,
                    error_action=self.error_action,
                    random_state=self.random_state + horizon_idx,
                    n_jobs=1,
                )
            except Exception:
                model = _MeanResidualModel(residuals)
            self.models.append(model)
            self.orders.append(getattr(model, "order", "unknown"))

        self._provenance = make_provenance(
            base_model_id=self.base_model_id,
            X=X_arr,
            y=y_arr,
            train_indices=train_indices,
            preprocessing_config={"residual_anchor": "lag_1_raw_load"},
            hyperparameters={
                "random_state": self.random_state,
                "seasonal": self.seasonal,
                "d": self.d,
                "start_p": self.start_p,
                "start_q": self.start_q,
                "max_p": self.max_p,
                "max_q": self.max_q,
                "stepwise": self.stepwise,
                "suppress_warnings": self.suppress_warnings,
                "error_action": self.error_action,
            },
            seed=self.random_state,
            extra={
                "orders": [str(order) for order in self.orders],
                "residual_means": [float(np.mean(values)) for values in residuals_by_horizon],
            },
        )
        self._fingerprint = self._provenance.fingerprint()
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.models:
            raise RuntimeError("model is not fit")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] == 0:
            raise ValueError("X must have shape (n_samples, n_lags)")
        anchor = X_arr[:, 0]
        predictions = []
        for model in self.models:
            residual_pred = np.asarray(model.predict(n_periods=len(X_arr)), dtype=float)
            predictions.append(anchor + residual_pred)
        return np.column_stack(predictions).astype(float)

    def predict_proba(self, *_args: Any, **_kwargs: Any) -> NDArray[np.float64]:
        raise NotImplementedError("time-series forecasters do not expose class probabilities")

    def fingerprint(self) -> str:
        return self._fingerprint

    def provenance(self) -> BaseModelProvenance:
        if self._provenance is None:
            raise RuntimeError("model is not fit")
        return self._provenance
