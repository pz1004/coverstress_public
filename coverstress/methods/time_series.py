"""Time-series conformal interval adapters over precomputed forecasts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.methods.registry import register_method
from coverstress.methods.split import conformal_quantile
from coverstress.methods.stubs import validate_temporal_adapter_scope
from coverstress.utils import stable_hash

DEFAULT_HORIZONS = (1, 3, 6, 12)
CPTC_SOURCE_REPO = "https://github.com/Rose-STL-Lab/CPTC"
CPTC_SOURCE_COMMIT = "f6925bf42ba38d239bb2f207594b27c4b8ba4b5b"


def require_temporal_method_identity(method_name: str) -> str:
    """Reject the historical horizon-bearing ``split`` alias."""

    normalized = str(method_name)
    if normalized == "split":
        raise ValueError(
            "forecasting method 'split' is prohibited; use the single identity 'mscp'"
        )
    return normalized


@dataclass(frozen=True)
class TimeSeriesIntervalResult:
    """Multi-horizon interval result."""

    y_pred: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    covered: NDArray[np.bool_]
    mean_interval_length: float
    horizon_coverage: dict[int, float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CPTCIntervalResult:
    """Online CPTC interval result for one sequence after warm start."""

    y_pred: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    covered: NDArray[np.bool_]
    mean_interval_length: float
    selected_state_count: NDArray[np.int64]
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_horizons(horizons: list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
    if horizons is None:
        horizons = DEFAULT_HORIZONS
    horizons_tuple = tuple(int(horizon) for horizon in horizons)
    if horizons_tuple != DEFAULT_HORIZONS:
        raise ValueError("time-series adapters require horizons [1, 3, 6, 12]")
    return horizons_tuple


def _as_2d(name: str, values: NDArray[np.float64], *, n_horizons: int) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (n_samples, n_horizons)")
    if array.shape[1] != n_horizons:
        raise ValueError(f"{name} horizon axis must have length {n_horizons}")
    return array


def _forecast_inputs(
    *,
    y_cal: NDArray[np.float64],
    y_pred_cal: NDArray[np.float64],
    y_test: NDArray[np.float64],
    y_pred_test: NDArray[np.float64],
    horizons: list[int] | tuple[int, ...] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[int, ...],
]:
    horizons_tuple = validate_horizons(horizons)
    n_horizons = len(horizons_tuple)
    y_cal = _as_2d("y_cal", y_cal, n_horizons=n_horizons)
    y_pred_cal = _as_2d("y_pred_cal", y_pred_cal, n_horizons=n_horizons)
    y_test = _as_2d("y_test", y_test, n_horizons=n_horizons)
    y_pred_test = _as_2d("y_pred_test", y_pred_test, n_horizons=n_horizons)
    if y_cal.shape != y_pred_cal.shape:
        raise ValueError("y_cal and y_pred_cal shapes must match")
    if y_test.shape != y_pred_test.shape:
        raise ValueError("y_test and y_pred_test shapes must match")
    return y_cal, y_pred_cal, y_test, y_pred_test, horizons_tuple


def _adapter_metadata(adapter: str, **extra: Any) -> dict[str, Any]:
    payload = {"adapter": adapter, **extra}
    payload["adapter_provenance_id"] = stable_hash(payload, length=16)
    return payload


def _quantiles(
    scores: NDArray[np.float64],
    alpha: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    alpha_array = np.asarray(alpha, dtype=float)
    if alpha_array.ndim == 0:
        alpha_array = np.full(scores.shape[1], float(alpha_array))
    if alpha_array.shape != (scores.shape[1],):
        raise ValueError("alpha must be scalar or one value per horizon")
    return np.asarray(
        [
            conformal_quantile(scores[:, h], alpha=float(alpha_array[h]))
            for h in range(scores.shape[1])
        ],
        dtype=float,
    )


def _result(
    *,
    y_pred: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    y_test: NDArray[np.float64],
    horizons: tuple[int, ...],
    metadata: dict[str, Any],
) -> TimeSeriesIntervalResult:
    covered = ((y_test >= lower) & (y_test <= upper)).astype(bool)
    horizon_coverage = {
        horizon: float(covered[:, idx].mean()) for idx, horizon in enumerate(horizons)
    }
    return TimeSeriesIntervalResult(
        y_pred=np.asarray(y_pred, dtype=float),
        lower=np.asarray(lower, dtype=float),
        upper=np.asarray(upper, dtype=float),
        covered=covered,
        mean_interval_length=float(np.mean(upper - lower)),
        horizon_coverage=horizon_coverage,
        metadata=metadata,
    )


@register_method("mscp")
class MSCPConformalMethod:
    """Multi-step split conformal predictor with one quantile per horizon."""

    name = "mscp"

    def run(
        self,
        *_args: Any,
        alpha: float,
        y_cal: NDArray[np.float64],
        y_pred_cal: NDArray[np.float64],
        y_test: NDArray[np.float64],
        y_pred_test: NDArray[np.float64],
        horizons: list[int] | tuple[int, ...] | None = None,
        **_: Any,
    ) -> TimeSeriesIntervalResult:
        y_cal, y_pred_cal, y_test, y_pred_test, horizons_tuple = _forecast_inputs(
            y_cal=y_cal,
            y_pred_cal=y_pred_cal,
            y_test=y_test,
            y_pred_test=y_pred_test,
            horizons=horizons,
        )
        scores = np.abs(y_cal - y_pred_cal)
        q_hat = _quantiles(scores, alpha)
        return _result(
            y_pred=y_pred_test,
            lower=y_pred_test - q_hat,
            upper=y_pred_test + q_hat,
            y_test=y_test,
            horizons=horizons_tuple,
            metadata=_adapter_metadata(
                self.name,
                rule="horizonwise_split_conformal",
                horizons=list(horizons_tuple),
                horizon_quantiles=q_hat.tolist(),
            ),
        )


@register_method("aci")
class ACIConformalMethod:
    """Adaptive conformal interval adapter with horizonwise alpha updates."""

    name = "aci"

    def __init__(
        self,
        *,
        gamma: float = 0.01,
        alpha_min: float = 1e-4,
        alpha_max: float = 0.95,
        update_scores: bool = True,
    ) -> None:
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.gamma = gamma
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.update_scores = update_scores

    def run(
        self,
        *_args: Any,
        alpha: float,
        y_cal: NDArray[np.float64],
        y_pred_cal: NDArray[np.float64],
        y_test: NDArray[np.float64],
        y_pred_test: NDArray[np.float64],
        horizons: list[int] | tuple[int, ...] | None = None,
        gamma: float | None = None,
        update_scores: bool | None = None,
        **_: Any,
    ) -> TimeSeriesIntervalResult:
        y_cal, y_pred_cal, y_test, y_pred_test, horizons_tuple = _forecast_inputs(
            y_cal=y_cal,
            y_pred_cal=y_pred_cal,
            y_test=y_test,
            y_pred_test=y_pred_test,
            horizons=horizons,
        )
        gamma_value = self.gamma if gamma is None else float(gamma)
        if gamma_value <= 0:
            raise ValueError("gamma must be positive")
        scores = np.abs(y_cal - y_pred_cal)
        online_scores = scores.copy()
        alpha_t = np.full(len(horizons_tuple), float(alpha))
        lower = np.zeros_like(y_pred_test, dtype=float)
        upper = np.zeros_like(y_pred_test, dtype=float)
        alpha_path = [alpha_t.copy()]
        score_update_enabled = self.update_scores if update_scores is None else bool(update_scores)
        score_counts = [int(len(online_scores))]
        for idx in range(len(y_test)):
            q_hat = _quantiles(online_scores, alpha_t)
            lower[idx] = y_pred_test[idx] - q_hat
            upper[idx] = y_pred_test[idx] + q_hat
            missed = ((y_test[idx] < lower[idx]) | (y_test[idx] > upper[idx])).astype(float)
            alpha_t = np.clip(
                alpha_t + gamma_value * (float(alpha) - missed),
                self.alpha_min,
                self.alpha_max,
            )
            if score_update_enabled:
                residual = np.abs(y_test[idx : idx + 1] - y_pred_test[idx : idx + 1])
                online_scores = np.vstack([online_scores, residual])
            score_counts.append(int(len(online_scores)))
            alpha_path.append(alpha_t.copy())
        alpha_array = np.asarray(alpha_path, dtype=float)
        return _result(
            y_pred=y_pred_test,
            lower=lower,
            upper=upper,
            y_test=y_test,
            horizons=horizons_tuple,
            metadata=_adapter_metadata(
                self.name,
                rule="adaptive_alpha_horizonwise",
                horizons=list(horizons_tuple),
                gamma=gamma_value,
                initial_alpha=float(alpha),
                final_alpha=alpha_array[-1].tolist(),
                min_alpha=alpha_array.min(axis=0).tolist(),
                max_alpha=alpha_array.max(axis=0).tolist(),
                update_scores=score_update_enabled,
                initial_score_count=score_counts[0],
                final_score_count=score_counts[-1],
                alpha_path=alpha_array.tolist(),
            ),
        )


@register_method("agaci")
class AgACIConformalMethod:
    """Conservative aggregate of ACI adapters over a pre-registered gamma grid."""

    name = "agaci"

    def __init__(self, *, gamma_grid: list[float] | None = None) -> None:
        self.gamma_grid = gamma_grid or [0.001, 0.005, 0.01, 0.05]
        if not self.gamma_grid or any(gamma <= 0 for gamma in self.gamma_grid):
            raise ValueError("gamma_grid must contain positive values")

    def run(
        self,
        *_args: Any,
        alpha: float,
        y_cal: NDArray[np.float64],
        y_pred_cal: NDArray[np.float64],
        y_test: NDArray[np.float64],
        y_pred_test: NDArray[np.float64],
        horizons: list[int] | tuple[int, ...] | None = None,
        gamma_grid: list[float] | None = None,
        **kwargs: Any,
    ) -> TimeSeriesIntervalResult:
        grid = gamma_grid or self.gamma_grid
        if not grid or any(gamma <= 0 for gamma in grid):
            raise ValueError("gamma_grid must contain positive values")
        members = [
            ACIConformalMethod(gamma=gamma).run(
                alpha=alpha,
                y_cal=y_cal,
                y_pred_cal=y_pred_cal,
                y_test=y_test,
                y_pred_test=y_pred_test,
                horizons=horizons,
                **kwargs,
            )
            for gamma in grid
        ]
        lower = np.minimum.reduce([member.lower for member in members])
        upper = np.maximum.reduce([member.upper for member in members])
        first = members[0]
        return _result(
            y_pred=first.y_pred,
            lower=lower,
            upper=upper,
            y_test=np.asarray(y_test, dtype=float),
            horizons=tuple(first.horizon_coverage),
            metadata=_adapter_metadata(
                self.name,
                rule="conservative_union_of_aci_grid",
                gamma_grid=[float(gamma) for gamma in grid],
                member_mean_interval_lengths=[member.mean_interval_length for member in members],
            ),
        )


def _ensemble_array(
    name: str,
    values: NDArray[np.float64],
    *,
    n_horizons: int,
) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 3:
        raise ValueError(f"{name} must have shape (n_samples, n_ensemble, n_horizons)")
    if array.shape[1] < 2:
        raise ValueError(f"{name} must contain at least two ensemble members")
    if array.shape[2] != n_horizons:
        raise ValueError(f"{name} horizon axis must have length {n_horizons}")
    return array


@register_method("enbpi")
class EnbPIConformalMethod:
    """EnbPI-style adapter using ensemble-mean forecasts and residual quantiles."""

    name = "enbpi"

    def run(
        self,
        *_args: Any,
        alpha: float,
        y_cal: NDArray[np.float64],
        ensemble_pred_cal: NDArray[np.float64],
        y_test: NDArray[np.float64],
        ensemble_pred_test: NDArray[np.float64],
        horizons: list[int] | tuple[int, ...] | None = None,
        **_: Any,
    ) -> TimeSeriesIntervalResult:
        horizons_tuple = validate_horizons(horizons)
        n_horizons = len(horizons_tuple)
        y_cal = _as_2d("y_cal", y_cal, n_horizons=n_horizons)
        y_test = _as_2d("y_test", y_test, n_horizons=n_horizons)
        ensemble_cal = _ensemble_array(
            "ensemble_pred_cal", ensemble_pred_cal, n_horizons=n_horizons
        )
        ensemble_test = _ensemble_array(
            "ensemble_pred_test", ensemble_pred_test, n_horizons=n_horizons
        )
        if len(ensemble_cal) != len(y_cal) or len(ensemble_test) != len(y_test):
            raise ValueError("ensemble prediction sample axes must match y_cal and y_test")
        y_pred_cal = ensemble_cal.mean(axis=1)
        y_pred_test = ensemble_test.mean(axis=1)
        scores = np.abs(y_cal - y_pred_cal)
        q_hat = _quantiles(scores, alpha)
        return _result(
            y_pred=y_pred_test,
            lower=y_pred_test - q_hat,
            upper=y_pred_test + q_hat,
            y_test=y_test,
            horizons=horizons_tuple,
            metadata=_adapter_metadata(
                self.name,
                rule="ensemble_mean_residual_quantile",
                horizons=list(horizons_tuple),
                ensemble_size=int(ensemble_cal.shape[1]),
                horizon_quantiles=q_hat.tolist(),
            ),
        )


@register_method("temporal_cqr")
class TemporalCQRConformalMethod:
    """CQR-style multi-horizon intervals from forecast ensemble quantiles."""

    name = "temporal_cqr"

    def run(
        self,
        *_args: Any,
        alpha: float,
        y_cal: NDArray[np.float64],
        ensemble_pred_cal: NDArray[np.float64],
        y_test: NDArray[np.float64],
        ensemble_pred_test: NDArray[np.float64],
        horizons: list[int] | tuple[int, ...] | None = None,
        lower_quantile: float | None = None,
        upper_quantile: float | None = None,
        **_: Any,
    ) -> TimeSeriesIntervalResult:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        horizons_tuple = validate_horizons(horizons)
        n_horizons = len(horizons_tuple)
        y_cal = _as_2d("y_cal", y_cal, n_horizons=n_horizons)
        y_test = _as_2d("y_test", y_test, n_horizons=n_horizons)
        ensemble_cal = _ensemble_array(
            "ensemble_pred_cal", ensemble_pred_cal, n_horizons=n_horizons
        )
        ensemble_test = _ensemble_array(
            "ensemble_pred_test", ensemble_pred_test, n_horizons=n_horizons
        )
        if len(ensemble_cal) != len(y_cal) or len(ensemble_test) != len(y_test):
            raise ValueError("ensemble prediction sample axes must match y_cal and y_test")

        lower_q = float(alpha / 2.0 if lower_quantile is None else lower_quantile)
        upper_q = float(1.0 - alpha / 2.0 if upper_quantile is None else upper_quantile)
        if not 0.0 <= lower_q < upper_q <= 1.0:
            raise ValueError(
                "lower_quantile and upper_quantile must satisfy 0 <= lower < upper <= 1"
            )

        lower_cal = np.quantile(ensemble_cal, lower_q, axis=1)
        upper_cal = np.quantile(ensemble_cal, upper_q, axis=1)
        lower_test = np.quantile(ensemble_test, lower_q, axis=1)
        upper_test = np.quantile(ensemble_test, upper_q, axis=1)
        scores = np.maximum.reduce([lower_cal - y_cal, y_cal - upper_cal, np.zeros_like(y_cal)])
        q_hat = _quantiles(scores, alpha)
        lower = lower_test - q_hat
        upper = upper_test + q_hat
        return _result(
            y_pred=np.quantile(ensemble_test, 0.5, axis=1),
            lower=lower,
            upper=upper,
            y_test=y_test,
            horizons=horizons_tuple,
            metadata=_adapter_metadata(
                self.name,
                public_method="cqr",
                rule="ensemble_quantile_conformalized_interval",
                horizons=list(horizons_tuple),
                ensemble_size=int(ensemble_cal.shape[1]),
                lower_quantile=lower_q,
                upper_quantile=upper_q,
                horizon_quantiles=q_hat.tolist(),
            ),
        )


def _as_sequence(name: str, value: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        return array[:, None]
    if array.ndim == 2:
        return array
    raise ValueError(f"{name} must have shape (time,) or (time, dim)")


def _as_state_probabilities(value: NDArray[np.float64]) -> NDArray[np.float64]:
    z_prob = np.asarray(value, dtype=float)
    if z_prob.ndim != 2:
        raise ValueError("z_prob must have shape (time, n_states)")
    if np.any(z_prob < 0):
        raise ValueError("z_prob must be non-negative")
    row_sum = z_prob.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0):
        raise ValueError("each z_prob row must have positive sum")
    return z_prob / row_sum


def _as_state_means(
    value: NDArray[np.float64],
    *,
    n_time: int,
    n_states: int,
) -> NDArray[np.float64]:
    z_mean = np.asarray(value, dtype=float)
    if z_mean.ndim == 2:
        z_mean = z_mean[:, :, None]
    if z_mean.ndim != 3:
        raise ValueError("z_mean must have shape (time, n_states) or (time, n_states, dim)")
    if z_mean.shape[:2] != (n_time, n_states):
        raise ValueError("z_mean time/state axes must match y and z_prob")
    return z_mean


def _norm_residual(y: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(y - y_pred))


def _contains(center: NDArray[np.float64], radius: float, y_value: NDArray[np.float64]) -> bool:
    if center.shape[0] == 1:
        return bool(center[0] - radius <= y_value[0] <= center[0] + radius)
    return bool(np.linalg.norm(y_value[:2] - center[:2]) <= radius)


@register_method("cptc")
class CPTCConformalMethod:
    """CPTC adapter following the official repository's callable algorithm boundary."""

    name = "cptc"

    def __init__(
        self,
        *,
        gamma: float = 0.2,
        max_width: float = 3.0,
        min_residuals: int = 25,
        state_probability_threshold: float = 0.3,
    ) -> None:
        self.gamma = gamma
        self.max_width = max_width
        self.min_residuals = min_residuals
        self.state_probability_threshold = state_probability_threshold

    def run(
        self,
        *_args: Any,
        alpha: float,
        y: NDArray[np.float64],
        y_pred: NDArray[np.float64],
        z_prob: NDArray[np.float64],
        z_mean: NDArray[np.float64],
        warm_start: int | None = None,
        gamma: float | None = None,
        max_width: float | None = None,
        min_residuals: int | None = None,
        state_probability_threshold: float | None = None,
        tier: str = "time_series",
        horizons: list[int] | None = None,
        seed: int | None = None,
        **_: Any,
    ) -> CPTCIntervalResult:
        validate_temporal_adapter_scope(tier=tier, horizons=horizons)
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        y_seq = _as_sequence("y", y)
        pred_seq = _as_sequence("y_pred", y_pred)
        if y_seq.shape != pred_seq.shape:
            raise ValueError("y and y_pred shapes must match")
        z_prob_arr = _as_state_probabilities(z_prob)
        if len(z_prob_arr) != len(y_seq):
            raise ValueError("z_prob time axis must match y")
        z_mean_arr = _as_state_means(
            z_mean,
            n_time=len(y_seq),
            n_states=z_prob_arr.shape[1],
        )
        if z_mean_arr.shape[2] != y_seq.shape[1]:
            raise ValueError("z_mean final dimension must match y dimension")

        n_time, n_dim = y_seq.shape
        warm = min(int(n_time / 2), 100) if warm_start is None else int(warm_start)
        if warm <= 0 or warm >= n_time:
            raise ValueError("warm_start must be in [1, len(y)-1]")
        gamma_value = self.gamma if gamma is None else float(gamma)
        max_width_value = self.max_width if max_width is None else float(max_width)
        min_residuals_value = self.min_residuals if min_residuals is None else int(min_residuals)
        threshold_value = (
            self.state_probability_threshold
            if state_probability_threshold is None
            else float(state_probability_threshold)
        )
        if gamma_value <= 0:
            raise ValueError("gamma must be positive")
        if min_residuals_value <= 0:
            raise ValueError("min_residuals must be positive")

        rng = np.random.default_rng(seed)
        states = list(range(z_prob_arr.shape[1]))
        state_residuals: dict[int | str, list[float]] = {
            state: [max_width_value] for state in states
        }
        alpha_by_state = {state: float(alpha) for state in states}

        warm_residuals: list[float] = []
        for t in range(warm):
            residual = _norm_residual(y_seq[t], pred_seq[t])
            warm_residuals.append(residual)
            for state, state_prob in enumerate(z_prob_arr[t]):
                if state_prob > threshold_value:
                    state_residuals[state].append(residual)
        state_residuals["all"] = warm_residuals + [max_width_value]

        n_eval = n_time - warm
        lower = np.zeros((n_eval, n_dim), dtype=float)
        upper = np.zeros((n_eval, n_dim), dtype=float)
        y_eval_pred = pred_seq[warm:]
        covered = np.zeros(n_eval, dtype=bool)
        selected_count = np.zeros(n_eval, dtype=np.int64)
        alpha_path: list[dict[int, float]] = []

        for out_idx, t in enumerate(range(warm, n_time)):
            candidates: list[tuple[NDArray[np.float64], float, float, int]] = []
            for state in states:
                probability = float(z_prob_arr[t, state])
                if probability <= 0:
                    continue
                residuals = state_residuals[state]
                if len(residuals) < min_residuals_value:
                    residuals = state_residuals["all"]
                quantile_level = float(np.clip(1.0 - alpha_by_state[state], 0.0, 1.0))
                radius = float(np.quantile(np.asarray(residuals, dtype=float), quantile_level))
                candidates.append((z_mean_arr[t, state].copy(), radius, probability, state))

            candidates.sort(key=lambda item: item[2])
            selected: list[tuple[NDArray[np.float64], float, float, int]] = []
            probability_sum = 0.0
            for candidate in candidates:
                if probability_sum < 1.0 - alpha:
                    selected.append(candidate)
                    probability_sum += candidate[2]
                else:
                    break
            if not selected:
                best_state = int(np.argmax(z_prob_arr[t]))
                selected = [
                    (
                        z_mean_arr[t, best_state].copy(),
                        max_width_value,
                        float(z_prob_arr[t, best_state]),
                        best_state,
                    )
                ]

            centers = np.stack([item[0] for item in selected], axis=0)
            radii = np.asarray([item[1] for item in selected], dtype=float)
            lower[out_idx] = np.min(centers - radii[:, None], axis=0)
            upper[out_idx] = np.max(centers + radii[:, None], axis=0)
            covered[out_idx] = any(
                _contains(center, radius, y_seq[t]) for center, radius, _, _ in selected
            )
            selected_count[out_idx] = len(selected)

            sampled_state = int(rng.choice(states, p=z_prob_arr[t]))
            error = int(not covered[out_idx])
            alpha_by_state[sampled_state] = alpha_by_state[sampled_state] + gamma_value * (
                alpha - error
            )
            state_residuals[sampled_state].append(_norm_residual(y_seq[t], pred_seq[t]))
            alpha_path.append({state: float(alpha_by_state[state]) for state in states})

        interval_lengths = upper - lower
        metadata = _adapter_metadata(
            self.name,
            source_repo=CPTC_SOURCE_REPO,
            source_commit=CPTC_SOURCE_COMMIT,
            rule="state_probability_union_with_statewise_adaptive_alpha",
            warm_start=warm,
            alpha=float(alpha),
            gamma=gamma_value,
            max_width=max_width_value,
            min_residuals=min_residuals_value,
            state_probability_threshold=threshold_value,
            selected_state_count_mean=float(np.mean(selected_count)),
            final_alpha_by_state={state: float(alpha_by_state[state]) for state in states},
            alpha_path=alpha_path,
        )
        return CPTCIntervalResult(
            y_pred=y_eval_pred[:, 0] if n_dim == 1 else y_eval_pred,
            lower=lower[:, 0] if n_dim == 1 else lower,
            upper=upper[:, 0] if n_dim == 1 else upper,
            covered=covered,
            mean_interval_length=float(np.mean(interval_lengths)),
            selected_state_count=selected_count,
            metadata=metadata,
        )
