"""Thin adapters around installed conformal libraries.

These adapters keep CoverStress' harness contract centered on cached base-model
outputs. Classification set adapters consume probability arrays. Regression
adapters that need refits, such as CV+ and CQR, require raw features and an
explicit estimator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

from coverstress.methods.registry import register_method
from coverstress.methods.split import (
    ConformalPredictionResult,
    classification_scores,
    conformal_quantile,
)
from coverstress.slices.structural import STRUCTURAL_KINDS
from coverstress.utils import stable_hash


@dataclass(frozen=True)
class ConformalIntervalResult:
    """Regression interval result used by MAPIE-based adapters."""

    y_pred: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    covered: NDArray[np.bool_]
    mean_interval_length: float
    metadata: dict[str, Any] = field(default_factory=dict)


class IndexedProbabilityClassifier(BaseEstimator, ClassifierMixin):
    """Prefit sklearn-compatible classifier backed by indexed probabilities."""

    def __init__(self, probabilities: tuple[tuple[float, ...], ...]) -> None:
        self.probabilities = probabilities
        self.classes_ = np.arange(len(probabilities[0]), dtype=int)
        self.n_features_in_ = 1

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> IndexedProbabilityClassifier:
        self.classes_ = np.arange(len(self.probabilities[0]), dtype=int)
        return self

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        indices = np.asarray(X)[:, 0].astype(int)
        return np.asarray([self.probabilities[int(index)] for index in indices], dtype=float)

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


def _library_version(module_name: str) -> str:
    module = __import__(module_name)
    return str(getattr(module, "__version__", "unknown"))


def _metadata(
    *,
    library: str,
    adapter: str,
    score: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "library": library,
        "library_version": _library_version(library),
        "adapter": adapter,
        "score": score,
    }
    if extra:
        payload.update(extra)
    payload["adapter_provenance_id"] = stable_hash(payload, length=16)
    return payload


def _check_classification_arrays(
    proba_cal: NDArray[np.float64],
    y_cal: NDArray[np.int64],
    proba_test: NDArray[np.float64],
    y_test: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    proba_cal = np.asarray(proba_cal, dtype=float)
    proba_test = np.asarray(proba_test, dtype=float)
    y_cal = np.asarray(y_cal, dtype=int)
    y_test = np.asarray(y_test, dtype=int)
    if proba_cal.ndim != 2 or proba_test.ndim != 2:
        raise ValueError("classification adapters require 2D probability arrays")
    if proba_cal.shape[1] != proba_test.shape[1]:
        raise ValueError("calibration and test probabilities must have the same class count")
    if len(proba_cal) != len(y_cal) or len(proba_test) != len(y_test):
        raise ValueError("probability and label lengths do not match")
    n_classes = proba_cal.shape[1]
    if np.any((y_cal < 0) | (y_cal >= n_classes)) or np.any((y_test < 0) | (y_test >= n_classes)):
        raise ValueError("labels must be integer class IDs within probability columns")
    return proba_cal, y_cal, proba_test, y_test


def _indexed_features(n: int, *, offset: int = 0) -> NDArray[np.float64]:
    return np.arange(offset, offset + n, dtype=float).reshape(-1, 1)


def _prediction_result(
    *,
    prediction_sets: NDArray[np.bool_],
    y_test: NDArray[np.int64],
    scores: NDArray[np.float64],
    threshold: float,
    metadata: dict[str, Any],
) -> ConformalPredictionResult:
    prediction_sets = np.asarray(prediction_sets, dtype=bool)
    empty = ~prediction_sets.any(axis=1)
    if np.any(empty):
        # External libraries should not normally emit empty sets, but keep the
        # same non-empty-set invariant as the core split implementation.
        prediction_sets[empty, 0] = True
    covered = prediction_sets[np.arange(len(y_test)), y_test.astype(int)]
    return ConformalPredictionResult(
        prediction_sets=prediction_sets,
        covered=covered.astype(bool),
        threshold=float(threshold),
        scores=np.asarray(scores, dtype=float),
        mean_set_size=float(prediction_sets.sum(axis=1).mean()),
        metadata=metadata,
    )


def _aps_scores(
    proba: NDArray[np.float64],
    *,
    penalty: float = 0.0,
    k_reg: int = 0,
) -> NDArray[np.float64]:
    order = np.argsort(-proba, axis=1)
    ordered = np.take_along_axis(proba, order, axis=1)
    cumulative = np.cumsum(ordered, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(len(proba))[:, None], order] = np.arange(proba.shape[1])
    scores = np.take_along_axis(cumulative, ranks, axis=1)
    if penalty > 0:
        scores = scores + np.maximum(penalty * (ranks + 1 - k_reg), 0.0)
    return scores


class MAPIEProbabilitySetMethod:
    """MAPIE split-conformal classification adapter over cached probabilities."""

    def __init__(
        self,
        *,
        score: str = "lac",
        method_name: str = "mapie_split",
        size_raps: float = 0.2,
        include_last_label: bool = True,
    ) -> None:
        self.name = method_name
        self.score = score
        self.size_raps = size_raps
        self.include_last_label = include_last_label

    def _mapie_score(self) -> Any:
        if self.score == "lac":
            return "lac"
        if self.score == "aps":
            return "aps"
        if self.score == "raps":
            from mapie.conformity_scores import RAPSConformityScore

            return RAPSConformityScore(size_raps=self.size_raps)
        raise ValueError(f"unsupported MAPIE classification score: {self.score}")

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        seed: int | None = None,
        **_: Any,
    ) -> ConformalPredictionResult:
        from mapie.classification import SplitConformalClassifier

        proba_cal, y_cal, proba_test, y_test = _check_classification_arrays(
            proba_cal, y_cal, proba_test, y_test
        )
        all_proba = tuple(tuple(row) for row in np.vstack([proba_cal, proba_test]))
        estimator = IndexedProbabilityClassifier(all_proba)
        classifier = SplitConformalClassifier(
            estimator=estimator,
            confidence_level=1.0 - alpha,
            conformity_score=self._mapie_score(),
            prefit=True,
            random_state=seed,
        )
        classifier.conformalize(_indexed_features(len(proba_cal)), y_cal)
        _, prediction_sets = classifier.predict_set(
            _indexed_features(len(proba_test), offset=len(proba_cal)),
            conformity_score_params={"include_last_label": self.include_last_label},
        )
        if prediction_sets.ndim == 3:
            prediction_sets = prediction_sets[:, :, 0]
        if self.score == "lac":
            scores = classification_scores(proba_cal, y_cal)
            threshold = conformal_quantile(scores, alpha=alpha)
        else:
            score_matrix = _aps_scores(proba_cal, penalty=0.0, k_reg=0)
            scores = score_matrix[np.arange(len(y_cal)), y_cal]
            threshold = conformal_quantile(scores, alpha=alpha)
        return _prediction_result(
            prediction_sets=prediction_sets.astype(bool),
            y_test=y_test,
            scores=scores,
            threshold=threshold,
            metadata=_metadata(library="mapie", adapter=self.name, score=self.score),
        )


@register_method("mapie_split")
class MAPIESplitConformalMethod(MAPIEProbabilitySetMethod):
    def __init__(self) -> None:
        super().__init__(score="lac", method_name="mapie_split")


@register_method("mapie_aps")
class MAPIEAPSConformalMethod(MAPIEProbabilitySetMethod):
    def __init__(self) -> None:
        super().__init__(score="aps", method_name="mapie_aps")


@register_method("mapie_raps")
class MAPIERAPSConformalMethod(MAPIEProbabilitySetMethod):
    def __init__(self, *, size_raps: float = 0.2) -> None:
        super().__init__(score="raps", method_name="mapie_raps", size_raps=size_raps)


@register_method("crepes_split")
class CrepesSplitConformalMethod:
    name = "crepes_split"

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        seed: int | None = None,
        **_: Any,
    ) -> ConformalPredictionResult:
        from crepes import ConformalClassifier

        proba_cal, y_cal, proba_test, y_test = _check_classification_arrays(
            proba_cal, y_cal, proba_test, y_test
        )
        scores = classification_scores(proba_cal, y_cal)
        score_matrix = 1.0 - proba_test
        classifier = ConformalClassifier().fit(scores, seed=seed)
        prediction_sets = classifier.predict_set(
            score_matrix,
            confidence=1.0 - alpha,
            smoothing=False,
            seed=seed,
        )
        return _prediction_result(
            prediction_sets=prediction_sets.astype(bool),
            y_test=y_test,
            scores=scores,
            threshold=conformal_quantile(scores, alpha=alpha),
            metadata=_metadata(library="crepes", adapter=self.name, score="lac"),
        )


@register_method("mondrian")
class MondrianConformalMethod:
    name = "mondrian"

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        slice_bins_cal: NDArray[Any],
        slice_bins_test: NDArray[Any],
        slicer_kind: str,
        seed: int | None = None,
        **_: Any,
    ) -> ConformalPredictionResult:
        from crepes import ConformalClassifier

        if slicer_kind not in STRUCTURAL_KINDS:
            raise ValueError(f"Mondrian conformal requires structural slicers, got {slicer_kind}")
        proba_cal, y_cal, proba_test, y_test = _check_classification_arrays(
            proba_cal, y_cal, proba_test, y_test
        )
        bins_cal = np.asarray(slice_bins_cal)
        bins_test = np.asarray(slice_bins_test)
        if len(bins_cal) != len(y_cal) or len(bins_test) != len(y_test):
            raise ValueError("Mondrian bin lengths must match calibration and test labels")
        scores = classification_scores(proba_cal, y_cal)
        classifier = ConformalClassifier().fit(scores, bins=bins_cal, seed=seed)
        prediction_sets = classifier.predict_set(
            1.0 - proba_test,
            bins=bins_test,
            confidence=1.0 - alpha,
            smoothing=False,
            seed=seed,
        )
        return _prediction_result(
            prediction_sets=prediction_sets.astype(bool),
            y_test=y_test,
            scores=scores,
            threshold=conformal_quantile(scores, alpha=alpha),
            metadata=_metadata(
                library="crepes",
                adapter=self.name,
                score="mondrian_lac",
                extra={"slicer_kind": slicer_kind},
            ),
        )


class TorchCPSetMethod:
    """TorchCP split-predictor adapter over probability tensors."""

    def __init__(
        self,
        *,
        score: str = "aps",
        method_name: str = "aps",
        penalty: float = 0.0,
        k_reg: int = 0,
    ) -> None:
        self.name = method_name
        self.score = score
        self.penalty = penalty
        self.k_reg = k_reg

    def run(
        self,
        proba_cal: NDArray[np.float64],
        y_cal: NDArray[np.int64],
        proba_test: NDArray[np.float64],
        y_test: NDArray[np.int64],
        *,
        alpha: float,
        **_: Any,
    ) -> ConformalPredictionResult:
        import torch
        from torchcp.classification import APS, LAC, RAPS, SplitPredictor

        proba_cal, y_cal, proba_test, y_test = _check_classification_arrays(
            proba_cal, y_cal, proba_test, y_test
        )
        if self.score == "lac":
            score_function = LAC(score_type="identity")
            score_matrix = 1.0 - proba_cal
        elif self.score == "aps":
            score_function = APS(score_type="identity", randomized=False)
            score_matrix = _aps_scores(proba_cal)
        elif self.score == "raps":
            score_function = RAPS(
                score_type="identity",
                randomized=False,
                penalty=self.penalty,
                kreg=self.k_reg,
            )
            score_matrix = _aps_scores(proba_cal, penalty=self.penalty, k_reg=self.k_reg)
        else:
            raise ValueError(f"unsupported TorchCP classification score: {self.score}")

        predictor = SplitPredictor(score_function=score_function, model=None, alpha=alpha)
        predictor.calculate_threshold(
            torch.as_tensor(proba_cal, dtype=torch.float32),
            torch.as_tensor(y_cal, dtype=torch.long),
            alpha=alpha,
        )
        prediction_sets = predictor.predict_with_logits(
            torch.as_tensor(proba_test, dtype=torch.float32)
        )
        scores = score_matrix[np.arange(len(y_cal)), y_cal]
        return _prediction_result(
            prediction_sets=prediction_sets.cpu().numpy().astype(bool),
            y_test=y_test,
            scores=scores,
            threshold=float(predictor.q_hat.cpu().item()),
            metadata=_metadata(
                library="torchcp",
                adapter=self.name,
                score=self.score,
                extra={"penalty": self.penalty, "k_reg": self.k_reg},
            ),
        )


@register_method("torchcp_split")
class TorchCPSplitConformalMethod(TorchCPSetMethod):
    def __init__(self) -> None:
        super().__init__(score="lac", method_name="torchcp_split")


@register_method("aps")
class APSConformalMethod(TorchCPSetMethod):
    def __init__(self, *, library: str = "torchcp") -> None:
        if library != "torchcp":
            raise ValueError(
                "method 'aps' currently uses the TorchCP adapter; use mapie_aps for MAPIE"
            )
        super().__init__(score="aps", method_name="aps")


@register_method("raps")
class RAPSConformalMethod(TorchCPSetMethod):
    def __init__(
        self,
        *,
        library: str = "torchcp",
        penalty: float = 0.01,
        k_reg: int = 1,
    ) -> None:
        if library != "torchcp":
            raise ValueError(
                "method 'raps' currently uses the TorchCP adapter; use mapie_raps for MAPIE"
            )
        if penalty <= 0:
            raise ValueError("RAPS requires positive regularization")
        if k_reg < 0:
            raise ValueError("RAPS k_reg must be non-negative")
        super().__init__(score="raps", method_name="raps", penalty=penalty, k_reg=k_reg)


@dataclass(frozen=True)
class RAPSSelection:
    """Held-out RAPS hyperparameter selection result."""

    penalty: float
    k_reg: int
    tuning_coverage: float
    tuning_mean_set_size: float
    absolute_coverage_gap: float
    candidate_within_tolerance: bool
    fit_indices: tuple[int, ...]
    evaluation_indices: tuple[int, ...]
    provenance: dict[str, Any]


def _select_raps_candidate(
    candidates: list[dict[str, float | int]],
    *,
    coverage_tolerance: float,
) -> dict[str, float | int]:
    if not candidates:
        raise ValueError("RAPS selection requires at least one candidate")
    eligible = [
        candidate
        for candidate in candidates
        if float(candidate["absolute_coverage_gap"]) <= float(coverage_tolerance)
    ]
    if eligible:
        return min(
            eligible,
            key=lambda item: (
                float(item["mean_set_size"]),
                float(item["absolute_coverage_gap"]),
                float(item["penalty"]),
                int(item["k_reg"]),
            ),
        )
    return min(
        candidates,
        key=lambda item: (
            float(item["absolute_coverage_gap"]),
            float(item["mean_set_size"]),
            float(item["penalty"]),
            int(item["k_reg"]),
        ),
    )


def tune_raps(
    proba_tune: NDArray[np.float64],
    y_tune: NDArray[np.int64],
    *,
    alpha: float,
    penalty_grid: tuple[float, ...] = (0.001, 0.01, 0.1),
    k_reg_grid: tuple[int, ...] = (1, 3, 5),
    seed: int = 0,
    coverage_tolerance: float = 0.02,
) -> RAPSSelection:
    """Tune RAPS on a stratified 50/50 internal split of ``source_tune``."""

    proba = np.asarray(proba_tune, dtype=float)
    labels = np.asarray(y_tune, dtype=np.int64)
    _check_classification_arrays(proba, labels, proba, labels)
    if not penalty_grid or any(float(value) <= 0 for value in penalty_grid):
        raise ValueError("RAPS penalty_grid must contain only positive values")
    if not k_reg_grid or any(int(value) < 0 for value in k_reg_grid):
        raise ValueError("RAPS k_reg_grid must contain non-negative values")
    indices = np.arange(len(labels), dtype=np.int64)
    fit_indices, evaluation_indices = train_test_split(
        indices,
        test_size=0.5,
        random_state=int(seed),
        shuffle=True,
        stratify=labels,
    )
    fit_indices = np.sort(np.asarray(fit_indices, dtype=np.int64))
    evaluation_indices = np.sort(np.asarray(evaluation_indices, dtype=np.int64))
    target_coverage = 1.0 - float(alpha)
    candidates: list[dict[str, float | int]] = []
    for penalty in penalty_grid:
        for k_reg in k_reg_grid:
            result = RAPSConformalMethod(
                penalty=float(penalty),
                k_reg=int(k_reg),
            ).run(
                proba[fit_indices],
                labels[fit_indices],
                proba[evaluation_indices],
                labels[evaluation_indices],
                alpha=float(alpha),
            )
            coverage = float(np.mean(result.covered))
            candidates.append(
                {
                    "penalty": float(penalty),
                    "k_reg": int(k_reg),
                    "coverage": coverage,
                    "mean_set_size": float(result.mean_set_size),
                    "absolute_coverage_gap": abs(coverage - target_coverage),
                }
            )
    selected = _select_raps_candidate(
        candidates,
        coverage_tolerance=float(coverage_tolerance),
    )
    provenance = {
        "selector": "stratified_source_tune_50_50",
        "seed": int(seed),
        "alpha": float(alpha),
        "coverage_tolerance": float(coverage_tolerance),
        "penalty_grid": [float(value) for value in penalty_grid],
        "k_reg_grid": [int(value) for value in k_reg_grid],
        "fit_indices_hash": stable_hash(fit_indices.tolist(), length=20),
        "evaluation_indices_hash": stable_hash(evaluation_indices.tolist(), length=20),
        "candidates": candidates,
        "selected": selected,
    }
    return RAPSSelection(
        penalty=float(selected["penalty"]),
        k_reg=int(selected["k_reg"]),
        tuning_coverage=float(selected["coverage"]),
        tuning_mean_set_size=float(selected["mean_set_size"]),
        absolute_coverage_gap=float(selected["absolute_coverage_gap"]),
        candidate_within_tolerance=(
            float(selected["absolute_coverage_gap"]) <= float(coverage_tolerance)
        ),
        fit_indices=tuple(int(value) for value in fit_indices),
        evaluation_indices=tuple(int(value) for value in evaluation_indices),
        provenance={
            **provenance,
            "selection_provenance_id": stable_hash(provenance, length=20),
        },
    )


def assert_raps_distinct_from_aps(
    aps_result: ConformalPredictionResult,
    raps_result: ConformalPredictionResult,
) -> None:
    """Reject a registered RAPS setting that is universally identical to APS."""

    if np.array_equal(aps_result.prediction_sets, raps_result.prediction_sets):
        raise ValueError("tuned RAPS prediction sets are universally identical to APS")


def _require_regression_arrays(
    *,
    X_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    X_test: NDArray[np.float64],
    y_test: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("regression adapters require 2D feature arrays")
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("regression feature and target lengths do not match")
    return X_train, y_train, X_test, y_test


def _interval_result(
    *,
    y_pred: NDArray[np.float64],
    intervals: NDArray[np.float64],
    y_test: NDArray[np.float64],
    metadata: dict[str, Any],
) -> ConformalIntervalResult:
    if intervals.ndim == 3:
        intervals = intervals[:, :, 0]
    lower = np.asarray(intervals[:, 0], dtype=float)
    upper = np.asarray(intervals[:, 1], dtype=float)
    covered = (y_test >= lower) & (y_test <= upper)
    return ConformalIntervalResult(
        y_pred=np.asarray(y_pred, dtype=float),
        lower=lower,
        upper=upper,
        covered=covered.astype(bool),
        mean_interval_length=float(np.mean(upper - lower)),
        metadata=metadata,
    )


@register_method("cvplus")
class MAPIECVPlusRegressorMethod:
    name = "cvplus"

    def __init__(self, *, folds: int = 5) -> None:
        self.folds = folds

    def run(
        self,
        *_args: Any,
        alpha: float,
        estimator: Any,
        X_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        X_test: NDArray[np.float64],
        y_test: NDArray[np.float64],
        seed: int | None = None,
        **_: Any,
    ) -> ConformalIntervalResult:
        from mapie.regression import CrossConformalRegressor

        X_train, y_train, X_test, y_test = _require_regression_arrays(
            X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
        )
        regressor = CrossConformalRegressor(
            estimator=estimator,
            confidence_level=1.0 - alpha,
            method="plus",
            cv=self.folds,
            random_state=seed,
        )
        regressor.fit_conformalize(X_train, y_train)
        y_pred, intervals = regressor.predict_interval(X_test)
        return _interval_result(
            y_pred=y_pred,
            intervals=intervals,
            y_test=y_test,
            metadata=_metadata(
                library="mapie",
                adapter=self.name,
                score="cvplus",
                extra={"folds": self.folds},
            ),
        )


@register_method("cqr")
class MAPIECQRMethod:
    name = "cqr"

    def __init__(self, *, prefit: bool = False) -> None:
        self.prefit = prefit

    def run(
        self,
        *_args: Any,
        alpha: float,
        estimator: Any,
        X_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        X_cal: NDArray[np.float64],
        y_cal: NDArray[np.float64],
        X_test: NDArray[np.float64],
        y_test: NDArray[np.float64],
        **_: Any,
    ) -> ConformalIntervalResult:
        from mapie.regression import ConformalizedQuantileRegressor

        X_train, y_train, X_test, y_test = _require_regression_arrays(
            X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
        )
        X_cal = np.asarray(X_cal, dtype=float)
        y_cal = np.asarray(y_cal, dtype=float)
        if len(X_cal) != len(y_cal):
            raise ValueError("CQR calibration feature and target lengths do not match")
        regressor = ConformalizedQuantileRegressor(
            estimator=estimator,
            confidence_level=1.0 - alpha,
            prefit=self.prefit,
        )
        if not self.prefit:
            regressor.fit(X_train, y_train)
        regressor.conformalize(X_cal, y_cal)
        y_pred, intervals = regressor.predict_interval(X_test)
        return _interval_result(
            y_pred=y_pred,
            intervals=intervals,
            y_test=y_test,
            metadata=_metadata(library="mapie", adapter=self.name, score="cqr"),
        )
