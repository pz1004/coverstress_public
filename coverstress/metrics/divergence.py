"""Classifier two-sample test divergence metric."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coverstress.utils import stable_hash


def _balanced_sample(
    source_X: NDArray[np.float64],
    target_X: NDArray[np.float64],
    *,
    sample_n: int | None,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if sample_n is None:
        n = min(len(source_X), len(target_X))
    else:
        n = min(sample_n // 2, len(source_X), len(target_X))
    rng = np.random.default_rng(seed)
    source_idx = rng.choice(len(source_X), size=n, replace=False)
    target_idx = rng.choice(len(target_X), size=n, replace=False)
    return source_X[source_idx], target_X[target_idx]


def c2st_auc(
    source_X: NDArray[np.float64],
    target_X: NDArray[np.float64],
    *,
    seed: int,
    feature_map: str = "raw",
    sample_n: int | None = 512,
    heldout_fraction: float = 0.5,
) -> dict[str, Any]:
    if not 0 < heldout_fraction < 1:
        raise ValueError("heldout_fraction must be in (0, 1)")
    source_sample, target_sample = _balanced_sample(
        source_X, target_X, sample_n=sample_n, seed=seed
    )
    X = np.vstack([source_sample, target_sample])
    y = np.r_[np.zeros(len(source_sample), dtype=int), np.ones(len(target_sample), dtype=int)]
    X_train, X_eval, y_train, y_eval = train_test_split(
        X,
        y,
        test_size=heldout_fraction,
        random_state=seed,
        stratify=y,
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    model.fit(X_train, y_train)
    score = model.predict_proba(X_eval)[:, 1]
    auc = float(roc_auc_score(y_eval, score))
    estimator_id = stable_hash(
        {
            "metric": "c2st_auc",
            "feature_map": feature_map,
            "classifier": "LogisticRegression",
            "heldout_fraction": heldout_fraction,
            "sample_n": len(X),
            "seed": seed,
        },
        length=16,
    )
    return {
        "realized_c2st_auc": auc,
        "divergence_estimator_id": estimator_id,
        "divergence_feature_map": feature_map,
        "divergence_sample_n": int(len(X)),
        "heldout_eval_n": int(len(X_eval)),
        "heldout": True,
    }
