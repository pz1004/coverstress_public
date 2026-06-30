"""Shared tabular snapshot helpers for real-tier loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from coverstress.datasets.splits import SPLIT_ROLES, SplitManifest
from coverstress.types import SampleBatch


def read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"tabular snapshot not found: {source}")
    suffix = source.suffix.lower()
    suffixes = tuple(item.lower() for item in source.suffixes)
    if suffix == ".csv" or suffixes[-2:] == (".csv", ".gz"):
        return pd.read_csv(source)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if suffix in {".json", ".jsonl"} or suffixes[-2:] in {(".json", ".gz"), (".jsonl", ".gz")}:
        lines = suffix == ".jsonl" or suffixes[-2:] == (".jsonl", ".gz")
        return pd.read_json(source, lines=lines)
    raise ValueError(f"unsupported tabular snapshot format: {''.join(source.suffixes)}")


@dataclass(frozen=True)
class TabularSnapshot:
    """In-memory tabular dataset with explicit feature/label/group columns."""

    dataset: str
    frame: pd.DataFrame
    label_column: str
    feature_columns: tuple[str, ...]
    group_columns: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required = {self.label_column, *self.feature_columns, *self.group_columns}
        missing = sorted(required.difference(self.frame.columns))
        if missing:
            raise ValueError(f"snapshot missing required columns: {missing}")
        if not self.feature_columns:
            raise ValueError("feature_columns must be non-empty")

    @property
    def n(self) -> int:
        return int(len(self.frame))

    def to_batch(self, indices: NDArray[np.int64], *, role: str) -> SampleBatch:
        if role not in SPLIT_ROLES:
            raise KeyError(f"unknown split role: {role}")
        indices = np.asarray(indices, dtype=np.int64)
        subset = self.frame.iloc[indices]
        X = subset.loc[:, self.feature_columns].to_numpy(dtype=float)
        y = subset.loc[:, self.label_column].to_numpy()
        groups = {column: subset.loc[:, column].to_numpy() for column in self.group_columns}
        return SampleBatch(
            X=X,
            y=y,
            groups=groups,
            metadata={
                "dataset": self.dataset,
                "snapshot_metadata": self.metadata,
                "feature_columns": list(self.feature_columns),
                "label_column": self.label_column,
            },
            split_role=role,
        )


def batches_from_manifest(
    snapshot: TabularSnapshot,
    manifest: SplitManifest,
) -> dict[str, SampleBatch]:
    if manifest.dataset != snapshot.dataset:
        raise ValueError(
            "split manifest dataset "
            f"'{manifest.dataset}' does not match snapshot '{snapshot.dataset}'"
        )
    return {role: snapshot.to_batch(manifest.role(role), role=role) for role in SPLIT_ROLES}


def infer_feature_columns(
    frame: pd.DataFrame,
    *,
    label_column: str,
    group_columns: tuple[str, ...] = (),
    excluded_columns: tuple[str, ...] = (),
) -> tuple[str, ...]:
    excluded = {label_column, *group_columns, *excluded_columns}
    return tuple(column for column in frame.columns if column not in excluded)
