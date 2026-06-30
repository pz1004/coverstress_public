"""Folktables snapshot loaders with split-manifest boundary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from coverstress.datasets.splits import SplitManifest
from coverstress.datasets.tabular import (
    TabularSnapshot,
    batches_from_manifest,
    infer_feature_columns,
    read_table,
)
from coverstress.types import SampleBatch


def load_folktables_snapshot(path: str | Path) -> pd.DataFrame:
    """Load a downloaded ACS snapshot without creating splits."""

    return read_table(path)


def load_folktables_tabular_snapshot(
    path: str | Path,
    *,
    label_column: str,
    group_columns: list[str] | tuple[str, ...] = (),
    feature_columns: list[str] | tuple[str, ...] | None = None,
    dataset: str = "folktables",
    source_year: int | None = None,
    source_states: list[str] | tuple[str, ...] | None = None,
    target_year: int | None = None,
    target_states: list[str] | tuple[str, ...] | None = None,
) -> TabularSnapshot:
    frame = load_folktables_snapshot(path)
    group_tuple = tuple(group_columns)
    if feature_columns is None:
        feature_tuple = infer_feature_columns(
            frame,
            label_column=label_column,
            group_columns=group_tuple,
        )
    else:
        feature_tuple = tuple(feature_columns)
    return TabularSnapshot(
        dataset=dataset,
        frame=frame,
        label_column=label_column,
        feature_columns=feature_tuple,
        group_columns=group_tuple,
        metadata={
            "loader": "folktables_snapshot",
            "path": str(Path(path)),
            "source_year": source_year,
            "source_states": list(source_states or []),
            "target_year": target_year,
            "target_states": list(target_states or []),
        },
    )


def load_folktables_batches(
    path: str | Path,
    *,
    label_column: str,
    manifest: SplitManifest,
    group_columns: list[str] | tuple[str, ...] = (),
    feature_columns: list[str] | tuple[str, ...] | None = None,
) -> dict[str, SampleBatch]:
    snapshot = load_folktables_tabular_snapshot(
        path,
        label_column=label_column,
        group_columns=group_columns,
        feature_columns=feature_columns,
        dataset=manifest.dataset,
    )
    return batches_from_manifest(snapshot, manifest)
