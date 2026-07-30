from __future__ import annotations

from pathlib import Path

import pandas as pd

from coverstress.datasets import build_ordered_split_manifest
from coverstress.datasets.folktables import (
    load_folktables_batches,
    load_folktables_tabular_snapshot,
)


def _counts() -> dict[str, int]:
    return {
        "source_train": 2,
        "source_tune": 1,
        "source_cal": 1,
        "target_adapt_unlabeled": 1,
        "c2st_pool": 1,
        "target_test": 2,
    }


def test_folktables_snapshot_batches_follow_split_manifest(tmp_path: Path) -> None:
    path = tmp_path / "acs.csv"
    pd.DataFrame(
        {
            "age": [20, 30, 40, 50, 60, 70, 80, 90],
            "hours": [35, 40, 20, 45, 38, 50, 10, 30],
            "label": [0, 1, 0, 1, 1, 0, 1, 0],
            "race": ["A", "B", "A", "B", "A", "B", "A", "B"],
            "domain": ["CA", "CA", "CA", "MI", "MI", "MI", "MI", "MI"],
        }
    ).to_csv(path, index=False)

    snapshot = load_folktables_tabular_snapshot(
        path,
        label_column="label",
        group_columns=("race", "domain"),
        source_year=2018,
        source_states=("CA",),
        target_year=2018,
        target_states=("MI",),
    )
    assert snapshot.feature_columns == ("age", "hours")
    assert snapshot.metadata["source_states"] == ["CA"]

    manifest = build_ordered_split_manifest(
        dataset="folktables",
        n_total=8,
        counts=_counts(),
        metadata={"fixture": True},
    )
    batches = load_folktables_batches(
        path,
        label_column="label",
        manifest=manifest,
        group_columns=("race", "domain"),
    )
    assert batches["source_train"].X.shape == (2, 2)
    assert batches["target_test"].split_role == "target_test"
    assert batches["target_test"].groups["domain"].tolist() == ["MI", "MI"]
