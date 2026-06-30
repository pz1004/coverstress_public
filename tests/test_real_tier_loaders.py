from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from coverstress.datasets import build_ordered_split_manifest
from coverstress.datasets.folktables import (
    load_folktables_batches,
    load_folktables_tabular_snapshot,
)
from coverstress.datasets.openml_temporal import (
    load_openml_temporal_batches,
    load_openml_temporal_snapshot,
    read_openml_manifest,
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


def test_openml_temporal_manifest_sorts_by_time_and_batches(tmp_path: Path) -> None:
    data_path = tmp_path / "task31.csv"
    pd.DataFrame(
        {
            "time": [3, 1, 2, 8, 7, 6, 5, 4],
            "feat_a": [30, 10, 20, 80, 70, 60, 50, 40],
            "feat_b": [0.3, 0.1, 0.2, 0.8, 0.7, 0.6, 0.5, 0.4],
            "target": [1, 0, 0, 1, 1, 0, 1, 0],
            "domain": ["early", "early", "early", "late", "late", "late", "late", "late"],
        }
    ).to_csv(data_path, index=False)
    manifest_path = tmp_path / "openml.yaml"
    manifest_path.write_text(
        "\n".join(
            [
                "tasks:",
                "  - task_id: 31",
                "    data_path: task31.csv",
                "    target_column: target",
                "    time_column: time",
                "    group_columns: [domain]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_data = read_openml_manifest(manifest_path)
    assert manifest_data["tasks"][0]["task_id"] == 31

    snapshot = load_openml_temporal_snapshot(manifest_path, task_id=31)
    assert snapshot.feature_columns == ("feat_a", "feat_b")
    assert snapshot.frame["time"].tolist() == sorted(snapshot.frame["time"].tolist())
    assert snapshot.metadata["ordered_by_time"] is True

    split_manifest = build_ordered_split_manifest(
        dataset="openml_temporal",
        n_total=8,
        counts=_counts(),
    )
    batches = load_openml_temporal_batches(
        manifest_path,
        split_manifest=split_manifest,
        task_id=31,
    )
    assert batches["source_train"].X[:, 0].tolist() == [10.0, 20.0]
    assert batches["target_test"].groups["domain"].tolist() == ["late", "late"]


def test_openml_manifest_rejects_missing_task(tmp_path: Path) -> None:
    data_path = tmp_path / "task31.csv"
    pd.DataFrame({"x": [1, 2], "target": [0, 1]}).to_csv(data_path, index=False)
    manifest_path = tmp_path / "openml.yaml"
    manifest_path.write_text(
        "tasks:\n  - task_id: 31\n    data_path: task31.csv\n    target_column: target\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="task_id"):
        load_openml_temporal_snapshot(manifest_path, task_id=999)
