from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from coverstress.datasets.split_builders import (
    build_snapshot_split_manifest,
    infer_snapshot_n_rows,
    parse_split_counts,
)
from coverstress.datasets.splits import SPLIT_ROLES, load_split_manifest


def _counts() -> dict[str, int]:
    return {
        "source_train": 10,
        "source_tune": 8,
        "source_cal": 8,
        "target_adapt_unlabeled": 8,
        "c2st_pool": 8,
        "target_test": 8,
    }


def _snapshot(path: Path, n: int = 60) -> Path:
    frame = pd.DataFrame({"x": range(n), "y": [item % 2 for item in range(n)]})
    frame.to_csv(path, index=False)
    return path


def test_build_snapshot_split_manifest_from_csv(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "snapshot.csv")
    manifest = build_snapshot_split_manifest(
        input_path=source,
        dataset="fixture",
        counts=_counts(),
        output=tmp_path / "splits.npz",
        splitter="random",
        seed=123,
    )
    loaded = load_split_manifest(tmp_path / "splits.npz")
    assert loaded.split_manifest_id == manifest.split_manifest_id
    assert loaded.fingerprint() == manifest.fingerprint()
    assert loaded.metadata["n_total"] == 60
    assert {role: len(loaded.role(role)) for role in SPLIT_ROLES} == _counts()


def test_parse_split_counts_rejects_unknown_or_missing_roles() -> None:
    values = [f"{role}=1" for role in SPLIT_ROLES]
    assert parse_split_counts(values) == {role: 1 for role in SPLIT_ROLES}
    with pytest.raises(ValueError, match="unknown split role"):
        parse_split_counts([*values, "bad=1"])
    with pytest.raises(ValueError, match="missing required roles"):
        parse_split_counts(values[:-1])


def test_infer_snapshot_n_rows_and_ordered_split(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "snapshot.csv", n=55)
    assert infer_snapshot_n_rows(source) == 55
    manifest = build_snapshot_split_manifest(
        input_path=source,
        dataset="fixture",
        counts=_counts(),
        output=tmp_path / "ordered.npz",
        splitter="ordered",
    )
    assert manifest.role("source_train").tolist() == list(range(10))
    assert manifest.role("source_tune").tolist() == list(range(10, 18))


def test_split_builder_accepts_gzipped_csv_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "snapshot.csv.gz"
    pd.DataFrame({"x": range(12), "y": [0, 1] * 6}).to_csv(
        source,
        index=False,
        compression="gzip",
    )
    counts = {
        "source_train": 2,
        "source_tune": 2,
        "source_cal": 2,
        "target_adapt_unlabeled": 2,
        "c2st_pool": 2,
        "target_test": 2,
    }
    manifest = build_snapshot_split_manifest(
        input_path=source,
        dataset="fixture",
        counts=counts,
        output=tmp_path / "splits_gz.npz",
        splitter="ordered",
    )
    assert manifest.metadata["n_total"] == 12
    assert manifest.role("target_test").tolist() == [10, 11]
