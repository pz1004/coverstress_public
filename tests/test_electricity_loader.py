from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

from coverstress.datasets.electricity_load import (
    build_electricity_rolling_manifest,
    list_electricity_members,
    load_electricity_long,
    load_electricity_wide,
)


def _archive(path: Path) -> Path:
    payload = "\n".join(
        [
            '"";"MT_001";"MT_002";"MT_003"',
            '"2011-01-01 00:15:00";1,5;0;2,5',
            '"2011-01-01 00:30:00";2,5;1;3,5',
            '"2011-01-01 00:45:00";3,5;2;4,5',
        ]
    )
    with ZipFile(path, "w") as handle:
        handle.writestr("LD2011_2014.txt", payload)
    return path


def test_electricity_archive_wide_and_long_loader(tmp_path: Path) -> None:
    archive = _archive(tmp_path / "electricity.zip")
    assert list_electricity_members(archive) == ["LD2011_2014.txt"]

    wide = load_electricity_wide(archive, nrows=2, meter_ids=["MT_001", "MT_003"])
    assert wide.columns.tolist() == ["timestamp", "MT_001", "MT_003"]
    assert wide["MT_001"].tolist() == [1.5, 2.5]

    long = load_electricity_long(archive, nrows=3, max_meters=2)
    assert long.columns.tolist() == ["timestamp", "meter_id", "load"]
    assert len(long) == 6
    assert sorted(long["meter_id"].unique().tolist()) == ["MT_001", "MT_002"]


def test_electricity_rolling_manifest_counts() -> None:
    counts = {
        "source_train": 3,
        "source_tune": 2,
        "source_cal": 2,
        "target_adapt_unlabeled": 2,
        "c2st_pool": 2,
        "target_test": 3,
    }
    manifest = build_electricity_rolling_manifest(n_total=20, counts=counts)
    assert manifest.dataset == "electricity_load"
    assert manifest.metadata["splitter"] == "rolling_origin"
    assert manifest.role("source_train").tolist() == [0, 1, 2]
    assert manifest.role("target_test").tolist() == [11, 12, 13]
