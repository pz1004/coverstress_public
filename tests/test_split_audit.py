from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from coverstress.analysis.split_audit import (
    DEFAULT_SPLIT_AUDIT_INPUTS,
    assert_split_manifest_audit_pass,
    split_manifest_audit_report,
)
from coverstress.cli import main
from coverstress.datasets.splits import (
    SPLIT_ROLES,
    build_ordered_split_manifest,
    save_split_manifest,
)


def _counts() -> dict[str, int]:
    return {
        "source_train": 2,
        "source_tune": 2,
        "source_cal": 2,
        "target_adapt_unlabeled": 2,
        "c2st_pool": 2,
        "target_test": 2,
    }


def _valid_split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="fixture",
        n_total=12,
        counts=_counts(),
        metadata={"n_total": 12},
    )
    return save_split_manifest(manifest, path)


def test_split_manifest_audit_passes_generated_manifest(tmp_path: Path) -> None:
    path = _valid_split(tmp_path / "splits.npz")
    report = assert_split_manifest_audit_pass(path, tmp_path / "audit.csv")
    row = report.iloc[0]
    assert row["passed"]
    assert row["dataset"] == "fixture"
    assert row["total_assigned"] == 12
    assert row["role_counts"] == ";".join(f"{role}=2" for role in SPLIT_ROLES)
    assert Path(tmp_path / "audit.csv").exists()


def test_split_manifest_audit_default_inputs_include_packaged_splits() -> None:
    assert DEFAULT_SPLIT_AUDIT_INPUTS == (
        Path("configs/splits"),
        Path("coverstress/datasets/splits"),
    )


def test_split_manifest_audit_fails_fingerprint_drift(tmp_path: Path) -> None:
    path = _valid_split(tmp_path / "splits.npz")
    with np.load(path, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    payload["fingerprint"] = np.array("tampered")
    np.savez_compressed(path, **payload)

    report = split_manifest_audit_report(path)
    assert not bool(report.iloc[0]["passed"])
    assert report.iloc[0]["failure_reason"] == "fingerprint_mismatch"
    with pytest.raises(ValueError, match="split manifest audit failed"):
        assert_split_manifest_audit_pass(path)


def test_split_manifest_audit_fails_overlapping_roles(tmp_path: Path) -> None:
    path = tmp_path / "overlap.npz"
    payload = {
        "dataset": np.array("fixture"),
        "split_manifest_id": np.array("bad"),
        "fingerprint": np.array("bad"),
        "metadata_json": np.array(json.dumps({"n_total": 12})),
    }
    payload.update(
        {role: np.array([cursor, cursor + 1]) for cursor, role in enumerate(SPLIT_ROLES)}
    )
    payload["source_train"] = np.array([0, 1])
    payload["source_tune"] = np.array([1, 2])
    np.savez_compressed(path, **payload)

    report = split_manifest_audit_report(path)
    assert not bool(report.iloc[0]["passed"])
    assert "appears in both" in report.iloc[0]["failure_reason"]


def test_split_audit_cli_writes_directory_report(tmp_path: Path) -> None:
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    _valid_split(split_dir / "a.npz")
    _valid_split(split_dir / "b.npz")
    output = tmp_path / "audit.csv"
    exit_code = main(
        [
            "split-audit",
            "--splits",
            str(split_dir),
            "--output",
            str(output),
            "--assert-pass",
        ]
    )
    assert exit_code == 0
    report = split_manifest_audit_report(split_dir)
    assert len(report) == 2
    assert report["passed"].all()
