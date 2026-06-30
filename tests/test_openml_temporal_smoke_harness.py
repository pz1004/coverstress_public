from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from coverstress.datasets.splits import build_ordered_split_manifest, save_split_manifest
from coverstress.harness.run_group import run_group


def _counts() -> dict[str, int]:
    return {
        "source_train": 8,
        "source_tune": 4,
        "source_cal": 4,
        "target_adapt_unlabeled": 4,
        "c2st_pool": 4,
        "target_test": 8,
    }


def test_openml_temporal_smoke_run_group_writes_records(tmp_path: Path) -> None:
    rows = 32
    frame = pd.DataFrame(
        {
            "time": list(range(rows)),
            "feat_a": [float(item) for item in range(rows)],
            "feat_b": [float(item % 5) for item in range(rows)],
            "domain_code": [0.0 if item < 16 else 1.0 for item in range(rows)],
            "class": ["good" if item % 2 == 0 else "bad" for item in range(rows)],
        }
    )
    snapshot_path = tmp_path / "task31.csv"
    frame.to_csv(snapshot_path, index=False)
    manifest_path = tmp_path / "task31.txt"
    manifest_path.write_text(
        "\n".join(
            [
                "task_id=31",
                "dataset_id=31",
                "target_column=class",
                "data_path=task31.csv",
                "time_column=time",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    split = build_ordered_split_manifest(
        dataset="openml_fixture",
        n_total=rows,
        counts=_counts(),
    )
    split_path = save_split_manifest(split, tmp_path / "split.npz")
    config = {
        "experiment_id": "openml_temporal_fixture",
        "experiment_type": "openml_temporal_smoke",
        "dataset": "openml_fixture",
        "shift": "temporal",
        "rho": 1.0,
        "task_id": 31,
        "base_model_id": "sklearn_logistic",
        "architecture_family": "tabular_linear",
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["split", "weighted_estimated_logistic"],
        "n_cal_override": 2,
        "manifest_path": str(manifest_path),
        "split_manifest": str(split_path),
        "positive_label_values": ["good"],
        "min_slice_n": 1,
        "c2st_sample_n": 8,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records")

    assert len(records) == 2
    assert {record.method for record in records} == {"split", "weighted_estimated_logistic"}
    assert {record.dataset for record in records} == {"openml_fixture"}
    assert all(record.shift == "temporal" for record in records)
    assert all(record.split_manifest_id == split.split_manifest_id for record in records)
    assert {record.n_cal for record in records} == {2}
    assert all(":source_cal:n_cal=2:subsample_seed=0" in record.source_cal_id for record in records)
    assert all(record.c2st_pool_id == f"{split.split_manifest_id}:c2st_pool" for record in records)
    assert all(record.base_model_fingerprint != "unfit" for record in records)
    assert len(list((tmp_path / "records").glob("*.json"))) == 2


def test_openml_temporal_smoke_allows_task_specific_split_manifest(tmp_path: Path) -> None:
    rows = 32
    frame = pd.DataFrame(
        {
            "time": list(range(rows)),
            "feat_a": [float(item) for item in range(rows)],
            "feat_b": [float(item % 5) for item in range(rows)],
            "class": ["good" if item % 2 == 0 else "bad" for item in range(rows)],
        }
    )
    snapshot_path = tmp_path / "task31.csv"
    frame.to_csv(snapshot_path, index=False)
    manifest_path = tmp_path / "task31.txt"
    manifest_path.write_text(
        "\n".join(
            [
                "task_id=31",
                "dataset_id=31",
                "target_column=class",
                "data_path=task31.csv",
                "time_column=time",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    split = build_ordered_split_manifest(
        dataset="openml_temporal_task31",
        n_total=rows,
        counts=_counts(),
    )
    split_path = save_split_manifest(split, tmp_path / "split.npz")
    config = {
        "experiment_id": "openml_temporal_fixture",
        "experiment_type": "openml_temporal_smoke",
        "dataset": "openml_temporal",
        "shift": "temporal",
        "rho": 1.0,
        "task_id": 31,
        "base_model_id": "sklearn_logistic",
        "architecture_family": "tabular_linear",
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["split"],
        "manifest_path": str(manifest_path),
        "split_manifest": str(split_path),
        "positive_label_values": ["good"],
        "min_slice_n": 1,
        "c2st_sample_n": 8,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records")

    assert len(records) == 1
    assert records[0].dataset == "openml_temporal"
    assert records[0].split_manifest_id == split.split_manifest_id
