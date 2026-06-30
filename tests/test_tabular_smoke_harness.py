from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from coverstress.datasets.splits import build_ordered_split_manifest, save_split_manifest
from coverstress.harness.run_group import run_group


def _counts() -> dict[str, int]:
    return {
        "source_train": 4,
        "source_tune": 3,
        "source_cal": 3,
        "target_adapt_unlabeled": 3,
        "c2st_pool": 3,
        "target_test": 4,
    }


def _frame(offset: float) -> pd.DataFrame:
    rows = 20
    return pd.DataFrame(
        {
            "AGEP": [20 + item + offset for item in range(rows)],
            "SCHL": [12 + item % 6 for item in range(rows)],
            "WKHP": [30 + item % 10 for item in range(rows)],
            "WAGP": [1000 * (item % 5) + offset for item in range(rows)],
            "PINCP": [20000 + 1000 * item + offset for item in range(rows)],
            "RAC1P": [1 + item % 3 for item in range(rows)],
            "SEX": [1 + item % 2 for item in range(rows)],
            "DIS": [1 + item % 2 for item in range(rows)],
            "ESR": [1.0 if item % 2 == 0 else 6.0 for item in range(rows)],
        }
    )


def test_tabular_smoke_run_group_writes_records(tmp_path: Path) -> None:
    source_path = tmp_path / "source.csv"
    target_path = tmp_path / "target.csv"
    _frame(0.0).to_csv(source_path, index=False)
    _frame(10.0).to_csv(target_path, index=False)
    source_manifest = build_ordered_split_manifest(
        dataset="source_fixture",
        n_total=20,
        counts=_counts(),
    )
    target_manifest = build_ordered_split_manifest(
        dataset="target_fixture",
        n_total=20,
        counts=_counts(),
    )
    source_manifest_path = save_split_manifest(source_manifest, tmp_path / "source.npz")
    target_manifest_path = save_split_manifest(target_manifest, tmp_path / "target.npz")
    config = {
        "experiment_id": "tabular_fixture",
        "experiment_type": "tabular_smoke",
        "dataset": "tabular_fixture",
        "shift": "covariate",
        "rho": 1.0,
        "base_model_id": "sklearn_logistic",
        "architecture_family": "tabular_linear",
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["split", "weighted_estimated_logistic"],
        "n_cal_override": 2,
        "source_path": str(source_path),
        "target_path": str(target_path),
        "source_split_manifest": str(source_manifest_path),
        "target_split_manifest": str(target_manifest_path),
        "label_column": "ESR",
        "positive_label_values": [1.0],
        "feature_columns": ["AGEP", "SCHL", "WKHP", "WAGP", "PINCP", "RAC1P", "SEX", "DIS"],
        "min_slice_n": 1,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    records = run_group(config_path, output=tmp_path / "records")
    assert len(records) == 2
    assert {record.method for record in records} == {"split", "weighted_estimated_logistic"}
    assert {record.n_cal for record in records} == {2}
    assert all(":source_cal:n_cal=2:subsample_seed=0" in record.source_cal_id for record in records)
    assert all(record.base_model_fingerprint != "unfit" for record in records)
    assert all(record.realized_c2st_auc >= 0.5 for record in records)
    assert len(list((tmp_path / "records").glob("*.json"))) == 2


def test_tabular_smoke_supports_bbse_with_source_tune_labels(tmp_path: Path) -> None:
    source_path = tmp_path / "source.csv"
    target_path = tmp_path / "target.csv"
    _frame(0.0).to_csv(source_path, index=False)
    _frame(10.0).to_csv(target_path, index=False)
    source_manifest = build_ordered_split_manifest(
        dataset="source_fixture",
        n_total=20,
        counts=_counts(),
    )
    target_manifest = build_ordered_split_manifest(
        dataset="target_fixture",
        n_total=20,
        counts=_counts(),
    )
    source_manifest_path = save_split_manifest(source_manifest, tmp_path / "source.npz")
    target_manifest_path = save_split_manifest(target_manifest, tmp_path / "target.npz")
    config = {
        "experiment_id": "tabular_fixture",
        "experiment_type": "tabular_smoke",
        "dataset": "tabular_fixture",
        "shift": "label",
        "rho": 1.0,
        "base_model_id": "sklearn_logistic",
        "architecture_family": "tabular_linear",
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["bbse_label_shift"],
        "source_path": str(source_path),
        "target_path": str(target_path),
        "source_split_manifest": str(source_manifest_path),
        "target_split_manifest": str(target_manifest_path),
        "label_column": "ESR",
        "positive_label_values": [1.0],
        "feature_columns": ["AGEP", "SCHL", "WKHP", "WAGP", "PINCP", "RAC1P", "SEX", "DIS"],
        "min_slice_n": 1,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records")

    assert len(records) == 1
    assert records[0].method == "bbse_label_shift"
    assert records[0].bbse_condition_number is not None
    assert records[0].bbse_clipping_rate is not None
