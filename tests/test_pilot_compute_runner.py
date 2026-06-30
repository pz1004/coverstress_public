from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from coverstress.harness.pilot_compute import (
    parse_tier_config_entries,
    run_measured_pilot_compute,
)
from coverstress.utils import read_json


def _synthetic_config(path: Path) -> Path:
    config = {
        "experiment_id": "pilot_compute_synthetic_fixture",
        "dataset": "synthetic_covariate",
        "tier": "synthetic",
        "shift": "covariate",
        "base_model_id": "sklearn_logistic",
        "alpha": 0.1,
        "n_train": 40,
        "n_tune": 30,
        "n_cal": 30,
        "n_adapt": 30,
        "n_c2st": 30,
        "n_test": 60,
        "seeds": [0],
        "rhos": [0.0],
        "methods": ["split"],
        "min_slice_n": 5,
        "generator": {
            "name": "synthetic_covariate",
            "type": "covariate",
            "task": "classification",
            "n_features": 4,
            "beta_mode": "aligned",
            "random_state": 17,
        },
    }
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_parse_tier_config_entries_rejects_bad_entries(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    parsed = parse_tier_config_entries([f"synthetic={config}"])
    assert parsed == {"synthetic": config}
    with pytest.raises(ValueError, match="tier=path"):
        parse_tier_config_entries(["synthetic"])
    with pytest.raises(ValueError, match="duplicate"):
        parse_tier_config_entries([f"synthetic={config}", f"synthetic={config}"])


def test_measured_pilot_compute_writes_measured_records(tmp_path: Path) -> None:
    config = _synthetic_config(tmp_path / "synthetic.yaml")
    output_root = tmp_path / "pilot_records"
    report_output = tmp_path / "pilot_compute.csv"
    report = run_measured_pilot_compute(
        {"synthetic": config},
        output_root=output_root,
        report_output=report_output,
        required_tiers=("synthetic",),
    )
    assert report_output.exists()
    assert len(report) == 1
    row = report.iloc[0]
    assert row["tiers"] == "synthetic"
    assert row["missing_required_tiers"] == ""
    assert float(row["runtime_total_s"]) > 0.0
    assert int(row["runtime_measured_record_count"]) == 1
    assert int(row["latency_measured_record_count"]) == 1
    assert int(row["latency_warmup_min"]) == 1
    assert int(row["latency_repeats_min"]) == 1
    assert float(row["peak_memory_mb_max"]) > 0.0
    assert float(row["cache_size_mb_total"]) > 0.0

    json_paths = sorted(output_root.glob("*.json"))
    assert len(json_paths) == 1
    record = read_json(json_paths[0])
    assert record["tier"] == "synthetic"
    assert record["runtime"] > 0.0
    assert record["hardware_id"] != "local-unknown"
    assert record["cache_policy"] == "pilot_end_to_end_measured"
    assert record["peak_memory_mb"] > 0.0
    assert record["cache_size_mb"] > 0.0

    reloaded = pd.read_csv(report_output)
    assert float(reloaded.loc[0, "runtime_total_s"]) > 0.0


def test_measured_pilot_compute_requires_fresh_output_root(tmp_path: Path) -> None:
    config = _synthetic_config(tmp_path / "synthetic.yaml")
    output_root = tmp_path / "pilot_records"
    output_root.mkdir()
    (output_root / "stale.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already contains JSON"):
        run_measured_pilot_compute(
            {"synthetic": config},
            output_root=output_root,
            report_output=tmp_path / "pilot_compute.csv",
            required_tiers=("synthetic",),
        )
