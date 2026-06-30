from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from coverstress.analysis.temporal_fairness import (
    assert_temporal_fairness_pass,
    temporal_fairness_report,
)
from coverstress.cli import main
from coverstress.utils import write_json


def _record(
    *,
    method: str,
    horizon: int,
    seed: int = 0,
    latency_wrapper_id: str = "latency_shared",
) -> dict[str, Any]:
    alpha = 0.1
    cov = 0.9
    suffix = f"{method}_{horizon}_{seed}"
    return {
        "cell_id": f"cell_{suffix}",
        "config_hash": f"cfg_{suffix}",
        "method": method,
        "dataset": "electricity_load",
        "split_manifest_id": "split_shared",
        "source_train_id": "source_train_shared",
        "source_tune_id": "source_tune_shared",
        "source_cal_id": "source_cal_shared",
        "target_adapt_unlabeled_id": "target_adapt_shared",
        "c2st_pool_id": "c2st_shared",
        "target_test_id": "target_test_shared",
        "shift": "temporal",
        "rho": 1.0,
        "native_intensity": 1.0,
        "realized_intensity": 0.7,
        "realized_c2st_auc": 0.7,
        "divergence_estimator_id": "c2st_fixture",
        "divergence_feature_map": "lag_features",
        "divergence_sample_n": 32,
        "seed": seed,
        "n_cal": 24,
        "alpha": alpha,
        "base_model_id": "ts_xgboost_direct",
        "architecture_family": "tree_ensemble",
        "horizon": horizon,
        "cov": cov,
        "signed_gap": cov - (1.0 - alpha),
        "worst_slice_cov": None,
        "slice_def": None,
        "slice_n": None,
        "eligible_slice_count": 0,
        "worst_slice_ci_lo": None,
        "worst_slice_ci_hi": None,
        "mean_set_size": None,
        "mean_interval_length": 2.0,
        "effective_sample_size_ratio": None,
        "bbse_condition_number": None,
        "bbse_clipping_rate": None,
        "bbse_failure_flag": None,
        "bbse_failure_reason": None,
        "base_latency_ms": 0.0,
        "wrapper_latency_ms": 0.0,
        "total_latency_ms": 0.0,
        "latency_overhead_ratio": 0.0,
        "base_latency_p50_ms": 0.0,
        "base_latency_p95_ms": 0.0,
        "wrapper_latency_p50_ms": 0.0,
        "wrapper_latency_p95_ms": 0.0,
        "total_latency_p50_ms": 0.0,
        "total_latency_p95_ms": 0.0,
        "hardware_id": "fixture_cpu",
        "batch_size": 0,
        "cache_policy": "not_measured",
        "latency_warmup": 0,
        "latency_repeats": 0,
        "lib_versions": {"numpy": "fixture"},
        "base_model_fingerprint": "forecast_tensor_shared",
        "runtime": 0.0,
        "temporal_update_cadence": "per_test_step",
        "temporal_state_reset": "rolling_origin" if method != "cptc" else "warm_start",
        "forecast_request_id": "forecast_request_shared",
        "horizon_tensor_id": "horizon_tensor_shared",
        "latency_wrapper_id": latency_wrapper_id,
    }


def _records(methods: list[str] | None = None) -> list[dict[str, Any]]:
    selected_methods = methods or ["mscp", "enbpi", "aci"]
    return [
        _record(method=method, horizon=horizon)
        for method in selected_methods
        for horizon in [1, 3, 6, 12]
    ]


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for idx, record in enumerate(records):
        write_json(path / f"{idx:03d}.json", record)


def test_temporal_fairness_report_passes_shared_protocol() -> None:
    report = assert_temporal_fairness_pass(pd.DataFrame(_records()))
    assert len(report) == 1
    assert bool(report.loc[0, "passed"]) is True
    assert report.loc[0, "status"] == "pass"


def test_temporal_fairness_rejects_missing_horizon() -> None:
    records = [
        record
        for record in _records(methods=["mscp", "enbpi"])
        if not (record["method"] == "enbpi" and record["horizon"] == 12)
    ]
    report = temporal_fairness_report(pd.DataFrame(records))
    assert bool(report.loc[0, "passed"]) is False
    assert "enbpi:horizon_set" in report.loc[0, "reason"]
    with pytest.raises(ValueError, match="temporal fairness"):
        assert_temporal_fairness_pass(pd.DataFrame(records))


def test_temporal_fairness_rejects_mismatched_latency_wrapper() -> None:
    records = []
    for record in _records(methods=["mscp", "aci"]):
        if record["method"] == "aci":
            record = {**record, "latency_wrapper_id": "latency_other"}
        records.append(record)
    report = temporal_fairness_report(pd.DataFrame(records))
    assert bool(report.loc[0, "passed"]) is False
    assert "latency_wrapper_id:not_shared" in report.loc[0, "reason"]


def test_temporal_fairness_cli_writes_report(tmp_path: Path) -> None:
    results = tmp_path / "records"
    output = tmp_path / "temporal_fairness.csv"
    _write_records(results, _records())

    exit_code = main(
        [
            "temporal-fairness",
            "--results",
            str(results),
            "--output",
            str(output),
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    assert output.exists()
    assert output.stat().st_size > 0
