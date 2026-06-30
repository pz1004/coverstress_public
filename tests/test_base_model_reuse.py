from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from coverstress.analysis.base_model_reuse import (
    assert_base_model_reuse_pass,
    base_model_reuse_report,
)
from coverstress.cli import main
from coverstress.utils import write_json


def _record(
    *,
    method: str,
    fingerprint: str = "fp_shared",
    seed: int = 0,
    native_intensity: float = 1.0,
    domain_detail: str | None = None,
    forecast_request_id: str | None = None,
    horizon_tensor_id: str | None = None,
) -> dict[str, Any]:
    alpha = 0.1
    suffix = f"{method}_{fingerprint}_{seed}"
    record = {
        "cell_id": f"cell_{suffix}",
        "config_hash": f"cfg_{suffix}",
        "method": method,
        "dataset": "folktables_acs",
        "split_manifest_id": "source_split:target_split",
        "source_train_id": "source_split:source_train",
        "source_tune_id": "source_split:source_tune",
        "source_cal_id": "source_split:source_cal",
        "target_adapt_unlabeled_id": "target_split:target_adapt_unlabeled",
        "c2st_pool_id": "source_split:target_split:c2st_pool",
        "target_test_id": "target_split:target_test",
        "shift": "covariate",
        "rho": 1.0,
        "native_intensity": native_intensity,
        "realized_intensity": 0.7,
        "realized_c2st_auc": 0.7,
        "divergence_estimator_id": "c2st_fixture",
        "divergence_feature_map": "tabular_features",
        "divergence_sample_n": 64,
        "seed": seed,
        "n_cal": 100,
        "alpha": alpha,
        "base_model_id": "sklearn_logistic",
        "architecture_family": "tabular_linear",
        "horizon": None,
        "cov": 0.9,
        "signed_gap": 0.0,
        "worst_slice_cov": 0.88,
        "slice_def": "class:0",
        "slice_n": 60,
        "eligible_slice_count": 1,
        "worst_slice_ci_lo": 0.8,
        "worst_slice_ci_hi": 0.95,
        "mean_set_size": 1.5,
        "mean_interval_length": None,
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
        "base_model_fingerprint": fingerprint,
        "runtime": 0.0,
    }
    if forecast_request_id is not None:
        record["forecast_request_id"] = forecast_request_id
    if horizon_tensor_id is not None:
        record["horizon_tensor_id"] = horizon_tensor_id
    if domain_detail is not None:
        record["domain_detail"] = domain_detail
    return record


def _records() -> list[dict[str, Any]]:
    return [
        _record(method="split"),
        _record(method="weighted_estimated_logistic"),
    ]


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for idx, record in enumerate(records):
        write_json(path / f"{idx:03d}.json", record)


def test_base_model_reuse_report_passes_shared_fingerprint() -> None:
    report = assert_base_model_reuse_pass(pd.DataFrame(_records()))
    assert len(report) == 1
    assert bool(report.loc[0, "passed"]) is True
    assert int(report.loc[0, "fingerprint_count"]) == 1


def test_base_model_reuse_rejects_method_specific_fingerprints() -> None:
    records = [
        _record(method="split", fingerprint="fp_split"),
        _record(method="weighted_estimated_logistic", fingerprint="fp_weighted"),
    ]
    report = base_model_reuse_report(pd.DataFrame(records))
    assert bool(report.loc[0, "passed"]) is False
    assert "fingerprint_not_shared" in report.loc[0, "reason"]
    with pytest.raises(ValueError, match="base-model reuse"):
        assert_base_model_reuse_pass(pd.DataFrame(records))


def test_base_model_reuse_rejects_unproven_single_method_group() -> None:
    report = base_model_reuse_report(pd.DataFrame([_record(method="split")]))
    assert bool(report.loc[0, "passed"]) is False
    assert "method_count<2" in report.loc[0, "reason"]


def test_base_model_reuse_separates_temporal_intensity_contexts() -> None:
    records = [
        _record(
            method="split",
            fingerprint="fp_rho01",
            native_intensity=0.1,
            forecast_request_id="forecast_rho01",
            horizon_tensor_id="tensor_rho01",
        ),
        _record(
            method="mscp",
            fingerprint="fp_rho01",
            native_intensity=0.1,
            forecast_request_id="forecast_rho01",
            horizon_tensor_id="tensor_rho01",
        ),
        _record(
            method="split",
            fingerprint="fp_rho025",
            native_intensity=0.25,
            forecast_request_id="forecast_rho025",
            horizon_tensor_id="tensor_rho025",
        ),
        _record(
            method="mscp",
            fingerprint="fp_rho025",
            native_intensity=0.25,
            forecast_request_id="forecast_rho025",
            horizon_tensor_id="tensor_rho025",
        ),
    ]

    report = assert_base_model_reuse_pass(pd.DataFrame(records))

    assert len(report) == 2
    assert report["passed"].astype(bool).all()
    assert set(report["native_intensity"].astype(float)) == {0.1, 0.25}
    assert set(report["fingerprint_count"]) == {1}


def test_base_model_reuse_separates_domain_detail_contexts() -> None:
    records = [
        {
            **_record(method="split", domain_detail="noise"),
            "dataset": "imagenetc",
        },
        {
            **_record(method="aps", domain_detail="noise"),
            "dataset": "imagenetc",
        },
        {
            **_record(method="split", domain_detail="blur"),
            "dataset": "imagenetc",
        },
        {
            **_record(method="aps", domain_detail="blur"),
            "dataset": "imagenetc",
        },
    ]

    report = assert_base_model_reuse_pass(pd.DataFrame(records))

    assert len(report) == 2
    assert set(report["domain_detail"]) == {"blur", "noise"}
    assert report["passed"].astype(bool).all()


def test_base_model_reuse_rejects_method_specific_temporal_request_ids() -> None:
    records = [
        _record(
            method="split",
            fingerprint="fp_split",
            native_intensity=0.1,
            forecast_request_id="forecast_split",
            horizon_tensor_id="tensor_split",
        ),
        _record(
            method="mscp",
            fingerprint="fp_mscp",
            native_intensity=0.1,
            forecast_request_id="forecast_mscp",
            horizon_tensor_id="tensor_mscp",
        ),
    ]

    report = base_model_reuse_report(pd.DataFrame(records))

    assert len(report) == 2
    assert not report["passed"].astype(bool).any()
    assert set(report["reason"]) == {"method_count<2"}


def test_base_model_reuse_cli_combines_result_dirs(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_records(first, [_record(method="split")])
    _write_records(second, [_record(method="weighted_estimated_logistic")])
    output = tmp_path / "base_model_reuse.csv"

    exit_code = main(
        [
            "base-model-reuse",
            "--results",
            str(first),
            "--results",
            str(second),
            "--output",
            str(output),
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    assert output.exists()
    assert pd.read_csv(output)["passed"].astype(bool).all()
