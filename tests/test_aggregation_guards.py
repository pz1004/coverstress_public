import json
from pathlib import Path

import pytest

from coverstress.harness.aggregate import aggregate_results


def _record(cell_id: str, *, base_model_id: str = "a", **overrides):
    record = {
        "cell_id": cell_id,
        "config_hash": "cfg",
        "method": "split",
        "dataset": "fixture",
        "shift": "covariate",
        "rho": 0.0,
        "seed": int(cell_id[-1]) if cell_id[-1].isdigit() else 0,
        "n_cal": 10,
        "alpha": 0.1,
        "base_model_id": base_model_id,
        "cov": 0.9,
        "signed_gap": 0.0,
        "mean_set_size": 1.2,
        "realized_c2st_auc": 0.5,
        "worst_slice_cov": 0.9,
        "slice_n": 50,
        "base_model_fingerprint": f"fp-{base_model_id}",
        "lib_versions": {"numpy": "test"},
        "bbse_failure_flag": False,
        "bbse_failure_reason": None,
    }
    record.update(overrides)
    return record


def _write_records(path: Path, records: list[dict]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for record in records:
        (path / f"{record['cell_id']}.json").write_text(
            json.dumps(record),
            encoding="utf-8",
        )


def test_aggregation_rejects_architecture_pooling_without_base_model_group(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(
        results,
        [_record("cell0", base_model_id="a"), _record("cell1", base_model_id="b")],
    )
    with pytest.raises(ValueError, match="pool multiple base_model_id"):
        aggregate_results(
            results,
            output=tmp_path / "summary.csv",
            group_columns=["method", "dataset", "shift", "rho", "alpha", "n_cal"],
        )


def test_aggregation_rejects_too_small_primary_worst_slice(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record("cell0", slice_n=49)])
    with pytest.raises(ValueError, match="below min_slice_n"):
        aggregate_results(results, output=tmp_path / "summary.csv", min_slice_n=50)


def test_aggregation_excludes_bbse_failures_and_reports_count(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(
        results,
        [
            _record("cell0", method="bbse_label_shift", cov=0.91),
            _record(
                "cell1",
                method="bbse_label_shift",
                cov=0.2,
                bbse_failure_flag=True,
                bbse_failure_reason="condition_number_exceeded",
            ),
        ],
    )
    summary = aggregate_results(results, output=tmp_path / "summary.csv")
    assert len(summary) == 1
    assert summary.loc[0, "cov_mean"] == 0.91
    assert summary.loc[0, "bbse_excluded_count"] == 1
    assert summary.loc[0, "bbse_exclusion_reasons"] == "condition_number_exceeded:1"
