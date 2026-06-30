from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from coverstress.analysis.vision_cache_audit import (
    assert_vision_cache_audit_pass,
    vision_cache_audit_report,
)
from coverstress.cli import main
from coverstress.datasets.splits import build_ordered_split_manifest, save_split_manifest
from coverstress.datasets.vision import VisionCache, save_vision_cache


def _cache(
    path: Path,
    *,
    backend: str = "torchvision",
    weights_name: str = "default",
    plan_complete: bool = True,
    reason: str = "full_fixture",
) -> Path:
    n = 24
    labels = np.tile(np.arange(4, dtype=np.int64), n // 4)
    features = np.arange(n * 8, dtype=float).reshape(n, 8) / 100.0
    logits = np.zeros((n, 4), dtype=float)
    logits[np.arange(n), labels] = 2.0
    cache = VisionCache(
        logits=logits,
        features=features,
        y=labels,
        sample_ids=np.asarray([f"sample-{idx}" for idx in range(n)]),
        groups={"domain": np.full(n, "fixture")},
        metadata={
            "backend": backend,
            "weights": weights_name,
            "base_model_id": "vision_resnet50",
            "actual_n": n,
            "expected_full_n": n,
            "cache_complete": plan_complete,
            "plan_cache_complete": plan_complete,
            "cache_scope": "full" if plan_complete else "subset",
            "plan_cache_scope": "full" if plan_complete else "subset",
            "cache_scope_reason": reason,
        },
    )
    return save_vision_cache(cache, path)


def _source_split(path: Path, *, source_cal: int = 8) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="source",
        n_total=24,
        counts={
            "source_train": 8,
            "source_tune": 4,
            "source_cal": source_cal,
            "target_adapt_unlabeled": 0,
            "c2st_pool": 24 - 8 - 4 - source_cal,
            "target_test": 0,
        },
    )
    return save_split_manifest(manifest, path)


def _target_split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="target",
        n_total=24,
        counts={
            "source_train": 0,
            "source_tune": 0,
            "source_cal": 0,
            "target_adapt_unlabeled": 6,
            "c2st_pool": 6,
            "target_test": 12,
        },
    )
    return save_split_manifest(manifest, path)


def _config(
    tmp_path: Path,
    *,
    source_cache: Path | None = None,
    target_cache: Path | None = None,
    source_split: Path | None = None,
    target_split: Path | None = None,
) -> Path:
    payload = {
        "source_cache": str(source_cache or tmp_path / "source.npz"),
        "target_cache": str(target_cache or tmp_path / "target.npz"),
        "source_split_manifest": str(source_split or tmp_path / "source_split.npz"),
        "target_split_manifest": str(target_split or tmp_path / "target_split.npz"),
    }
    path = tmp_path / "dataset.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _row(config_path: Path, *, method: str = "split", n_cal: int = 8) -> dict:
    return {
        "experiment_id": "rq1",
        "output_artifact": "table1",
        "method": method,
        "dataset": "cifar10c",
        "tier": "vision",
        "task_family": "classification",
        "shift": "covariate",
        "native_intensity": 1.0,
        "intensity_label": "severity_1",
        "intensity_source": "corruption_severity",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 99,
        "seed_count": 100,
        "n_cal": n_cal,
        "base_model_id": "vision_resnet50",
        "horizon": "",
        "cell_count": 100,
        "status": "planned_not_run",
        "requires_external_data": True,
        "domain_detail": "fixture",
        "source_config": str(config_path),
        "cell_plan_id": "vision_fixture",
    }


def _ready_plan(tmp_path: Path) -> pd.DataFrame:
    source_cache = _cache(tmp_path / "source.npz")
    target_cache = _cache(tmp_path / "target.npz")
    source_split = _source_split(tmp_path / "source_split.npz")
    target_split = _target_split(tmp_path / "target_split.npz")
    return pd.DataFrame(
        [
            _row(
                _config(
                    tmp_path,
                    source_cache=source_cache,
                    target_cache=target_cache,
                    source_split=source_split,
                    target_split=target_split,
                )
            )
        ]
    )


def test_vision_cache_audit_passes_ready_nonfixture_caches(tmp_path: Path) -> None:
    report = assert_vision_cache_audit_pass(_ready_plan(tmp_path), tmp_path / "audit.csv")

    row = report.iloc[0]
    assert bool(row["passed"]) is True
    assert row["status"] == "pass"
    assert row["source_backend"] == "torchvision"
    assert int(row["source_cal_n"]) == 8
    assert pd.read_csv(tmp_path / "audit.csv").shape[0] == 1


def test_vision_cache_audit_reports_missing_paths(tmp_path: Path) -> None:
    plan = pd.DataFrame([_row(_config(tmp_path))])
    report = vision_cache_audit_report(plan)

    assert bool(report.loc[0, "passed"]) is False
    assert "source_cache_missing_path" in report.loc[0, "reason"]
    assert "target_split_missing_path" in report.loc[0, "reason"]


def test_vision_cache_audit_rejects_fixture_backend(tmp_path: Path) -> None:
    source_cache = _cache(tmp_path / "source.npz", backend="pixel_stats")
    target_cache = _cache(tmp_path / "target.npz")
    plan = pd.DataFrame(
        [
            _row(
                _config(
                    tmp_path,
                    source_cache=source_cache,
                    target_cache=target_cache,
                    source_split=_source_split(tmp_path / "source_split.npz"),
                    target_split=_target_split(tmp_path / "target_split.npz"),
                )
            )
        ]
    )
    report = vision_cache_audit_report(plan)

    assert "source_cache_fixture_backend:pixel_stats" in report.loc[0, "reason"]


def test_vision_cache_audit_rejects_untrained_torchvision_weights(
    tmp_path: Path,
) -> None:
    source_cache = _cache(tmp_path / "source.npz", weights_name="none")
    target_cache = _cache(tmp_path / "target.npz")
    plan = pd.DataFrame(
        [
            _row(
                _config(
                    tmp_path,
                    source_cache=source_cache,
                    target_cache=target_cache,
                    source_split=_source_split(tmp_path / "source_split.npz"),
                    target_split=_target_split(tmp_path / "target_split.npz"),
                )
            )
        ]
    )

    report = vision_cache_audit_report(plan)

    assert "source_cache_untrained_weights:none" in report.loc[0, "reason"]
    assert report.loc[0, "source_weights"] == "none"
    assert report.loc[0, "target_weights"] == "default"


def test_vision_cache_audit_rejects_incomplete_cache_and_small_calibration(
    tmp_path: Path,
) -> None:
    source_cache = _cache(
        tmp_path / "source.npz",
        plan_complete=False,
        reason="source_subset",
    )
    target_cache = _cache(tmp_path / "target.npz")
    plan = pd.DataFrame(
        [
            _row(
                _config(
                    tmp_path,
                    source_cache=source_cache,
                    target_cache=target_cache,
                    source_split=_source_split(tmp_path / "source_split.npz", source_cal=4),
                    target_split=_target_split(tmp_path / "target_split.npz"),
                ),
                n_cal=8,
            )
        ]
    )
    report = vision_cache_audit_report(plan)

    reason = report.loc[0, "reason"]
    assert "source_cache_incomplete:source_subset" in reason
    assert "source_split_source_cal_below_n_cal:4<8" in reason
    with pytest.raises(ValueError, match="vision cache audit failed"):
        assert_vision_cache_audit_pass(plan)


def test_vision_cache_audit_cli_writes_report(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.csv"
    plan = _ready_plan(tmp_path)
    other = plan.iloc[0].to_dict()
    other["domain_detail"] = "other_domain"
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    other["source_config"] = str(_config(missing_dir))
    pd.DataFrame([plan.iloc[0].to_dict(), other]).to_csv(plan_path, index=False)
    output = tmp_path / "audit.csv"

    exit_code = main(
        [
            "vision-cache-audit",
            "--plan",
            str(plan_path),
            "--output",
            str(output),
            "--assert-pass",
            "--domain-detail",
            "fixture",
        ]
    )

    assert exit_code == 0
    report = pd.read_csv(output)
    assert report["status"].tolist() == ["pass"]
    assert report["domain_detail"].tolist() == ["fixture"]
