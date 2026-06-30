from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from coverstress.cli import main
from coverstress.datasets.splits import build_ordered_split_manifest, save_split_manifest
from coverstress.datasets.vision import VisionCache, save_vision_cache
from coverstress.harness.run_vision_plan import run_vision_plan
from coverstress.utils import read_json


def _cache(
    path: Path,
    *,
    seed: int,
    domain: str,
    loc: float = 0.0,
    backend: str | None = None,
    weights_name: str | None = None,
    plan_complete: bool | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    n = 120
    n_features = 32
    n_classes = 4
    labels = np.tile(np.arange(n_classes, dtype=np.int64), n // n_classes)
    rng.shuffle(labels)
    features = rng.normal(loc=loc, scale=1.0, size=(n, n_features))
    weights = rng.normal(scale=0.08, size=(n_features, n_classes))
    logits = features @ weights
    logits[np.arange(n), labels] += 2.0
    metadata = {"fixture": True, "domain": domain}
    if backend is not None:
        metadata["backend"] = backend
    if weights_name is not None:
        metadata["weights"] = weights_name
    if plan_complete is not None:
        metadata.update(
            {
                "actual_n": n,
                "expected_full_n": n,
                "cache_complete": plan_complete,
                "plan_cache_complete": plan_complete,
                "cache_scope": "full" if plan_complete else "subset",
                "plan_cache_scope": "full" if plan_complete else "subset",
                "cache_scope_reason": "full_fixture" if plan_complete else "subset_fixture",
            }
        )
    cache = VisionCache(
        logits=logits,
        features=features,
        y=labels,
        sample_ids=np.asarray([f"{domain}-{idx}" for idx in range(n)]),
        groups={"domain": np.full(n, domain)},
        metadata=metadata,
    )
    return save_vision_cache(cache, path)


def _source_split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="vision_source_fixture",
        n_total=120,
        counts={
            "source_train": 30,
            "source_tune": 20,
            "source_cal": 40,
            "target_adapt_unlabeled": 10,
            "c2st_pool": 20,
            "target_test": 0,
        },
        metadata={"fixture": "vision_source"},
    )
    return save_split_manifest(manifest, path)


def _target_split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="vision_target_fixture",
        n_total=120,
        counts={
            "source_train": 10,
            "source_tune": 10,
            "source_cal": 10,
            "target_adapt_unlabeled": 20,
            "c2st_pool": 30,
            "target_test": 40,
        },
        metadata={"fixture": "vision_target"},
    )
    return save_split_manifest(manifest, path)


def _dataset_config(
    tmp_path: Path,
    *,
    missing: bool = False,
    allow_incomplete: bool = True,
    allow_untrained: bool = False,
    backend: str | None = None,
    weights_name: str | None = None,
    plan_complete: bool | None = None,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    if missing:
        source_cache = tmp_path / "missing_source.npz"
        target_cache = tmp_path / "missing_target.npz"
        source_split = tmp_path / "missing_source_split.npz"
        target_split = tmp_path / "missing_target_split.npz"
    else:
        source_cache = _cache(
            tmp_path / "source.npz",
            seed=1,
            domain="clean",
            backend=backend,
            weights_name=weights_name,
            plan_complete=plan_complete,
        )
        target_cache = _cache(
            tmp_path / "target.npz",
            seed=2,
            domain="corrupt",
            loc=0.2,
            backend=backend,
            weights_name=weights_name,
            plan_complete=plan_complete,
        )
        source_split = _source_split(tmp_path / "source_split.npz")
        target_split = _target_split(tmp_path / "target_split.npz")
    config = {
        "dataset": "vision_fixture",
        "source_cache": str(source_cache),
        "target_cache": str(target_cache),
        "source_split_manifest": str(source_split),
        "target_split_manifest": str(target_split),
        "min_slice_n": 5,
        "c2st_sample_n": 60,
        "latency": {"cache_policy": "fixture_cached_logits_features"},
        "method_params": {"lr_qr": {"lambda_reg": 0.01, "max_iter": 5}},
    }
    if allow_incomplete:
        config["allow_incomplete_vision_cache"] = True
    if allow_untrained:
        config["allow_untrained_vision_weights"] = True
    path = tmp_path / ("missing_dataset.yaml" if missing else "dataset.yaml")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _base_row(source_config: Path) -> dict:
    return {
        "experiment_id": "rq1",
        "output_artifact": "table1",
        "method": "split",
        "dataset": "cifar10c",
        "tier": "vision",
        "task_family": "classification",
        "shift": "covariate",
        "native_intensity": 1.0,
        "intensity_label": "severity_1",
        "intensity_source": "corruption_severity",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 1,
        "seed_count": 2,
        "n_cal": 30,
        "base_model_id": "vision_resnet50",
        "horizon": "",
        "cell_count": 2,
        "status": "planned_not_run",
        "requires_external_data": True,
        "domain_detail": "fixture_domain",
        "source_config": str(source_config),
        "cell_plan_id": "vision_fixture_split",
    }


def _vision_plan(source_config: Path) -> pd.DataFrame:
    base = _base_row(source_config)
    return pd.DataFrame(
        [
            base,
            {
                **base,
                "experiment_id": "rq2",
                "output_artifact": "figure2",
                "cell_plan_id": "vision_duplicate_split",
            },
            {
                **base,
                "experiment_id": "rq3",
                "output_artifact": "table3",
                "method": "weighted_estimated_logistic",
                "cell_plan_id": "unsupported_vision_weighting",
            },
        ]
    )


def test_run_vision_plan_executes_cached_split_and_skips_duplicates(tmp_path: Path) -> None:
    plan = _vision_plan(_dataset_config(tmp_path))
    records, report = run_vision_plan(
        plan,
        output=tmp_path / "records",
        report_output=tmp_path / "report.csv",
        seed_limit=1,
    )

    assert len(records) == 1
    assert records[0].n_cal == 30
    assert records[0].domain_detail == "fixture_domain"
    assert "duplicate_scientific_cell" in set(report["reason"])
    assert "method_not_supported_for_experiment" in set(report["reason"])
    record_path = Path(report.loc[report["status"] == "ran", "record_path"].iloc[0])
    assert read_json(record_path)["n_cal"] == 30
    assert pd.read_csv(tmp_path / "report.csv").shape[0] == len(report)


def test_run_vision_plan_reports_missing_cache_without_records(tmp_path: Path) -> None:
    row = _base_row(_dataset_config(tmp_path, missing=True))
    row["experiment_id"] = "rq1b"
    row["method"] = "aps"
    records, report = run_vision_plan(pd.DataFrame([row]), output=tmp_path / "records")

    assert records == []
    assert report["status"].tolist() == ["skipped"]
    assert report["reason"].tolist() == ["missing_cache_or_split"]
    assert "source_cache=" in report["resolved_paths"].iloc[0]


def test_run_vision_plan_rejects_incomplete_cache_without_opt_in(tmp_path: Path) -> None:
    row = _base_row(_dataset_config(tmp_path, allow_incomplete=False))

    records, report = run_vision_plan(pd.DataFrame([row]), output=tmp_path / "records")

    assert records == []
    assert report["status"].tolist() == ["skipped"]
    assert report["reason"].tolist() == ["incomplete_cache_not_allowed"]


def test_run_vision_plan_rejects_untrained_torchvision_weights_by_default(
    tmp_path: Path,
) -> None:
    config_path = _dataset_config(
        tmp_path,
        allow_incomplete=False,
        backend="torchvision",
        weights_name="none",
        plan_complete=True,
    )

    records, report = run_vision_plan(
        pd.DataFrame([_base_row(config_path)]),
        output=tmp_path / "records",
    )

    assert records == []
    assert report["status"].tolist() == ["skipped"]
    assert report["reason"].tolist() == ["untrained_vision_weights_not_allowed"]

    opt_in_config = _dataset_config(
        tmp_path / "opt_in",
        allow_incomplete=False,
        allow_untrained=True,
        backend="torchvision",
        weights_name="none",
        plan_complete=True,
    )
    opt_in_records, opt_in_report = run_vision_plan(
        pd.DataFrame([_base_row(opt_in_config)]),
        output=tmp_path / "opt_in_records",
        seed_limit=1,
    )

    assert len(opt_in_records) == 1
    assert opt_in_report["status"].tolist() == ["ran"]


def test_run_vision_plan_accepts_seed_window(tmp_path: Path) -> None:
    records, report = run_vision_plan(
        pd.DataFrame([_base_row(_dataset_config(tmp_path))]),
        output=tmp_path / "records",
        seed_start=1,
        seed_stop=1,
    )

    assert len(records) == 1
    assert records[0].seed == 1
    assert report["seed"].tolist() == [1]


def test_run_vision_plan_batches_cache_sharing_method_seed_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _dataset_config(tmp_path)
    split_row = _base_row(config_path)
    split_row["experiment_id"] = "rq1b"
    split_row["method"] = "split"
    split_row["cell_plan_id"] = "vision_fixture_split_rq1b"
    aps_row = {**split_row, "method": "aps", "cell_plan_id": "vision_fixture_aps_rq1b"}
    calls = []

    def fake_runner(config: dict, *, output: Path) -> list[SimpleNamespace]:
        calls.append(
            {
                "methods": tuple(config["methods"]),
                "seeds": tuple(config["seeds"]),
                "output": output,
            }
        )
        return [
            SimpleNamespace(method=method, seed=seed, cell_id=f"{method}-{seed}")
            for seed in config["seeds"]
            for method in config["methods"]
        ]

    monkeypatch.setitem(
        __import__(
            "coverstress.harness.run_vision_plan",
            fromlist=["RUNNERS"],
        ).RUNNERS,
        "vision_smoke",
        fake_runner,
    )

    records, report = run_vision_plan(
        pd.DataFrame([split_row, aps_row]),
        output=tmp_path / "records",
    )

    assert calls == [
        {
            "methods": ("split", "aps"),
            "seeds": (0, 1),
            "output": tmp_path / "records",
        }
    ]
    assert len(records) == 4
    assert report["status"].tolist() == ["ran", "ran", "ran", "ran"]
    assert report["record_cell_id"].tolist() == ["split-0", "split-1", "aps-0", "aps-1"]


def test_run_vision_plan_reports_empty_seed_window(tmp_path: Path) -> None:
    records, report = run_vision_plan(
        pd.DataFrame([_base_row(_dataset_config(tmp_path))]),
        output=tmp_path / "records",
        seed_start=5,
        seed_stop=6,
    )

    assert records == []
    assert report["reason"].tolist() == ["seed_window_empty"]


def test_run_vision_plan_rejects_invalid_seed_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed_start"):
        run_vision_plan(
            pd.DataFrame([_base_row(_dataset_config(tmp_path))]),
            output=tmp_path / "records",
            seed_start=2,
            seed_stop=1,
        )


def test_run_vision_plan_cli_writes_report(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.csv"
    report_path = tmp_path / "report.csv"
    selected = _base_row(_dataset_config(tmp_path / "selected"))
    skipped = _base_row(_dataset_config(tmp_path / "other", missing=True))
    skipped["domain_detail"] = "other_domain"
    pd.DataFrame([selected, skipped]).to_csv(plan_path, index=False)

    exit_code = main(
        [
            "run-vision-plan",
            "--plan",
            str(plan_path),
            "--output",
            str(tmp_path / "records"),
            "--report-output",
            str(report_path),
            "--dataset",
            "cifar10c",
            "--domain-detail",
            "fixture_domain",
            "--method",
            "split",
            "--seed-start",
            "1",
            "--seed-stop",
            "1",
        ]
    )

    assert exit_code == 0
    report = pd.read_csv(report_path)
    assert report["status"].tolist() == ["ran"]
    assert report["seed"].tolist() == [1]
    assert report["domain_detail"].tolist() == ["fixture_domain"]
