#!/usr/bin/env python3
"""Run and freeze the predeclared CoverStress 10-seed case study."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from coverstress.analysis.evaluation import evaluate_gate
from coverstress.analysis.evidence_manifest import build_evidence_manifest
from coverstress.analysis.method_fidelity import fidelity_verified_methods
from coverstress.harness.run_group import run_group
from coverstress.utils import ensure_dir, load_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_CONFIG_ROOT = PROJECT_ROOT / "configs/experiments/coverstress_case_study"
CONFIG_NAMES = (
    "synthetic_covariate.yaml",
    "folktables_logistic_low.yaml",
    "folktables_logistic_high.yaml",
    "folktables_xgboost_low.yaml",
    "folktables_xgboost_high.yaml",
    "ts_stream.yaml",
    "vision_resnet50_low.yaml",
    "vision_resnet50_high.yaml",
    "vision_vit_b16_low.yaml",
    "vision_vit_b16_high.yaml",
)
STATIC_CONFIG_PATHS = tuple(STATIC_CONFIG_ROOT / name for name in CONFIG_NAMES)
GATE_SPEC = PROJECT_ROOT / "configs/gates/coverstress_diagnostic_v1.yaml"
FIDELITY_REPORT = (
    PROJECT_ROOT / "configs/method_fidelity/coverstress_case_study_status.csv"
)


def _base_models(config: dict[str, Any]) -> list[str]:
    values = config.get("base_model_ids")
    if values is not None:
        return [str(value) for value in values]
    return [str(config.get("base_model_id", ""))]


def _intensities(config: dict[str, Any]) -> list[float]:
    values = config.get("rhos")
    if values is not None:
        return [float(value) for value in values]
    return [float(config.get("rho", config.get("severity", 1.0)))]


def _n_cal(config: dict[str, Any]) -> int:
    return int(config.get("n_cal_override", config.get("n_cal", 500)))


def build_expected_cells(
    config_paths: tuple[Path, ...] = STATIC_CONFIG_PATHS,
) -> pd.DataFrame:
    """Expand all diagnostic cells before any result execution."""

    rows: list[dict[str, Any]] = []
    for path in config_paths:
        config = load_yaml(path)
        horizons: list[int | None]
        if config.get("experiment_type") in {
            "ts_stream_smoke",
            "temporal_smoke",
            "electricity_smoke",
            "synthetic_temporal_forecast_smoke",
        }:
            horizons = [int(value) for value in config["horizons"]]
        else:
            horizons = [None]
        for method, seed, intensity, base_model, horizon in product(
            [str(value) for value in config["methods"]],
            [int(value) for value in config["seeds"]],
            _intensities(config),
            _base_models(config),
            horizons,
        ):
            rows.append(
                {
                    "method": method,
                    "dataset": str(config["dataset"]),
                    "domain_detail": config.get("domain_detail"),
                    "shift": str(config["shift"]),
                    "native_intensity": float(intensity),
                    "seed": int(seed),
                    "n_cal": _n_cal(config),
                    "alpha": float(config.get("alpha", 0.1)),
                    "base_model_id": base_model,
                    "horizon": horizon,
                    "source_config": str(path),
                }
            )
    frame = pd.DataFrame(rows)
    key_columns = [
        "method",
        "dataset",
        "domain_detail",
        "shift",
        "native_intensity",
        "seed",
        "n_cal",
        "alpha",
        "base_model_id",
        "horizon",
    ]
    if frame.duplicated(key_columns).any():
        raise ValueError("case-study declaration contains duplicate scientific cells")
    return frame.sort_values(key_columns, na_position="first").reset_index(drop=True)


def _copy_static_split(name: str, workspace_root: Path) -> Path:
    source = PROJECT_ROOT / "configs/splits" / name
    if not source.is_file():
        raise FileNotFoundError(f"required static split is missing: {source}")
    target = workspace_root / "configs/splits" / name
    ensure_dir(target.parent)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite runtime split: {target}")
    target.write_bytes(source.read_bytes())
    return target


def _runtime_configs(workspace_root: Path) -> tuple[Path, ...]:
    runtime_root = workspace_root / "configs/experiments/coverstress_case_study"
    if runtime_root.exists():
        raise FileExistsError(f"refusing to overwrite runtime configs: {runtime_root}")
    ensure_dir(runtime_root)
    split_root = workspace_root / "configs/splits"
    for name in (
        "folktables_acs_2018_CA_person_smoke.npz",
        "folktables_acs_2018_CA_person_case_study_target.npz",
        "folktables_acs_2018_MI_person_smoke.npz",
    ):
        _copy_static_split(name, workspace_root)

    runtime_paths: list[Path] = []
    for static_path in STATIC_CONFIG_PATHS:
        config = load_yaml(static_path)
        if config.get("dataset") == "folktables":
            for key in ("source_path", "target_path"):
                config[key] = str(
                    workspace_root / "data/raw/folktables" / Path(config[key]).name
                )
            for key in ("source_split_manifest", "target_split_manifest"):
                config[key] = str(split_root / Path(config[key]).name)
        if config.get("dataset") == "cifar10c":
            base_model = str(config["base_model_ids"][0])
            severity = int(float(config["rho"]))
            config["source_cache"] = str(
                workspace_root
                / "data/processed/vision/cifar10c"
                / base_model
                / "train.npz"
            )
            config["target_cache"] = str(
                workspace_root
                / "data/processed/vision/cifar10c"
                / base_model
                / f"severity_{severity}.npz"
            )
            config["source_split_manifest"] = str(
                split_root / f"cifar10c_source_train_{base_model}.npz"
            )
            config["target_split_manifest"] = str(
                split_root / f"cifar10c_severity_{severity}.npz"
            )
        runtime_path = runtime_root / static_path.name
        runtime_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        runtime_paths.append(runtime_path)
    return tuple(runtime_paths)


def _source_paths(
    *,
    config_paths: tuple[Path, ...],
    workspace_root: Path,
) -> list[Path]:
    paths = list(config_paths)
    paths.extend(
        [
            PROJECT_ROOT / "coverstress/types.py",
            PROJECT_ROOT / "coverstress/basemodels/vision.py",
            PROJECT_ROOT / "coverstress/datasets/vision_splits.py",
            PROJECT_ROOT / "coverstress/methods/external.py",
            PROJECT_ROOT / "coverstress/methods/time_series.py",
            PROJECT_ROOT / "coverstress/harness/run_vision_smoke.py",
            PROJECT_ROOT / "coverstress/harness/run_tabular_smoke.py",
            PROJECT_ROOT / "coverstress/harness/run_ts_stream_smoke.py",
            PROJECT_ROOT / "coverstress/analysis/evidence_manifest.py",
            PROJECT_ROOT / "coverstress/analysis/evaluation.py",
            PROJECT_ROOT / "coverstress/analysis/method_fidelity.py",
            Path(__file__).resolve(),
            GATE_SPEC,
            FIDELITY_REPORT,
        ]
    )
    paths.extend(sorted((workspace_root / "configs/splits").glob("*.npz")))
    paths.extend(
        [
            workspace_root
            / "data/processed/vision/cifar10c"
            / model
            / cache
            for model in ("vision_resnet50", "vision_vit_b16")
            for cache in ("train.npz", "severity_0.npz", "severity_5.npz")
        ]
    )
    return paths


def _resolve_workspace(value: Path) -> Path:
    return value.expanduser().resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(""),
        help="Root for generated configs, data references, results, and audits.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Write the 480-cell declaration without requiring datasets.",
    )
    parser.add_argument(
        "--freeze-existing",
        action="store_true",
        help="Freeze a complete result root without rerunning cells.",
    )
    args = parser.parse_args()
    workspace_root = _resolve_workspace(args.workspace_root)
    result_root = workspace_root / "results/coverstress_case_study"
    audit_root = workspace_root / "audit/coverstress_case_study"
    if audit_root.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {audit_root}")
    if result_root.exists() and not args.freeze_existing:
        raise FileExistsError(f"refusing to overwrite result root: {result_root}")
    ensure_dir(audit_root)
    expected_cells = audit_root / "diagnostic_expected_cells.csv"
    evidence_manifest = audit_root / "diagnostic_evidence_manifest.json"
    gate_report = audit_root / "diagnostic_gate.json"

    if args.plan_only:
        expected = build_expected_cells()
        expected.to_csv(expected_cells, index=False)
        print(f"declared {len(expected)} diagnostic cells in {expected_cells}", flush=True)
        return 0

    config_paths = _runtime_configs(workspace_root)
    expected = build_expected_cells(config_paths)
    expected.to_csv(expected_cells, index=False)
    print(f"declared {len(expected)} diagnostic cells in {expected_cells}", flush=True)
    existing = sorted(result_root.glob("*.json")) if result_root.exists() else []
    if args.freeze_existing:
        if len(existing) != len(expected):
            raise ValueError(
                f"cannot freeze {len(existing)} records for {len(expected)} expected cells"
            )
    else:
        ensure_dir(result_root)
        total_records = 0
        for index, config_path in enumerate(config_paths, start=1):
            print(f"[{index}/{len(config_paths)}] running {config_path}", flush=True)
            records = run_group(config_path, output=result_root)
            total_records += len(records)
            print(
                f"[{index}/{len(config_paths)}] wrote {len(records)} records "
                f"(cumulative={total_records})",
                flush=True,
            )
    manifest = build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected_cells,
        source_paths=_source_paths(
            config_paths=config_paths,
            workspace_root=workspace_root,
        ),
        output=evidence_manifest,
        universe="diagnostic",
    )
    verified = set(fidelity_verified_methods(FIDELITY_REPORT))
    verified.add("raps")
    gate = evaluate_gate(
        evidence_manifest,
        gate_spec=GATE_SPEC,
        fidelity_verified_methods=verified,
        output=gate_report,
    )
    print(
        f"manifest={manifest['inclusion_status']} gate={gate['decision']}",
        flush=True,
    )
    return 0 if gate["all_gates_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
