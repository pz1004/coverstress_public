"""Portable installed-wheel reproduction of the CoverStress case study."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata, resources
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from coverstress.analysis.evaluation import build_analysis_bundle, evaluate_gate
from coverstress.analysis.evidence_manifest import build_evidence_manifest
from coverstress.analysis.method_fidelity import fidelity_verified_methods
from coverstress.datasets.vision_materialize import (
    CIFAR10C_CORRUPTIONS,
    materialize_cifar10_training_source,
    materialize_cifar10c_bundle,
)
from coverstress.harness.run_group import run_group
from coverstress.utils import ensure_dir, lib_versions, write_json

RESOURCE_PACKAGE = "coverstress.resources"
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
FOLKTABLES_FILES = (
    "acs_2018_CA_person_1-Year.csv.gz",
    "acs_2018_MI_person_1-Year.csv.gz",
)
SPLIT_RESOURCE_NAMES = (
    "folktables_acs_2018_CA_person_smoke.npz",
    "folktables_acs_2018_CA_person_case_study_target.npz",
    "folktables_acs_2018_MI_person_smoke.npz",
)
RESOLVED_WEIGHTS = {
    "vision_resnet50": "IMAGENET1K_V2",
    "vision_vit_b16": "IMAGENET1K_V1",
}
CIFAR10_ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
CASE_STUDY_CELL_COUNT = 480


@dataclass(frozen=True)
class CaseStudyArtifacts:
    """Authoritative outputs of one installed case-study execution."""

    workspace_root: Path
    result_root: Path
    portable_bundle: Path
    evidence_manifest: Path
    gate_report: Path
    analysis_dir: Path
    bundle_index: Path


def _resource(relative: str):
    return resources.files(RESOURCE_PACKAGE).joinpath(relative)


def _resource_bytes(relative: str) -> bytes:
    target = _resource(relative)
    if not target.is_file():
        raise FileNotFoundError(f"installed case-study resource is missing: {relative}")
    return target.read_bytes()


def _resource_yaml(relative: str) -> dict[str, Any]:
    payload = yaml.safe_load(_resource_bytes(relative).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"case-study resource must contain a mapping: {relative}")
    return payload


def _write_new(path: Path, content: bytes) -> Path:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite staged resource: {path}")
    ensure_dir(path.parent)
    path.write_bytes(content)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - official torchvision archive identity
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scientific_key_columns() -> list[str]:
    return [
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


def _base_models(config: dict[str, Any]) -> list[str]:
    values = config.get("base_model_ids")
    return (
        [str(value) for value in values]
        if values is not None
        else [str(config.get("base_model_id", ""))]
    )


def _intensities(config: dict[str, Any]) -> list[float]:
    values = config.get("rhos")
    return (
        [float(value) for value in values]
        if values is not None
        else [float(config.get("rho", config.get("severity", 1.0)))]
    )


def _n_cal(config: dict[str, Any]) -> int:
    return int(config.get("n_cal_override", config.get("n_cal", 500)))


def _resource_configurations() -> list[tuple[str, dict[str, Any]]]:
    return [
        (
            name,
            _resource_yaml(f"case_study/experiments/{name}"),
        )
        for name in CONFIG_NAMES
    ]


def build_expected_cells(
    configurations: Sequence[tuple[str, dict[str, Any]]] | None = None,
) -> pd.DataFrame:
    """Expand the predeclared 480 scientific cells without loading any dataset."""

    rows: list[dict[str, Any]] = []
    for name, config in configurations or _resource_configurations():
        temporal = config.get("experiment_type") in {
            "ts_stream_smoke",
            "temporal_smoke",
            "electricity_smoke",
            "synthetic_temporal_forecast_smoke",
        }
        horizons = (
            [int(value) for value in config["horizons"]]
            if temporal
            else [None]
        )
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
                    "source_config": (
                        f"coverstress.resources/case_study/experiments/{name}"
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    keys = _scientific_key_columns()
    if frame.duplicated(keys).any():
        raise ValueError("case-study declaration contains duplicate scientific cells")
    frame = frame.sort_values(keys, na_position="first").reset_index(drop=True)
    if len(frame) != CASE_STUDY_CELL_COUNT:
        raise ValueError(
            f"case-study resource declares {len(frame)} cells; "
            f"expected {CASE_STUDY_CELL_COUNT}"
        )
    return frame


def _stage_resource_inputs(workspace_root: Path) -> list[Path]:
    staged: list[Path] = []
    for name in CONFIG_NAMES:
        relative = f"case_study/experiments/{name}"
        staged.append(
            _write_new(
                workspace_root / "configs/case_study" / name,
                _resource_bytes(relative),
            )
        )
    mappings = (
        (
            "case_study/gates/coverstress_diagnostic_v1.yaml",
            "configs/gates/coverstress_diagnostic_v1.yaml",
        ),
        (
            "case_study/method_fidelity/coverstress_case_study_status.csv",
            "configs/method_fidelity/coverstress_case_study_status.csv",
        ),
        (
            "validation/fault_injection_v1.yaml",
            "configs/validation/fault_injection_v1.yaml",
        ),
        (
            "validation/capabilities_v1.yaml",
            "configs/validation/capabilities_v1.yaml",
        ),
        (
            "validation/evidence_lifecycle_v1.yaml",
            "configs/validation/evidence_lifecycle_v1.yaml",
        ),
    )
    for source, target in mappings:
        staged.append(_write_new(workspace_root / target, _resource_bytes(source)))
    for name in SPLIT_RESOURCE_NAMES:
        staged.append(
            _write_new(
                workspace_root / "configs/splits" / name,
                _resource_bytes(f"case_study/splits/{name}"),
            )
        )
    return staged


def _runtime_configurations(workspace_root: Path) -> list[tuple[str, dict[str, Any]]]:
    configurations: list[tuple[str, dict[str, Any]]] = []
    config_root = workspace_root / "configs/case_study"
    for name in CONFIG_NAMES:
        config = yaml.safe_load((config_root / name).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"runtime config must contain a mapping: {name}")
        if config.get("dataset") == "folktables":
            for key in ("source_path", "target_path"):
                config[key] = f"data/raw/folktables/{Path(config[key]).name}"
            for key in ("source_split_manifest", "target_split_manifest"):
                config[key] = f"configs/splits/{Path(config[key]).name}"
        if config.get("dataset") == "cifar10c":
            base_model = str(config["base_model_ids"][0])
            severity = int(float(config["rho"]))
            config["source_cache"] = (
                f"data/processed/vision/cifar10c/{base_model}/train.npz"
            )
            config["target_cache"] = (
                f"data/processed/vision/cifar10c/{base_model}/severity_{severity}.npz"
            )
            config["source_split_manifest"] = (
                f"configs/splits/cifar10c_source_train_{base_model}.npz"
            )
            config["target_split_manifest"] = (
                f"configs/splits/cifar10c_severity_{severity}.npz"
            )
        (config_root / name).write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        configurations.append((name, config))
    return configurations


def _stage_folktables(
    destination: Path,
    *,
    snapshot_root: Path | None,
) -> list[Path]:
    ensure_dir(destination)
    outputs: list[Path] = []
    if snapshot_root is not None:
        for name in FOLKTABLES_FILES:
            source = snapshot_root / name
            if not source.is_file():
                raise FileNotFoundError(f"Folktables snapshot is missing: {source}")
            target = destination / name
            if target.exists():
                raise FileExistsError(f"refusing to overwrite Folktables snapshot: {target}")
            shutil.copy2(source, target)
            outputs.append(target)
        return outputs

    from folktables import ACSDataSource

    data_source = ACSDataSource(
        survey_year="2018",
        horizon="1-Year",
        survey="person",
    )
    for state, name in zip(("CA", "MI"), FOLKTABLES_FILES, strict=True):
        frame = data_source.get_data(states=[state], download=True)
        target = destination / name
        frame.to_csv(target, index=False, compression="gzip")
        outputs.append(target)
    return outputs


def _stage_cifar10_archive(source: Path | None, torchvision_root: Path) -> None:
    if source is None:
        return
    if not source.is_file():
        raise FileNotFoundError(f"CIFAR-10 archive is missing: {source}")
    if _md5(source) != CIFAR10_ARCHIVE_MD5:
        raise ValueError("CIFAR-10 archive does not match the official torchvision MD5")
    ensure_dir(torchvision_root)
    target = torchvision_root / "cifar-10-python.tar.gz"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite CIFAR-10 archive: {target}")
    shutil.copy2(source, target)


def _materialize_vision(
    workspace_root: Path,
    *,
    cifar10c_archive: Path,
    cifar10_archive: Path | None,
    device: str,
    batch_size: int,
) -> None:
    if not cifar10c_archive.is_file():
        raise FileNotFoundError(f"CIFAR-10-C archive is missing: {cifar10c_archive}")
    raw_torchvision = workspace_root / "data/raw/torchvision"
    _stage_cifar10_archive(cifar10_archive, raw_torchvision)
    vision_root = workspace_root / "data/processed/vision"
    split_root = workspace_root / "configs/splits"
    for base_model, weights in RESOLVED_WEIGHTS.items():
        materialize_cifar10_training_source(
            clean_torchvision_root=raw_torchvision,
            download_clean=True,
            base_model_id=base_model,
            output_root=vision_root,
            split_dir=split_root,
            backend="torchvision",
            weights=weights,
            batch_size=batch_size,
            device=device,
            seed=0,
            overwrite=False,
        )
        for severity in (0, 5):
            materialize_cifar10c_bundle(
                archive=cifar10c_archive,
                clean_source_npz=None,
                clean_torchvision_root=raw_torchvision,
                download_clean=True,
                base_model_id=base_model,
                severity=severity,
                output_root=vision_root,
                split_dir=split_root,
                corruptions=CIFAR10C_CORRUPTIONS,
                backend="torchvision",
                weights=weights,
                batch_size=batch_size,
                device=device,
                seed=0,
                overwrite=False,
            )


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _installed_package_provenance() -> dict[str, Any]:
    distribution = metadata.distribution("coverstress")
    hashes: dict[str, str] = {}
    for entry in distribution.files or ():
        relative = str(entry)
        if not relative.startswith("coverstress/"):
            continue
        if not relative.endswith((".py", ".yaml", ".csv", ".npz")):
            continue
        located = Path(distribution.locate_file(entry))
        if located.is_file():
            hashes[relative] = _sha256(located)
    if not hashes:
        raise ValueError("installed CoverStress distribution contains no auditable files")
    return {
        "schema_version": 1,
        "distribution": "coverstress",
        "version": distribution.version,
        "file_hashes": dict(sorted(hashes.items())),
        "combined_checksum": hashlib.sha256(
            json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def _environment_fingerprint(device: str, batch_size: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "device_request": device,
        "batch_size": batch_size,
        "libraries": lib_versions(),
    }
    try:
        import torch

        payload["torch"] = {
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()
            ),
        }
    except ImportError:
        payload["torch"] = {"available": False}
    return payload


def _copy_provenance_inputs(
    workspace_root: Path,
    bundle_root: Path,
    *,
    cifar10c_archive: Path,
    cifar10_archive: Path | None,
    folktables_paths: Sequence[Path],
) -> list[Path]:
    provenance_root = bundle_root / "provenance"
    source_paths: list[Path] = []
    for relative_root in (
        Path("configs/case_study"),
        Path("configs/gates"),
        Path("configs/method_fidelity"),
        Path("configs/validation"),
        Path("configs/splits"),
    ):
        source_root = workspace_root / relative_root
        for source in sorted(path for path in source_root.rglob("*") if path.is_file()):
            target = provenance_root / relative_root / source.relative_to(source_root)
            ensure_dir(target.parent)
            shutil.copy2(source, target)
            source_paths.append(target)

    cache_paths = sorted(
        (workspace_root / "data/processed/vision/cifar10c").rglob("*.npz")
    )
    external_inputs = [cifar10c_archive, *folktables_paths, *cache_paths]
    if cifar10_archive is not None:
        external_inputs.append(cifar10_archive)
    input_checksums: dict[str, str] = {}
    for path in external_inputs:
        resolved = path.resolve()
        if resolved.is_relative_to(workspace_root):
            key = str(resolved.relative_to(workspace_root))
        else:
            key = f"external/{resolved.name}"
        if key in input_checksums:
            raise ValueError(f"duplicate portable input identity: {key}")
        input_checksums[key] = _sha256(resolved)
    checksum_path = provenance_root / "input_checksums.json"
    write_json(
        checksum_path,
        {
            "schema_version": 1,
            "files": dict(sorted(input_checksums.items())),
        },
    )
    source_paths.append(checksum_path)
    package_path = provenance_root / "installed_package.json"
    write_json(package_path, _installed_package_provenance())
    source_paths.append(package_path)
    return source_paths


def _write_bundle_index(bundle_root: Path) -> Path:
    index_path = bundle_root / "bundle_index.json"
    hashes = {
        str(path.relative_to(bundle_root)): _sha256(path)
        for path in sorted(bundle_root.rglob("*"))
        if path.is_file() and path != index_path
    }
    write_json(
        index_path,
        {
            "schema_version": 1,
            "path_mode": "bundle_relative",
            "file_hashes": hashes,
            "combined_checksum": hashlib.sha256(
                json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest(),
        },
    )
    return index_path


def _forbidden_warning(caught: warnings.WarningMessage) -> bool:
    text = str(caught.message).lower()
    category = caught.category.__name__.lower()
    return (
        "convergence" in category
        or "converg" in text
        or "deterministic" in text
        or "nonfinite" in text
        or "non-finite" in text
        or "normalization" in text
        or "probability" in text
    )


def _warning_rows(
    caught: Sequence[warnings.WarningMessage],
    *,
    phase: str,
) -> list[dict[str, Any]]:
    return [
        {
            "phase": phase,
            "category": item.category.__name__,
            "message": str(item.message),
            "filename": Path(item.filename).name,
            "line": int(item.lineno),
            "forbidden": _forbidden_warning(item),
        }
        for item in caught
    ]


def run_case_study(
    workspace_root: str | Path,
    *,
    configurations: Sequence[tuple[str, dict[str, Any]]],
    cifar10c_archive: Path,
    cifar10_archive: Path | None,
    folktables_paths: Sequence[Path],
    device: str,
    batch_size: int,
    preparation_warning_rows: Sequence[dict[str, Any]] = (),
) -> CaseStudyArtifacts:
    """Execute, freeze, analyze, and index one prepared case-study workspace."""

    root = Path(workspace_root).expanduser().resolve()
    result_root = root / "results/coverstress_case_study"
    audit_root = root / "audit/coverstress_case_study"
    if result_root.exists() or audit_root.exists():
        raise FileExistsError("refusing to overwrite case-study results or audit outputs")
    ensure_dir(result_root)
    ensure_dir(audit_root)
    environment_path = audit_root / "environment_fingerprint.json"
    write_json(environment_path, _environment_fingerprint(device, batch_size))

    config_paths = [root / "configs/case_study" / name for name, _ in configurations]
    with warnings.catch_warnings(record=True) as caught, _working_directory(root):
        warnings.simplefilter("always")
        total = 0
        for index, path in enumerate(config_paths, start=1):
            print(f"[{index}/{len(config_paths)}] running {path.name}", flush=True)
            records = run_group(path, output=result_root)
            total += len(records)
            print(
                f"[{index}/{len(config_paths)}] wrote {len(records)} "
                f"records (cumulative={total})",
                flush=True,
            )
    warning_rows = [
        *preparation_warning_rows,
        *_warning_rows(caught, phase="experiment_execution"),
    ]
    write_json(audit_root / "runtime_warnings.json", warning_rows)
    forbidden = [row for row in warning_rows if row["forbidden"]]
    if forbidden:
        raise RuntimeError(
            f"case study emitted {len(forbidden)} forbidden numerical warning(s)"
        )
    if total != CASE_STUDY_CELL_COUNT:
        raise ValueError(
            f"case study wrote {total} records; expected {CASE_STUDY_CELL_COUNT}"
        )

    bundle_root = audit_root / "portable_bundle"
    record_root = ensure_dir(bundle_root / "records")
    for source in sorted(result_root.glob("*.json")):
        shutil.copy2(source, record_root / source.name)
    expected_path = bundle_root / "expected_cells.csv"
    build_expected_cells(configurations).to_csv(expected_path, index=False)
    source_paths = _copy_provenance_inputs(
        root,
        bundle_root,
        cifar10c_archive=cifar10c_archive,
        cifar10_archive=cifar10_archive,
        folktables_paths=folktables_paths,
    )
    manifest_path = bundle_root / "evidence_manifest.json"
    manifest = build_evidence_manifest(
        result_roots=[record_root],
        expected_cells=expected_path,
        source_paths=source_paths,
        output=manifest_path,
        universe="diagnostic",
        bundle_root=bundle_root,
    )
    if manifest["inclusion_status"] != "included":
        raise ValueError(
            "repaired evidence manifest was excluded: "
            + ", ".join(manifest["exclusion_reasons"])
        )
    analysis_dir = bundle_root / "analysis"
    build_analysis_bundle(manifest_path, output_dir=analysis_dir)
    gate_spec = (
        bundle_root
        / "provenance/configs/gates/coverstress_diagnostic_v1.yaml"
    )
    fidelity_path = (
        bundle_root
        / "provenance/configs/method_fidelity/coverstress_case_study_status.csv"
    )
    verified = set(fidelity_verified_methods(fidelity_path))
    verified.add("raps")
    gate_path = analysis_dir / "diagnostic_gate.json"
    gate = evaluate_gate(
        manifest_path,
        gate_spec=gate_spec,
        fidelity_verified_methods=verified,
        output=gate_path,
    )
    gate["evidence_manifest"] = "evidence_manifest.json"
    gate["gate_specification"] = (
        "provenance/configs/gates/coverstress_diagnostic_v1.yaml"
    )
    write_json(gate_path, gate)
    write_json(
        analysis_dir / "release_gate.json",
        {
            "schema_version": 1,
            "manifest_included": True,
            "expected_cells": CASE_STUDY_CELL_COUNT,
            "observed_cells": int(manifest["observed_cell_count"]),
            "scientific_gate_decision": gate["decision"],
            "scientific_gates": {
                name: gate[name]
                for name in (
                    "static_degradation",
                    "predictor_interaction",
                    "non_oracle_signal",
                    "traceability",
                )
            },
            "technical_release_gate": "pending_cross_workspace_comparison",
        },
    )
    index_path = _write_bundle_index(bundle_root)
    return CaseStudyArtifacts(
        workspace_root=root,
        result_root=result_root,
        portable_bundle=bundle_root,
        evidence_manifest=manifest_path,
        gate_report=gate_path,
        analysis_dir=analysis_dir,
        bundle_index=index_path,
    )


def reproduce_case_study(
    workspace_root: str | Path,
    *,
    cifar10c_archive: str | Path | None = None,
    cifar10_archive: str | Path | None = None,
    folktables_snapshot_root: str | Path | None = None,
    device: str = "cpu",
    batch_size: int = 128,
    plan_only: bool = False,
) -> CaseStudyArtifacts | Path:
    """Run the public case study without requiring a source checkout."""

    root = Path(workspace_root).expanduser().resolve()
    ensure_dir(root)
    audit_root = root / "audit/coverstress_case_study"
    if plan_only:
        if audit_root.exists():
            raise FileExistsError(f"refusing to overwrite audit output: {audit_root}")
        ensure_dir(audit_root)
        expected = audit_root / "diagnostic_expected_cells.csv"
        build_expected_cells().to_csv(expected, index=False)
        return expected

    protected = [
        root / "data",
        root / "results/coverstress_case_study",
        audit_root,
        root / "configs",
    ]
    existing = [path for path in protected if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing)
        )
    if cifar10c_archive is None:
        raise ValueError("--cifar10c-archive is required outside --plan-only")
    cifar10c_path = Path(cifar10c_archive).expanduser().resolve()
    cifar10_path = (
        None
        if cifar10_archive is None
        else Path(cifar10_archive).expanduser().resolve()
    )
    snapshot_root = (
        None
        if folktables_snapshot_root is None
        else Path(folktables_snapshot_root).expanduser().resolve()
    )
    _stage_resource_inputs(root)
    configurations = _runtime_configurations(root)
    folktables_paths = _stage_folktables(
        root / "data/raw/folktables",
        snapshot_root=snapshot_root,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _materialize_vision(
            root,
            cifar10c_archive=cifar10c_path,
            cifar10_archive=cifar10_path,
            device=device,
            batch_size=int(batch_size),
        )
    preparation_warning_rows = _warning_rows(
        caught,
        phase="vision_materialization",
    )
    forbidden = [row for row in preparation_warning_rows if row["forbidden"]]
    if forbidden:
        failed_audit = ensure_dir(root / "audit/coverstress_case_study")
        write_json(
            failed_audit / "materialization_warnings.json",
            preparation_warning_rows,
        )
        raise RuntimeError(
            f"vision materialization emitted {len(forbidden)} forbidden warning(s)"
        )
    return run_case_study(
        root,
        configurations=configurations,
        cifar10c_archive=cifar10c_path,
        cifar10_archive=cifar10_path,
        folktables_paths=folktables_paths,
        device=device,
        batch_size=int(batch_size),
        preparation_warning_rows=preparation_warning_rows,
    )
