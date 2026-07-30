from __future__ import annotations

import json
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml

import coverstress.workflows.case_study as case_study


def test_stage_resources_and_rewrite_runtime_configurations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        case_study,
        "CONFIG_NAMES",
        ("folktables.yaml", "vision.yaml"),
    )
    monkeypatch.setattr(case_study, "SPLIT_RESOURCE_NAMES", ("fixture.npz",))
    resources = {
        "case_study/experiments/folktables.yaml": yaml.safe_dump(
            {
                "dataset": "folktables",
                "source_path": "/snapshot/ca.csv.gz",
                "target_path": "/snapshot/mi.csv.gz",
                "source_split_manifest": "/splits/source.npz",
                "target_split_manifest": "/splits/target.npz",
            }
        ).encode(),
        "case_study/experiments/vision.yaml": yaml.safe_dump(
            {
                "dataset": "cifar10c",
                "base_model_ids": ["vision_resnet50"],
                "rho": 5,
            }
        ).encode(),
    }
    monkeypatch.setattr(
        case_study,
        "_resource_bytes",
        lambda relative: resources.get(relative, relative.encode()),
    )

    staged = case_study._stage_resource_inputs(tmp_path)
    assert len(staged) == 8
    assert all(path.is_file() for path in staged)

    configurations = dict(case_study._runtime_configurations(tmp_path))
    folktables = configurations["folktables.yaml"]
    assert folktables["source_path"] == "data/raw/folktables/ca.csv.gz"
    assert folktables["target_path"] == "data/raw/folktables/mi.csv.gz"
    assert folktables["source_split_manifest"] == "configs/splits/source.npz"
    assert folktables["target_split_manifest"] == "configs/splits/target.npz"
    vision = configurations["vision.yaml"]
    assert vision["source_cache"].endswith("vision_resnet50/train.npz")
    assert vision["target_cache"].endswith("vision_resnet50/severity_5.npz")
    assert vision["source_split_manifest"].endswith("cifar10c_source_train_vision_resnet50.npz")
    assert vision["target_split_manifest"].endswith("cifar10c_severity_5.npz")


def test_stage_folktables_from_snapshot(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for index, name in enumerate(case_study.FOLKTABLES_FILES):
        (snapshot / name).write_bytes(f"fixture-{index}".encode())

    outputs = case_study._stage_folktables(
        tmp_path / "destination",
        snapshot_root=snapshot,
    )

    assert [path.name for path in outputs] == list(case_study.FOLKTABLES_FILES)
    assert [path.read_bytes() for path in outputs] == [b"fixture-0", b"fixture-1"]


def test_materialize_vision_dispatches_predeclared_models_and_severities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive = tmp_path / "cifar10c.tar"
    archive.write_bytes(b"fixture")
    clean_archive = tmp_path / "cifar10.tar.gz"
    clean_archive.write_bytes(b"clean")
    staged_archives: list[tuple[Path | None, Path]] = []
    source_calls: list[dict] = []
    target_calls: list[dict] = []
    monkeypatch.setattr(
        case_study,
        "RESOLVED_WEIGHTS",
        {"vision_fixture": "FIXTURE_WEIGHTS"},
    )
    monkeypatch.setattr(
        case_study,
        "_stage_cifar10_archive",
        lambda source, root: staged_archives.append((source, root)),
    )
    monkeypatch.setattr(
        case_study,
        "materialize_cifar10_training_source",
        lambda **kwargs: source_calls.append(kwargs),
    )
    monkeypatch.setattr(
        case_study,
        "materialize_cifar10c_bundle",
        lambda **kwargs: target_calls.append(kwargs),
    )

    case_study._materialize_vision(
        tmp_path / "workspace",
        cifar10c_archive=archive,
        cifar10_archive=clean_archive,
        device="cpu",
        batch_size=4,
    )

    assert staged_archives == [
        (
            clean_archive,
            tmp_path / "workspace/data/raw/torchvision",
        )
    ]
    assert len(source_calls) == 1
    assert source_calls[0]["base_model_id"] == "vision_fixture"
    assert source_calls[0]["weights"] == "FIXTURE_WEIGHTS"
    assert source_calls[0]["batch_size"] == 4
    assert [call["severity"] for call in target_calls] == [0, 5]
    assert all(call["archive"] == archive for call in target_calls)


def test_installed_provenance_and_torch_environment_success_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package_file = tmp_path / "coverstress/module.py"
    package_file.parent.mkdir()
    package_file.write_bytes(b"print('fixture')\n")
    unrelated = tmp_path / "other.txt"
    unrelated.write_bytes(b"unrelated")
    skipped_suffix = tmp_path / "coverstress/readme.md"
    skipped_suffix.write_bytes(b"skip")
    distribution = types.SimpleNamespace(
        files=(
            Path("coverstress/module.py"),
            Path("other.txt"),
            Path("coverstress/readme.md"),
            Path("coverstress/missing.py"),
        ),
        version="0.2.0",
        locate_file=lambda entry: tmp_path / entry,
    )
    monkeypatch.setattr(
        case_study.metadata,
        "distribution",
        lambda name: distribution,
    )

    provenance = case_study._installed_package_provenance()
    assert provenance["version"] == "0.2.0"
    assert list(provenance["file_hashes"]) == ["coverstress/module.py"]
    assert len(provenance["combined_checksum"]) == 64

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            get_device_name=lambda index: "unused",
        ),
        are_deterministic_algorithms_enabled=lambda: True,
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    environment = case_study._environment_fingerprint("cpu", 4)
    assert environment["torch"] == {
        "cuda_available": False,
        "cuda_device": None,
        "deterministic_algorithms": True,
    }


def test_copy_portable_inputs_and_write_bundle_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    bundle = tmp_path / "bundle"
    for relative in (
        "configs/case_study",
        "configs/gates",
        "configs/method_fidelity",
        "configs/validation",
        "configs/splits",
    ):
        path = workspace / relative / "fixture.txt"
        path.parent.mkdir(parents=True)
        path.write_text(relative, encoding="utf-8")
    cache = workspace / "data/processed/vision/cifar10c/model/train.npz"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"cache")
    folktables = workspace / "data/raw/folktables/ca.csv.gz"
    folktables.parent.mkdir(parents=True)
    folktables.write_bytes(b"folktables")
    cifar10c = tmp_path / "cifar10c.tar"
    cifar10c.write_bytes(b"cifar10c")
    cifar10 = tmp_path / "cifar10.tar.gz"
    cifar10.write_bytes(b"cifar10")
    monkeypatch.setattr(
        case_study,
        "_installed_package_provenance",
        lambda: {"schema_version": 1, "version": "0.2.0"},
    )

    sources = case_study._copy_provenance_inputs(
        workspace,
        bundle,
        cifar10c_archive=cifar10c,
        cifar10_archive=cifar10,
        folktables_paths=[folktables],
    )

    assert len(sources) == 7
    checksum_path = bundle / "provenance/input_checksums.json"
    checksums = json.loads(checksum_path.read_text(encoding="utf-8"))["files"]
    assert set(checksums) == {
        "external/cifar10c.tar",
        "external/cifar10.tar.gz",
        "data/raw/folktables/ca.csv.gz",
        "data/processed/vision/cifar10c/model/train.npz",
    }
    index_path = case_study._write_bundle_index(bundle)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index["path_mode"] == "bundle_relative"
    assert "bundle_index.json" not in index["file_hashes"]
    assert "provenance/installed_package.json" in index["file_hashes"]


def test_run_case_study_success_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_root = tmp_path / "configs/case_study"
    config_root.mkdir(parents=True)
    (config_root / "fixture.yaml").write_text("dataset: fixture\n", encoding="utf-8")
    configurations = [("fixture.yaml", {"dataset": "fixture"})]
    monkeypatch.setattr(
        case_study,
        "_environment_fingerprint",
        lambda device, batch_size: {"device": device, "batch_size": batch_size},
    )

    def fake_run_group(path: Path, output: Path) -> list[object]:
        (output / "record.json").write_text('{"fixture": true}\n', encoding="utf-8")
        return [object()] * case_study.CASE_STUDY_CELL_COUNT

    monkeypatch.setattr(case_study, "run_group", fake_run_group)
    monkeypatch.setattr(
        case_study,
        "build_expected_cells",
        lambda configurations: pd.DataFrame([{"method": "fixture"}]),
    )
    monkeypatch.setattr(case_study, "_copy_provenance_inputs", lambda *a, **k: [])

    def fake_manifest(**kwargs) -> dict:
        case_study.write_json(
            kwargs["output"],
            {"inclusion_status": "included", "observed_cell_count": 480},
        )
        return {"inclusion_status": "included", "observed_cell_count": 480}

    monkeypatch.setattr(case_study, "build_evidence_manifest", fake_manifest)

    def fake_analysis(manifest_path: Path, *, output_dir: Path) -> None:
        output_dir.mkdir(parents=True)

    monkeypatch.setattr(case_study, "build_analysis_bundle", fake_analysis)
    monkeypatch.setattr(
        case_study,
        "fidelity_verified_methods",
        lambda path: ["split"],
    )
    monkeypatch.setattr(
        case_study,
        "evaluate_gate",
        lambda *args, **kwargs: {
            "decision": "stop_before_confirmatory_run",
            "static_degradation": {"pass": True},
            "predictor_interaction": {"pass": True},
            "non_oracle_signal": {"pass": True},
            "traceability": {"pass": True},
        },
    )

    artifacts = case_study.run_case_study(
        tmp_path,
        configurations=configurations,
        cifar10c_archive=tmp_path / "cifar10c.tar",
        cifar10_archive=None,
        folktables_paths=[],
        device="cpu",
        batch_size=4,
    )

    assert artifacts.workspace_root == tmp_path
    assert (artifacts.portable_bundle / "records/record.json").is_file()
    assert artifacts.evidence_manifest.is_file()
    assert artifacts.gate_report.is_file()
    assert artifacts.bundle_index.is_file()
    release_gate = json.loads(
        (artifacts.analysis_dir / "release_gate.json").read_text(encoding="utf-8")
    )
    assert release_gate["observed_cells"] == case_study.CASE_STUDY_CELL_COUNT
    assert release_gate["technical_release_gate"] == ("pending_cross_workspace_comparison")


def test_reproduce_case_study_successful_orchestration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cifar10c = tmp_path / "inputs/cifar10c.tar"
    cifar10 = tmp_path / "inputs/cifar10.tar.gz"
    snapshot = tmp_path / "inputs/folktables"
    cifar10c.parent.mkdir()
    cifar10c.write_bytes(b"cifar10c")
    cifar10.write_bytes(b"cifar10")
    snapshot.mkdir()
    workspace = tmp_path / "workspace"
    calls: dict[str, object] = {}
    configurations = [("fixture.yaml", {"dataset": "fixture"})]
    folktables_paths = [snapshot / "ca.csv.gz"]
    monkeypatch.setattr(
        case_study,
        "_stage_resource_inputs",
        lambda root: calls.setdefault("staged", root),
    )
    monkeypatch.setattr(
        case_study,
        "_runtime_configurations",
        lambda root: configurations,
    )
    monkeypatch.setattr(
        case_study,
        "_stage_folktables",
        lambda destination, *, snapshot_root: folktables_paths,
    )
    monkeypatch.setattr(
        case_study,
        "_materialize_vision",
        lambda root, **kwargs: calls.setdefault("materialized", (root, kwargs)),
    )
    sentinel = object()

    def fake_run(root: Path, **kwargs):
        calls["run"] = (root, kwargs)
        return sentinel

    monkeypatch.setattr(case_study, "run_case_study", fake_run)

    output = case_study.reproduce_case_study(
        workspace,
        cifar10c_archive=cifar10c,
        cifar10_archive=cifar10,
        folktables_snapshot_root=snapshot,
        device="cpu",
        batch_size=4,
    )

    assert output is sentinel
    run_root, run_kwargs = calls["run"]
    assert run_root == workspace
    assert run_kwargs["configurations"] == configurations
    assert run_kwargs["cifar10c_archive"] == cifar10c
    assert run_kwargs["cifar10_archive"] == cifar10
    assert run_kwargs["folktables_paths"] == folktables_paths
    assert run_kwargs["preparation_warning_rows"] == []
