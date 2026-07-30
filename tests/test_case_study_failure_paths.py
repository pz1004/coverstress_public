from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import pandas as pd
import pytest

import coverstress.workflows.case_study as case_study


def _minimal_config(*, methods: list[str], seeds: list[int]) -> dict:
    return {
        "methods": methods,
        "seeds": seeds,
        "rhos": [0.0],
        "base_model_ids": ["model"],
        "dataset": "fixture",
        "shift": "covariate",
        "n_cal": 500,
        "alpha": 0.1,
    }


def test_resource_and_staging_helpers_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingResource:
        def is_file(self) -> bool:
            return False

    monkeypatch.setattr(case_study, "_resource", lambda relative: MissingResource())
    with pytest.raises(FileNotFoundError, match="resource is missing"):
        case_study._resource_bytes("missing.yaml")

    monkeypatch.setattr(case_study, "_resource_bytes", lambda relative: b"- not-a-mapping\n")
    with pytest.raises(ValueError, match="must contain a mapping"):
        case_study._resource_yaml("invalid.yaml")

    target = tmp_path / "existing"
    target.write_bytes(b"x")
    with pytest.raises(FileExistsError, match="refusing to overwrite staged"):
        case_study._write_new(target, b"y")

    payload = tmp_path / "payload"
    payload.write_bytes(b"content")
    assert case_study._md5(payload) == "9a0364b9e99bb480dd25e1f0284c8555"


def test_expected_cell_declaration_rejects_wrong_count_and_duplicates() -> None:
    with pytest.raises(ValueError, match="declares 1 cells"):
        case_study.build_expected_cells(
            [("one.yaml", _minimal_config(methods=["split"], seeds=[0]))]
        )
    duplicate = _minimal_config(
        methods=["split", "split"],
        seeds=list(range(case_study.CASE_STUDY_CELL_COUNT // 2)),
    )
    with pytest.raises(ValueError, match="duplicate scientific cells"):
        case_study.build_expected_cells([("duplicate.yaml", duplicate)])


def test_runtime_configuration_rejects_nonmapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path
    config_root = root / "configs/case_study"
    config_root.mkdir(parents=True)
    monkeypatch.setattr(case_study, "CONFIG_NAMES", ("invalid.yaml",))
    (config_root / "invalid.yaml").write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="runtime config must contain a mapping"):
        case_study._runtime_configurations(root)


def test_folktables_snapshot_guards_and_download_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "destination"
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    with pytest.raises(FileNotFoundError, match="snapshot is missing"):
        case_study._stage_folktables(destination, snapshot_root=snapshot)

    for name in case_study.FOLKTABLES_FILES:
        (snapshot / name).write_bytes(b"fixture")
    (destination / case_study.FOLKTABLES_FILES[0]).parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    (destination / case_study.FOLKTABLES_FILES[0]).write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        case_study._stage_folktables(destination, snapshot_root=snapshot)

    class FakeDataSource:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_data(self, *, states, download):
            assert download
            return pd.DataFrame({"state": states, "value": [1]})

    monkeypatch.setitem(
        sys.modules,
        "folktables",
        types.SimpleNamespace(ACSDataSource=FakeDataSource),
    )
    downloaded = case_study._stage_folktables(
        tmp_path / "downloaded",
        snapshot_root=None,
    )
    assert [path.name for path in downloaded] == list(case_study.FOLKTABLES_FILES)
    assert all(path.is_file() for path in downloaded)


def test_cifar_archive_staging_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "torchvision"
    case_study._stage_cifar10_archive(None, destination)
    with pytest.raises(FileNotFoundError, match="archive is missing"):
        case_study._stage_cifar10_archive(tmp_path / "missing", destination)
    archive = tmp_path / "archive.tar.gz"
    archive.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="official torchvision MD5"):
        case_study._stage_cifar10_archive(archive, destination)
    monkeypatch.setattr(case_study, "_md5", lambda path: case_study.CIFAR10_ARCHIVE_MD5)
    case_study._stage_cifar10_archive(archive, destination)
    target = destination / "cifar-10-python.tar.gz"
    assert target.is_file()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        case_study._stage_cifar10_archive(archive, destination)


def test_materialization_and_working_directory_guards(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="CIFAR-10-C archive is missing"):
        case_study._materialize_vision(
            tmp_path,
            cifar10c_archive=tmp_path / "missing.tar",
            cifar10_archive=None,
            device="cpu",
            batch_size=1,
        )
    before = Path.cwd()
    with case_study._working_directory(tmp_path):
        assert Path.cwd() == tmp_path
    assert Path.cwd() == before


def test_installed_provenance_and_environment_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_distribution = types.SimpleNamespace(files=(), version="0.2.0")
    monkeypatch.setattr(
        case_study.metadata,
        "distribution",
        lambda name: fake_distribution,
    )
    with pytest.raises(ValueError, match="contains no auditable files"):
        case_study._installed_package_provenance()

    original_import = __import__

    def import_without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("fixture")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_torch)
    payload = case_study._environment_fingerprint("cpu", 8)
    assert payload["torch"] == {"available": False}


def test_provenance_copy_rejects_duplicate_external_identity(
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
        "data/processed/vision/cifar10c",
    ):
        (workspace / relative).mkdir(parents=True)
    left = tmp_path / "left" / "same.tar"
    right = tmp_path / "right" / "same.tar"
    left.parent.mkdir()
    right.parent.mkdir()
    left.write_bytes(b"left")
    right.write_bytes(b"right")
    monkeypatch.setattr(
        case_study,
        "_installed_package_provenance",
        lambda: {"schema_version": 1},
    )
    with pytest.raises(ValueError, match="duplicate portable input identity"):
        case_study._copy_provenance_inputs(
            workspace,
            bundle,
            cifar10c_archive=left,
            cifar10_archive=right,
            folktables_paths=[],
        )


def test_warning_classification_records_safe_and_forbidden_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.warn("ordinary fixture", UserWarning, stacklevel=2)
        warnings.warn(
            "probability normalization failure",
            RuntimeWarning,
            stacklevel=2,
        )
    rows = case_study._warning_rows(caught, phase="fixture")
    assert [row["forbidden"] for row in rows] == [False, True]
    assert all(row["phase"] == "fixture" for row in rows)


def test_run_case_study_rejects_existing_outputs(tmp_path: Path) -> None:
    (tmp_path / "results/coverstress_case_study").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        case_study.run_case_study(
            tmp_path,
            configurations=[],
            cifar10c_archive=tmp_path / "cifar.tar",
            cifar10_archive=None,
            folktables_paths=[],
            device="cpu",
            batch_size=1,
        )


def test_run_case_study_rejects_warnings_wrong_count_and_excluded_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_root = tmp_path / "configs/case_study"
    config_root.mkdir(parents=True)
    config = config_root / "fixture.yaml"
    config.write_text("dataset: fixture\n", encoding="utf-8")
    configurations = [("fixture.yaml", {"dataset": "fixture"})]
    monkeypatch.setattr(
        case_study,
        "_environment_fingerprint",
        lambda device, batch_size: {"device": device, "batch_size": batch_size},
    )
    monkeypatch.setattr(
        case_study,
        "run_group",
        lambda path, output: [object()] * case_study.CASE_STUDY_CELL_COUNT,
    )
    with pytest.raises(RuntimeError, match="forbidden numerical warning"):
        case_study.run_case_study(
            tmp_path,
            configurations=configurations,
            cifar10c_archive=tmp_path / "cifar.tar",
            cifar10_archive=None,
            folktables_paths=[],
            device="cpu",
            batch_size=1,
            preparation_warning_rows=[{"forbidden": True}],
        )

    second = tmp_path / "wrong-count"
    (second / "configs/case_study").mkdir(parents=True)
    (second / "configs/case_study/fixture.yaml").write_text(
        "dataset: fixture\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(case_study, "run_group", lambda path, output: [])
    with pytest.raises(ValueError, match="wrote 0 records"):
        case_study.run_case_study(
            second,
            configurations=configurations,
            cifar10c_archive=tmp_path / "cifar.tar",
            cifar10_archive=None,
            folktables_paths=[],
            device="cpu",
            batch_size=1,
        )

    third = tmp_path / "excluded"
    (third / "configs/case_study").mkdir(parents=True)
    (third / "configs/case_study/fixture.yaml").write_text(
        "dataset: fixture\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        case_study,
        "run_group",
        lambda path, output: [object()] * case_study.CASE_STUDY_CELL_COUNT,
    )
    monkeypatch.setattr(
        case_study,
        "build_expected_cells",
        lambda configurations: pd.DataFrame([{"method": "fixture"}]),
    )
    monkeypatch.setattr(case_study, "_copy_provenance_inputs", lambda *a, **k: [])
    monkeypatch.setattr(
        case_study,
        "build_evidence_manifest",
        lambda **kwargs: {
            "inclusion_status": "excluded",
            "exclusion_reasons": ["fixture"],
        },
    )
    with pytest.raises(ValueError, match="manifest was excluded"):
        case_study.run_case_study(
            third,
            configurations=configurations,
            cifar10c_archive=tmp_path / "cifar.tar",
            cifar10_archive=None,
            folktables_paths=[],
            device="cpu",
            batch_size=1,
        )


def test_reproduce_case_study_guards_and_materialization_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = tmp_path / "existing"
    (existing / "data").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="refusing to overwrite existing"):
        case_study.reproduce_case_study(
            existing,
            cifar10c_archive=tmp_path / "archive.tar",
        )

    missing_archive = tmp_path / "missing-archive"
    with pytest.raises(ValueError, match="cifar10c-archive is required"):
        case_study.reproduce_case_study(missing_archive)

    warning_root = tmp_path / "warning"
    archive = tmp_path / "archive.tar"
    archive.write_bytes(b"fixture")
    monkeypatch.setattr(case_study, "_stage_resource_inputs", lambda root: [])
    monkeypatch.setattr(case_study, "_runtime_configurations", lambda root: [])
    monkeypatch.setattr(case_study, "_stage_folktables", lambda *a, **k: [])

    def warn(*args, **kwargs):
        warnings.warn("probability failure", RuntimeWarning, stacklevel=2)

    monkeypatch.setattr(case_study, "_materialize_vision", warn)
    with pytest.raises(RuntimeError, match="materialization emitted 1 forbidden"):
        case_study.reproduce_case_study(
            warning_root,
            cifar10c_archive=archive,
        )
    assert (
        warning_root
        / "audit/coverstress_case_study/materialization_warnings.json"
    ).is_file()
