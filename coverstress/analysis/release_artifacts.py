"""Release-readiness artifact builders."""

from __future__ import annotations

import hashlib
import json
import platform
import shlex
import socket
import subprocess
import sys
import tarfile
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.harness.guards import assert_required_result_fields
from coverstress.utils import ensure_dir, read_json

CORE_POSITIVE_CONTROL_CHECK_IDS = (
    "rho0_split_nominal_gap",
    "rho0_c2st_near_null",
    "oracle_weighting_improves_abs_gap",
)

TEMPORAL_POSITIVE_CONTROL_CHECK_IDS = (
    "temporal_rho0_split_nominal_gap",
    "temporal_concept_drift_aci_coverage",
    "temporal_concept_drift_aci_wider_than_split",
)

REQUIRED_POSITIVE_CONTROL_CHECK_IDS = (
    *CORE_POSITIVE_CONTROL_CHECK_IDS,
    *TEMPORAL_POSITIVE_CONTROL_CHECK_IDS,
)

PILOT_COMPUTE_REQUIRED_TIERS = ("synthetic", "tabular", "vision", "temporal")

RELATED_WORK_SWEEP_DATE = "2026-06-17"

CLEAN_REBUILD_DEFAULT_COMMANDS = (
    "conda run -n des_knn ruff check coverstress tests scripts",
    "conda run -n des_knn python -m compileall coverstress scripts tests",
    "conda run -n des_knn python -m pytest -q",
    "conda run -n des_knn python scripts/download_datasets.py --list",
    (
        "conda run -n des_knn python -m coverstress.cli package-build "
        "--output package_build_report.md --build-dir build/package_audit "
        "--run-checks --timeout-s 1800"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli manifest-audit "
        "--output tables/p10_manifest_audit_smoke.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli split-audit "
        "--splits configs/splits --splits coverstress/datasets/splits "
        "--output tables/p10_split_audit_smoke.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli environment-audit "
        "--output tables/p10_environment_audit_current.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli result-provenance "
        "--results results --output tables/p10_result_record_provenance_current.csv "
        "--assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli adapter-parity "
        "--output tables/p10_adapter_parity_smoke.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli method-numerical-reproduction "
        "--output tables/p10_method_numerical_reproduction_current.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli method-source-audit "
        "--adapter-parity tables/p10_adapter_parity_smoke.csv "
        "--numeric-evidence tables/p10_method_numerical_reproduction_current.csv "
        "--output tables/p10_method_source_audit_current.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli method-headline-audit "
        "--method-source-audit tables/p10_method_source_audit_current.csv "
        "--output tables/p10_method_headline_reproduction_current.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli related-work "
        f"--output related_work.md --sweep-date {RELATED_WORK_SWEEP_DATE}"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli current-artifacts "
        "--results results --manifest-output tables/p10_current_artifacts_manifest.csv"
    ),
    (
        "conda run -n des_knn python -W error::UserWarning -m coverstress.cli render-figures "
        "--figure2-data figures/p10_figure2_current.csv "
        "--figure4-data figures/p10_figure4_current.csv "
        "--figure5-data figures/p10_figure5_current.csv "
        "--output-dir figures/rendered --formats png,pdf,svg --stem-suffix current"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli reproducibility-statement "
        "--output reproducibility_statement.md"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli clean-machine-availability "
        "--output clean_machine_availability.md --run-checks --timeout-s 10"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli release-bundle "
        "--manifest-output tables/p10_release_bundle_manifest.csv "
        "--summary-output release_bundle.md --create-archive"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli clean-machine-source-manifest "
        "--output tables/p10_clean_machine_source_manifest.csv "
        "--summary-output clean_machine_source_manifest.md "
        "--release-bundle-manifest tables/p10_release_bundle_manifest.csv"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli clean-machine-handoff "
        "--output clean_machine_handoff.md"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli claim-gate "
        "--output tables/p10_claim_gate_current.csv"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli manuscript-claim-audit "
        "--draft coverstress_paper_draft.md --claim-gate tables/p10_claim_gate_current.csv "
        "--output tables/p10_manuscript_claim_audit_current.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli manuscript-summary "
        "--output manuscript_summary.md"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli claim-ledger "
        "--output tables/p10_claim_ledger_current.csv --assert-pass"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli implementation-checklist "
        "--output tables/p10_implementation_checklist_current.csv"
    ),
    (
        "conda run -n des_knn python -m coverstress.cli claim-gate "
        "--output tables/p10_claim_gate_current.csv"
    ),
)

CLEAN_REBUILD_OUTPUT_TAIL_CHARS = 600
DEFAULT_CLEAN_ENVIRONMENT_REBUILD_PATH = Path("clean_environment_rebuild.md")
DEFAULT_CLEAN_ENVIRONMENT_NAME = "coverstress_py312"
DEFAULT_CLEAN_MACHINE_HANDOFF_PATH = Path("clean_machine_handoff.md")
DEFAULT_CLEAN_MACHINE_SOURCE_MANIFEST_PATH = Path(
    "tables/p10_clean_machine_source_manifest.csv"
)
DEFAULT_CLEAN_MACHINE_SOURCE_SUMMARY_PATH = Path("clean_machine_source_manifest.md")
DEFAULT_CLEAN_MACHINE_AVAILABILITY_PATH = Path("clean_machine_availability.md")
DEFAULT_CLEAN_MACHINE_EVIDENCE_PATH = Path("clean_machine_evidence.md")
DEFAULT_CLEAN_MACHINE_EVIDENCE_CSV_PATH = Path(
    "tables/p10_clean_machine_evidence_current.csv"
)
DEFAULT_RELEASE_BUNDLE_MANIFEST_PATH = Path("tables/p10_release_bundle_manifest.csv")
DEFAULT_RELEASE_BUNDLE_SUMMARY_PATH = Path("release_bundle.md")
DEFAULT_RELEASE_BUNDLE_ARCHIVE_PATH = Path("build/release/coverstress_release_bundle.tar.gz")
DEFAULT_PACKAGE_BUILD_REPORT_PATH = Path("package_build_report.md")
DEFAULT_PACKAGE_BUILD_DIR = Path("build/package_audit")
DEFAULT_CLEAN_MACHINE_SOURCE_PATHS = (
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "environment.lock.yml",
    "coverstress_implementation_plan.md",
    "coverstress_paper_draft.md",
    "coverstress",
    "configs",
    "scripts",
    "tests",
    "tables",
    "figures",
    "results",
    "clean_rebuild.md",
    "clean_environment_rebuild.md",
    "clean_machine_availability.md",
    "clean_machine_handoff.md",
    "clean_machine_evidence.md",
    "package_build_report.md",
    "reproducibility_statement.md",
    "related_work.md",
    "manuscript_summary.md",
)
DEFAULT_CLEAN_MACHINE_ARTIFACT_PATHS = frozenset({"tables", "figures", "results"})
DEFAULT_RELEASE_BUNDLE_PATHS = tuple(
    path for path in DEFAULT_CLEAN_MACHINE_SOURCE_PATHS if path != "release_bundle.md"
)
DEFAULT_RELEASE_BUNDLE_EXCLUDED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".vscode",
        "__pycache__",
        "build",
        "dist",
    }
)
DEFAULT_RELEASE_BUNDLE_EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})

CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS = (
    "command -v docker",
    "docker context ls",
    "docker version",
    "docker --context default version",
    "test -S /var/run/docker.sock",
    "systemctl is-active docker",
    "id",
    "getent group docker",
    "sudo -n true",
    "command -v podman",
    "podman version",
    "command -v lxc",
    "lxc version",
    "command -v incus",
    "incus version",
    "command -v bwrap",
    "bwrap --version",
    "command -v qemu-system-x86_64",
    "qemu-system-x86_64 --version",
    "command -v qemu-img",
    "qemu-img --version",
    "command -v ssh",
    "command -v rsync",
)

CLEAN_MACHINE_CONTAINER_RUNTIME_COMMANDS = frozenset(
    {
        "docker version",
        "docker --context default version",
        "podman version",
        "lxc version",
        "incus version",
    }
)

CLEAN_MACHINE_NAMESPACE_TOOL_COMMANDS = frozenset(
    {
        "command -v bwrap",
        "bwrap --version",
    }
)

CLEAN_MACHINE_VM_TOOL_COMMANDS = frozenset(
    {
        "command -v qemu-system-x86_64",
        "qemu-system-x86_64 --version",
        "command -v qemu-img",
        "qemu-img --version",
    }
)

CLEAN_MACHINE_REMOTE_HANDOFF_TOOL_COMMANDS = frozenset(
    {
        "command -v ssh",
        "command -v rsync",
    }
)

STATIONARY_TEMPORAL_POSITIVE_CONTROL_DATASETS = ("synthetic_temporal",)
CONCEPT_DRIFT_TEMPORAL_POSITIVE_CONTROL_DATASETS = ("synthetic_temporal", "ts_stream")


@dataclass(frozen=True)
class CleanRebuildCommandResult:
    """Observed local rebuild command outcome."""

    command: str
    exit_code: int
    duration_s: float
    stdout_tail: str = ""
    stderr_tail: str = ""
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@dataclass(frozen=True)
class PackageBuildInspection:
    """Metadata readback from a built package wheel."""

    wheel_path: str
    wheel_size_bytes: int
    metadata_name: str
    requires_python: str
    contains_package: bool
    contains_cli: bool

    @property
    def passed(self) -> bool:
        return (
            self.metadata_name == "coverstress"
            and self.requires_python == ">=3.12"
            and self.contains_package
            and self.contains_cli
            and self.wheel_size_bytes > 0
        )


@dataclass(frozen=True)
class CleanMachineEvidenceCheck:
    """One read-only check over artifacts returned by a clean-machine handoff."""

    check_id: str
    path: str
    passed: bool
    status: str
    reason: str
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "path": self.path,
            "passed": self.passed,
            "status": self.status,
            "reason": self.reason,
            "evidence": self.evidence,
        }


def _git_output(args: Sequence[str], *, cwd: Path) -> list[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        return []
    return [line for line in completed.stdout.splitlines() if line.strip()]


def _git_available(root: Path) -> bool:
    completed = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
    )
    return completed.returncode == 0 and completed.stdout.strip() == "true"


def _count_files(path: Path, *, max_files: int) -> tuple[int, bool]:
    if not path.exists():
        return 0, False
    if path.is_file():
        return 1, False
    count = 0
    for child in path.rglob("*"):
        if child.is_file():
            count += 1
            if count >= max_files:
                return count, True
    return count, False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_machine_path_role(rel: str) -> tuple[str, str]:
    path_role = (
        "release_artifact"
        if rel in DEFAULT_CLEAN_MACHINE_ARTIFACT_PATHS
        else "source"
    )
    delivery_requirement = (
        "git_or_external_archive"
        if path_role == "release_artifact"
        else "git_tracked"
    )
    return path_role, delivery_requirement


def _iter_bundle_files(path: Path, *, max_files: int) -> tuple[list[Path], bool]:
    if not path.exists():
        return [], False
    if path.is_file():
        return [path], False
    files: list[Path] = []
    for child in path.rglob("*"):
        excluded_part = any(
            part in DEFAULT_RELEASE_BUNDLE_EXCLUDED_PARTS or part.endswith(".egg-info")
            for part in child.parts
        )
        excluded_suffix = child.suffix in DEFAULT_RELEASE_BUNDLE_EXCLUDED_SUFFIXES
        if child.is_file() and not excluded_part and not excluded_suffix:
            files.append(child)
            if len(files) >= max_files:
                return files, True
    return files, False


def build_release_bundle_manifest(
    output: str | Path = DEFAULT_RELEASE_BUNDLE_MANIFEST_PATH,
    *,
    summary_output: str | Path | None = DEFAULT_RELEASE_BUNDLE_SUMMARY_PATH,
    archive_output: str | Path | None = DEFAULT_RELEASE_BUNDLE_ARCHIVE_PATH,
    root: str | Path = ".",
    include_paths: Sequence[str] | None = None,
    max_files_per_path: int = 500_000,
    create_archive: bool = False,
) -> tuple[Path, Path | None, Path | None]:
    """Write a release bundle inventory and optionally create a tar.gz archive.

    This is packaging evidence for handoff, not clean-machine certification. A
    passing manifest says the requested paths exist and can be bundled; it does
    not prove that a fresh host rebuilt the artifacts.
    """

    repo_root = Path(root)
    target = Path(output)
    ensure_dir(target.parent)
    path_list = tuple(include_paths or DEFAULT_RELEASE_BUNDLE_PATHS)
    archive_path = Path(archive_output) if archive_output is not None else None
    generated_output_paths = {
        (repo_root / path if not path.is_absolute() else path).resolve()
        for path in (
            target,
            Path(summary_output) if summary_output is not None else None,
            archive_path,
        )
        if path is not None
    }
    archive_members: list[tuple[Path, str]] = []
    rows: list[dict[str, Any]] = []
    seen_arc_names: set[str] = set()
    for raw_path in path_list:
        rel = raw_path.strip()
        path = repo_root / rel
        path_role, delivery_requirement = _clean_machine_path_role(rel)
        exists = path.exists()
        kind = "missing"
        if exists:
            kind = "directory" if path.is_dir() else "file"
        files, file_count_capped = _iter_bundle_files(
            path,
            max_files=max_files_per_path,
        )
        files = [file for file in files if file.resolve() not in generated_output_paths]
        total_size_bytes = sum(file.stat().st_size for file in files)
        duplicate_members = 0
        for file in files:
            arc_name = file.relative_to(repo_root).as_posix()
            if arc_name in seen_arc_names:
                duplicate_members += 1
                continue
            seen_arc_names.add(arc_name)
            archive_members.append((file, arc_name))
        if not exists:
            status = "fail"
            reason = "path_missing"
        elif file_count_capped:
            status = "fail"
            reason = "file_count_capped"
        elif not files:
            status = "fail"
            reason = "path_has_no_files"
        elif duplicate_members:
            status = "fail"
            reason = "duplicate_archive_members"
        else:
            status = "pass"
            reason = "included"
        rows.append(
            {
                "path": rel,
                "path_role": path_role,
                "delivery_requirement": delivery_requirement,
                "exists": bool(exists),
                "kind": kind,
                "file_count": len(files),
                "file_count_capped": bool(file_count_capped),
                "total_size_bytes": total_size_bytes,
                "status": status,
                "reason": reason,
            }
        )

    created_archive: Path | None = None
    archive_size_bytes = 0
    archive_sha256 = ""
    if create_archive:
        if archive_path is None:
            raise ValueError("archive_output is required when create_archive=True")
        failures = [row for row in rows if row["status"] != "pass"]
        if failures:
            details = "; ".join(f"{row['path']}:{row['reason']}" for row in failures)
            raise ValueError(f"cannot create release bundle with failing paths: {details}")
        ensure_dir(archive_path.parent)
        with tarfile.open(archive_path, mode="w:gz") as archive:
            for file, arc_name in archive_members:
                archive.add(file, arcname=arc_name, recursive=False)
        created_archive = archive_path
        archive_size_bytes = archive_path.stat().st_size
        archive_sha256 = _sha256_file(archive_path)
    archive_path_text = created_archive.as_posix() if created_archive else ""
    for row in rows:
        row["archive_created"] = bool(created_archive)
        row["archive_path"] = archive_path_text
        row["archive_size_bytes"] = archive_size_bytes
        row["archive_sha256"] = archive_sha256

    pd.DataFrame(rows).to_csv(target, index=False)

    summary_path: Path | None = None
    if summary_output is not None:
        summary_path = Path(summary_output)
        ensure_dir(summary_path.parent)
        pass_count = sum(1 for row in rows if row["status"] == "pass")
        file_count = sum(int(row["file_count"]) for row in rows)
        total_size = sum(int(row["total_size_bytes"]) for row in rows)
        status = "pass" if pass_count == len(rows) else "fail"
        lines = [
            "# Release Bundle Manifest",
            "",
            f"Status: {status}",
            f"Manifest artifact: `{target.as_posix()}`",
            "Archive artifact: "
            f"`{created_archive.as_posix() if created_archive else 'not_created'}`",
            f"Archive size bytes: {archive_size_bytes}",
            f"Archive sha256: {archive_sha256 or 'not_created'}",
            f"Required paths: {len(rows)}",
            f"Passing paths: {pass_count}/{len(rows)}",
            f"Bundled file count: {file_count}",
            f"Bundled size bytes: {total_size}",
            "",
            "## Purpose",
            "",
            "This manifest inventories the source, report, result, table, and figure "
            "paths needed to hand off the current workspace state. It is supporting "
            "packaging evidence only; it does not certify a clean-machine rebuild.",
            "",
            "## Path Summary",
            "",
        ]
        for row in rows:
            lines.append(
                "- `{path}`: {status} ({reason}; role={path_role}; "
                "delivery={delivery_requirement}; files={file_count}; "
                "bytes={total_size_bytes})".format(**row)
            )
        lines.extend(
            [
                "",
                "## Boundary",
                "",
                "- `Status: pass` means the requested paths were present and packageable.",
                "- Full-submission readiness still requires `clean_rebuild.md` with "
                "`Status: pass`, `Clean machine verified: true`, "
                "`Verification scope: clean-machine`, and host run metadata from a real "
                "clean host.",
                "- Large licensed raw data under `data/raw/` is not included by default; "
                "the clean host must provision licensed data through the documented paths.",
            ]
        )
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return target, summary_path, created_archive


def assert_release_bundle_manifest_pass(path: str | Path) -> None:
    """Raise when the release bundle manifest has failing rows."""

    rows = pd.read_csv(path)
    if rows.empty:
        raise AssertionError("release bundle manifest is empty")
    required_columns = {"path", "status", "reason", "file_count"}
    missing_columns = sorted(required_columns.difference(rows.columns))
    if missing_columns:
        raise AssertionError(
            f"release bundle manifest missing columns: {','.join(missing_columns)}"
        )
    status = rows["status"].astype(str).str.lower()
    failed = rows[status != "pass"]
    if not failed.empty:
        details = "; ".join(
            f"{row.path}:{row.reason}" for row in failed.itertuples(index=False)
        )
        raise AssertionError(f"release bundle manifest has failing paths: {details}")


def assert_release_bundle_archive_ready(path: str | Path, *, root: str | Path = ".") -> None:
    """Raise when the release bundle manifest lacks a usable matching archive."""

    target = Path(path)
    assert_release_bundle_manifest_pass(target)
    frame = pd.read_csv(target)
    if not _release_bundle_archive_ready(frame, root=Path(root), manifest_path=target):
        raise AssertionError("release bundle archive is not ready")


def _archive_name_for(path: Path, *, root: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def _release_bundle_archive_ready(
    frame: pd.DataFrame,
    *,
    root: Path,
    manifest_path: Path | None = None,
) -> bool:
    required_columns = {
        "archive_created",
        "archive_path",
        "archive_size_bytes",
        "archive_sha256",
        "file_count",
    }
    if not required_columns.issubset(frame.columns):
        return False
    archive_created = frame["archive_created"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    if not archive_created.all():
        return False
    archive_paths = [
        str(value).strip()
        for value in frame["archive_path"].dropna().unique()
        if str(value).strip()
    ]
    if not archive_paths:
        return False
    archive_path = Path(archive_paths[0])
    if not archive_path.is_absolute():
        archive_path = root / archive_path
    sizes = pd.to_numeric(frame["archive_size_bytes"], errors="coerce")
    sha_values = {
        str(value).strip().lower()
        for value in frame["archive_sha256"].dropna().unique()
        if str(value).strip()
    }
    file_counts = pd.to_numeric(frame["file_count"], errors="coerce")
    if not archive_path.exists() or not archive_path.is_file():
        return False
    actual_size = archive_path.stat().st_size
    if not (actual_size > 0 and sizes.notna().all() and (sizes == actual_size).all()):
        return False
    if len(sha_values) != 1:
        return False
    if next(iter(sha_values)) != _sha256_file(archive_path):
        return False
    if file_counts.isna().any():
        return False
    generated_output_paths = [
        path
        for path in (
            manifest_path,
            root / DEFAULT_RELEASE_BUNDLE_SUMMARY_PATH,
            archive_path,
        )
        if path is not None
    ]
    generated_archive_names = {
        name
        for path in generated_output_paths
        for name in [_archive_name_for(path, root=root)]
        if name
    }
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            member_names = archive.getnames()
    except (tarfile.TarError, OSError):
        return False
    if generated_archive_names.intersection(member_names):
        return False
    return bool(
        len(member_names) == int(file_counts.sum())
    )


def build_clean_machine_source_manifest(
    output: str | Path = DEFAULT_CLEAN_MACHINE_SOURCE_MANIFEST_PATH,
    *,
    summary_output: str | Path | None = DEFAULT_CLEAN_MACHINE_SOURCE_SUMMARY_PATH,
    release_bundle_manifest: str | Path | None = DEFAULT_RELEASE_BUNDLE_MANIFEST_PATH,
    root: str | Path = ".",
    required_paths: Sequence[str] | None = None,
    max_files_per_path: int = 10_000,
) -> tuple[Path, Path | None]:
    """Write clone-readiness evidence for the clean-machine handoff.

    The report is deliberately conservative. A path is clone-ready only when it
    exists and every file under that required path is tracked by git. Generated
    release artifacts are labeled separately because some are intentionally
    git-ignored by the working policy, but they still need either git tracking or
    an external archive before a clean machine can reproduce the current state.
    """

    repo_root = Path(root)
    path_list = tuple(required_paths or DEFAULT_CLEAN_MACHINE_SOURCE_PATHS)
    target = Path(output)
    ensure_dir(target.parent)
    git_ok = _git_available(repo_root)
    bundle_paths: set[str] = set()
    bundle_archive_ready = False
    bundle_status = "not_provided"
    bundle_path = Path(release_bundle_manifest) if release_bundle_manifest else None
    if bundle_path is not None:
        if bundle_path.exists():
            try:
                assert_release_bundle_manifest_pass(bundle_path)
                bundle_frame = pd.read_csv(bundle_path)
                bundle_paths = set(bundle_frame["path"].astype(str))
                bundle_archive_ready = _release_bundle_archive_ready(
                    bundle_frame,
                    root=repo_root,
                    manifest_path=bundle_path,
                )
                bundle_status = "pass_archive" if bundle_archive_ready else "pass_manifest_only"
            except (AssertionError, OSError, pd.errors.EmptyDataError, KeyError):
                bundle_status = "fail"
        else:
            bundle_status = "missing"
    rows: list[dict[str, Any]] = []
    for raw_path in path_list:
        rel = raw_path.strip()
        path_role, delivery_requirement = _clean_machine_path_role(rel)
        path = repo_root / rel
        exists = path.exists()
        kind = "missing"
        if exists:
            kind = "directory" if path.is_dir() else "file"
        file_count, file_count_capped = _count_files(path, max_files=max_files_per_path)
        tracked = _git_output(["ls-files", "--", rel], cwd=repo_root) if git_ok else []
        untracked = (
            _git_output(["ls-files", "--others", "--exclude-standard", "--", rel], cwd=repo_root)
            if git_ok
            else []
        )
        ignored = (
            _git_output(
                ["ls-files", "--others", "-i", "--exclude-standard", "--", rel],
                cwd=repo_root,
            )
            if git_ok
            else []
        )
        tracked_count = len(tracked)
        untracked_count = len(untracked)
        ignored_count = len(ignored)
        clone_ready = (
            exists
            and git_ok
            and tracked_count > 0
            and untracked_count == 0
            and ignored_count == 0
        )
        if not exists:
            status = "missing"
            reason = "path_missing"
        elif not git_ok:
            status = "unknown"
            reason = "not_inside_git_worktree"
        elif clone_ready:
            status = "pass"
            reason = "all_files_tracked"
        elif path_role == "release_artifact" and tracked_count == 0:
            status = "fail"
            reason = "release_artifact_requires_git_tracking_or_archive"
        elif path_role == "release_artifact":
            status = "fail"
            reason = "release_artifact_has_untracked_or_ignored_files"
        elif tracked_count == 0:
            status = "fail"
            reason = "no_tracked_files_for_required_path"
        else:
            status = "fail"
            reason = "required_path_has_untracked_or_ignored_files"
        if clone_ready:
            handoff_ready = True
            handoff_reason = "all_files_tracked"
        elif rel in bundle_paths and bundle_archive_ready:
            handoff_ready = True
            handoff_reason = f"{path_role}_covered_by_release_archive"
        elif rel in bundle_paths:
            handoff_ready = False
            handoff_reason = f"{path_role}_bundle_manifest_without_archive"
        elif path_role == "release_artifact":
            handoff_ready = False
            handoff_reason = f"release_artifact_bundle_{bundle_status}"
        else:
            handoff_ready = False
            handoff_reason = f"source_bundle_{bundle_status}"
        rows.append(
            {
                "path": rel,
                "path_role": path_role,
                "delivery_requirement": delivery_requirement,
                "exists": bool(exists),
                "kind": kind,
                "file_count": file_count,
                "file_count_capped": bool(file_count_capped),
                "tracked_count": tracked_count,
                "untracked_count": untracked_count,
                "ignored_count": ignored_count,
                "clone_ready": bool(clone_ready),
                "handoff_ready": bool(handoff_ready),
                "status": status,
                "reason": reason,
                "handoff_reason": handoff_reason,
            }
        )

    pd.DataFrame(rows).to_csv(target, index=False)

    summary_path: Path | None = None
    if summary_output is not None:
        summary_path = Path(summary_output)
        ensure_dir(summary_path.parent)
        ready_count = sum(1 for row in rows if row["clone_ready"])
        handoff_ready_count = sum(1 for row in rows if row["handoff_ready"])
        status = "clone_ready" if ready_count == len(rows) else "not_clone_ready"
        handoff_status = (
            "handoff_ready" if handoff_ready_count == len(rows) else "not_handoff_ready"
        )
        lines = [
            "# Clean-Machine Source Manifest",
            "",
            f"Status: {status}",
            f"Handoff status: {handoff_status}",
            f"Git metadata available: {str(git_ok).lower()}",
            f"Release bundle manifest status: {bundle_status}",
            f"Required paths: {len(rows)}",
            f"Clone-ready paths: {ready_count}/{len(rows)}",
            f"Handoff-ready paths: {handoff_ready_count}/{len(rows)}",
            f"CSV artifact: `{target.as_posix()}`",
            "",
            "## Purpose",
            "",
            "This report checks whether source files are git-tracked and whether "
            "generated release artifacts are git-tracked or still need an external "
            "archive before the clean-machine handoff. It does not certify a "
            "clean-machine rebuild.",
            "",
            "## Non-Ready Paths",
            "",
        ]
        failing = [row for row in rows if not row["clone_ready"]]
        if failing:
            for row in failing:
                lines.append(
                    "- `{path}`: {reason} "
                    "(role={path_role}, delivery={delivery_requirement}, "
                    "tracked={tracked_count}, untracked={untracked_count}, "
                    "ignored={ignored_count}, files={file_count})".format(**row)
                )
        else:
            lines.append("- None.")
        lines.extend(["", "## Non-Handoff-Ready Paths", ""])
        handoff_failing = [row for row in rows if not row["handoff_ready"]]
        if handoff_failing:
            for row in handoff_failing:
                lines.append(
                    "- `{path}`: {handoff_reason} "
                    "(role={path_role}, delivery={delivery_requirement}, "
                    "tracked={tracked_count}, untracked={untracked_count}, "
                    "ignored={ignored_count}, files={file_count})".format(**row)
                )
        else:
            lines.append("- None.")
        lines.extend(
            [
                "",
                "## Boundary",
                "",
                "- `Status: clone_ready` only means a clean checkout should contain the "
                "required paths.",
                "- `Handoff status: handoff_ready` allows generated release artifacts "
                "and source/report paths to be supplied by a passing release-bundle "
                "manifest with an actual archive file.",
                "- Full-submission readiness still requires `clean_rebuild.md` with "
                "`Status: pass`, `Clean machine verified: true`, "
                "`Verification scope: clean-machine`, and host run metadata from a real "
                "clean host.",
                "- If this report is `not_clone_ready`, publish or archive the missing, "
                "ignored, or untracked paths before running the clean-machine handoff.",
                "- `release_artifact` rows can be satisfied by git tracking or by a "
                "separate archive/publishing step, but they are not clone-ready until "
                "the clean host can receive those files.",
                "- Source/report rows can be handoff-ready through the release archive, "
                "but clone-readiness still requires git tracking.",
            ]
        )
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return target, summary_path


def assert_clean_machine_source_manifest_pass(path: str | Path) -> None:
    """Raise when the source manifest says a clean clone is incomplete."""

    rows = pd.read_csv(path)
    if rows.empty:
        raise AssertionError("source manifest is empty")
    clone_ready = rows["clone_ready"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    failed = rows[~clone_ready]
    if not failed.empty:
        details = "; ".join(
            f"{row.path}:{row.reason}" for row in failed.itertuples(index=False)
        )
        raise AssertionError(f"source manifest is not clone-ready: {details}")


def assert_clean_machine_source_manifest_handoff_ready(path: str | Path) -> None:
    """Raise when source/report paths or bundled artifacts are not handoff-ready."""

    rows = pd.read_csv(path)
    if rows.empty:
        raise AssertionError("source manifest is empty")
    required_columns = {"path", "handoff_ready", "handoff_reason"}
    missing_columns = sorted(required_columns.difference(rows.columns))
    if missing_columns:
        raise AssertionError(
            f"source manifest missing handoff columns: {','.join(missing_columns)}"
        )
    handoff_ready = rows["handoff_ready"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    failed = rows[~handoff_ready]
    if not failed.empty:
        details = "; ".join(
            f"{row.path}:{row.handoff_reason}"
            for row in failed.itertuples(index=False)
        )
        raise AssertionError(f"source manifest is not handoff-ready: {details}")


def _boolish(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "pass"}


def _clean_machine_host_fingerprint(text: str) -> str:
    for line in text.splitlines():
        if "Host fingerprint:" not in line:
            continue
        value = line.split("Host fingerprint:", 1)[1].strip()
        value = value.removeprefix("-").strip()
        return value.strip("` ")
    return ""


def _clean_rebuild_evidence_check(path: Path, *, root: Path) -> CleanMachineEvidenceCheck:
    rel_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    if not path.exists():
        return CleanMachineEvidenceCheck(
            check_id="clean_rebuild_report",
            path=rel_path,
            passed=False,
            status="fail",
            reason="missing_path",
            evidence="clean_rebuild.md is required",
        )
    text = path.read_text(encoding="utf-8")
    marker_reasons = []
    if "Status: pass" not in text:
        marker_reasons.append("missing_status_pass")
    if "Clean machine verified: true" not in text:
        marker_reasons.append("missing_clean_machine_verified_true")
    if "Verification scope: `clean-machine`" not in text:
        marker_reasons.append("missing_clean_machine_scope")
    if "## Run Metadata" not in text:
        marker_reasons.append("missing_run_metadata")
    host_fingerprint = _clean_machine_host_fingerprint(text)
    if host_fingerprint.lower() in {"", "unknown", "not_recorded", "none"}:
        marker_reasons.append("missing_host_fingerprint")
    passed = not marker_reasons
    return CleanMachineEvidenceCheck(
        check_id="clean_rebuild_report",
        path=rel_path,
        passed=passed,
        status="pass" if passed else "fail",
        reason="clean_rebuild_clean_machine_pass" if passed else ";".join(marker_reasons),
        evidence=f"host_fingerprint={host_fingerprint or 'missing'}",
    )


def _csv_all_rows_pass_check(
    path: Path,
    *,
    root: Path,
    check_id: str,
    id_column: str,
) -> CleanMachineEvidenceCheck:
    rel_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    if not path.exists():
        return CleanMachineEvidenceCheck(
            check_id=check_id,
            path=rel_path,
            passed=False,
            status="fail",
            reason="missing_path",
            evidence=f"{rel_path} is required",
        )
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError) as exc:
        return CleanMachineEvidenceCheck(
            check_id=check_id,
            path=rel_path,
            passed=False,
            status="fail",
            reason="unreadable_csv",
            evidence=exc.__class__.__name__,
        )
    required_columns = {id_column, "passed", "status"}
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        return CleanMachineEvidenceCheck(
            check_id=check_id,
            path=rel_path,
            passed=False,
            status="fail",
            reason=f"missing_columns:{','.join(missing_columns)}",
            evidence=f"columns={','.join(frame.columns.astype(str))}",
        )
    if frame.empty:
        return CleanMachineEvidenceCheck(
            check_id=check_id,
            path=rel_path,
            passed=False,
            status="fail",
            reason="empty_csv",
            evidence="row_count=0",
        )
    passed_series = frame["passed"].map(_boolish)
    status_series = frame["status"].astype(str).str.strip().str.lower().eq("pass")
    failed = frame.loc[~(passed_series & status_series), id_column].astype(str).tolist()
    passed = not failed
    return CleanMachineEvidenceCheck(
        check_id=check_id,
        path=rel_path,
        passed=passed,
        status="pass" if passed else "fail",
        reason="all_rows_pass" if passed else f"failed_rows:{'|'.join(failed[:20])}",
        evidence=f"row_count={len(frame)} failed_count={len(failed)}",
    )


def _clean_machine_source_handoff_check(
    path: Path,
    *,
    root: Path,
) -> CleanMachineEvidenceCheck:
    rel_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
    if not path.exists():
        return CleanMachineEvidenceCheck(
            check_id="clean_machine_source_manifest",
            path=rel_path,
            passed=False,
            status="fail",
            reason="missing_path",
            evidence="clean-machine source manifest is required",
        )
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError) as exc:
        return CleanMachineEvidenceCheck(
            check_id="clean_machine_source_manifest",
            path=rel_path,
            passed=False,
            status="fail",
            reason="unreadable_csv",
            evidence=exc.__class__.__name__,
        )
    required_columns = {"path", "handoff_ready"}
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        return CleanMachineEvidenceCheck(
            check_id="clean_machine_source_manifest",
            path=rel_path,
            passed=False,
            status="fail",
            reason=f"missing_columns:{','.join(missing_columns)}",
            evidence=f"columns={','.join(frame.columns.astype(str))}",
        )
    if frame.empty:
        return CleanMachineEvidenceCheck(
            check_id="clean_machine_source_manifest",
            path=rel_path,
            passed=False,
            status="fail",
            reason="empty_csv",
            evidence="row_count=0",
        )
    ready = frame["handoff_ready"].map(_boolish)
    failed_paths = frame.loc[~ready, "path"].astype(str).tolist()
    passed = not failed_paths
    return CleanMachineEvidenceCheck(
        check_id="clean_machine_source_manifest",
        path=rel_path,
        passed=passed,
        status="pass" if passed else "fail",
        reason=(
            "all_rows_handoff_ready"
            if passed
            else f"not_handoff_ready:{'|'.join(failed_paths[:20])}"
        ),
        evidence=f"row_count={len(frame)} failed_count={len(failed_paths)}",
    )


def evaluate_clean_machine_evidence(
    root: str | Path = ".",
) -> tuple[CleanMachineEvidenceCheck, ...]:
    """Evaluate artifacts returned from an external clean-machine handoff."""

    evidence_root = Path(root)
    return (
        _clean_rebuild_evidence_check(
            evidence_root / "clean_rebuild.md",
            root=evidence_root,
        ),
        _csv_all_rows_pass_check(
            evidence_root / "tables/p10_implementation_checklist_current.csv",
            root=evidence_root,
            check_id="implementation_checklist",
            id_column="check_id",
        ),
        _csv_all_rows_pass_check(
            evidence_root / "tables/p10_claim_gate_current.csv",
            root=evidence_root,
            check_id="claim_gate",
            id_column="artifact_key",
        ),
        _clean_machine_source_handoff_check(
            evidence_root / "tables/p10_clean_machine_source_manifest.csv",
            root=evidence_root,
        ),
    )


def build_clean_machine_evidence_report(
    output: str | Path = DEFAULT_CLEAN_MACHINE_EVIDENCE_PATH,
    *,
    csv_output: str | Path | None = DEFAULT_CLEAN_MACHINE_EVIDENCE_CSV_PATH,
    root: str | Path = ".",
    generated_at_utc: str | None = None,
) -> tuple[Path, Path | None]:
    """Write a read-only report over returned clean-machine handoff artifacts."""

    evidence_root = Path(root)
    checks = evaluate_clean_machine_evidence(evidence_root)
    rows = [check.to_dict() for check in checks]
    status = "pass" if all(check.passed for check in checks) else "fail"
    generated_at_utc = generated_at_utc or datetime.now(UTC).replace(
        microsecond=0
    ).isoformat()

    csv_path: Path | None = None
    if csv_output is not None:
        csv_path = Path(csv_output)
        ensure_dir(csv_path.parent)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    target = Path(output)
    ensure_dir(target.parent)
    lines = [
        "# Clean-Machine Evidence Report",
        "",
        f"Status: {status}",
        f"Evidence root: `{evidence_root.as_posix()}`",
        f"Generated at UTC: `{generated_at_utc}`",
        f"CSV artifact: `{csv_path.as_posix() if csv_path else 'not_written'}`",
        "",
        "## Purpose",
        "",
        "This report validates artifacts returned from an external clean-machine "
        "handoff. It is read-only evidence validation; it does not execute the "
        "handoff and does not edit the returned artifacts.",
        "",
        "## Check Results",
        "",
    ]
    for check in checks:
        lines.append(
            "- `{check_id}`: {status} ({reason}; path=`{path}`; {evidence})".format(
                **check.to_dict()
            )
        )
    lines.extend(
        [
            "",
            "## Required Returned Artifacts",
            "",
            "- `clean_rebuild.md` with `Status: pass`, `Clean machine verified: true`, "
            "`Verification scope: clean-machine`, and a non-unknown host fingerprint.",
            "- `tables/p10_implementation_checklist_current.csv` with every row passing.",
            "- `tables/p10_claim_gate_current.csv` with every row passing.",
            "- `tables/p10_clean_machine_source_manifest.csv` with every row "
            "`handoff_ready=true`.",
            "",
            "## Boundary",
            "",
            "- A passing evidence report means the returned artifact set is internally "
            "consistent with the clean-machine release gate.",
            "- It is not a substitute for running the handoff on a fresh host.",
            "- A local `des_knn` rebuild should fail this verifier until an external "
            "clean-machine run returns passing artifacts.",
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target, csv_path


def assert_clean_machine_evidence_pass(path: str | Path) -> None:
    """Raise when a clean-machine evidence CSV contains failed rows."""

    frame = pd.read_csv(path)
    if frame.empty:
        raise AssertionError("clean-machine evidence report is empty")
    required_columns = {"check_id", "passed", "status", "reason"}
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise AssertionError(
            "clean-machine evidence report missing columns: "
            + ",".join(missing_columns)
        )
    passed = frame["passed"].map(_boolish)
    status = frame["status"].astype(str).str.strip().str.lower().eq("pass")
    failed = frame.loc[~(passed & status)]
    if not failed.empty:
        details = "; ".join(
            f"{row.check_id}:{row.reason}" for row in failed.itertuples(index=False)
        )
        raise AssertionError(f"clean-machine evidence failed: {details}")


def package_build_default_commands(
    *,
    build_dir: str | Path = DEFAULT_PACKAGE_BUILD_DIR,
    python_executable: str | Path = "python",
) -> tuple[str, ...]:
    """Return the local package distribution-build command."""

    return (
        (
            f"{shlex.quote(str(python_executable))} -m pip wheel . --no-deps "
            f"--no-build-isolation --wheel-dir {shlex.quote(str(build_dir))}"
        ),
    )


def clean_environment_default_commands(
    *,
    env_name: str = DEFAULT_CLEAN_ENVIRONMENT_NAME,
    environment_file: str | Path = "environment.lock.yml",
    include_create_env: bool = False,
) -> tuple[str, ...]:
    """Return clean-environment preflight commands for a conda env.

    This command set is intentionally separate from ``CLEAN_REBUILD_DEFAULT_COMMANDS``.
    Passing it is useful installability evidence, but it is not a clean-machine
    verification and must not unlock the full-submission claim gate.
    """

    prefix = f"conda run -n {env_name}"
    commands: list[str] = []
    if include_create_env:
        commands.append(f"conda env create -n {env_name} -f {environment_file}")
    commands.extend(
        [
            f"{prefix} python -m pip install -e .[dev]",
            f"{prefix} python -m coverstress.cli doctor",
            (
                f"{prefix} python -m coverstress.cli environment-audit "
                "--output tables/p10_environment_audit_clean_env.csv --assert-pass"
            ),
            f"{prefix} python -m compileall coverstress scripts tests",
            f"{prefix} python -m pytest -q",
        ]
    )
    return tuple(commands)


def conda_environment_exists(
    env_name: str,
    *,
    conda_executable: str = "conda",
    timeout_s: int = 60,
) -> bool:
    """Return whether a named conda environment is visible to conda."""

    try:
        completed = subprocess.run(
            [conda_executable, "env", "list", "--json"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if completed.returncode != 0:
        return False
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return False
    env_paths = payload.get("envs", [])
    return any(Path(path).name == env_name for path in env_paths)


def _find_latest_wheel(build_dir: str | Path, *, package_name: str = "coverstress") -> Path | None:
    target = Path(build_dir)
    if not target.exists():
        return None
    wheels = sorted(
        target.glob(f"{package_name.replace('-', '_')}*.whl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return wheels[0] if wheels else None


def inspect_package_wheel(wheel_path: str | Path) -> PackageBuildInspection:
    """Inspect the built wheel metadata needed for installability evidence."""

    target = Path(wheel_path)
    metadata_name = ""
    requires_python = ""
    with zipfile.ZipFile(target) as archive:
        names = set(archive.namelist())
        metadata_paths = [
            name for name in names if name.endswith(".dist-info/METADATA")
        ]
        metadata_text = (
            archive.read(metadata_paths[0]).decode("utf-8", errors="replace")
            if metadata_paths
            else ""
        )
        for line in metadata_text.splitlines():
            if line.startswith("Name: "):
                metadata_name = line.removeprefix("Name: ").strip()
            elif line.startswith("Requires-Python: "):
                requires_python = line.removeprefix("Requires-Python: ").strip()
    return PackageBuildInspection(
        wheel_path=str(target),
        wheel_size_bytes=target.stat().st_size,
        metadata_name=metadata_name,
        requires_python=requires_python,
        contains_package="coverstress/__init__.py" in names,
        contains_cli="coverstress/cli.py" in names,
    )


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _result_dirs(results: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(results, str | Path):
        return [Path(results)]
    return [Path(result) for result in results]


def _load_result_records(results: str | Path | Sequence[str | Path]) -> pd.DataFrame:
    result_dirs = _result_dirs(results)
    records = [
        read_json(path)
        for result_dir in result_dirs
        for path in sorted(result_dir.glob("*.json"))
    ]
    if not records:
        roots = ", ".join(str(result_dir) for result_dir in result_dirs)
        raise ValueError(f"no JSON result records found under {roots}")
    frame = pd.DataFrame.from_records(records)
    assert_required_result_fields(frame)
    return frame


def _control_row(
    *,
    check_id: str,
    passed: bool,
    observed: float | None,
    threshold: str,
    n_records: int,
    details: str,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "observed": observed,
        "threshold": threshold,
        "n_records": int(n_records),
        "details": details,
    }


def _rho_values(frame: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(frame["rho"], errors="coerce")


def _controlled_temporal_frame(
    frame: pd.DataFrame,
    *,
    datasets: tuple[str, ...],
) -> pd.DataFrame:
    temporal = frame.loc[
        (frame["shift"].astype(str) == "temporal")
        & frame["dataset"].astype(str).isin(datasets)
    ].copy()
    if temporal.empty:
        return temporal
    temporal["__rho_value"] = _rho_values(temporal)
    temporal["__signed_gap_value"] = pd.to_numeric(temporal["signed_gap"], errors="coerce")
    temporal["__interval_value"] = pd.to_numeric(
        temporal["mean_interval_length"], errors="coerce"
    )
    return temporal


def _missing_temporal_control_rows() -> list[dict[str, Any]]:
    return [
        _control_row(
            check_id="temporal_rho0_split_nominal_gap",
            passed=False,
            observed=None,
            threshold="abs(mean signed_gap) <= tolerance",
            n_records=0,
            details="missing controlled temporal split records at rho=0",
        ),
        _control_row(
            check_id="temporal_concept_drift_aci_coverage",
            passed=False,
            observed=None,
            threshold="min grouped ACI signed_gap >= -tolerance",
            n_records=0,
            details="missing controlled temporal ACI records at rho>0",
        ),
        _control_row(
            check_id="temporal_concept_drift_aci_wider_than_split",
            passed=False,
            observed=None,
            threshold="mean(ACI interval length - split interval length) >= 0.0",
            n_records=0,
            details="missing paired controlled temporal split and ACI records at rho>0",
        ),
    ]


def _append_temporal_positive_controls(
    rows: list[dict[str, Any]],
    frame: pd.DataFrame,
    *,
    require_temporal_controls: bool,
    nominal_gap_tolerance: float,
    temporal_widen_min_delta: float,
) -> None:
    stationary = _controlled_temporal_frame(
        frame,
        datasets=STATIONARY_TEMPORAL_POSITIVE_CONTROL_DATASETS,
    )
    concept_drift = _controlled_temporal_frame(
        frame,
        datasets=CONCEPT_DRIFT_TEMPORAL_POSITIVE_CONTROL_DATASETS,
    )
    if stationary.empty and concept_drift.empty:
        if require_temporal_controls:
            rows.extend(_missing_temporal_control_rows())
        return

    rho0_split = stationary.loc[
        (stationary["method"] == "split") & np.isclose(stationary["__rho_value"], 0.0)
    ]
    if rho0_split.empty:
        rows.append(_missing_temporal_control_rows()[0])
    else:
        groups = ["dataset", "base_model_id", "alpha", "n_cal", "horizon"]
        min_group_gap = float(
            rho0_split.groupby(groups, dropna=False)["__signed_gap_value"]
            .mean()
            .min()
        )
        rows.append(
            _control_row(
                check_id="temporal_rho0_split_nominal_gap",
                passed=min_group_gap >= -nominal_gap_tolerance,
                observed=min_group_gap,
                threshold=f"min grouped signed_gap >= {-nominal_gap_tolerance}",
                n_records=len(rho0_split),
                details=(
                    "controlled temporal rho=0 split conformal should meet the "
                    "stationary nominal-coverage bound"
                ),
            )
        )

    drift_aci = concept_drift.loc[
        (concept_drift["method"] == "aci") & (concept_drift["__rho_value"] > 0.0)
    ]
    if drift_aci.empty:
        rows.append(_missing_temporal_control_rows()[1])
    else:
        mean_gap = float(drift_aci["__signed_gap_value"].mean())
        rows.append(
            _control_row(
                check_id="temporal_concept_drift_aci_coverage",
                passed=mean_gap >= -nominal_gap_tolerance,
                observed=mean_gap,
                threshold=f"mean ACI signed_gap >= {-nominal_gap_tolerance}",
                n_records=len(drift_aci),
                details=(
                    "controlled temporal concept-drift ACI should maintain long-run "
                    "coverage within the smoke tolerance"
                ),
            )
        )

    paired_methods = concept_drift.loc[
        concept_drift["method"].isin(["split", "aci"])
        & (concept_drift["__rho_value"] > 0.0)
        & concept_drift["__interval_value"].notna()
    ]
    pair_index = ["dataset", "rho", "base_model_id", "alpha", "n_cal", "seed", "horizon"]
    pivot = paired_methods.pivot_table(
        index=pair_index,
        columns="method",
        values="__interval_value",
        aggfunc="mean",
    )
    if {"split", "aci"}.issubset(set(pivot.columns)):
        pivot = pivot.dropna(subset=["split", "aci"])
    else:
        pivot = pd.DataFrame()
    if pivot.empty:
        rows.append(_missing_temporal_control_rows()[2])
    else:
        mean_delta = float((pivot["aci"] - pivot["split"]).mean())
        rows.append(
            _control_row(
                check_id="temporal_concept_drift_aci_wider_than_split",
                passed=mean_delta >= temporal_widen_min_delta,
                observed=mean_delta,
                threshold=(
                    "mean(ACI interval length - split interval length) "
                    f">= {temporal_widen_min_delta}"
                ),
                n_records=len(pivot),
                details=(
                    "record-level proxy for the post-change ACI widening positive control "
                    "using paired target-window mean_interval_length"
                ),
            )
        )


def build_positive_control_report(
    results: str | Path | Sequence[str | Path],
    output: str | Path,
    *,
    nominal_gap_tolerance: float = 0.05,
    c2st_null_tolerance: float = 0.08,
    oracle_min_abs_gap_improvement: float = 0.0,
    temporal_widen_min_delta: float = 0.0,
    require_temporal_controls: bool = False,
) -> pd.DataFrame:
    """Build a deterministic positive-control report from raw result records."""

    frame = _load_result_records(results)
    rows: list[dict[str, Any]] = []
    core_frame = frame.loc[frame["shift"].astype(str) != "temporal"].copy()

    rho0_split = core_frame.loc[
        (core_frame["method"] == "split") & np.isclose(core_frame["rho"], 0.0)
    ]
    if rho0_split.empty:
        rows.append(
            _control_row(
                check_id="rho0_split_nominal_gap",
                passed=False,
                observed=None,
                threshold=f"abs(mean signed_gap) <= {nominal_gap_tolerance}",
                n_records=0,
                details="missing split records at rho=0",
            )
        )
    else:
        groups = ["dataset", "shift", "base_model_id", "alpha", "n_cal"]
        max_abs_gap = float(
            rho0_split.groupby(groups, dropna=False)["signed_gap"].mean().abs().max()
        )
        rows.append(
            _control_row(
                check_id="rho0_split_nominal_gap",
                passed=max_abs_gap <= nominal_gap_tolerance,
                observed=max_abs_gap,
                threshold=f"abs(mean signed_gap) <= {nominal_gap_tolerance}",
                n_records=len(rho0_split),
                details="rho=0 split conformal should be close to nominal coverage",
            )
        )

    rho0_all = core_frame.loc[np.isclose(core_frame["rho"], 0.0)]
    if rho0_all.empty:
        rows.append(
            _control_row(
                check_id="rho0_c2st_near_null",
                passed=False,
                observed=None,
                threshold=f"abs(mean realized_c2st_auc - 0.5) <= {c2st_null_tolerance}",
                n_records=0,
                details="missing rho=0 records",
            )
        )
    else:
        c2st_offset = float(abs(rho0_all["realized_c2st_auc"].mean() - 0.5))
        rows.append(
            _control_row(
                check_id="rho0_c2st_near_null",
                passed=c2st_offset <= c2st_null_tolerance,
                observed=c2st_offset,
                threshold=f"abs(mean realized_c2st_auc - 0.5) <= {c2st_null_tolerance}",
                n_records=len(rho0_all),
                details="rho=0 source and target should be hard to distinguish",
            )
        )

    paired_methods = core_frame.loc[
        (core_frame["method"].isin(["split", "weighted_oracle"]))
        & (core_frame["rho"] > 0.0)
    ]
    pair_index = ["dataset", "shift", "rho", "base_model_id", "alpha", "n_cal", "seed"]
    pivot = paired_methods.pivot_table(
        index=pair_index,
        columns="method",
        values="signed_gap",
        aggfunc="mean",
    )
    if {"split", "weighted_oracle"}.issubset(set(pivot.columns)):
        pivot = pivot.dropna(subset=["split", "weighted_oracle"])
    else:
        pivot = pd.DataFrame()
    if pivot.empty:
        rows.append(
            _control_row(
                check_id="oracle_weighting_improves_abs_gap",
                passed=False,
                observed=None,
                threshold=(
                    "mean(abs(split gap) - abs(weighted_oracle gap)) "
                    f">= {oracle_min_abs_gap_improvement}"
                ),
                n_records=0,
                details="missing paired split and weighted_oracle records at rho>0",
            )
        )
    else:
        improvement = float((pivot["split"].abs() - pivot["weighted_oracle"].abs()).mean())
        rows.append(
            _control_row(
                check_id="oracle_weighting_improves_abs_gap",
                passed=improvement >= oracle_min_abs_gap_improvement,
                observed=improvement,
                threshold=(
                    "mean(abs(split gap) - abs(weighted_oracle gap)) "
                    f">= {oracle_min_abs_gap_improvement}"
                ),
                n_records=len(pivot),
                details="oracle covariate weighting should reduce absolute coverage gap",
            )
        )

    _append_temporal_positive_controls(
        rows,
        frame,
        require_temporal_controls=require_temporal_controls,
        nominal_gap_tolerance=nominal_gap_tolerance,
        temporal_widen_min_delta=temporal_widen_min_delta,
    )

    report = pd.DataFrame(rows)
    return _write_csv(report, output)


def assert_positive_controls_pass(
    results: str | Path | Sequence[str | Path],
    output: str | Path,
    *,
    nominal_gap_tolerance: float = 0.05,
    c2st_null_tolerance: float = 0.08,
    oracle_min_abs_gap_improvement: float = 0.0,
    temporal_widen_min_delta: float = 0.0,
    require_temporal_controls: bool = False,
) -> pd.DataFrame:
    report = build_positive_control_report(
        results,
        output,
        nominal_gap_tolerance=nominal_gap_tolerance,
        c2st_null_tolerance=c2st_null_tolerance,
        oracle_min_abs_gap_improvement=oracle_min_abs_gap_improvement,
        temporal_widen_min_delta=temporal_widen_min_delta,
        require_temporal_controls=require_temporal_controls,
    )
    failures = report.loc[~report["passed"].astype(bool)]
    if not failures.empty:
        failed = ", ".join(failures["check_id"].astype(str).tolist())
        raise ValueError(f"positive-control report failed: {failed}")
    return report


def _json_or_empty(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return ""


def _numeric_column_or_nan(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([np.nan] * len(frame), index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _infer_pilot_tier(row: pd.Series) -> str:
    if "tier" in row and pd.notna(row["tier"]) and str(row["tier"]).strip():
        return str(row["tier"]).strip()
    dataset = str(row.get("dataset", "")).strip().lower()
    horizon = row.get("horizon")
    if pd.notna(horizon) and str(horizon).strip().lower() not in {"", "none", "nan"}:
        return "temporal"
    if dataset in {"synthetic_temporal", "ts_stream", "electricity_load"}:
        return "temporal"
    if dataset.startswith("synthetic"):
        return "synthetic"
    if "folktables" in dataset or "openml" in dataset or dataset.startswith("acs"):
        return "tabular"
    if "cifar" in dataset or "imagenet" in dataset:
        return "vision"
    return "unknown"


def build_pilot_compute_report(
    results: str | Path,
    output: str | Path,
    *,
    required_tiers: Sequence[str] = PILOT_COMPUTE_REQUIRED_TIERS,
) -> pd.DataFrame:
    """Build a compact compute/provenance report for a pilot result directory."""

    frame = _load_result_records(results)
    latency_columns = [
        "base_latency_ms",
        "wrapper_latency_ms",
        "total_latency_ms",
        "latency_overhead_ratio",
        "base_latency_p50_ms",
        "base_latency_p95_ms",
        "wrapper_latency_p50_ms",
        "wrapper_latency_p95_ms",
        "total_latency_p50_ms",
        "total_latency_p95_ms",
    ]
    measured_latency = frame.loc[frame["cache_policy"] != "not_measured"]
    runtime = _numeric_column_or_nan(frame, "runtime")
    measured_runtime = runtime.loc[runtime > 0.0]
    peak_memory = _numeric_column_or_nan(frame, "peak_memory_mb")
    measured_peak_memory = peak_memory.loc[peak_memory > 0.0]
    cache_size = _numeric_column_or_nan(frame, "cache_size_mb")
    measured_cache_size = cache_size.loc[cache_size > 0.0]
    tiers = frame.apply(_infer_pilot_tier, axis=1)
    observed_tiers = sorted(tier for tier in tiers.dropna().astype(str).unique() if tier)
    missing_required_tiers = [tier for tier in required_tiers if tier not in observed_tiers]
    row: dict[str, Any] = {
        "result_count": int(len(frame)),
        "unique_cell_count": int(frame["cell_id"].nunique()),
        "tier_count": int(len(set(observed_tiers))),
        "tiers": ";".join(observed_tiers),
        "missing_required_tiers": ";".join(missing_required_tiers),
        "unknown_tier_record_count": int((tiers == "unknown").sum()),
        "dataset_count": int(frame["dataset"].nunique()),
        "datasets": ";".join(sorted(frame["dataset"].astype(str).unique())),
        "shift_count": int(frame["shift"].nunique()),
        "shifts": ";".join(sorted(frame["shift"].astype(str).unique())),
        "method_count": int(frame["method"].nunique()),
        "methods": ";".join(sorted(frame["method"].astype(str).unique())),
        "seed_count": int(frame["seed"].nunique()),
        "rho_count": int(frame["rho"].nunique()),
        "base_model_count": int(frame["base_model_id"].nunique()),
        "base_models": ";".join(sorted(frame["base_model_id"].astype(str).unique())),
        "runtime_total_s": float(runtime.sum()),
        "runtime_median_s": float(runtime.median()),
        "runtime_max_s": float(runtime.max()),
        "runtime_measured_record_count": int(len(measured_runtime)),
        "cache_policies": ";".join(sorted(frame["cache_policy"].astype(str).unique())),
        "hardware_ids": ";".join(sorted(frame["hardware_id"].astype(str).unique())),
        "batch_sizes": ";".join(str(item) for item in sorted(frame["batch_size"].unique())),
        "latency_measured_record_count": int(len(measured_latency)),
        "latency_warmup_min": int(frame["latency_warmup"].min())
        if "latency_warmup" in frame
        else 0,
        "latency_repeats_min": int(frame["latency_repeats"].min())
        if "latency_repeats" in frame
        else 0,
        "peak_memory_mb_max": float(measured_peak_memory.max())
        if len(measured_peak_memory)
        else float("nan"),
        "peak_memory_mb_median": float(measured_peak_memory.median())
        if len(measured_peak_memory)
        else float("nan"),
        "peak_memory_measured_record_count": int(len(measured_peak_memory)),
        "cache_size_mb_total": float(measured_cache_size.sum())
        if len(measured_cache_size)
        else float("nan"),
        "cache_size_mb_max": float(measured_cache_size.max())
        if len(measured_cache_size)
        else float("nan"),
        "cache_size_measured_record_count": int(len(measured_cache_size)),
        "lib_versions": _json_or_empty(frame["lib_versions"].iloc[0]),
    }
    for column in latency_columns:
        row[f"{column}_median"] = (
            float(measured_latency[column].median()) if len(measured_latency) else float("nan")
        )
    report = pd.DataFrame([row])
    return _write_csv(report, output)


@dataclass(frozen=True)
class RelatedWorkEntry:
    work_id: str
    title: str
    source_url: str
    category: str
    relation_to_coverstress: str
    positioning: str


RELATED_WORK_ENTRIES: tuple[RelatedWorkEntry, ...] = (
    RelatedWorkEntry(
        work_id="mapie",
        title="MAPIE",
        source_url="https://mapie.readthedocs.io/",
        category="library",
        relation_to_coverstress="Python conformal prediction library used as an adapter source.",
        positioning="CoverStress consumes MAPIE methods; it is not a competing library.",
    ),
    RelatedWorkEntry(
        work_id="crepes",
        title="crepes",
        source_url="https://crepes.readthedocs.io/",
        category="library",
        relation_to_coverstress="Python conformal prediction package for classifiers/regressors.",
        positioning="CoverStress wraps selected crepes surfaces for benchmark comparability.",
    ),
    RelatedWorkEntry(
        work_id="puncc",
        title="PUNCC: a Python Library for Predictive Uncertainty Calibration and Conformalization",
        source_url="https://proceedings.mlr.press/v204/mendil23a.html",
        category="library",
        relation_to_coverstress=(
            "Python package integrating conformal prediction algorithms for regression "
            "and classification."
        ),
        positioning=(
            "Adjacent CP library; CoverStress contributes benchmark protocol and shift "
            "artifacts rather than another general-purpose library."
        ),
    ),
    RelatedWorkEntry(
        work_id="fortuna",
        title="Fortuna: A Library for Uncertainty Quantification in Deep Learning",
        source_url="https://www.jmlr.org/papers/v25/23-0145.html",
        category="library",
        relation_to_coverstress=(
            "Uncertainty-quantification library with calibration and conformal components."
        ),
        positioning=(
            "Adjacent UQ library; CoverStress consumes conformal tooling but focuses on "
            "coverage stress testing under shift."
        ),
    ),
    RelatedWorkEntry(
        work_id="torchcp",
        title="TorchCP",
        source_url="https://torchcp.readthedocs.io/",
        category="library",
        relation_to_coverstress="PyTorch-native conformal prediction toolbox.",
        positioning="CoverStress uses TorchCP adapters rather than reimplementing deep CP methods.",
    ),
    RelatedWorkEntry(
        work_id="enbpi",
        title="Conformal prediction interval for dynamic time-series",
        source_url="https://proceedings.mlr.press/v139/xu21h.html",
        category="time_series_method",
        relation_to_coverstress="Introduces EnbPI for sequential prediction intervals.",
        positioning=(
            "CoverStress evaluates EnbPI as a time-series method under shared harness rules."
        ),
    ),
    RelatedWorkEntry(
        work_id="agaci",
        title="Adaptive Conformal Predictions for Time Series",
        source_url="https://arxiv.org/abs/2202.07282",
        category="time_series_method",
        relation_to_coverstress="Introduces AgACI as an online aggregation wrapper around ACI.",
        positioning="CoverStress treats AgACI as a method adapter, not as a benchmark suite.",
    ),
    RelatedWorkEntry(
        work_id="cptc",
        title="Conformal Prediction for Time-series Forecasting with Change Points",
        source_url="https://github.com/Rose-STL-Lab/CPTC",
        category="time_series_method",
        relation_to_coverstress="Released implementation for time-series change-point CP.",
        positioning="CoverStress wraps CPTC for RQ4 parity after source-level checks.",
    ),
    RelatedWorkEntry(
        work_id="lr_qr",
        title=(
            "Conformal Inference under High-Dimensional Covariate Shifts via "
            "Likelihood-Ratio Regularization"
        ),
        source_url="https://arxiv.org/abs/2502.13030",
        category="shift_method",
        relation_to_coverstress=(
            "Adapts conformal prediction under high-dimensional covariate shift."
        ),
        positioning="CoverStress uses LR-QR as a vision/high-dimensional recovery baseline.",
    ),
    RelatedWorkEntry(
        work_id="mscp_benchmark",
        title="Conformal Prediction Algorithms for Time Series Forecasting",
        source_url="https://arxiv.org/abs/2601.18509",
        category="time_series_benchmark",
        relation_to_coverstress="Surveys and benchmarks time-series CP methods including MSCP.",
        positioning="Closest time-series-specific benchmark; CoverStress remains cross-tier.",
    ),
    RelatedWorkEntry(
        work_id="ds_cp_llm",
        title="Domain-Shift-Aware Conformal Prediction for Large Language Models",
        source_url="https://arxiv.org/abs/2510.05566",
        category="domain_shift_method",
        relation_to_coverstress="Domain-shift CP method for LLM uncertainty quantification.",
        positioning=(
            "Modality-specific LLM method; useful DS-CP comparison but outside current tiers."
        ),
    ),
    RelatedWorkEntry(
        work_id="pseudo_calibrated_shift",
        title=(
            "Coverage Guarantees for Pseudo-Calibrated Conformal Prediction under "
            "Distribution Shift"
        ),
        source_url="https://arxiv.org/abs/2602.14913",
        category="domain_shift_method",
        relation_to_coverstress=(
            "Analyzes pseudo-calibration under bounded label-conditional covariate shift."
        ),
        positioning=(
            "Nearby shift-adaptation theory; not a cross-modality benchmark or a "
            "replacement for the CoverStress protocol."
        ),
    ),
    RelatedWorkEntry(
        work_id="covid_shift_natural_experiment",
        title="Conformal Prediction Under Distribution Shift: A COVID-19 Natural Experiment",
        source_url="https://arxiv.org/abs/2601.00908",
        category="distribution_shift_case_study",
        relation_to_coverstress=(
            "Studies conformal coverage degradation under a natural supply-chain shift."
        ),
        positioning=(
            "Useful empirical motivation for shift sensitivity; task-specific rather than "
            "a controlled cross-tier stress-test suite."
        ),
    ),
    RelatedWorkEntry(
        work_id="missingness_aware_cross_hospital",
        title="Missingness-Aware Conformal Prediction Under Cross-Hospital Shift",
        source_url="https://openreview.net/forum?id=h2I7GN4hTh",
        category="healthcare_shift_method",
        relation_to_coverstress=(
            "Shows subgroup coverage failures from cross-hospital missingness shift."
        ),
        positioning=(
            "Closest recent structural-slice warning in healthcare; modality-specific and "
            "outside the current benchmark tiers."
        ),
    ),
    RelatedWorkEntry(
        work_id="unknown_subpopulation_shift",
        title="Conformal Prediction Adaptive to Unknown Subpopulation Shifts",
        source_url="https://openreview.net/forum?id=0aNfWttgHd",
        category="subpopulation_shift_method",
        relation_to_coverstress=(
            "Adapts conformal prediction when target mixtures over latent subpopulations "
            "differ from calibration mixtures."
        ),
        positioning=(
            "Relevant to structural-slice and group-mixture shift; it is a method paper, "
            "not a cross-tier benchmark protocol."
        ),
    ),
    RelatedWorkEntry(
        work_id="levy_prokhorov_shift",
        title=(
            "Conformal Prediction under Lévy-Prokhorov Distribution Shifts: "
            "Robustness to Local and Global Perturbations"
        ),
        source_url="https://openreview.net/forum?id=1ULQvdbZ3X",
        category="robust_shift_theory",
        relation_to_coverstress=(
            "Builds robust conformal intervals by propagating ambiguity-set shifts "
            "through the score distribution."
        ),
        positioning=(
            "Nearby robustness theory for distribution shifts; complementary to "
            "CoverStress's measured stress-test protocol."
        ),
    ),
    RelatedWorkEntry(
        work_id="weight_clipping_covariate_shift",
        title="Weight Clipping for Robust Conformal Inference under Unbounded Covariate Shifts",
        source_url="https://openreview.net/forum?id=OPZ2f3MnrQ",
        category="covariate_shift_method",
        relation_to_coverstress=(
            "Studies variance and undercoverage risks when learned density ratios are "
            "plugged into weighted conformal prediction."
        ),
        positioning=(
            "Important context for estimated-weight baselines; not evaluated as a "
            "current CoverStress method."
        ),
    ),
    RelatedWorkEntry(
        work_id="dasc_streaming_drift",
        title="Drift-Aware Spectral Conformal Prediction for Non-Exchangeable Streaming Data",
        source_url="https://arxiv.org/abs/2606.15953",
        category="time_series_method",
        relation_to_coverstress=(
            "Introduces a streaming conformal method with spectral similarity weights "
            "and drift diagnostics."
        ),
        positioning=(
            "Recent temporal-drift method relevant to RQ4 extensions; not part of the "
            "current evaluated method set."
        ),
    ),
    RelatedWorkEntry(
        work_id="shiftbench",
        title="ShiftBench",
        source_url="https://openreview.net/attachment?id=JLnxxLg0nX&name=pdf",
        category="distribution_shift_benchmark",
        relation_to_coverstress=(
            "Distribution-shift benchmark adjacent to conformal weighting diagnostics."
        ),
        positioning="Closest benchmark-style neighbor; does not replace CoverStress modality grid.",
    ),
)


RELATED_WORK_SEARCH_QUERIES = (
    "cross-modality conformal prediction benchmark distribution shift",
    "conformal prediction distribution shift benchmark suite",
    "DS-CP conformal prediction distribution shift benchmark",
    "pseudo-calibrated conformal prediction distribution shift coverage guarantee",
    "missingness-aware conformal prediction cross-hospital shift subgroup coverage",
    "conformal prediction distribution shift COVID natural experiment",
    "conformal prediction adaptive unknown subpopulation shifts",
    "robust conformal prediction Levy Prokhorov distribution shifts",
    "weight clipping robust conformal inference covariate shift",
    "drift-aware spectral conformal prediction streaming data",
    "EnbPI AgACI CPTC MSCP conformal prediction time series benchmark",
    "LR-QR conformal prediction high-dimensional covariate shift",
    "TorchCP MAPIE crepes PUNCC Fortuna conformal prediction library",
)


def build_related_work_note(
    output: str | Path,
    *,
    entries: Sequence[RelatedWorkEntry] = RELATED_WORK_ENTRIES,
    sweep_date: str | None = None,
    searched_after_june_2026: bool = False,
) -> Path:
    """Write a related-work positioning note for the release gate."""

    sweep_date = sweep_date or date.today().isoformat()
    target = Path(output)
    ensure_dir(target.parent)
    lines = [
        "# Related Work Positioning Sweep",
        "",
        "Status: current",
        f"Sweep date: {sweep_date}",
        f"Post-June-2026 sweep complete: {str(searched_after_june_2026).lower()}",
        "",
        "Scope: EnbPI, AgACI, BBSE/CPTC/LR-QR/MSCP/TorchCP/DS-CP, "
        "conformal libraries, and closest distribution-shift benchmarks.",
        "",
        "Boundary: this note supports positioning only. It does not certify method parity "
        "or populate empirical results.",
        (
            "Current sweep conclusion: the searched items are method papers, "
            "modality-specific case studies, libraries, or adjacent shift benchmarks; "
            "none is treated here as replacing a cross-tier CoverStress-style coverage "
            "stress-test suite."
        ),
        "",
        "Search queries:",
    ]
    lines.extend(f"- {query}" for query in RELATED_WORK_SEARCH_QUERIES)
    lines.extend(["", "Entries:"])
    for entry in entries:
        lines.extend(
            [
                f"- ID: {entry.work_id}",
                f"  Title: {entry.title}",
                f"  Category: {entry.category}",
                f"  Source: {entry.source_url}",
                f"  Relation: {entry.relation_to_coverstress}",
                f"  Positioning: {entry.positioning}",
            ]
        )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_reproducibility_statement(
    output: str | Path,
    *,
    statement_date: str | None = None,
    expected_python: str = "3.12",
    active_environment: str = "des_knn",
    command_prefix: str = "conda run -n des_knn",
) -> Path:
    """Write a release-harness reproducibility statement."""

    statement_date = statement_date or date.today().isoformat()
    target = Path(output)
    ensure_dir(target.parent)
    commands = [
        f"{command_prefix} python -m coverstress.cli doctor",
        (
            f"{command_prefix} python -m coverstress.cli environment-audit "
            "--output tables/p10_environment_audit_current.csv --assert-pass"
        ),
        (
            f"{command_prefix} python -m coverstress.cli package-build "
            "--output package_build_report.md --build-dir build/package_audit "
            "--run-checks --timeout-s 1800"
        ),
        (
            f"{command_prefix} python -m coverstress.cli result-provenance "
            "--results results --output tables/p10_result_record_provenance_current.csv "
            "--assert-pass"
        ),
        (
            f"{command_prefix} python -m coverstress.cli split-audit "
            "--splits configs/splits --splits coverstress/datasets/splits "
            "--output tables/p10_split_audit_smoke.csv --assert-pass"
        ),
        (
            f"{command_prefix} python -m coverstress.cli current-artifacts "
            "--results results --manifest-output tables/p10_current_artifacts_manifest.csv"
        ),
        (
            f"{command_prefix} python -W error::UserWarning -m coverstress.cli "
            "render-figures --figure2-data figures/p10_figure2_current.csv "
            "--figure4-data figures/p10_figure4_current.csv "
            "--figure5-data figures/p10_figure5_current.csv --output-dir figures/rendered "
            "--formats png,pdf,svg --stem-suffix current"
        ),
        (
            f"{command_prefix} python -m coverstress.cli claim-gate "
            "--output tables/p10_claim_gate_current.csv"
        ),
        (
            f"{command_prefix} python -m coverstress.cli manuscript-summary "
            "--output manuscript_summary.md"
        ),
        (
            f"{command_prefix} python -m coverstress.cli claim-ledger "
            "--output tables/p10_claim_ledger_current.csv --assert-pass"
        ),
        (
            f"{command_prefix} python -m coverstress.cli manuscript-claim-audit "
            "--draft coverstress_paper_draft.md --claim-gate tables/p10_claim_gate_current.csv "
            "--output tables/p10_manuscript_claim_audit_current.csv --assert-pass"
        ),
        (
            f"{command_prefix} python -m coverstress.cli clean-env-rebuild "
            "--output clean_environment_rebuild.md --env-name coverstress_py312 "
            "--environment-file environment.lock.yml --create-env --run-checks "
            "--timeout-s 1800"
        ),
        (
            f"{command_prefix} python -m coverstress.cli release-bundle "
            "--manifest-output tables/p10_release_bundle_manifest.csv "
            "--summary-output release_bundle.md --create-archive"
        ),
        (
            f"{command_prefix} python -m coverstress.cli implementation-checklist "
            "--output tables/p10_implementation_checklist_current.csv"
        ),
        (
            f"{command_prefix} python -m coverstress.cli claim-gate "
            "--output tables/p10_claim_gate_current.csv"
        ),
    ]
    optional_qa_commands = [
        (
            f"{command_prefix} python -m coverstress.cli clean-machine-availability "
            "--output clean_machine_availability.md --run-checks --timeout-s 10"
        ),
        (
            f"{command_prefix} python -m coverstress.cli clean-machine-source-manifest "
            "--output tables/p10_clean_machine_source_manifest.csv "
            "--summary-output clean_machine_source_manifest.md "
            "--release-bundle-manifest tables/p10_release_bundle_manifest.csv"
        ),
        (
            f"{command_prefix} python -m coverstress.cli clean-machine-handoff "
            "--output clean_machine_handoff.md"
        ),
        (
            f"{command_prefix} python -m coverstress.cli clean-rebuild "
            "--output clean_rebuild.md --run-local-checks --timeout-s 1800 "
            "--clean-machine-verified"
        ),
        (
            f"{command_prefix} python -m coverstress.cli implementation-checklist "
            "--output tables/p10_implementation_checklist_current.csv"
        ),
        (
            f"{command_prefix} python -m coverstress.cli claim-gate "
            "--output tables/p10_claim_gate_current.csv --assert-pass"
        ),
        (
            f"{command_prefix} python -m coverstress.cli clean-machine-evidence "
            "--root . --output clean_machine_evidence.md "
            "--csv-output tables/p10_clean_machine_evidence_current.csv --assert-pass"
        ),
    ]
    lines = [
        "# Reproducibility Statement",
        "",
        f"Statement date: {statement_date}",
        (
            "Reproducibility Status: preliminary local artifact results available; "
            "strict clean-machine release QA is separate optional evidence."
        ),
        "",
        "## Environment",
        "",
        f"- Active environment used for local verification: `{active_environment}`",
        f"- Required Python runtime: `{expected_python}`",
        "- Environment contract artifact: `tables/p10_environment_audit_current.csv`",
        "- Remediation note for runtime mismatches: `environment_remediation.md`",
        "",
        "## Data And Splits",
        "",
        "- Public dataset acquisition entrypoint: `scripts/download_datasets.py --list`",
        "- Immutable split-manifest audit artifact: `tables/p10_split_audit_smoke.csv`",
        "- Vision cache-readiness artifact: `tables/p10_vision_cache_audit_smoke.csv`",
        "- Raw per-cell results live under `results/` and are treated as source records.",
        "",
        "## Regeneration Commands",
        "",
        (
            "Run these commands from the repository root after installing the "
            "environment to regenerate the current preliminary paper artifacts:"
        ),
        "",
        "```bash",
        *commands,
        "```",
        "",
        "## Optional External QA",
        "",
        (
            "These commands support strict release/full-reproduction certification. "
            "They are not required for interpreting the preliminary manuscript results."
        ),
        "",
        "```bash",
        *optional_qa_commands,
        "```",
        "",
        "## Current Gate",
        "",
        "- Claim-gate artifact: `tables/p10_claim_gate_current.csv`",
        "- Package-build artifact: `package_build_report.md`",
        "- Result-provenance artifact: `tables/p10_result_record_provenance_current.csv`",
        "- Clean-environment preflight artifact: `clean_environment_rebuild.md`",
        "- Release-bundle preflight artifact: `tables/p10_release_bundle_manifest.csv`",
        "- Manuscript summary artifact: `manuscript_summary.md`",
        "- Manuscript claim-ledger artifact: `tables/p10_claim_ledger_current.csv`",
        "- Manuscript claim-audit artifact: `tables/p10_manuscript_claim_audit_current.csv`",
        "- Optional clean-machine availability diagnostic: `clean_machine_availability.md`",
        "- Optional clean-machine source manifest: `tables/p10_clean_machine_source_manifest.csv`",
        "- Optional clean-machine evidence report: `tables/p10_clean_machine_evidence_current.csv`",
        "- Optional clean-machine handoff artifact: `clean_machine_handoff.md`",
        "- Optional clean-rebuild artifact: `clean_rebuild.md`",
        "- Strict release QA requires `coverstress claim-gate --assert-pass` and "
        "`clean_rebuild.md` with `Status: pass`, `Clean machine verified: true`, "
        "`Verification scope: clean-machine`, and host run metadata; this is separate "
        "from the preliminary manuscript result readback.",
        "",
        "## Boundary",
        "",
        "- This statement describes the released harness and regeneration path.",
        "- Current local CSV artifacts are preliminary manuscript evidence with local "
        "artifact provenance; they are not independently clean-machine-certified.",
        "- The clean-environment preflight is supporting installability evidence, not "
        "clean-machine certification.",
        "- Strict release/full-reproduction gates may remain incomplete without changing "
        "the interpretation of the preliminary paper results.",
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_clean_machine_handoff(
    output: str | Path,
    *,
    handoff_date: str | None = None,
    env_name: str = "des_knn",
    expected_python: str = "3.12",
    timeout_s: int = 1800,
) -> Path:
    """Write the optional external clean-machine reproduction QA contract."""

    handoff_date = handoff_date or date.today().isoformat()
    target = Path(output)
    ensure_dir(target.parent)
    prefix = f"conda run -n {env_name}"
    commands = [
        "git clone <repo-url> coverstress",
        "cd coverstress",
        f"conda env create -n {env_name} -f environment.lock.yml",
        f'{prefix} python -m pip install -e ".[dev]"',
        f"{prefix} python --version",
        f"{prefix} python -m coverstress.cli doctor",
        (
            f"{prefix} python -m coverstress.cli clean-machine-availability "
            "--output clean_machine_availability.md --run-checks --timeout-s 10"
        ),
        (
            f"{prefix} python -m coverstress.cli release-bundle "
            "--manifest-output tables/p10_release_bundle_manifest.csv "
            "--summary-output release_bundle.md --create-archive"
        ),
        (
            f"{prefix} python -m coverstress.cli clean-machine-source-manifest "
            "--output tables/p10_clean_machine_source_manifest.csv "
            "--summary-output clean_machine_source_manifest.md "
            "--release-bundle-manifest tables/p10_release_bundle_manifest.csv "
            "--assert-handoff-ready"
        ),
        (
            f"{prefix} python -m coverstress.cli clean-rebuild "
            f"--output clean_rebuild.md --run-local-checks --timeout-s {timeout_s} "
            "--clean-machine-verified"
        ),
        (
            f"{prefix} python -m coverstress.cli implementation-checklist "
            "--output tables/p10_implementation_checklist_current.csv"
        ),
        (
            f"{prefix} python -m coverstress.cli claim-gate "
            "--output tables/p10_claim_gate_current.csv --assert-pass"
        ),
        (
            f"{prefix} python -m coverstress.cli clean-machine-evidence "
            "--root . --output clean_machine_evidence.md "
            "--csv-output tables/p10_clean_machine_evidence_current.csv --assert-pass"
        ),
    ]
    lines = [
        "# Optional Clean-Machine Reproduction QA",
        "",
        f"QA date: {handoff_date}",
        "Status: optional_external_qa_ready",
        "Clean machine verified here: false",
        "",
        "## Purpose",
        "",
        "This file records an optional external clean-machine reproduction contract. "
        "It is release QA evidence, not a paper experiment, and it is not required "
        "for interpreting the current preliminary manuscript results.",
        "",
        "## Host Requirements",
        "",
        "- Fresh host or VM/container with no reused CoverStress Python environment.",
        "- Conda available on PATH.",
        f"- Python runtime must satisfy CPython {expected_python}.x after environment creation.",
        "- `clean-machine-availability` records local Docker/Podman/sudo availability "
        "for the clean host; a blocked availability report is diagnostic and does "
        "not by itself fail the clean-machine rebuild if the direct clean-rebuild "
        "commands pass on that host.",
        "- Repository checkout or an explicit external release archive must include "
        "the same source/report files, release artifacts, data manifests, and result "
        "records being submitted.",
        "- Source/report paths should be git-tracked or restored from the release "
        "archive; generated `tables`, `figures`, and `results` artifacts may also "
        "be restored from that archive before the source-manifest assertion.",
        "- `clean-machine-source-manifest --assert-handoff-ready` must pass before an "
        "optional clean rebuild is interpreted as source/archive-complete.",
        "- Licensed/user-supplied datasets, especially ImageNet validation inputs, must "
        "be provisioned under the paths expected by the configs before running rebuilds.",
        "",
        "## Commands",
        "",
        "Run from the parent directory where the optional clean checkout should be created:",
        "",
        "Use either `git clone <repo-url> coverstress` or restore "
        "`build/release/coverstress_release_bundle.tar.gz` into `coverstress/` before "
        "running the commands below.",
        "For archive-only handoff, the repository also ships "
        "`scripts/run_clean_machine_handoff.sh --archive "
        "build/release/coverstress_release_bundle.tar.gz --work-dir "
        f"/tmp/coverstress_clean_machine_handoff --env-name {env_name} --force`.",
        "The archive script records `clean-machine-availability` before rebuilding; "
        "`--skip-env-create` is local-debug only and does not mark "
        "`clean_rebuild.md` as clean-machine verified.",
        "For optional SSH-based QA on a fresh VM, use "
        "`scripts/run_clean_machine_remote_handoff.sh --host <vm-host> --archive "
        "build/release/coverstress_release_bundle.tar.gz --remote-dir "
        f"/tmp/coverstress_clean_machine_handoff --env-name {env_name} "
        "--pull-artifacts-dir returned_clean_machine_artifacts`.",
        "Add `--dry-run` to the optional SSH command to validate the local archive "
        "path and print the planned remote command sequence without opening SSH.",
        "When `--pull-artifacts-dir` is supplied, the remote script copies the returned "
        "clean-host reports and gate CSVs into that local directory so "
        "`coverstress clean-machine-evidence --root returned_clean_machine_artifacts "
        "--assert-pass` can validate the returned artifact set locally.",
        "",
        "```bash",
        *commands,
        "```",
        "",
        "## Optional QA Acceptance Criteria",
        "",
        "- `clean_rebuild.md` must contain `Status: pass`.",
        "- `clean_rebuild.md` must contain `Clean machine verified: true`.",
        "- `clean_rebuild.md` must contain `Verification scope: clean-machine` under "
        "`## Run Metadata`.",
        "- `tables/p10_implementation_checklist_current.csv` must be regenerated after "
        "`clean_rebuild.md` and pass every required row.",
        "- `tables/p10_claim_gate_current.csv` must pass every required artifact row.",
        "- The final `coverstress claim-gate --assert-pass` command must exit 0.",
        "- `coverstress clean-machine-evidence --assert-pass` must validate the "
        "returned clean-host artifact set.",
        "- `tables/p10_clean_machine_source_manifest.csv` must have all rows "
        "`handoff_ready=true` on the clean host.",
        "",
        "## Boundary",
        "",
        "- A local `des_knn` run, a fresh conda-env preflight, or this handoff file is "
        "not a clean-machine rebuild.",
        "- Do not edit `clean_rebuild.md` by hand to mark pass; generate it with "
        "`coverstress clean-rebuild --run-local-checks --clean-machine-verified` on "
        "the clean host.",
        "- This optional QA contract is separate from the preliminary manuscript result "
        "readback from current local CSV artifacts.",
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _tail_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    return text[-CLEAN_REBUILD_OUTPUT_TAIL_CHARS:].replace("\n", "\\n")


def _clean_rebuild_run_metadata(*, clean_machine_verified: bool) -> dict[str, str]:
    """Return auditable non-secret metadata for a clean-rebuild report."""

    hostname = socket.gethostname()
    host_material = "|".join(
        [
            hostname,
            platform.platform(),
            platform.machine(),
            platform.python_version(),
        ]
    )
    host_fingerprint = hashlib.blake2b(
        host_material.encode("utf-8"),
        digest_size=8,
    ).hexdigest()
    return {
        "generated_at_utc": datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat(),
        "verification_scope": "clean-machine" if clean_machine_verified else "local-only",
        "working_directory": str(Path.cwd()),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "host_fingerprint": host_fingerprint,
    }


def run_clean_rebuild_checks(
    commands: Sequence[str] | None = None,
    *,
    cwd: str | Path | None = None,
    timeout_s: int = 1800,
) -> tuple[CleanRebuildCommandResult, ...]:
    """Run local rebuild commands and return auditable outcomes.

    This intentionally records local command evidence only. A full-submission
    clean-machine pass still requires the caller to provide independent clean-machine
    verification through ``clean_machine_verified=True``.
    """

    command_list = tuple(commands or CLEAN_REBUILD_DEFAULT_COMMANDS)
    results: list[CleanRebuildCommandResult] = []
    for command in command_list:
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=Path(cwd) if cwd is not None else None,
                shell=True,
                check=False,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
            duration = time.monotonic() - started
            results.append(
                CleanRebuildCommandResult(
                    command=command,
                    exit_code=int(completed.returncode),
                    duration_s=duration,
                    stdout_tail=_tail_output(completed.stdout),
                    stderr_tail=_tail_output(completed.stderr),
                    timed_out=False,
                )
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            results.append(
                CleanRebuildCommandResult(
                    command=command,
                    exit_code=124,
                    duration_s=duration,
                    stdout_tail=_tail_output(exc.stdout),
                    stderr_tail=_tail_output(exc.stderr),
                    timed_out=True,
                )
            )
    return tuple(results)


def run_clean_environment_rebuild_checks(
    commands: Sequence[str],
    *,
    cwd: str | Path | None = None,
    timeout_s: int = 1800,
) -> tuple[CleanRebuildCommandResult, ...]:
    """Run clean-environment commands and stop at the first failed prerequisite."""

    results: list[CleanRebuildCommandResult] = []
    for command in commands:
        result = run_clean_rebuild_checks((command,), cwd=cwd, timeout_s=timeout_s)[0]
        results.append(result)
        if not result.passed:
            break
    return tuple(results)


def run_clean_machine_availability_checks(
    commands: Sequence[str] | None = None,
    *,
    cwd: str | Path | None = None,
    timeout_s: int = 10,
) -> tuple[CleanRebuildCommandResult, ...]:
    """Run non-mutating probes for local clean-machine execution surfaces."""

    return run_clean_rebuild_checks(
        commands or CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS,
        cwd=cwd,
        timeout_s=timeout_s,
    )


def _container_runtime_accessible(
    command_results: Sequence[CleanRebuildCommandResult] | None,
) -> bool:
    if command_results is None:
        return False
    return any(
        result.passed and result.command in CLEAN_MACHINE_CONTAINER_RUNTIME_COMMANDS
        for result in command_results
    )


def _any_command_passed(
    command_results: Sequence[CleanRebuildCommandResult] | None,
    commands: frozenset[str],
) -> bool:
    if command_results is None:
        return False
    return any(result.passed and result.command in commands for result in command_results)


def build_clean_machine_availability_report(
    output: str | Path = DEFAULT_CLEAN_MACHINE_AVAILABILITY_PATH,
    *,
    command_results: Sequence[CleanRebuildCommandResult] | None = None,
    commands: Sequence[str] | None = None,
    status: str | None = None,
    generated_at_utc: str | None = None,
    notes: Sequence[str] | None = None,
) -> Path:
    """Write local host availability evidence without certifying clean-machine status."""

    target = Path(output)
    ensure_dir(target.parent)
    command_list = tuple(
        commands
        or (
            tuple(result.command for result in command_results)
            if command_results is not None
            else CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
        )
    )
    runtime_accessible = _container_runtime_accessible(command_results)
    namespace_tool_available = _any_command_passed(
        command_results,
        CLEAN_MACHINE_NAMESPACE_TOOL_COMMANDS,
    )
    vm_tool_available = _any_command_passed(
        command_results,
        CLEAN_MACHINE_VM_TOOL_COMMANDS,
    )
    remote_handoff_tool_available = _any_command_passed(
        command_results,
        CLEAN_MACHINE_REMOTE_HANDOFF_TOOL_COMMANDS,
    )
    if status is None:
        if command_results is None:
            status = "recorded"
        elif runtime_accessible:
            status = "container-runtime-accessible"
        else:
            status = "blocked"
    generated_at_utc = generated_at_utc or datetime.now(UTC).replace(
        microsecond=0
    ).isoformat()
    notes = notes or ()

    lines = [
        "# Clean-Machine Availability Report",
        "",
        f"Status: {status}",
        "Clean machine verified: false",
        f"Generated at UTC: `{generated_at_utc}`",
        f"Container runtime accessible: {str(runtime_accessible).lower()}",
        f"Namespace isolation tool available: {str(namespace_tool_available).lower()}",
        f"VM binary available: {str(vm_tool_available).lower()}",
        f"Remote handoff tool available: {str(remote_handoff_tool_available).lower()}",
        "",
        "## Purpose",
        "",
        "This report records whether the current host can launch a container or "
        "equivalent execution surface for the external clean-machine handoff.",
        "It is diagnostic evidence only; it is not a clean-machine rebuild.",
        "",
        "## Commands",
        "",
    ]
    lines.extend(f"- `{command}`" for command in command_list)
    if command_results is not None:
        lines.extend(["", "## Probe Results", ""])
        for result in command_results:
            lines.extend(
                [
                    f"- Command: `{result.command}`",
                    f"  - exit_code: {result.exit_code}",
                    f"  - passed: {str(result.passed).lower()}",
                    f"  - duration_s: {result.duration_s:.3f}",
                    f"  - timed_out: {str(result.timed_out).lower()}",
                ]
            )
            if result.stdout_tail:
                lines.append(f"  - stdout_tail: `{result.stdout_tail}`")
            if result.stderr_tail:
                lines.append(f"  - stderr_tail: `{result.stderr_tail}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `container-runtime-accessible` means a local Docker, Podman, LXD, or "
            "Incus version probe succeeded; it still does not prove a fresh external "
            "rebuild.",
            "- Namespace or VM binaries such as Bubblewrap or QEMU are recorded as "
            "availability facts, but they are not treated as clean-machine proof "
            "without a successful full handoff run.",
            "- Remote handoff tools such as SSH or rsync are recorded as availability "
            "facts for VM-based execution, but a passing remote run is still required.",
            "- `blocked` means these probes did not prove that this session can launch "
            "a usable clean-machine execution surface.",
            "- Use `clean_machine_handoff.md` or "
            "`scripts/run_clean_machine_handoff.sh` on a fresh host, VM, or container "
            "with the required data paths provisioned. Use "
            "`scripts/run_clean_machine_remote_handoff.sh` when the fresh VM is "
            "reachable only through SSH.",
            "",
            "## Boundary",
            "",
            "- This artifact must not be used to satisfy `clean_rebuild.md`, "
            "`implementation-checklist`, or `claim-gate` clean-machine requirements.",
            "- Full-submission readiness still requires `clean_rebuild.md` with "
            "`Status: pass`, `Clean machine verified: true`, "
            "`Verification scope: clean-machine`, and host run metadata from a real "
            "clean host.",
        ]
    )
    if notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in notes)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def run_package_build_checks(
    commands: Sequence[str] | None = None,
    *,
    build_dir: str | Path = DEFAULT_PACKAGE_BUILD_DIR,
    cwd: str | Path | None = None,
    timeout_s: int = 1800,
) -> tuple[CleanRebuildCommandResult, ...]:
    """Run local package-build commands and return auditable outcomes."""

    ensure_dir(Path(cwd or ".") / build_dir)
    return run_clean_rebuild_checks(
        commands or package_build_default_commands(build_dir=build_dir),
        cwd=cwd,
        timeout_s=timeout_s,
    )


def build_package_build_report(
    output: str | Path = DEFAULT_PACKAGE_BUILD_REPORT_PATH,
    *,
    build_dir: str | Path = DEFAULT_PACKAGE_BUILD_DIR,
    command_results: Sequence[CleanRebuildCommandResult] | None = None,
    commands: Sequence[str] | None = None,
    wheel_path: str | Path | None = None,
    status: str | None = None,
    notes: Sequence[str] | None = None,
) -> Path:
    """Write local package distribution-build evidence."""

    target = Path(output)
    ensure_dir(target.parent)
    commands = tuple(commands or package_build_default_commands(build_dir=build_dir))
    wheel = Path(wheel_path) if wheel_path is not None else _find_latest_wheel(build_dir)
    inspection = inspect_package_wheel(wheel) if wheel is not None and wheel.exists() else None
    commands_passed = command_results is not None and all(
        result.passed for result in command_results
    )
    if status is None:
        if command_results is None and inspection is None:
            status = "recorded"
        elif commands_passed and inspection is not None and inspection.passed:
            status = "pass"
        else:
            status = "blocked"
    notes = notes or (
        "This artifact records local wheel-build installability evidence.",
        "It does not certify a clean-machine rebuild.",
    )
    lines = [
        "# Package Build Report",
        "",
        f"Status: {status}",
        f"Build directory: `{build_dir}`",
        "Clean machine verified: false",
        "",
        "Boundary:",
        "- This artifact verifies that the package can build a wheel locally.",
        "- It does not certify a clean-machine rebuild and does not satisfy the "
        "full-submission clean-rebuild gate.",
        "",
        "Commands:",
    ]
    lines.extend(f"- `{command}`" for command in commands)
    if command_results is not None:
        lines.extend(["", "Command results:"])
        for result in command_results:
            lines.extend(
                [
                    f"- Command: `{result.command}`",
                    f"  - exit_code: {result.exit_code}",
                    f"  - duration_s: {result.duration_s:.3f}",
                    f"  - timed_out: {str(result.timed_out).lower()}",
                ]
            )
            if result.stdout_tail:
                lines.append(f"  - stdout_tail: `{result.stdout_tail}`")
            if result.stderr_tail:
                lines.append(f"  - stderr_tail: `{result.stderr_tail}`")
    lines.extend(["", "Wheel inspection:"])
    if inspection is None:
        lines.append("- Wheel artifact: `missing`")
    else:
        lines.extend(
            [
                f"- Wheel artifact: `{inspection.wheel_path}`",
                f"- Wheel size bytes: {inspection.wheel_size_bytes}",
                f"- Metadata name: `{inspection.metadata_name}`",
                f"- Requires-Python: `{inspection.requires_python}`",
                f"- Contains package: {str(inspection.contains_package).lower()}",
                f"- Contains CLI: {str(inspection.contains_cli).lower()}",
            ]
        )
    lines.extend(["", "Notes:"])
    lines.extend(f"- {note}" for note in notes)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_clean_rebuild_report(
    output: str | Path,
    *,
    status: str = "local-pass",
    clean_machine_verified: bool = False,
    commands: Sequence[str] | None = None,
    notes: Sequence[str] | None = None,
    command_results: Sequence[CleanRebuildCommandResult] | None = None,
    run_metadata: dict[str, str] | None = None,
) -> Path:
    """Write the clean-rebuild gate artifact without overstating verification."""

    target = Path(output)
    ensure_dir(target.parent)
    commands = commands or (
        tuple(result.command for result in command_results)
        if command_results is not None
        else CLEAN_REBUILD_DEFAULT_COMMANDS
    )
    notes = notes or (
        "This artifact records the rebuild command set.",
        "Full submission requires rerunning on a clean machine and setting status to pass.",
    )
    metadata = run_metadata or _clean_rebuild_run_metadata(
        clean_machine_verified=clean_machine_verified
    )
    lines = [
        "# Clean Rebuild Report",
        "",
        f"Status: {status}",
        f"Clean machine verified: {str(clean_machine_verified).lower()}",
        "",
        "## Run Metadata",
        "",
        f"- Generated at UTC: `{metadata.get('generated_at_utc', 'unknown')}`",
        f"- Verification scope: `{metadata.get('verification_scope', 'unknown')}`",
        f"- Working directory: `{metadata.get('working_directory', 'unknown')}`",
        f"- Python executable: `{metadata.get('python_executable', 'unknown')}`",
        f"- Python version: `{metadata.get('python_version', 'unknown')}`",
        f"- Platform: `{metadata.get('platform', 'unknown')}`",
        f"- Machine: `{metadata.get('machine', 'unknown')}`",
        f"- Host fingerprint: `{metadata.get('host_fingerprint', 'unknown')}`",
        "",
        "## Commands",
        "",
    ]
    lines.extend(f"- `{command}`" for command in commands)
    if command_results is not None:
        lines.extend(["", "Command results:"])
        for result in command_results:
            lines.extend(
                [
                    f"- Command: `{result.command}`",
                    f"  - exit_code: {result.exit_code}",
                    f"  - duration_s: {result.duration_s:.3f}",
                    f"  - timed_out: {str(result.timed_out).lower()}",
                ]
            )
            if result.stdout_tail:
                lines.append(f"  - stdout_tail: `{result.stdout_tail}`")
            if result.stderr_tail:
                lines.append(f"  - stderr_tail: `{result.stderr_tail}`")
    lines.extend(["", "Notes:"])
    lines.extend(f"- {note}" for note in notes)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_clean_environment_rebuild_report(
    output: str | Path = DEFAULT_CLEAN_ENVIRONMENT_REBUILD_PATH,
    *,
    env_name: str = DEFAULT_CLEAN_ENVIRONMENT_NAME,
    environment_file: str | Path = "environment.lock.yml",
    command_results: Sequence[CleanRebuildCommandResult] | None = None,
    commands: Sequence[str] | None = None,
    status: str | None = None,
    notes: Sequence[str] | None = None,
) -> Path:
    """Write clean-environment preflight evidence without claiming clean-machine status."""

    target = Path(output)
    ensure_dir(target.parent)
    commands = tuple(
        commands
        or (
            tuple(result.command for result in command_results)
            if command_results is not None
            else clean_environment_default_commands(
                env_name=env_name,
                environment_file=environment_file,
            )
        )
    )
    if status is None:
        if command_results is None:
            status = "recorded"
        else:
            status = "pass" if all(result.passed for result in command_results) else "blocked"
    notes = notes or ()
    lines = [
        "# Clean Environment Rebuild Report",
        "",
        f"Status: {status}",
        f"Environment: `{env_name}`",
        f"Environment file: `{environment_file}`",
        "Clean machine verified: false",
        "",
        "Boundary:",
        "- This artifact is a fresh-conda-environment preflight.",
        "- It does not certify a clean-machine rebuild and does not satisfy the "
        "full-submission claim gate.",
        "",
        "Commands:",
    ]
    lines.extend(f"- `{command}`" for command in commands)
    if command_results is not None:
        lines.extend(["", "Command results:"])
        for result in command_results:
            lines.extend(
                [
                    f"- Command: `{result.command}`",
                    f"  - exit_code: {result.exit_code}",
                    f"  - duration_s: {result.duration_s:.3f}",
                    f"  - timed_out: {str(result.timed_out).lower()}",
                ]
            )
            if result.stdout_tail:
                lines.append(f"  - stdout_tail: `{result.stdout_tail}`")
            if result.stderr_tail:
                lines.append(f"  - stderr_tail: `{result.stderr_tail}`")
    if notes:
        lines.extend(["", "Notes:"])
        lines.extend(f"- {note}" for note in notes)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
