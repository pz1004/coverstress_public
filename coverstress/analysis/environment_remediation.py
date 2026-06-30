"""Non-mutating environment remediation report helpers."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coverstress.utils import ensure_dir

DEFAULT_ENVIRONMENT_REMEDIATION_PATH = Path("environment_remediation.md")


@dataclass(frozen=True)
class CondaPackageChange:
    """A package entry from a conda dry-run action block."""

    action: str
    name: str
    version: str
    build: str
    channel: str

    @property
    def spec(self) -> str:
        parts = [self.name, self.version]
        if self.build:
            parts.append(self.build)
        if self.channel:
            parts.append(f"[{self.channel}]")
        return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class CondaDryRunEvidence:
    """Parsed evidence from `conda install --dry-run --json`."""

    command: tuple[str, ...]
    exit_code: int
    success: bool
    link: tuple[CondaPackageChange, ...]
    unlink: tuple[CondaPackageChange, ...]
    fetch: tuple[CondaPackageChange, ...]
    error: str = ""
    stdout_tail: str = ""
    stderr_tail: str = ""

    @property
    def target_python(self) -> CondaPackageChange | None:
        return next((entry for entry in self.link if entry.name == "python"), None)


@dataclass(frozen=True)
class EnvironmentBackupArtifact:
    """Read-only pre-mutation export written before changing a conda environment."""

    label: str
    path: str
    command: tuple[str, ...]
    exit_code: int
    status: str
    line_count: int
    byte_count: int
    stderr_tail: str = ""


def _current_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _json_from_conda_output(text: str) -> dict[str, Any]:
    """Parse conda JSON while tolerating warning text around the object."""

    if not text.strip():
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        stop = text.rfind("}")
        if start < 0 or stop < start:
            raise
        value = json.loads(text[start : stop + 1])
    if not isinstance(value, dict):
        raise ValueError("conda dry-run JSON must be an object")
    return value


def _package_change(action: str, value: Any) -> CondaPackageChange:
    if isinstance(value, str):
        return CondaPackageChange(
            action=action,
            name=value.split("-")[0] if value else "unknown",
            version="",
            build="",
            channel="",
        )
    if not isinstance(value, dict):
        return CondaPackageChange(
            action=action,
            name="unknown",
            version="",
            build="",
            channel="",
        )
    channel = value.get("channel") or value.get("schannel") or value.get("base_url") or ""
    return CondaPackageChange(
        action=action,
        name=str(value.get("name") or "unknown"),
        version=str(value.get("version") or ""),
        build=str(value.get("build_string") or value.get("build") or ""),
        channel=str(channel),
    )


def parse_conda_dry_run_json(
    payload: dict[str, Any],
    *,
    command: tuple[str, ...] = (),
    exit_code: int = 0,
    stdout_tail: str = "",
    stderr_tail: str = "",
) -> CondaDryRunEvidence:
    """Return structured package-change evidence from a conda dry-run payload."""

    actions = payload.get("actions", {})
    if not isinstance(actions, dict):
        actions = {}
    link = tuple(_package_change("link", entry) for entry in actions.get("LINK", []) or [])
    unlink = tuple(_package_change("unlink", entry) for entry in actions.get("UNLINK", []) or [])
    fetch = tuple(_package_change("fetch", entry) for entry in actions.get("FETCH", []) or [])
    error = str(payload.get("error") or payload.get("message") or "")
    success_value = payload.get("success")
    success = bool(success_value) if success_value is not None else exit_code == 0 and not error
    return CondaDryRunEvidence(
        command=command,
        exit_code=int(exit_code),
        success=success,
        link=link,
        unlink=unlink,
        fetch=fetch,
        error=error,
        stdout_tail=stdout_tail[-600:],
        stderr_tail=stderr_tail[-600:],
    )


def run_conda_python_dry_run(
    *,
    env_name: str,
    expected_python: str,
    conda_executable: str = "conda",
    timeout_s: int = 600,
) -> CondaDryRunEvidence:
    """Run a read-only conda solve for the requested Python version."""

    command = (
        conda_executable,
        "install",
        "-n",
        env_name,
        f"python={expected_python}",
        "--dry-run",
        "--json",
    )
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        return CondaDryRunEvidence(
            command=command,
            exit_code=124,
            success=False,
            link=(),
            unlink=(),
            fetch=(),
            error=f"conda dry-run timed out after {timeout_s}s",
            stdout_tail=(exc.stdout or "")[-600:] if isinstance(exc.stdout, str) else "",
            stderr_tail=(exc.stderr or "")[-600:] if isinstance(exc.stderr, str) else "",
        )
    except OSError as exc:
        return CondaDryRunEvidence(
            command=command,
            exit_code=127,
            success=False,
            link=(),
            unlink=(),
            fetch=(),
            error=f"{exc.__class__.__name__}: {exc}",
        )

    try:
        payload = _json_from_conda_output(completed.stdout)
    except (json.JSONDecodeError, ValueError) as exc:
        payload = {"success": False, "error": f"invalid conda JSON: {exc}"}
    return parse_conda_dry_run_json(
        payload,
        command=command,
        exit_code=completed.returncode,
        stdout_tail=completed.stdout,
        stderr_tail=completed.stderr,
    )


def run_conda_history_export(
    *,
    env_name: str,
    conda_executable: str = "conda",
    timeout_s: int = 120,
) -> str:
    """Read the user-requested environment history without changing it."""

    command = [conda_executable, "env", "export", "-n", env_name, "--from-history"]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if completed.returncode != 0:
        return completed.stderr.strip()
    return completed.stdout


def _run_backup_command(
    command: tuple[str, ...],
    *,
    timeout_s: int,
) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        return 124, stdout, stderr or f"command timed out after {timeout_s}s"
    except OSError as exc:
        return 127, "", f"{exc.__class__.__name__}: {exc}"
    return int(completed.returncode), completed.stdout, completed.stderr


def write_environment_backup_exports(
    output_dir: str | Path,
    *,
    env_name: str = "des_knn",
    conda_executable: str = "conda",
    timeout_s: int = 300,
) -> tuple[EnvironmentBackupArtifact, ...]:
    """Write read-only environment exports before any in-place Python change."""

    target_dir = Path(output_dir)
    ensure_dir(target_dir)
    commands = (
        (
            "conda_history",
            target_dir / f"{env_name}_history_before_python_change.yml",
            (conda_executable, "env", "export", "-n", env_name, "--from-history"),
        ),
        (
            "conda_explicit",
            target_dir / f"{env_name}_explicit_before_python_change.txt",
            (conda_executable, "list", "-n", env_name, "--explicit"),
        ),
        (
            "pip_freeze",
            target_dir / f"{env_name}_pip_freeze_before_python_change.txt",
            (conda_executable, "run", "-n", env_name, "python", "-m", "pip", "freeze"),
        ),
    )
    artifacts: list[EnvironmentBackupArtifact] = []
    for label, path, command in commands:
        exit_code, stdout, stderr = _run_backup_command(command, timeout_s=timeout_s)
        content = stdout if exit_code == 0 else "\n".join(part for part in (stdout, stderr) if part)
        path.write_text(content, encoding="utf-8")
        artifacts.append(
            EnvironmentBackupArtifact(
                label=label,
                path=str(path),
                command=command,
                exit_code=exit_code,
                status="pass" if exit_code == 0 else "fail",
                line_count=len(content.splitlines()),
                byte_count=len(content.encode("utf-8")),
                stderr_tail=stderr[-600:],
            )
        )
    return tuple(artifacts)


def python_spec_from_history_text(text: str) -> str | None:
    """Extract a `python=...` spec from conda history export text."""

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            stripped = stripped[2:].strip()
        if stripped.startswith("python="):
            return stripped
    return None


def _format_package_list(entries: tuple[CondaPackageChange, ...]) -> list[str]:
    if not entries:
        return ["- none recorded"]
    return [f"- `{entry.spec}`" for entry in entries]


def _format_backup_artifacts(
    artifacts: tuple[EnvironmentBackupArtifact, ...]
) -> list[str]:
    lines = ["## Pre-Mutation Backup Exports", ""]
    if not artifacts:
        lines.append("- none recorded")
        return lines
    for artifact in artifacts:
        lines.append(
            f"- `{artifact.label}`: `{artifact.status}`; path `{artifact.path}`; "
            f"lines `{artifact.line_count}`; bytes `{artifact.byte_count}`; "
            f"exit_code `{artifact.exit_code}`; command `{' '.join(artifact.command)}`"
        )
        if artifact.stderr_tail:
            lines.append(f"  - stderr_tail: `{artifact.stderr_tail.strip()}`")
    return lines


def build_environment_remediation_markdown(
    *,
    env_name: str = "des_knn",
    expected_python: str = "3.12",
    active_python: str | None = None,
    history_text: str | None = None,
    dry_run: CondaDryRunEvidence | None = None,
    backup_artifacts: tuple[EnvironmentBackupArtifact, ...] = (),
) -> str:
    """Build a non-mutating remediation note for the Python-version gate."""

    observed_python = active_python or _current_python_version()
    observed_major_minor = ".".join(observed_python.split(".")[:2])
    runtime_matches = observed_major_minor == expected_python
    history_python = python_spec_from_history_text(history_text or "") or "not recorded"
    target_python = (
        dry_run.target_python.spec
        if dry_run and dry_run.target_python
        else "not required"
        if runtime_matches
        else "not evaluated"
        if dry_run is None
        else "not solved"
    )
    solves_expected = bool(
        dry_run
        and dry_run.success
        and dry_run.target_python is not None
        and dry_run.target_python.version.startswith(f"{expected_python}.")
    )
    command = (
        " ".join(dry_run.command)
        if dry_run and dry_run.command
        else f"conda install -n {env_name} python={expected_python} --dry-run --json"
    )
    dry_run_status = (
        "not_run" if dry_run is None else "success" if dry_run.success else "failed"
    )
    status = (
        "not_required"
        if runtime_matches
        else
        "ready_for_human_approval"
        if solves_expected
        else "needs_solver_evidence"
        if dry_run is None
        else "blocked_or_incomplete"
    )
    lines = [
        "# Environment Remediation",
        "",
        f"- Environment: `{env_name}`",
        f"- Expected Python: `{expected_python}`",
        f"- Active Python: `{observed_python}`",
        f"- Conda history Python spec: `{history_python}`",
        f"- Dry-run command: `{command}`",
        f"- Dry-run solve status: `{dry_run_status}`",
        f"- Target Python package: `{target_python}`",
        f"- Remediation status: `{status}`",
        "",
        "## Interpretation",
        "",
    ]
    if runtime_matches:
        lines.append("- The active runtime already matches the guide-level Python target.")
    else:
        lines.append(
            "- The active runtime does not match the guide-level Python target, so "
            "`environment-audit --assert-pass` must keep failing."
        )
    if runtime_matches:
        lines.append(
            "- No Python-version remediation is required for the active environment."
        )
    elif dry_run is None:
        lines.append(
            "- No read-only conda solve evidence was provided; rerun with "
            "`--run-conda-dry-run` or `--dry-run-json` before using this report for "
            "remediation planning."
        )
    elif solves_expected:
        lines.append(
            f"- The read-only conda solve found a Python {expected_python} transition for "
            "this environment."
        )
    else:
        lines.append(
            f"- The read-only conda solve did not prove a Python {expected_python} "
            "transition for this environment."
        )
    if runtime_matches:
        gate_boundary = (
            "- The remaining full-submission claim-gate condition is a real clean-machine "
            "rebuild: `clean_rebuild.md` must record `Status: pass` with "
            "`Clean machine verified: true`."
        )
    else:
        gate_boundary = (
            f"- The full-submission claim gate should stay blocked until Python "
            f"{expected_python} is active and `clean_rebuild.md` records `Status: pass` "
            "with `Clean machine verified: true`."
        )
    lines.extend(
        [
            "- This report does not mutate the environment and does not satisfy the clean-rebuild "
            "claim gate.",
            "",
            "## Dry-Run Package Changes",
            "",
            f"- Packages to unlink: `{len(dry_run.unlink) if dry_run else 0}`",
            f"- Packages to link: `{len(dry_run.link) if dry_run else 0}`",
            f"- Packages to fetch: `{len(dry_run.fetch) if dry_run else 0}`",
            "",
            "### Unlink",
            *_format_package_list(dry_run.unlink if dry_run else ()),
            "",
            "### Link",
            *_format_package_list(dry_run.link if dry_run else ()),
            "",
            "### Fetch",
            *_format_package_list(dry_run.fetch if dry_run else ()),
            "",
            "## Human-Approved Remediation Commands",
            "",
            "Use one of these paths after deciding whether to mutate `des_knn`.",
            "",
            "### Lower-Risk Clean Environment",
            "",
            "```bash",
            f"conda env create -n coverstress_py{expected_python.replace('.', '')} "
            "-f environment.lock.yml",
            f"conda run -n coverstress_py{expected_python.replace('.', '')} "
            "python -m pip install -e .[dev]",
            f"conda run -n coverstress_py{expected_python.replace('.', '')} "
            "python -m coverstress.cli environment-audit "
            "--output tables/p10_environment_audit_current.csv --assert-pass",
            "```",
            "",
            "### Mutate `des_knn` In Place",
            "",
            "```bash",
            f"conda env export -n {env_name} --from-history > "
            f"{env_name}_history_before_python_change.yml",
            f"conda list -n {env_name} --explicit > "
            f"{env_name}_explicit_before_python_change.txt",
            f"conda run -n {env_name} python -m pip freeze > "
            f"{env_name}_pip_freeze_before_python_change.txt",
            f"conda install -n {env_name} python={expected_python}",
            f"conda run -n {env_name} python -m pip install -e .[dev]",
            f"conda run -n {env_name} python -m coverstress.cli environment-audit "
            "--output tables/p10_environment_audit_current.csv --assert-pass",
            "```",
            "",
            "## Risk Boundary",
            "",
            "- Mutating `des_knn` may require reinstalling pip-installed binary packages.",
            gate_boundary,
        ]
    )
    if backup_artifacts:
        lines.extend(["", *_format_backup_artifacts(backup_artifacts)])
    if dry_run and dry_run.error:
        lines.extend(["", "## Dry-Run Error", "", f"- `{dry_run.error}`"])
    if dry_run and dry_run.stderr_tail:
        lines.extend(["", "## Dry-Run Stderr Tail", "", "```text", dry_run.stderr_tail, "```"])
    return "\n".join(lines) + "\n"


def write_environment_remediation_report(
    output: str | Path = DEFAULT_ENVIRONMENT_REMEDIATION_PATH,
    *,
    env_name: str = "des_knn",
    expected_python: str = "3.12",
    active_python: str | None = None,
    history_text: str | None = None,
    dry_run: CondaDryRunEvidence | None = None,
    backup_artifacts: tuple[EnvironmentBackupArtifact, ...] = (),
) -> Path:
    """Write the non-mutating environment remediation report."""

    target = Path(output)
    ensure_dir(target.parent)
    target.write_text(
        build_environment_remediation_markdown(
            env_name=env_name,
            expected_python=expected_python,
            active_python=active_python,
            history_text=history_text,
            dry_run=dry_run,
            backup_artifacts=backup_artifacts,
        ),
        encoding="utf-8",
    )
    return target
