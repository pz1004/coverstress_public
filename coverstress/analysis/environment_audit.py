"""Environment and dependency provenance audit helpers."""

from __future__ import annotations

import importlib
import re
import sys
import tomllib
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.utils import ensure_dir, load_yaml

DEFAULT_CORE_DEPS = ("numpy", "scipy", "sklearn", "pandas", "yaml")
DEFAULT_PLANNED_DEPS = (
    "matplotlib",
    "xgboost",
    "mapie",
    "crepes",
    "torch",
    "torchvision",
    "torchcp",
    "folktables",
    "openml",
    "datasets",
    "gdown",
    "statsmodels",
    "pmdarima",
    "pytest",
    "ruff",
)

MODULE_PACKAGE_NAMES = {
    "sklearn": ("scikit-learn",),
    "yaml": ("PyYAML",),
    "torch": ("torch", "pytorch"),
}


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _row(
    *,
    check_id: str,
    scope: str,
    expected: Any,
    observed: Any,
    passed: bool,
    reason: str,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "scope": scope,
        "expected": str(expected),
        "observed": str(observed),
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "reason": reason,
    }


def _parse_version_prefix(value: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\.(\d+)", value)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _python_spec_allows(spec: str, expected_python: str) -> bool:
    expected = _parse_version_prefix(expected_python)
    if expected is None:
        return False
    clauses = [clause.strip() for clause in spec.split(",") if clause.strip()]
    if not clauses:
        return False
    for clause in clauses:
        op_match = re.match(r"(>=|<=|==|>|<|~=)?\s*(\d+(?:\.\d+)*)", clause)
        if op_match is None:
            return expected_python in clause
        op = op_match.group(1) or "=="
        version = _parse_version_prefix(op_match.group(2))
        if version is None:
            return False
        if op == ">=" and not (expected >= version):
            return False
        if op == ">" and not (expected > version):
            return False
        if op == "<=" and not (expected <= version):
            return False
        if op == "<" and not (expected < version):
            return False
        if op == "==" and not (expected == version):
            return False
        if op == "~=" and not (expected >= version and expected[0] == version[0]):
            return False
    return True


def _normal_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9_.-]+)", requirement)
    if match is None:
        return ""
    return _normal_name(match.group(1))


def _package_names(module_name: str) -> tuple[str, ...]:
    names = MODULE_PACKAGE_NAMES.get(module_name, (module_name,))
    return tuple(_normal_name(name) for name in names)


def _load_pyproject_dependencies(path: Path) -> tuple[str | None, set[str]]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    project = data.get("project", {})
    requires_python = project.get("requires-python")
    dependencies = project.get("dependencies", [])
    optional = project.get("optional-dependencies", {})
    declared = {_requirement_name(str(requirement)) for requirement in dependencies}
    if isinstance(optional, dict):
        for group in optional.values():
            if isinstance(group, list):
                declared.update(_requirement_name(str(requirement)) for requirement in group)
    declared.discard("")
    return str(requires_python) if requires_python is not None else None, declared


def _flatten_lock_specs(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        specs: list[str] = []
        for item in value:
            specs.extend(_flatten_lock_specs(item))
        return specs
    if isinstance(value, dict):
        specs = []
        for item in value.values():
            specs.extend(_flatten_lock_specs(item))
        return specs
    return []


def _load_lock_dependencies(path: Path) -> tuple[str | None, set[str]]:
    data = load_yaml(path)
    specs = _flatten_lock_specs(data.get("dependencies", []))
    declared = {_requirement_name(spec) for spec in specs}
    declared.discard("")
    python_pin = next((spec for spec in specs if _requirement_name(spec) == "python"), None)
    return python_pin, declared


def _module_version(module_name: str) -> tuple[bool, str, str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            module = importlib.import_module(module_name)
    except Exception as exc:
        return False, "not-importable", f"{exc.__class__.__name__}: {exc}"
    version = getattr(module, "__version__", None)
    if version is not None:
        return True, str(version), "imported"
    for package_name in MODULE_PACKAGE_NAMES.get(module_name, (module_name,)):
        try:
            return True, metadata.version(package_name), "imported"
        except metadata.PackageNotFoundError:
            continue
    return True, "unknown", "imported"


def _dependency_declared(declared: set[str], module_name: str) -> bool:
    return any(name in declared for name in _package_names(module_name))


def build_environment_audit_report(
    output: str | Path | None = None,
    *,
    expected_python: str = "3.12",
    pyproject_path: str | Path | None = "pyproject.toml",
    lock_path: str | Path | None = "environment.lock.yml",
    core_deps: tuple[str, ...] = DEFAULT_CORE_DEPS,
    planned_deps: tuple[str, ...] = DEFAULT_PLANNED_DEPS,
) -> pd.DataFrame:
    """Build a machine-readable report for the guide-level environment contract."""

    rows: list[dict[str, Any]] = []
    observed_python = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    observed_major_minor = f"{sys.version_info.major}.{sys.version_info.minor}"
    rows.append(
        _row(
            check_id="python_version_exact",
            scope="runtime",
            expected=expected_python,
            observed=observed_python,
            passed=observed_major_minor == expected_python,
            reason=(
                "runtime_python_matches"
                if observed_major_minor == expected_python
                else "runtime_python_mismatch"
            ),
        )
    )

    pyproject_deps: set[str] = set()
    if pyproject_path is not None:
        path = Path(pyproject_path)
        if path.exists():
            requires_python, pyproject_deps = _load_pyproject_dependencies(path)
            passed = requires_python is not None and _python_spec_allows(
                requires_python, expected_python
            )
            rows.append(
                _row(
                    check_id="pyproject_requires_python",
                    scope="pyproject",
                    expected=f"allows {expected_python}",
                    observed=requires_python or "missing",
                    passed=passed,
                    reason="pyproject_python_allows_expected"
                    if passed
                    else "pyproject_python_missing_or_disallows_expected",
                )
            )
        else:
            rows.append(
                _row(
                    check_id="pyproject_requires_python",
                    scope="pyproject",
                    expected=f"allows {expected_python}",
                    observed=f"missing:{path}",
                    passed=False,
                    reason="pyproject_missing",
                )
            )

    lock_deps: set[str] = set()
    if lock_path is not None:
        path = Path(lock_path)
        if path.exists():
            python_pin, lock_deps = _load_lock_dependencies(path)
            expected_pin = f"python={expected_python}"
            passed = python_pin is not None and python_pin.startswith(expected_pin)
            rows.append(
                _row(
                    check_id="lock_python_pin",
                    scope="environment_lock",
                    expected=expected_pin,
                    observed=python_pin or "missing",
                    passed=passed,
                    reason="lock_python_pin_matches"
                    if passed
                    else "lock_python_pin_missing_or_mismatch",
                )
            )
        else:
            rows.append(
                _row(
                    check_id="lock_python_pin",
                    scope="environment_lock",
                    expected=f"python={expected_python}",
                    observed=f"missing:{path}",
                    passed=False,
                    reason="lock_missing",
                )
            )

    for tier, modules in (("core", core_deps), ("planned", planned_deps)):
        for module_name in modules:
            imported, observed, reason = _module_version(module_name)
            rows.append(
                _row(
                    check_id=f"{tier}_dependency_import:{module_name}",
                    scope="runtime_dependency",
                    expected="importable",
                    observed=observed,
                    passed=imported,
                    reason=reason if imported else f"dependency_import_failed:{reason}",
                )
            )
            if pyproject_path is not None:
                declared = _dependency_declared(pyproject_deps, module_name)
                rows.append(
                    _row(
                        check_id=f"{tier}_dependency_pyproject:{module_name}",
                        scope="pyproject_dependency",
                        expected="declared",
                        observed="declared" if declared else "missing",
                        passed=declared,
                        reason="pyproject_dependency_declared"
                        if declared
                        else "pyproject_dependency_missing",
                    )
                )
            if lock_path is not None:
                declared = _dependency_declared(lock_deps, module_name)
                rows.append(
                    _row(
                        check_id=f"{tier}_dependency_lock:{module_name}",
                        scope="environment_lock_dependency",
                        expected="declared",
                        observed="declared" if declared else "missing",
                        passed=declared,
                        reason=(
                            "lock_dependency_declared" if declared else "lock_dependency_missing"
                        ),
                    )
                )
    frame = pd.DataFrame(rows)
    if output is not None:
        _write_csv(frame, output)
    return frame


def assert_environment_audit_pass(
    output: str | Path | None = None,
    *,
    expected_python: str = "3.12",
    pyproject_path: str | Path | None = "pyproject.toml",
    lock_path: str | Path | None = "environment.lock.yml",
    core_deps: tuple[str, ...] = DEFAULT_CORE_DEPS,
    planned_deps: tuple[str, ...] = DEFAULT_PLANNED_DEPS,
) -> pd.DataFrame:
    """Build the environment-audit report and raise if any row fails."""

    frame = build_environment_audit_report(
        output,
        expected_python=expected_python,
        pyproject_path=pyproject_path,
        lock_path=lock_path,
        core_deps=core_deps,
        planned_deps=planned_deps,
    )
    failed = frame.loc[~frame["passed"]]
    if not failed.empty:
        details = ", ".join(
            f"{row.check_id}:{row.reason}" for row in failed.itertuples(index=False)
        )
        raise ValueError(f"environment audit failed: {details}")
    return frame
