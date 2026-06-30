"""IEIE SPC submission-readiness checks."""

from __future__ import annotations

import hashlib
import re
import subprocess
import zipfile
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from coverstress.utils import ensure_dir

DEFAULT_IEIE_READINESS_PATH = Path("tables/ieie_submission_readiness_current.csv")
DEFAULT_IEIE_READINESS_SUMMARY_PATH = Path("ieie_submission_readiness.md")

IEIE_READINESS_COLUMNS = [
    "check_id",
    "category",
    "status",
    "passed",
    "observed",
    "required",
    "path",
    "notes",
]

PLACEHOLDER_PATTERNS = {
    "author_names": "Author Name",
    "running_author": "Author et al.",
    "affiliation": "Affiliation",
    "email": "email@example.com",
    "corresponding_author": "Corresponding Author",
    "biography": "Author biography will be inserted",
}

EXPECTED_PACKAGE_FILES = {
    "README.md",
    "SHA256SUMS",
    "audit/ieie_author_metadata_checklist.md",
    "audit/ieie_spc_submission_audit.md",
    "audit/ieie_statistical_support_current.csv",
    "compiled/Template_IEIE SPC_Manuscript.pdf",
    "source/SPC.cls",
    "source/Template_IEIE SPC_Manuscript.tex",
    "source/figure2_current.pdf",
    "source/figure4_current.pdf",
    "source/orcid_mark.jpg",
    "source/picins.sty",
}


def _status(passed: bool) -> str:
    return "pass" if passed else "fail"


def _row(
    *,
    check_id: str,
    category: str,
    passed: bool,
    observed: str,
    required: str,
    path: str | Path,
    notes: str = "",
) -> dict[str, str | bool]:
    return {
        "check_id": check_id,
        "category": category,
        "status": _status(passed),
        "passed": bool(passed),
        "observed": observed,
        "required": required,
        "path": str(path),
        "notes": notes,
    }


def _word_count(text: str) -> int:
    words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", text)
    return len(words)


def _extract_environment(source: str, name: str) -> str:
    pattern = rf"\\begin\{{{re.escape(name)}\}}(.*?)\\end\{{{re.escape(name)}\}}"
    match = re.search(pattern, source, re.S)
    return match.group(1).strip() if match else ""


def _citation_keys(source: str) -> set[str]:
    keys: set[str] = set()
    for match in re.findall(r"\\cite\{([^}]+)\}", source):
        keys.update(key.strip() for key in match.split(",") if key.strip())
    return keys


def _figure_paths(source: str) -> list[str]:
    return re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source)


def _figure_exists(root: Path, figure: str) -> bool:
    path = root / figure
    if path.exists():
        return True
    return any(
        Path(f"{path}{suffix}").exists() for suffix in [".pdf", ".png", ".jpg", ".jpeg"]
    )


def _pdf_page_count(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        completed = subprocess.run(
            ["pdfinfo", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        completed = None
    if completed is not None and completed.returncode == 0:
        for line in completed.stdout.splitlines():
            if line.startswith("Pages:"):
                try:
                    return int(line.split(":", 1)[1].strip())
                except ValueError:
                    break
    data = path.read_bytes()
    # Works for the local Tectonic PDFs and for uncompressed test fixtures.
    matches = re.findall(rb"/Type\s*/Page\b", data)
    if matches:
        return len(matches)
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_sha_path(raw_path: str) -> str:
    value = raw_path.strip()
    if value.startswith("*"):
        value = value[1:]
    if value.startswith("./"):
        value = value[2:]
    return value


def _validate_sha256sums(package_dir: Path) -> tuple[bool, str]:
    sums_path = package_dir / "SHA256SUMS"
    if not sums_path.exists():
        return False, "missing SHA256SUMS"
    checked = 0
    for line_no, line in enumerate(sums_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            return False, f"malformed SHA256SUMS line {line_no}"
        expected, rel_raw = parts
        rel = _normalise_sha_path(rel_raw)
        target = package_dir / rel
        if not target.exists():
            return False, f"missing hashed file {rel}"
        actual = _sha256(target)
        if actual != expected:
            return False, f"hash mismatch for {rel}"
        checked += 1
    return checked > 0, f"checked {checked} file(s)"


def _zip_contains_expected_files(archive_path: Path) -> tuple[bool, str]:
    if not archive_path.exists():
        return False, "missing archive"
    try:
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                return False, f"zip test failed at {bad_member}"
            names = {name.removeprefix("ieie_spc_submission/") for name in archive.namelist()}
    except zipfile.BadZipFile as exc:
        return False, f"bad zip file: {exc}"
    missing = sorted(EXPECTED_PACKAGE_FILES - names)
    if missing:
        return False, "missing " + ", ".join(missing)
    return True, f"contains {len(EXPECTED_PACKAGE_FILES)} expected file(s)"


def _support_status(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing support CSV"
    frame = pd.read_csv(path)
    if frame.empty:
        return False, "empty support CSV"
    if "status" not in frame.columns:
        return False, "missing status column"
    failed = int((frame["status"].astype(str) != "pass").sum())
    return failed == 0, f"rows={len(frame)}; failed={failed}"


def _write_markdown_summary(
    frame: pd.DataFrame,
    output: Path,
    *,
    archive_path: Path | None = None,
) -> Path:
    ensure_dir(output.parent)
    failed = frame.loc[~frame["passed"].astype(bool)]
    lines = [
        "# IEIE SPC Submission Readiness",
        "",
        f"Overall status: {'ready' if failed.empty else 'not_ready'}",
        f"Checks: {len(frame)}",
        f"Failed checks: {len(failed)}",
    ]
    if archive_path is not None and archive_path.exists():
        lines.append(f"Archive SHA256: `{_sha256(archive_path)}`")
    lines.extend(["", "## Failed Checks"])
    if failed.empty:
        lines.append("- None.")
    else:
        for row in failed.itertuples(index=False):
            lines.append(
                f"- `{row.check_id}`: observed {row.observed}; required {row.required}. {row.notes}"
            )
    lines.extend(["", "## All Checks", ""])
    for row in frame.itertuples(index=False):
        lines.append(
            f"- `{row.check_id}` [{row.status}]: observed {row.observed}; "
            f"required {row.required}."
        )
    output.write_text("\n".join(lines) + "\n")
    return output


def build_ieie_submission_readiness(
    output: str | Path = DEFAULT_IEIE_READINESS_PATH,
    *,
    tex: str | Path = Path("LaTeX/Template_IEIE SPC_Manuscript.tex"),
    pdf: str | Path = Path("LaTeX/Template_IEIE SPC_Manuscript.pdf"),
    log: str | Path = Path("LaTeX/Template_IEIE SPC_Manuscript.log"),
    support: str | Path = Path("tables/ieie_statistical_support_current.csv"),
    package_dir: str | Path | None = Path("build/ieie_spc_submission"),
    package_archive: str | Path | None = Path("build/ieie_spc_submission_package.zip"),
    summary_output: str | Path | None = DEFAULT_IEIE_READINESS_SUMMARY_PATH,
    orcid_scholarone_confirmed: bool = False,
) -> pd.DataFrame:
    """Write a CSV readiness report for the IEIE SPC submission bundle."""

    output_path = Path(output)
    tex_path = Path(tex)
    pdf_path = Path(pdf)
    log_path = Path(log)
    support_path = Path(support)
    package_dir_path = Path(package_dir) if package_dir is not None else None
    archive_path = Path(package_archive) if package_archive is not None else None

    rows: list[dict[str, str | bool]] = []
    source = tex_path.read_text() if tex_path.exists() else ""
    source_dir = tex_path.parent

    rows.append(
        _row(
            check_id="tex_source_exists",
            category="source",
            passed=tex_path.exists(),
            observed="present" if tex_path.exists() else "missing",
            required="present",
            path=tex_path,
        )
    )

    abstract = _extract_environment(source, "abstract")
    abstract_words = _word_count(abstract)
    rows.append(
        _row(
            check_id="abstract_word_count",
            category="venue_format",
            passed=100 <= abstract_words <= 200,
            observed=str(abstract_words),
            required="100..200",
            path=tex_path,
        )
    )

    keyword_text = _extract_environment(source, "keywords")
    keywords = [item.strip() for item in re.split(r"[,;]", keyword_text) if item.strip()]
    rows.append(
        _row(
            check_id="keyword_count",
            category="venue_format",
            passed=5 <= len(keywords) <= 6,
            observed=str(len(keywords)),
            required="5..6",
            path=tex_path,
            notes=", ".join(keywords),
        )
    )

    page_count = _pdf_page_count(pdf_path)
    rows.append(
        _row(
            check_id="regular_paper_page_count",
            category="venue_format",
            passed=page_count is not None and 8 < page_count <= 14,
            observed="unknown" if page_count is None else str(page_count),
            required="more than 8 and within 14",
            path=pdf_path,
        )
    )

    for check_id, pattern in PLACEHOLDER_PATTERNS.items():
        count = source.count(pattern)
        rows.append(
            _row(
                check_id=f"metadata_placeholder_{check_id}",
                category="author_metadata",
                passed=count == 0,
                observed=str(count),
                required="0",
                path=tex_path,
                notes=f"literal placeholder `{pattern}`",
            )
        )

    orcid_count = len(re.findall(r"\\orcid\{[^}]+\}", source))
    rows.append(
        _row(
            check_id="orcid_scholarone_confirmed",
            category="author_metadata",
            passed=orcid_scholarone_confirmed or orcid_count > 0,
            observed=(
                "external-confirmed"
                if orcid_scholarone_confirmed
                else f"orcid_macros={orcid_count}"
            ),
            required="all authors ORCID-linked in ScholarOne",
            path=tex_path,
            notes="Use --orcid-scholarone-confirmed if ORCID is handled outside the TeX source.",
        )
    )

    cite_keys = _citation_keys(source)
    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", source))
    missing_cites = sorted(cite_keys - bibitems)
    unused_refs = sorted(bibitems - cite_keys)
    rows.append(
        _row(
            check_id="citations_match_references",
            category="source",
            passed=not missing_cites and not unused_refs and bool(cite_keys),
            observed=f"cites={len(cite_keys)}; bibitems={len(bibitems)}",
            required="no missing or unused references",
            path=tex_path,
            notes=f"missing={missing_cites}; unused={unused_refs}",
        )
    )

    figures = _figure_paths(source)
    missing_figures = [figure for figure in figures if not _figure_exists(source_dir, figure)]
    rows.append(
        _row(
            check_id="figures_exist",
            category="source",
            passed=not missing_figures and bool(figures),
            observed=f"figures={len(figures)}; missing={len(missing_figures)}",
            required="all included figures present",
            path=source_dir,
            notes=", ".join(missing_figures),
        )
    )

    if log_path.exists():
        log_text = log_path.read_text(errors="replace")
        error_patterns = [
            "Overfull",
            "undefined references",
            "Citation ",
            "LaTeX Warning: Reference",
            "LaTeX Warning: Citation",
        ]
        hits = [pattern for pattern in error_patterns if pattern in log_text]
        passed = not hits
        observed = "none" if passed else ", ".join(hits)
    else:
        passed = False
        observed = "missing log"
    rows.append(
        _row(
            check_id="tex_log_no_blocking_warnings",
            category="build",
            passed=passed,
            observed=observed,
            required="no overfull/citation/reference errors",
            path=log_path,
        )
    )

    support_passed, support_notes = _support_status(support_path)
    rows.append(
        _row(
            check_id="ieie_statistical_support_passes",
            category="evidence",
            passed=support_passed,
            observed=support_notes,
            required="all support rows pass",
            path=support_path,
        )
    )

    if package_dir_path is not None:
        files = {
            str(path.relative_to(package_dir_path))
            for path in package_dir_path.rglob("*")
            if path.is_file()
        } if package_dir_path.exists() else set()
        missing = sorted(EXPECTED_PACKAGE_FILES - files)
        rows.append(
            _row(
                check_id="package_expected_files_present",
                category="package",
                passed=not missing and bool(files),
                observed=f"files={len(files)}; missing={len(missing)}",
                required=f"{len(EXPECTED_PACKAGE_FILES)} expected files",
                path=package_dir_path,
                notes=", ".join(missing),
            )
        )
        sums_passed, sums_notes = _validate_sha256sums(package_dir_path)
        rows.append(
            _row(
                check_id="package_sha256sums_valid",
                category="package",
                passed=sums_passed,
                observed=sums_notes,
                required="all SHA256SUMS entries match package files",
                path=package_dir_path / "SHA256SUMS",
            )
        )

    if archive_path is not None:
        zip_passed, zip_notes = _zip_contains_expected_files(archive_path)
        rows.append(
            _row(
                check_id="package_zip_valid",
                category="package",
                passed=zip_passed,
                observed=zip_notes,
                required="valid zip containing expected submission package files",
                path=archive_path,
            )
        )

    frame = pd.DataFrame(rows, columns=IEIE_READINESS_COLUMNS)
    ensure_dir(output_path.parent)
    frame.to_csv(output_path, index=False)
    if summary_output is not None:
        _write_markdown_summary(frame, Path(summary_output), archive_path=archive_path)
    return frame


def assert_ieie_submission_ready(
    output: str | Path = DEFAULT_IEIE_READINESS_PATH,
    **kwargs: object,
) -> pd.DataFrame:
    """Write the readiness report and raise if any final-upload gate fails."""

    frame = build_ieie_submission_readiness(output, **kwargs)
    failed = frame.loc[~frame["passed"].astype(bool)]
    if not failed.empty:
        failed_ids = ", ".join(failed["check_id"].astype(str))
        raise ValueError(f"IEIE submission readiness failed: {failed_ids}")
    return frame


def failed_check_ids(frame: pd.DataFrame) -> Iterable[str]:
    """Return failed check IDs for concise callers and tests."""

    return frame.loc[~frame["passed"].astype(bool), "check_id"].astype(str).tolist()
