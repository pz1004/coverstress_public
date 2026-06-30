"""Build current full-ledger table and figure-data artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from coverstress.analysis.make_figures import (
    make_figure2_data,
    make_figure4_data,
    make_figure5_data,
)
from coverstress.analysis.make_tables import (
    make_table1,
    make_table2,
    make_table3,
    make_table_a1,
    make_table_s1,
)
from coverstress.harness.aggregate import load_records_from_results
from coverstress.utils import ensure_dir

CURRENT_TABLE_FIGURE_ARTIFACTS = {
    "table1": Path("tables/p10_table1_current.csv"),
    "table2": Path("tables/p10_table2_current.csv"),
    "table3": Path("tables/p10_table3_current.csv"),
    "table_s1": Path("tables/p10_table_s1_current.csv"),
    "table_a1": Path("tables/p10_table_a1_current.csv"),
    "figure2": Path("figures/p10_figure2_current.csv"),
    "figure4": Path("figures/p10_figure4_current.csv"),
    "figure5": Path("figures/p10_figure5_current.csv"),
}


def discover_result_roots(results_root: str | Path) -> tuple[Path, ...]:
    """Return result directories containing JSON records below a root directory."""

    root = Path(results_root)
    if any(root.glob("*.json")):
        return (root,)
    return tuple(
        sorted(path for path in root.iterdir() if path.is_dir() and any(path.glob("*.json")))
    )


def _normalise_results(results: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    if isinstance(results, str | Path):
        return discover_result_roots(results)
    return tuple(Path(result) for result in results)


def _row_count(path: Path) -> int:
    return int(len(pd.read_csv(path)))


def build_current_artifact_bundle(
    results: str | Path | Sequence[str | Path] = "results",
    *,
    artifact_paths: dict[str, Path] | None = None,
    manifest_output: str | Path | None = "tables/p10_current_artifacts_manifest.csv",
) -> pd.DataFrame:
    """Build the current table/figure-data artifact bundle from JSON result roots."""

    result_roots = _normalise_results(results)
    if not result_roots:
        raise ValueError(f"no JSON result roots found under {results}")
    paths = dict(CURRENT_TABLE_FIGURE_ARTIFACTS)
    if artifact_paths:
        paths.update({key: Path(value) for key, value in artifact_paths.items()})
    records = load_records_from_results(result_roots)

    builders = {
        "table1": make_table1,
        "table2": make_table2,
        "table3": make_table3,
        "table_s1": make_table_s1,
        "table_a1": make_table_a1,
        "figure2": make_figure2_data,
        "figure4": make_figure4_data,
        "figure5": make_figure5_data,
    }
    rows: list[dict] = []
    for key, builder in builders.items():
        output = paths[key]
        frame = builder(records, output)
        rows.append(
            {
                "artifact_key": key,
                "path": str(output),
                "row_count": int(len(frame)),
                "result_root_count": len(result_roots),
                "status": "pass",
            }
        )
    manifest = pd.DataFrame(rows)
    if manifest_output is not None:
        target = Path(manifest_output)
        ensure_dir(target.parent)
        manifest.to_csv(target, index=False)
    return manifest
