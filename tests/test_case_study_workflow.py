from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from coverstress.workflows.case_study import (
    CASE_STUDY_CELL_COUNT,
    build_expected_cells,
    reproduce_case_study,
)


def test_installed_resources_declare_exact_case_study_universe() -> None:
    expected = build_expected_cells()
    assert len(expected) == CASE_STUDY_CELL_COUNT
    keys = [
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
    assert not expected.duplicated(keys).any()
    assert expected["source_config"].str.startswith("coverstress.resources/").all()


def test_plan_only_requires_no_dataset_archive_and_fails_closed(
    tmp_path: Path,
) -> None:
    output = reproduce_case_study(tmp_path, plan_only=True)
    assert isinstance(output, Path)
    assert output.is_file()
    assert len(pd.read_csv(output)) == CASE_STUDY_CELL_COUNT
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        reproduce_case_study(tmp_path, plan_only=True)
