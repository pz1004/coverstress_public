import json
from pathlib import Path

import pandas as pd

from coverstress.harness.aggregate import aggregate_results
from coverstress.harness.run_group import run_group

PUBLIC_ROOT = Path(__file__).resolve().parents[1]


def _records(path: Path) -> list[dict]:
    return [json.loads(item.read_text(encoding="utf-8")) for item in sorted(path.glob("*.json"))]


def test_smoke_group_writes_deterministic_records_and_aggregate(tmp_path: Path) -> None:
    config = PUBLIC_ROOT / "configs/experiments/smoke_synthetic.yaml"
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    records_a = run_group(config, output=out_a)
    records_b = run_group(config, output=out_b)
    assert len(records_a) == 18
    assert len(records_b) == 18
    assert _records(out_a) == _records(out_b)
    assert {record.divergence_heldout for record in records_a} == {True}
    assert all((record.divergence_heldout_eval_n or 0) > 0 for record in records_a)
    assert all(item["divergence_heldout"] is True for item in _records(out_a))

    csv_path = tmp_path / "summary.csv"
    frame = aggregate_results(out_a, output=csv_path)
    assert csv_path.exists()
    loaded = pd.read_csv(csv_path)
    assert len(frame) == len(loaded)
    assert {"method", "rho", "cov_mean", "vr_0p02", "vr_0p02_ci_lo", "vr_0p02_ci_hi"}.issubset(
        set(loaded.columns)
    )
