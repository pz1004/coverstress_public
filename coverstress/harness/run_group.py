"""Run a group manifest."""

from __future__ import annotations

from pathlib import Path

from coverstress.harness.run_cell import run_cell
from coverstress.harness.run_electricity_smoke import run_electricity_smoke
from coverstress.harness.run_openml_temporal_smoke import run_openml_temporal_smoke
from coverstress.harness.run_synthetic_temporal_forecast_smoke import (
    run_synthetic_temporal_forecast_smoke,
)
from coverstress.harness.run_tabular_smoke import run_tabular_smoke
from coverstress.harness.run_temporal_smoke import run_temporal_smoke
from coverstress.harness.run_ts_stream_smoke import run_ts_stream_smoke
from coverstress.harness.run_vision_smoke import run_vision_smoke
from coverstress.types import ResultRecord
from coverstress.utils import load_yaml


def run_group(config_path: str | Path, *, output: str | Path) -> list[ResultRecord]:
    config = load_yaml(config_path)
    if config.get("experiment_type") == "tabular_smoke":
        return run_tabular_smoke(config, output=output)
    if config.get("experiment_type") == "openml_temporal_smoke":
        return run_openml_temporal_smoke(config, output=output)
    if config.get("experiment_type") == "temporal_smoke":
        return run_temporal_smoke(config, output=output)
    if config.get("experiment_type") == "synthetic_temporal_forecast_smoke":
        return run_synthetic_temporal_forecast_smoke(config, output=output)
    if config.get("experiment_type") == "ts_stream_smoke":
        return run_ts_stream_smoke(config, output=output)
    if config.get("experiment_type") == "electricity_smoke":
        return run_electricity_smoke(config, output=output)
    if config.get("experiment_type") == "vision_smoke":
        return run_vision_smoke(config, output=output)
    records: list[ResultRecord] = []
    for method_name in config.get("methods", ["split"]):
        for seed in config.get("seeds", [0]):
            for rho in config.get("rhos", [0.0]):
                records.append(
                    run_cell(
                        config,
                        method_name=str(method_name),
                        rho=float(rho),
                        seed=int(seed),
                        output=output,
                    )
                )
    return records
