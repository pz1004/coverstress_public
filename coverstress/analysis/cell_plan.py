"""Guide-level experiment cell-plan expansion."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.utils import ensure_dir, load_yaml, stable_hash

RQ_OUTPUTS = {
    "rq1": "table1",
    "rq1b": "table2",
    "rq2": "figure2",
    "rq3": "table3",
    "rq4": "figure4",
    "rq5": "figure5",
}

GUIDE_HORIZONS = (1, 3, 6, 12)
PRIMARY_N_CAL_DEFAULT = 500


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _as_list(value: Any, *, default: list[Any] | None = None) -> list[Any]:
    if value is None:
        return list(default or [])
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _seed_list(value: Any) -> list[int]:
    if isinstance(value, int):
        return list(range(value))
    seeds = [int(seed) for seed in _as_list(value)]
    if not seeds:
        raise ValueError("seed list must not be empty")
    return seeds


def _rho_grid(shift_configs: dict[str, dict[str, Any]], shift: str) -> list[float]:
    return [float(value) for value in shift_configs[shift]["rho_grid"]]


def _dataset_config(dataset_configs: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    try:
        return dataset_configs[name]
    except KeyError as exc:
        raise ValueError(f"missing dataset config: {name}") from exc


def _load_configs(
    *,
    config_dir: str | Path,
    dataset_config_dir: str | Path,
    shift_config_dir: str | Path,
    base_config: str | Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    experiments = {
        path.stem: load_yaml(path) for path in sorted(Path(config_dir).glob("*.yaml"))
    }
    datasets = {
        path.stem: load_yaml(path) for path in sorted(Path(dataset_config_dir).glob("*.yaml"))
    }
    shifts = {path.stem: load_yaml(path) for path in sorted(Path(shift_config_dir).glob("*.yaml"))}
    base = load_yaml(base_config)
    return experiments, datasets, shifts, base


def _source_config(*parts: str) -> str:
    return ";".join(parts)


def _stratum(
    *,
    dataset: str,
    tier: str,
    task_family: str,
    shift: str,
    native_intensity: float,
    intensity_label: str,
    intensity_source: str,
    base_model_ids: Iterable[str],
    horizons: Iterable[int | None],
    requires_external_data: bool,
    domain_detail: str,
    source_config: str,
    max_n_cal: int | None = None,
    capacity_note: str = "",
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "tier": tier,
        "task_family": task_family,
        "shift": shift,
        "native_intensity": float(native_intensity),
        "intensity_label": intensity_label,
        "intensity_source": intensity_source,
        "base_model_ids": tuple(str(value) for value in base_model_ids),
        "horizons": tuple(horizons),
        "requires_external_data": bool(requires_external_data),
        "domain_detail": domain_detail,
        "source_config": source_config,
        "max_n_cal": max_n_cal,
        "capacity_note": capacity_note,
    }


def _task_n_cal_capacity(config: dict[str, Any], task_id: Any) -> tuple[int | None, str]:
    capacities = config.get("task_n_cal_capacity", {})
    task_config = capacities.get(str(task_id), {}) if isinstance(capacities, dict) else {}
    max_n_cal = task_config.get("max_n_cal") if isinstance(task_config, dict) else None
    if max_n_cal is None:
        return None, ""
    reason = str(task_config.get("reason", f"task_{task_id}_max_n_cal_{max_n_cal}"))
    return int(max_n_cal), reason


def _classification_synthetic_strata(
    shift_configs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, shift in [("synthetic_covariate", "covariate"), ("synthetic_label", "label")]:
        for rho in _rho_grid(shift_configs, shift):
            rows.append(
                _stratum(
                    dataset=dataset,
                    tier="synthetic",
                    task_family="classification",
                    shift=shift,
                    native_intensity=rho,
                    intensity_label=f"rho_{rho:g}",
                    intensity_source="rho_grid",
                    base_model_ids=("sklearn_logistic",),
                    horizons=(None,),
                    requires_external_data=False,
                    domain_detail="synthetic_generator",
                    source_config=f"configs/shifts/{shift}.yaml",
                )
            )
    return rows


def _temporal_synthetic_strata(
    shift_configs: dict[str, dict[str, Any]],
    dataset_configs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    ts_cfg = _dataset_config(dataset_configs, "ts_stream")
    horizons = tuple(int(value) for value in ts_cfg.get("horizons", GUIDE_HORIZONS))
    base_models = tuple(str(value) for value in ts_cfg.get("base_model_ids", []))
    return [
        _stratum(
            dataset="synthetic_temporal",
            tier="synthetic",
            task_family="forecasting",
            shift="temporal",
            native_intensity=rho,
            intensity_label=f"rho_{rho:g}",
            intensity_source="rho_grid",
            base_model_ids=base_models,
            horizons=horizons,
            requires_external_data=False,
            domain_detail="synthetic_temporal_generator",
            source_config="configs/shifts/temporal.yaml;configs/datasets/ts_stream.yaml",
        )
        for rho in _rho_grid(shift_configs, "temporal")
    ]


def _tabular_strata(dataset_configs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    folktables = _dataset_config(dataset_configs, "folktables")
    folktables_bm = tuple(str(value) for value in folktables.get("base_model_ids", []))
    source_states = ",".join(str(value) for value in _as_list(folktables.get("source_states")))
    target_states = ",".join(str(value) for value in _as_list(folktables.get("target_states")))
    source_year = folktables.get("source_year")
    target_year = folktables.get("target_year")
    domain = f"{source_year}:{source_states}->{target_year}:{target_states}"
    for shift in ("covariate", "label"):
        rows.append(
            _stratum(
                dataset="folktables",
                tier="tabular",
                task_family="classification",
                shift=shift,
                native_intensity=1.0,
                intensity_label="configured_domain_shift",
                intensity_source="measured_domain_shift",
                base_model_ids=folktables_bm,
                horizons=(None,),
                requires_external_data=True,
                domain_detail=domain,
                source_config="configs/datasets/folktables.yaml",
            )
        )

    openml = _dataset_config(dataset_configs, "openml_temporal")
    openml_bm = tuple(str(value) for value in openml.get("base_model_ids", []))
    for task_id in _as_list(openml.get("task_ids")):
        max_n_cal, capacity_note = _task_n_cal_capacity(openml, task_id)
        rows.append(
            _stratum(
                dataset="openml_temporal",
                tier="tabular",
                task_family=str(openml.get("task_type", "classification")),
                shift="temporal",
                native_intensity=1.0,
                intensity_label=f"task_{task_id}_ordered_gap",
                intensity_source="ordered_temporal_gap",
                base_model_ids=openml_bm,
                horizons=(None,),
                requires_external_data=True,
                domain_detail=f"task_id={task_id}",
                source_config="configs/datasets/openml_temporal.yaml",
                max_n_cal=max_n_cal,
                capacity_note=capacity_note,
            )
        )
    return rows


def _vision_strata(dataset_configs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cifar = _dataset_config(dataset_configs, "cifar10c")
    for severity in _as_list(cifar.get("corruption_severities")):
        rows.append(
            _stratum(
                dataset="cifar10c",
                tier="vision",
                task_family="classification",
                shift="covariate",
                native_intensity=float(severity),
                intensity_label=f"severity_{severity}",
                intensity_source="corruption_severity",
                base_model_ids=tuple(str(value) for value in cifar.get("base_model_ids", [])),
                horizons=(None,),
                requires_external_data=True,
                domain_detail="cifar10c_all_corruptions",
                source_config="configs/datasets/cifar10c.yaml",
            )
        )

    imagenetc = _dataset_config(dataset_configs, "imagenetc")
    imagenetc_bm = tuple(str(value) for value in imagenetc.get("base_model_ids", []))
    for archive in _as_list(imagenetc.get("corruption_archives")):
        for severity in _as_list(imagenetc.get("corruption_severities")):
            rows.append(
                _stratum(
                    dataset="imagenetc",
                    tier="vision",
                    task_family="classification",
                    shift="covariate",
                    native_intensity=float(severity),
                    intensity_label=f"{archive}_severity_{severity}",
                    intensity_source="corruption_archive_severity",
                    base_model_ids=imagenetc_bm,
                    horizons=(None,),
                    requires_external_data=True,
                    domain_detail=str(archive),
                    source_config="configs/datasets/imagenetc.yaml",
                )
            )

    sketch = _dataset_config(dataset_configs, "imagenet_sketch")
    rows.append(
        _stratum(
            dataset="imagenet_sketch",
            tier="vision",
            task_family="classification",
            shift="covariate",
            native_intensity=1.0,
            intensity_label="sketch_domain",
            intensity_source="style_domain",
            base_model_ids=tuple(str(value) for value in sketch.get("base_model_ids", [])),
            horizons=(None,),
            requires_external_data=True,
            domain_detail=str(sketch.get("target_domain", "sketch")),
            source_config="configs/datasets/imagenet_sketch.yaml",
        )
    )
    return rows


def _time_series_strata(
    dataset_configs: dict[str, dict[str, Any]],
    shift_configs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ts_stream = _dataset_config(dataset_configs, "ts_stream")
    ts_horizons = tuple(int(value) for value in ts_stream.get("horizons", GUIDE_HORIZONS))
    ts_bm = tuple(str(value) for value in ts_stream.get("base_model_ids", []))
    for rho in _rho_grid(shift_configs, "temporal"):
        rows.append(
            _stratum(
                dataset="ts_stream",
                tier="time_series",
                task_family="forecasting",
                shift="temporal",
                native_intensity=rho,
                intensity_label=f"rho_{rho:g}",
                intensity_source="rho_grid",
                base_model_ids=ts_bm,
                horizons=ts_horizons,
                requires_external_data=False,
                domain_detail="controlled_ar_stream",
                source_config="configs/datasets/ts_stream.yaml;configs/shifts/temporal.yaml",
            )
        )

    electricity = _dataset_config(dataset_configs, "electricity_load")
    rows.append(
        _stratum(
            dataset="electricity_load",
            tier="time_series",
            task_family="forecasting",
            shift="temporal",
            native_intensity=1.0,
            intensity_label="rolling_origin_gap",
            intensity_source="ordered_temporal_gap",
            base_model_ids=tuple(str(value) for value in electricity.get("base_model_ids", [])),
            horizons=tuple(int(value) for value in electricity.get("horizons", GUIDE_HORIZONS)),
            requires_external_data=True,
            domain_detail="uci_electricity_load",
            source_config="configs/datasets/electricity_load.yaml",
        )
    )
    return rows


def _all_strata(
    dataset_configs: dict[str, dict[str, Any]],
    shift_configs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        *_classification_synthetic_strata(shift_configs),
        *_temporal_synthetic_strata(shift_configs, dataset_configs),
        *_tabular_strata(dataset_configs),
        *_vision_strata(dataset_configs),
        *_time_series_strata(dataset_configs, shift_configs),
    ]


def _rq1b_methods(stratum: dict[str, Any]) -> tuple[str, ...]:
    if stratum["task_family"] == "classification":
        return ("split", "aps", "raps")
    if stratum["task_family"] == "forecasting":
        return ("split", "cqr")
    return ("split",)


def _cell_rows_for_stratum(
    *,
    experiment_id: str,
    output_artifact: str,
    methods: Iterable[str],
    stratum: dict[str, Any],
    seeds: list[int],
    n_cals: Iterable[int],
    expand_seeds: bool,
    status: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seed_start = min(seeds)
    seed_stop = max(seeds)
    for method in methods:
        for base_model_id in stratum["base_model_ids"]:
            for horizon in stratum["horizons"]:
                for n_cal in n_cals:
                    base_row: dict[str, Any] = {
                        "experiment_id": experiment_id,
                        "output_artifact": output_artifact,
                        "method": str(method),
                        "dataset": stratum["dataset"],
                        "tier": stratum["tier"],
                        "task_family": stratum["task_family"],
                        "shift": stratum["shift"],
                        "native_intensity": stratum["native_intensity"],
                        "intensity_label": stratum["intensity_label"],
                        "intensity_source": stratum["intensity_source"],
                        "seed": "*" if not expand_seeds else None,
                        "seed_start": seed_start,
                        "seed_stop": seed_stop,
                        "seed_count": len(seeds),
                        "n_cal": int(n_cal),
                        "base_model_id": str(base_model_id),
                        "horizon": "" if horizon is None else int(horizon),
                        "cell_count": len(seeds),
                        "status": status,
                        "requires_external_data": stratum["requires_external_data"],
                        "domain_detail": stratum["domain_detail"],
                        "source_config": stratum["source_config"],
                        "max_n_cal": ""
                        if stratum.get("max_n_cal") is None
                        else int(stratum["max_n_cal"]),
                        "capacity_note": stratum.get("capacity_note", ""),
                    }
                    if expand_seeds:
                        for seed in seeds:
                            row = dict(base_row)
                            row["seed"] = int(seed)
                            row["seed_count"] = 1
                            row["cell_count"] = 1
                            row["cell_plan_id"] = stable_hash(row, length=20)
                            rows.append(row)
                    else:
                        base_row["cell_plan_id"] = stable_hash(base_row, length=20)
                        rows.append(base_row)
    return rows


def _eligible_n_cals_for_stratum(stratum: dict[str, Any], n_cal_grid: Iterable[int]) -> list[int]:
    """Return calibration sizes that are feasible for the stratum's fixed splits."""

    max_n_cal = stratum.get("max_n_cal")
    if max_n_cal in (None, ""):
        return [int(value) for value in n_cal_grid]
    return [int(value) for value in n_cal_grid if int(value) <= int(max_n_cal)]


def _rq_rows(
    *,
    experiment_id: str,
    experiments: dict[str, dict[str, Any]],
    strata: list[dict[str, Any]],
    seeds: list[int],
    primary_n_cal: int,
    n_cal_grid: list[int],
    expand_seeds: bool,
) -> list[dict[str, Any]]:
    cfg = experiments[experiment_id]
    output_artifact = RQ_OUTPUTS[experiment_id]
    rows: list[dict[str, Any]] = []
    if experiment_id == "rq1":
        for stratum in strata:
            rows.extend(
                _cell_rows_for_stratum(
                    experiment_id=experiment_id,
                    output_artifact=output_artifact,
                    methods=("split",),
                    stratum=stratum,
                    seeds=seeds,
                    n_cals=(primary_n_cal,),
                    expand_seeds=expand_seeds,
                    status="planned_not_run",
                )
            )
    elif experiment_id == "rq1b":
        for stratum in [item for item in strata if item["tier"] != "synthetic"]:
            rows.extend(
                _cell_rows_for_stratum(
                    experiment_id=experiment_id,
                    output_artifact=output_artifact,
                    methods=_rq1b_methods(stratum),
                    stratum=stratum,
                    seeds=seeds,
                    n_cals=(primary_n_cal,),
                    expand_seeds=expand_seeds,
                    status="planned_not_run",
                )
            )
    elif experiment_id == "rq2":
        selected = [
            item
            for item in strata
            if item["task_family"] == "classification" and item["shift"] in {"covariate", "label"}
        ]
        for stratum in selected:
            rows.extend(
                _cell_rows_for_stratum(
                    experiment_id=experiment_id,
                    output_artifact=output_artifact,
                    methods=cfg["methods"],
                    stratum=stratum,
                    seeds=seeds,
                    n_cals=(primary_n_cal,),
                    expand_seeds=expand_seeds,
                    status="planned_not_run",
                )
            )
    elif experiment_id == "rq3":
        for stratum in strata:
            methods: tuple[str, ...] = ()
            if stratum["dataset"] == "synthetic_covariate":
                methods = ("split", "weighted_oracle", "weighted_estimated_logistic")
            elif stratum["dataset"] == "folktables" and stratum["shift"] == "covariate":
                methods = ("split", "weighted_estimated_logistic")
            elif stratum["dataset"] == "synthetic_label":
                methods = ("split", "bbse_label_shift")
            elif stratum["dataset"] == "folktables" and stratum["shift"] == "label":
                methods = ("split", "bbse_label_shift")
            elif stratum["tier"] == "vision" and stratum["shift"] == "covariate":
                methods = ("split", "lr_qr")
            if not methods:
                continue
            rows.extend(
                _cell_rows_for_stratum(
                    experiment_id=experiment_id,
                    output_artifact=output_artifact,
                    methods=methods,
                    stratum=stratum,
                    seeds=seeds,
                    n_cals=(primary_n_cal,),
                    expand_seeds=expand_seeds,
                    status="planned_not_run",
                )
            )
    elif experiment_id == "rq4":
        selected = [
            item
            for item in strata
            if item["task_family"] == "forecasting" and item["shift"] == "temporal"
        ]
        for stratum in selected:
            rows.extend(
                _cell_rows_for_stratum(
                    experiment_id=experiment_id,
                    output_artifact=output_artifact,
                    methods=cfg["methods"],
                    stratum=stratum,
                    seeds=seeds,
                    n_cals=(primary_n_cal,),
                    expand_seeds=expand_seeds,
                    status="planned_not_run",
                )
            )
    elif experiment_id == "rq5":
        selected = [
            item
            for item in strata
            if item["tier"] in {"synthetic", "tabular"} and item["task_family"] == "classification"
        ]
        for stratum in selected:
            eligible_n_cals = _eligible_n_cals_for_stratum(stratum, n_cal_grid)
            if not eligible_n_cals:
                continue
            rows.extend(
                _cell_rows_for_stratum(
                    experiment_id=experiment_id,
                    output_artifact=output_artifact,
                    methods=("split",),
                    stratum=stratum,
                    seeds=seeds,
                    n_cals=eligible_n_cals,
                    expand_seeds=expand_seeds,
                    status="planned_not_run",
                )
            )
    else:  # pragma: no cover - caller restricts experiment IDs.
        raise ValueError(f"unsupported experiment_id: {experiment_id}")
    return rows


def build_cell_plan(
    output: str | Path | None = None,
    *,
    config_dir: str | Path = "configs/experiments",
    dataset_config_dir: str | Path = "configs/datasets",
    shift_config_dir: str | Path = "configs/shifts",
    base_config: str | Path = "configs/base.yaml",
    experiments: Iterable[str] | None = None,
    expand_seeds: bool = False,
) -> pd.DataFrame:
    """Build a deterministic pre-execution cell plan from guide-level configs.

    The plan is intentionally separate from result artifacts. Rows with
    ``status=planned_not_run`` are declarations, not evidence that a cell ran.
    """

    experiment_cfgs, dataset_cfgs, shift_cfgs, base_cfg = _load_configs(
        config_dir=config_dir,
        dataset_config_dir=dataset_config_dir,
        shift_config_dir=shift_config_dir,
        base_config=base_config,
    )
    selected_experiments = list(experiments or ("rq1", "rq1b", "rq2", "rq3", "rq4", "rq5"))
    missing = sorted(set(selected_experiments) - set(experiment_cfgs))
    if missing:
        raise ValueError("missing experiment manifests: " + ",".join(missing))
    seeds = _seed_list(base_cfg.get("seeds", 100))
    primary_n_cal = int(base_cfg.get("primary_n_cal", PRIMARY_N_CAL_DEFAULT))
    n_cal_grid = [int(value) for value in _as_list(base_cfg.get("n_cal_grid", [primary_n_cal]))]
    strata = _all_strata(dataset_cfgs, shift_cfgs)

    rows: list[dict[str, Any]] = []
    for experiment_id in selected_experiments:
        rows.extend(
            _rq_rows(
                experiment_id=experiment_id,
                experiments=experiment_cfgs,
                strata=strata,
                seeds=seeds,
                primary_n_cal=primary_n_cal,
                n_cal_grid=n_cal_grid,
                expand_seeds=expand_seeds,
            )
        )
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(
        [
            "experiment_id",
            "dataset",
            "shift",
            "native_intensity",
            "intensity_label",
            "base_model_id",
            "method",
            "horizon",
            "n_cal",
            "seed",
        ],
        kind="mergesort",
    ).reset_index(drop=True)
    return _write_csv(frame, output) if output is not None else frame


def summarize_cell_plan(plan: pd.DataFrame, output: str | Path | None = None) -> pd.DataFrame:
    """Summarize a cell plan by RQ and artifact target."""

    if plan.empty:
        summary = pd.DataFrame(
            columns=[
                "experiment_id",
                "output_artifact",
                "planned_cell_count",
                "row_count",
                "method_count",
                "dataset_count",
                "requires_external_data",
                "status",
            ]
        )
    else:
        grouped = plan.groupby(["experiment_id", "output_artifact"], dropna=False)
        summary = grouped.agg(
            planned_cell_count=("cell_count", "sum"),
            row_count=("cell_plan_id", "count"),
            method_count=("method", "nunique"),
            dataset_count=("dataset", "nunique"),
            requires_external_data=("requires_external_data", "any"),
        ).reset_index()
        summary["status"] = "planned_not_run"
    summary = summary.sort_values(["experiment_id", "output_artifact"]).reset_index(drop=True)
    return _write_csv(summary, output) if output is not None else summary
