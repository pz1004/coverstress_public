"""Matplotlib renderers for Figure 2/4/5 smoke artifacts.

The deterministic CSV builders in :mod:`coverstress.analysis.make_figures`
remain the statistical rebuild path. This module only turns those CSVs into
inspectable figure files.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from coverstress.utils import ensure_dir

FigureData = str | Path | pd.DataFrame
AXIS_LABEL_FONTSIZE = 12
TICK_LABEL_FONTSIZE = 10
LEGEND_FONTSIZE = 10
FIGURE2_SCATTER_STYLE = {
    "raps": {"marker": "^", "s": 58, "alpha": 0.85, "zorder": 2, "color": "C1"},
    "split": {"marker": "o", "s": 54, "alpha": 0.75, "zorder": 3, "color": "C2"},
    "aps": {
        "marker": "o",
        "s": 96,
        "alpha": 1.0,
        "zorder": 4,
        "facecolors": "none",
        "edgecolors": "C0",
    },
}
FIGURE2_SCATTER_ORDER = ("raps", "split", "aps")
FIGURE4_LINE_STYLE = {
    "aci": {"color": "C0", "marker": "o", "linestyle": "-", "zorder": 2},
    "cptc": {"color": "C2", "marker": "o", "linestyle": "-", "zorder": 3},
    "enbpi": {"color": "C3", "marker": "D", "linestyle": "--", "zorder": 4},
    "split": {"color": "C5", "marker": "X", "linestyle": ":", "zorder": 5},
    "agaci": {
        "color": "C1",
        "marker": "^",
        "linestyle": "-.",
        "markerfacecolor": "white",
        "markeredgewidth": 1.5,
        "zorder": 6,
    },
    "mscp": {
        "color": "C4",
        "marker": "s",
        "linestyle": (0, (3, 1, 1, 1)),
        "markerfacecolor": "white",
        "markeredgewidth": 1.6,
        "zorder": 7,
    },
}
FIGURE4_DRAW_ORDER = ("aci", "cptc", "enbpi", "split", "agaci", "mscp")
FIGURE4_LEGEND_ORDER = ("aci", "agaci", "cptc", "enbpi", "mscp", "split")


def _load_frame(data: FigureData, *, figure_name: str) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        path = Path(data)
        if not path.exists():
            raise FileNotFoundError(f"{figure_name} data not found: {path}")
        frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{figure_name} data is empty")
    return frame


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], *, figure_name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{figure_name} data missing required columns: {', '.join(missing)}")


def _normalise_formats(formats: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(formats, str):
        raw_formats = formats.split(",")
    else:
        raw_formats = list(formats)
    cleaned = tuple(fmt.strip().lower().removeprefix(".") for fmt in raw_formats if fmt.strip())
    if not cleaned:
        raise ValueError("at least one output format is required")
    supported = {"png", "pdf", "svg"}
    unsupported = sorted(set(cleaned) - supported)
    if unsupported:
        raise ValueError(f"unsupported figure format(s): {', '.join(unsupported)}")
    return cleaned


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _method_groups(frame: pd.DataFrame) -> Iterable[tuple[str, pd.DataFrame]]:
    methods = sorted(frame["method"].dropna().astype(str).unique())
    for method in methods:
        yield method, frame.loc[frame["method"].astype(str) == method].copy()


def _ordered_method_groups(
    frame: pd.DataFrame, method_order: Iterable[str]
) -> Iterable[tuple[str, pd.DataFrame]]:
    present = set(frame["method"].dropna().astype(str).unique())
    ordered = [method for method in method_order if method in present]
    ordered.extend(sorted(present - set(ordered)))
    for method in ordered:
        yield method, frame.loc[frame["method"].astype(str) == method].copy()


def _save(fig: Figure, output_prefix: str | Path, formats: str | Iterable[str]) -> tuple[Path, ...]:
    prefix = Path(output_prefix)
    ensure_dir(prefix.parent)
    paths: list[Path] = []
    for fmt in _normalise_formats(formats):
        path = prefix.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        paths.append(path)
    return tuple(paths)


def _label(method: str, rho: float | None = None) -> str:
    if rho is None or not np.isfinite(rho):
        return method
    return f"{method}, rho={rho:g}"


def _style_axis(ax) -> None:
    ax.xaxis.label.set_size(AXIS_LABEL_FONTSIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)


def render_figure2(
    data: FigureData,
    output_prefix: str | Path,
    *,
    formats: str | Iterable[str] = ("png", "pdf"),
) -> tuple[Path, ...]:
    """Render Figure 2: efficiency versus coverage-gap summary."""

    frame = _load_frame(data, figure_name="Figure 2")
    _require_columns(
        frame,
        ["method", "rho", "mean_set_size", "signed_gap_mean", "wrapper_latency_p50_ms"],
        figure_name="Figure 2",
    )
    frame = frame.assign(
        rho=_numeric(frame, "rho"),
        mean_set_size=_numeric(frame, "mean_set_size"),
        signed_gap_abs=_numeric(frame, "signed_gap_mean").abs(),
        wrapper_latency_p50_ms=_numeric(frame, "wrapper_latency_p50_ms").fillna(0.0),
    ).dropna(subset=["mean_set_size", "signed_gap_abs"])
    if frame.empty:
        raise ValueError("Figure 2 data has no plottable rows")

    fig = Figure(figsize=(8.0, 4.2), constrained_layout=True)
    axes = fig.subplots(1, 2)
    scatter_ax = axes[0]
    latency_ax = axes[1]

    for method, group in _ordered_method_groups(frame, FIGURE2_SCATTER_ORDER):
        style = FIGURE2_SCATTER_STYLE.get(
            method, {"marker": "o", "s": 54, "alpha": 0.9, "zorder": 2}
        )
        scatter_ax.scatter(
            group["mean_set_size"],
            group["signed_gap_abs"],
            label=method,
            linewidths=1.4,
            **style,
        )
    scatter_ax.set_xlabel("Mean set size")
    scatter_ax.set_ylabel("Absolute coverage gap")
    scatter_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    scatter_ax.grid(True, linewidth=0.5, alpha=0.35)
    handles, labels = scatter_ax.get_legend_handles_labels()
    legend_order = ["aps", "raps", "split"]
    label_to_handle = dict(zip(labels, handles, strict=False))
    ordered_labels = [label for label in legend_order if label in label_to_handle]
    ordered_labels.extend(label for label in labels if label not in set(ordered_labels))
    scatter_ax.legend(
        [label_to_handle[label] for label in ordered_labels],
        ordered_labels,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
    )
    _style_axis(scatter_ax)

    latency = (
        frame.groupby("method", dropna=False)["wrapper_latency_p50_ms"]
        .mean()
        .sort_values(ascending=False)
    )
    latency_ax.bar(np.arange(len(latency)), latency.to_numpy(dtype=float), color="#4c78a8")
    latency_ax.set_xticks(
        np.arange(len(latency)),
        latency.index.astype(str),
        rotation=0,
        ha="center",
    )
    latency_ax.set_ylabel("Wrapper p50 latency (ms)")
    latency_ax.grid(True, axis="y", linewidth=0.5, alpha=0.35)
    _style_axis(latency_ax)
    return _save(fig, output_prefix, formats)


def render_figure4(
    data: FigureData,
    output_prefix: str | Path,
    *,
    formats: str | Iterable[str] = ("png", "pdf"),
) -> tuple[Path, ...]:
    """Render Figure 4: temporal horizon recovery/coverage behavior."""

    frame = _load_frame(data, figure_name="Figure 4")
    _require_columns(
        frame,
        ["method", "horizon", "absolute_gap_mean", "signed_gap_mean"],
        figure_name="Figure 4",
    )
    frame = frame.assign(
        horizon=_numeric(frame, "horizon"),
        absolute_gap_mean=_numeric(frame, "absolute_gap_mean"),
        signed_gap_mean=_numeric(frame, "signed_gap_mean"),
    ).dropna(subset=["horizon", "absolute_gap_mean"])
    if frame.empty:
        raise ValueError("Figure 4 data has no plottable rows")

    has_interval = "mean_interval_length" in frame.columns
    if has_interval:
        frame["mean_interval_length"] = _numeric(frame, "mean_interval_length")
    fig = Figure(figsize=(8.0, 4.4), constrained_layout=False)
    axes = fig.subplots(1, 2 if has_interval else 1)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.97, bottom=0.28, wspace=0.32)
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    gap_ax = axes[0]

    for method, group in _ordered_method_groups(frame, FIGURE4_DRAW_ORDER):
        summary = (
            group.groupby("horizon", dropna=False)
            .agg(absolute_gap_mean=("absolute_gap_mean", "mean"))
            .reset_index()
            .sort_values("horizon")
        )
        style = FIGURE4_LINE_STYLE.get(
            method, {"marker": "o", "linestyle": "-", "color": "C0", "zorder": 2}
        )
        gap_ax.plot(
            summary["horizon"],
            summary["absolute_gap_mean"],
            linewidth=2.0,
            markersize=6.8,
            label=method,
            **style,
        )
    horizons = sorted(frame["horizon"].dropna().unique())
    gap_ax.set_xticks(horizons)
    gap_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    gap_ax.set_xlabel("Forecast horizon")
    gap_ax.set_ylabel("Absolute coverage gap")
    gap_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    gap_ax.grid(True, linewidth=0.5, alpha=0.35)
    _style_axis(gap_ax)
    handles, labels = gap_ax.get_legend_handles_labels()

    if has_interval:
        interval_ax = axes[1]
        interval_frame = frame.dropna(subset=["mean_interval_length"])
        for method, group in _ordered_method_groups(interval_frame, FIGURE4_DRAW_ORDER):
            summary = (
                group.groupby("horizon", dropna=False)
                .agg(mean_interval_length=("mean_interval_length", "mean"))
                .reset_index()
                .sort_values("horizon")
            )
            style = FIGURE4_LINE_STYLE.get(
                method, {"marker": "o", "linestyle": "-", "color": "C0", "zorder": 2}
            )
            interval_ax.plot(
                summary["horizon"],
                summary["mean_interval_length"],
                linewidth=2.0,
                markersize=6.8,
                label=method,
                **style,
            )
        interval_ax.set_xticks(horizons)
        interval_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        interval_ax.set_xlabel("Forecast horizon")
        interval_ax.set_ylabel("Mean interval length")
        interval_ax.grid(True, linewidth=0.5, alpha=0.35)
        _style_axis(interval_ax)
    if handles:
        label_to_handle = dict(zip(labels, handles, strict=False))
        ordered_labels = [label for label in FIGURE4_LEGEND_ORDER if label in label_to_handle]
        ordered_labels.extend(label for label in labels if label not in set(ordered_labels))
        fig.legend(
            [label_to_handle[label] for label in ordered_labels],
            ordered_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.03),
            ncol=min(len(ordered_labels), 6),
            frameon=False,
            fontsize=LEGEND_FONTSIZE,
        )
    return _save(fig, output_prefix, formats)


def render_figure5(
    data: FigureData,
    output_prefix: str | Path,
    *,
    formats: str | Iterable[str] = ("png", "pdf"),
) -> tuple[Path, ...]:
    """Render Figure 5: calibration size and realized-shift sensitivity."""

    frame = _load_frame(data, figure_name="Figure 5")
    _require_columns(
        frame,
        ["method", "rho", "n_cal", "signed_gap_mean", "mean_set_size"],
        figure_name="Figure 5",
    )
    frame = frame.assign(
        rho=_numeric(frame, "rho"),
        n_cal=_numeric(frame, "n_cal"),
        signed_gap_mean=_numeric(frame, "signed_gap_mean"),
        mean_set_size=_numeric(frame, "mean_set_size"),
    ).dropna(subset=["rho", "n_cal", "signed_gap_mean"])
    if frame.empty:
        raise ValueError("Figure 5 data has no plottable rows")
    x_column = "realized_c2st_auc_mean" if "realized_c2st_auc_mean" in frame.columns else "rho"
    if x_column in frame.columns:
        frame[x_column] = _numeric(frame, x_column)

    fig = Figure(figsize=(8.0, 4.2), constrained_layout=True)
    gap_ax, shift_ax = fig.subplots(1, 2)

    for (method, rho), group in frame.groupby(["method", "rho"], dropna=False):
        summary = (
            group.groupby("n_cal", dropna=False)
            .agg(signed_gap_mean=("signed_gap_mean", "mean"))
            .reset_index()
            .sort_values("n_cal")
        )
        gap_ax.plot(
            summary["n_cal"],
            summary["signed_gap_mean"],
            marker="o",
            linewidth=1.8,
            label=_label(str(method), float(rho)),
        )
    gap_ax.axhline(0.0, color="#333333", linewidth=0.8)
    gap_ax.set_xlabel("Calibration size")
    gap_ax.set_ylabel("Signed coverage gap")
    gap_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    gap_ax.grid(True, linewidth=0.5, alpha=0.35)
    gap_ax.legend(frameon=False, fontsize=7)

    shift_frame = frame.dropna(subset=[x_column, "mean_set_size"])
    for method, group in _method_groups(shift_frame):
        summary = (
            group.groupby(x_column, dropna=False)
            .agg(mean_set_size=("mean_set_size", "mean"))
            .reset_index()
            .sort_values(x_column)
        )
        shift_ax.plot(
            summary[x_column],
            summary["mean_set_size"],
            marker="o",
            linewidth=1.8,
            label=method,
        )
    shift_ax.set_xlabel("Realized C2ST AUC" if x_column == "realized_c2st_auc_mean" else "rho")
    shift_ax.set_ylabel("Mean set size")
    shift_ax.grid(True, linewidth=0.5, alpha=0.35)
    fig.suptitle("Figure 5. Calibration size and C2ST-linked set size", fontsize=11)
    return _save(fig, output_prefix, formats)


def render_all_figures(
    *,
    figure2_data: FigureData,
    figure4_data: FigureData,
    figure5_data: FigureData,
    output_dir: str | Path,
    formats: str | Iterable[str] = ("png", "pdf"),
    stem_suffix: str | None = None,
) -> Mapping[str, tuple[Path, ...]]:
    """Render all supported paper figures from existing figure-data tables."""

    directory = ensure_dir(output_dir)
    suffix = f"_{stem_suffix}" if stem_suffix else ""
    normalised_formats = _normalise_formats(formats)
    return {
        "figure2": render_figure2(
            figure2_data, directory / f"figure2{suffix}", formats=normalised_formats
        ),
        "figure4": render_figure4(
            figure4_data, directory / f"figure4{suffix}", formats=normalised_formats
        ),
        "figure5": render_figure5(
            figure5_data, directory / f"figure5{suffix}", formats=normalised_formats
        ),
    }
