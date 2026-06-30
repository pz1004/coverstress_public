"""Dataset and split-manifest utilities."""

from coverstress.datasets.electricity_load import (
    build_electricity_rolling_manifest,
    list_electricity_members,
    load_electricity_long,
    load_electricity_wide,
    require_electricity_archive,
    select_active_electricity_meters,
)
from coverstress.datasets.forecasting import (
    ForecastTensorBundle,
    LaggedForecastFrame,
    build_lagged_forecast_frame,
    build_rolling_forecast_manifest,
    forecast_role_counts,
    make_direct_forecast_tensors,
)
from coverstress.datasets.split_builders import (
    build_snapshot_split_manifest,
    infer_snapshot_n_rows,
    parse_split_counts,
)
from coverstress.datasets.splits import (
    SPLIT_ROLES,
    SplitManifest,
    assert_c2st_pool_disjoint,
    assert_disjoint_splits,
    build_ordered_split_manifest,
    build_random_split_manifest,
    load_split_manifest,
    save_split_manifest,
)
from coverstress.datasets.tabular import TabularSnapshot, batches_from_manifest, read_table
from coverstress.datasets.ts_stream import (
    ControlledARStream,
    build_ts_stream_rolling_manifest,
    generate_controlled_ar_stream,
    ts_stream_role_counts,
)
from coverstress.datasets.vision import (
    VisionCache,
    load_corruption_cache,
    load_imagenet_sketch_cache,
    load_vision_cache,
    require_imagenet_val_root,
    save_vision_cache,
)

__all__ = [
    "SPLIT_ROLES",
    "SplitManifest",
    "assert_c2st_pool_disjoint",
    "assert_disjoint_splits",
    "build_electricity_rolling_manifest",
    "build_ordered_split_manifest",
    "build_random_split_manifest",
    "build_snapshot_split_manifest",
    "infer_snapshot_n_rows",
    "list_electricity_members",
    "load_electricity_long",
    "load_electricity_wide",
    "load_split_manifest",
    "make_direct_forecast_tensors",
    "parse_split_counts",
    "require_electricity_archive",
    "save_split_manifest",
    "select_active_electricity_meters",
    "TabularSnapshot",
    "batches_from_manifest",
    "build_lagged_forecast_frame",
    "build_rolling_forecast_manifest",
    "build_ts_stream_rolling_manifest",
    "ControlledARStream",
    "forecast_role_counts",
    "ForecastTensorBundle",
    "generate_controlled_ar_stream",
    "LaggedForecastFrame",
    "read_table",
    "VisionCache",
    "load_corruption_cache",
    "load_imagenet_sketch_cache",
    "load_vision_cache",
    "require_imagenet_val_root",
    "save_vision_cache",
    "ts_stream_role_counts",
]
