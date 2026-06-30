"""Base-model registry exports."""

# Import side effects register the MVP base models.
from coverstress.basemodels import tabular as _tabular  # noqa: F401
from coverstress.basemodels import time_series as _time_series  # noqa: F401
from coverstress.basemodels import vision as _vision  # noqa: F401
from coverstress.basemodels.registry import (
    BaseModelSpec,
    get_base_model,
    list_base_models,
    register_base_model,
)

__all__ = ["BaseModelSpec", "get_base_model", "list_base_models", "register_base_model"]
