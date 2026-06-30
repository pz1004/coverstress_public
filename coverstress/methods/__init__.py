"""Conformal method registry exports."""

from coverstress.methods import bbse_label_shift as _bbse_label_shift  # noqa: F401
from coverstress.methods import external as _external  # noqa: F401
from coverstress.methods import lr_qr as _lr_qr  # noqa: F401

# Import side effects register Core MVP methods.
from coverstress.methods import split as _split  # noqa: F401
from coverstress.methods import stubs as _stubs  # noqa: F401
from coverstress.methods import time_series as _time_series  # noqa: F401
from coverstress.methods import weighted as _weighted  # noqa: F401
from coverstress.methods.registry import get_method, list_methods, register_method

__all__ = ["get_method", "list_methods", "register_method"]
