"""Objective structural slicers for worst-slice coverage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

STRUCTURAL_KINDS = {"class", "demographic", "domain"}


@dataclass(frozen=True)
class StructuralSlicer:
    name: str
    kind: str
    values: NDArray[Any]

    @property
    def is_structural(self) -> bool:
        return self.kind in STRUCTURAL_KINDS


def class_slicer(y: NDArray[Any]) -> StructuralSlicer:
    return StructuralSlicer(name="class", kind="class", values=np.asarray(y))


def demographic_slicer(values: NDArray[Any], *, name: str = "demographic") -> StructuralSlicer:
    return StructuralSlicer(name=name, kind="demographic", values=np.asarray(values))


def domain_slicer(values: NDArray[Any]) -> StructuralSlicer:
    return StructuralSlicer(name="domain", kind="domain", values=np.asarray(values))


def difficulty_slicer(values: NDArray[Any]) -> StructuralSlicer:
    """Diagnostic-only slicer; worst-slice coverage must reject it."""

    return StructuralSlicer(name="difficulty", kind="difficulty", values=np.asarray(values))
