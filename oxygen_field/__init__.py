"""Whole-field oxygen solver on a uniform grid (NumPy on the CPU, CuPy on the GPU); see solver.py for the model."""

from .capillary import CapillaryParams, ReferenceTerritories
from .coupling import tissue_mask
from .regions import region_extent, region_labels
from .solver import FieldResult, solve, solve_grid

__all__ = [
    "CapillaryParams", "FieldResult", "ReferenceTerritories", "region_extent", "region_labels", "solve", "solve_grid",
    "tissue_mask",
]  # fmt: skip
