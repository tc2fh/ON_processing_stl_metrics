"""Whole-field oxygen solver on a uniform grid (NumPy on the CPU, CuPy on the GPU); see solver.py for the model."""

from .capillary import CapillaryParams
from .coupling import tissue_mask
from .solver import FieldResult, solve

__all__ = ["CapillaryParams", "FieldResult", "solve", "tissue_mask"]
