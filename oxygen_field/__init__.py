"""Whole-field oxygen solver on a uniform grid (NumPy on the CPU, CuPy on the GPU); see solver.py for the model."""

from .coupling import tissue_mask
from .solver import FieldResult, solve

__all__ = ["FieldResult", "solve", "tissue_mask"]
