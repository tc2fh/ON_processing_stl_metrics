"""Nerve region labels on the solver grid: `region_labels` resamples the label volume written by
scripts/nerve_regions.py (uint8 on the imaging grid, axes x, y, z) to the cells of the grid solver.

Each solver cell gets the label that holds the largest share of the cell's volume. The shares are the exact
overlap volumes of the cell box with the label voxels (the overlap of two boxes is the product of the overlaps per
axis, so the sum over voxels is a separable sparse contraction), the part of the cell that lies outside the label
volume or in voxels of label 0 counts for label 0. A tie goes to the lower label (the surroundings, then the sheath,
gap, core), so a cell is never put into the nerve on equal shares. Memory: the label volume is loaded once as uint8
and processed in slabs of solver cells along x.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

LABELS = (1, 2, 3)  # sheath, gap, core (0 is everything else)
SLAB_CELLS = 16  # solver cells along x per slab


def region_labels(
    path: str | Path, origin: np.ndarray, shape: tuple[int, int, int], spacing: float, key: str = "labels"
) -> np.ndarray:
    """Label of every solver cell by largest volume share (see the module docstring).

    Args:
        path: Label file written by scripts/nerve_regions.py: npz with `labels` (uint8, axes x, y, z), `voxel_size`
            (um per axis, shape (3,)), `origin` (um, low corner of voxel (0, 0, 0)) and `axis_order` ("xyz").
        origin: Low corner of solver cell (0, 0, 0) (um), shape (3,); cell (i, j, k) covers
            origin + [index, index + 1) * spacing, in the same coordinates as the label file.
        shape: Solver grid shape (nx, ny, nz).
        spacing: Solver cell size (um).
        key: Array of the file to resample: "labels" (values 0 to 3), or a flag volume such as "rim_excluded" (0 or 1,
            same grid as the labels): a cell is 1 if the flagged voxels hold more than half of its volume.

    Returns:
        uint8 array of the given shape: the label (0 to 3) of every cell, 0 for cells outside the label volume (for
        a flag volume 0 or 1).

    Raises:
        ValueError: If the file's axis order is not "xyz".
    """
    with np.load(path) as file:
        if str(file["axis_order"]) != "xyz":
            raise ValueError(f"the label file has axis order {str(file['axis_order'])!r}, not 'xyz'")
        labels, voxel, low = file[key], file["voxel_size"].astype(float), file["origin"].astype(float)
    origin = np.asarray(origin, float)
    h = float(spacing)

    def weights(axis: int, first: int, count: int) -> sparse.csr_matrix:
        """Overlap lengths (um) of the solver cells first..first+count-1 with the label voxels of one axis.

        Args:
            axis: Axis (0, 1, 2).
            first: Index of the first solver cell.
            count: Number of solver cells.

        Returns:
            Sparse (count, n voxels) matrix, zero for voxels outside the cells.
        """
        n = labels.shape[axis]
        c0 = origin[axis] + (first + np.arange(count)) * h - low[axis]
        v0 = np.clip(np.floor(c0 / voxel[axis]).astype(int), 0, n)
        v1 = np.clip(np.ceil((c0 + h) / voxel[axis]).astype(int), 0, n)
        rows = np.repeat(np.arange(count), v1 - v0)
        cols = np.concatenate([np.arange(a, b) for a, b in zip(v0, v1, strict=True)] or [np.zeros(0, int)])
        lo = np.maximum(c0[rows], cols * voxel[axis])
        hi = np.minimum(c0[rows] + h, (cols + 1) * voxel[axis])
        return sparse.csr_matrix((np.maximum(hi - lo, 0.0), (rows, cols)), shape=(count, n))

    out = np.zeros(shape, dtype=np.uint8)
    wy, wz = weights(1, 0, shape[1]), weights(2, 0, shape[2])
    volume = h**3
    for first in range(0, shape[0], SLAB_CELLS):
        count = min(SLAB_CELLS, shape[0] - first)
        wx = weights(0, first, count)
        if wx.nnz == 0:
            continue  # the slab lies outside the label volume
        v0, v1 = wx.indices.min(), wx.indices.max() + 1
        wx = wx[:, v0:v1]
        slab = labels[v0:v1]
        share = np.zeros((4, count, shape[1], shape[2]))
        for label in LABELS if key == "labels" else (1,):
            part = (slab == label).astype(np.float32).reshape(-1, slab.shape[2])  # (x * y, z)
            part = np.asarray((wz @ part.T).T).reshape(v1 - v0, slab.shape[1], shape[2])  # contract z
            part = np.asarray(wy @ part.transpose(1, 0, 2).reshape(slab.shape[1], -1))  # (ny, x * nz)
            part = part.reshape(shape[1], v1 - v0, shape[2]).transpose(1, 0, 2).reshape(v1 - v0, -1)
            share[label] = (wx @ part).reshape(count, shape[1], shape[2])
        share[0] = volume - share[1:].sum(axis=0)
        out[first : first + count] = share.argmax(axis=0)
    return out


def region_extent(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of the labelled nerve (labels above 0) of a label file.

    Args:
        path: Label file written by scripts/nerve_regions.py.

    Returns:
        (low, high) corners (um), each of shape (3,), in the coordinates of the file (axes x, y, z).
    """
    with np.load(path) as file:
        labels, voxel, low = file["labels"], file["voxel_size"].astype(float), file["origin"].astype(float)
    ends = []
    for axis in range(3):
        used = np.flatnonzero(labels.any(axis=tuple(a for a in range(3) if a != axis)))
        ends.append((used.min(), used.max() + 1))
    ends = np.array(ends, dtype=float)
    return low + ends[:, 0] * voxel, low + ends[:, 1] * voxel
