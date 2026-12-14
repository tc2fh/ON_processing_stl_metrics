"""Reduce a saved run of `scripts/oxygen_whole_tree.py` to a small file for plots and comparisons between runs.

Run:  python -m scripts.oxygen_reduce RUN.npz OUT.npz [--yz-x-um 3500 6000 ...]

A saved field has 30 to 250 million cells; the comparison plots need only sums along the long axis, distributions and
a few planes. OUT.npz holds, with x the first grid axis (the long axis of the image):
  x_um                (nx,) centre of every x slice (um); spacing_um; origin_um (3,); shape (3,)
  classes             names of the cell classes below: "surroundings" (consuming cells outside the nerve), "sheath",
                      "gap", "core" (all non-lumen cells of that nerve region) and "idle" (non-lumen cells outside the
                      nerve that do not consume: they only conduct oxygen and are not tissue of the model)
  profile_sum         (5, nx) sum of the oxygen tension (mmHg) over the cells of each class in each x slice
  profile_count       (5, nx) number of those cells; sum / count is the mean tension, sum x cell volume the tension
                      integrated over the slice (mmHg um3)
  histogram           (5, 201) cells per class in tension bins of 0.5 mmHg from 0 to 100 mmHg (last bin: above)
  plane_xy, plane_xz  the field (float16, NaN in lumen cells) in the two planes along x through the centre of the
                      labelled nerve (through the middle of the box without regions); plane_xy_class and
                      plane_xz_class give the class of every cell of the plane (uint8, 255 for lumen)
  plane_xy_z_um, plane_xz_y_um   position of the two planes (um)
  plane_yz, plane_yz_class, plane_yz_x_um   the field in the cross sections nearest to the requested x positions
  segment_po2, segment_diameter, segment_flow and every tip array of the run, unchanged
A run without --regions has no nerve labels: all non-lumen cells are then "surroundings" or "idle".
Units: tensions mmHg, lengths um, flows nl/min.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CLASSES = ("surroundings", "sheath", "gap", "core", "idle")
IDLE, LUMEN = 4, 255
BINS = np.append(np.arange(0.0, 100.5, 0.5), np.inf)  # 0.5 mmHg bins up to 100 mmHg, then one bin for everything above


def reduce(run: str | Path, out: str | Path, yz_x_um: list[float]) -> dict:
    """Reduce the saved run `run` (OUT.npz of `scripts/oxygen_whole_tree.py`) and write the small file `out`.

    Args:
        run: The saved run (.npz).
        out: The file to write (.npz; its folder is created).
        yz_x_um: x positions (um) of the cross sections to keep; each must lie inside the grid.

    Returns:
        The arrays that were written, by name.

    Raises:
        ValueError: If a requested cross section lies outside the grid or `out` does not end in .npz.
    """
    out = Path(out)
    if out.suffix != ".npz":
        raise ValueError(f"the output path must end in .npz, not {str(out)!r}")
    with np.load(run) as file:
        po2, lumen, tissue = file["po2"], file["lumen"].astype(bool), file["tissue"] > 0
        labels = file["regions"] if "regions" in file.files else np.zeros(po2.shape, np.uint8)
        origin, spacing = file["origin"].astype(float), float(file["spacing"])
        kept = {k: file[k] for k in file.files if k.startswith(("segment_", "tip_"))}
    shape = np.array(po2.shape)
    x_um = origin[0] + (np.arange(shape[0]) + 0.5) * spacing
    index = np.rint((np.asarray(yz_x_um, float) - origin[0]) / spacing - 0.5).astype(int)
    if np.any((index < 0) | (index >= shape[0])):
        raise ValueError(f"cross sections {yz_x_um} must lie between {x_um[0]:g} and {x_um[-1]:g} um")
    cls = np.where(labels > 0, labels, np.where(tissue, 0, IDLE)).astype(np.uint8)
    cls[lumen] = LUMEN
    del labels, tissue
    profile_sum, profile_count = np.zeros((2, len(CLASSES), shape[0]))
    histogram = np.zeros((len(CLASSES), len(BINS) - 1), np.int64)
    for i in range(shape[0]):  # slice by slice: the masks of a whole 25 um field would not fit beside it
        values, kind = po2[i].astype(np.float64), cls[i]
        for c in range(len(CLASSES)):
            mine = values[kind == c]
            profile_sum[c, i], profile_count[c, i] = mine.sum(), mine.size
            histogram[c] += np.histogram(mine, BINS)[0]
    nerve = np.argwhere((cls >= 1) & (cls <= 3))
    j, k = np.rint(nerve[:, 1:].mean(axis=0)).astype(int) if len(nerve) else shape[1:] // 2
    field = np.where(lumen, np.nan, po2).astype(np.float16)
    arrays = {
        "x_um": x_um, "spacing_um": spacing, "origin_um": origin, "shape": shape, "classes": np.array(CLASSES),
        "profile_sum": profile_sum, "profile_count": profile_count, "histogram": histogram,
        "plane_xy": field[:, :, k], "plane_xy_class": cls[:, :, k], "plane_xy_z_um": origin[2] + (k + 0.5) * spacing,
        "plane_xz": field[:, j, :], "plane_xz_class": cls[:, j, :], "plane_xz_y_um": origin[1] + (j + 0.5) * spacing,
        "plane_yz": field[index], "plane_yz_class": cls[index], "plane_yz_x_um": x_um[index],
        **kept,
    }  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return arrays


def main(argv: list[str] | None = None) -> dict:
    """Command line: reduce one saved run (see the module docstring).

    Args:
        argv: Arguments without the program name (default: the command line).

    Returns:
        The arrays that were written.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="saved run of scripts/oxygen_whole_tree.py (.npz)")
    parser.add_argument("out", type=Path, help="small file to write (.npz)")
    parser.add_argument("--yz-x-um", type=float, nargs="*", default=[], help="x positions of cross sections (um)")
    args = parser.parse_args(argv)
    try:
        arrays = reduce(args.run, args.out, args.yz_x_um)
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        raise SystemExit(2) from err
    print(f"wrote {args.out}: {len(arrays['x_um'])} slices, cross sections at {arrays['plane_yz_x_um'].tolist()} um")
    return arrays


if __name__ == "__main__":
    main()
