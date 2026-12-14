"""Napari-free pieces shared by the napari viewers and the web viewer: vessel geometry, flow and whole-tree results.

tube_mesh builds the tube surfaces of vessels and vessel_tubes those of a network colored by blood PO2 along each
vessel; quantity_values, contrast_limits and describe_segment serve the flow display. check_tree refuses a whole-tree
result (scripts.oxygen_whole_tree) that does not belong to a network and tree_summary describes one in a few lines;
tree_result, saved_tree_result, tree_run_arguments, tree_notes and install_tree_result serve a whole-tree run started
from a viewer. spawn starts a solver process that dies with the viewer (a Windows job object) and terminate kills it
with everything it started. pick_segment finds the vessel under the mouse along a line, as the napari viewer's
NetFlowPanel.pick does. Nothing here imports napari or Qt.

TODO after the merge of the web-viewer branch with netflow-oxygen-solvers: quantity_values, describe_segment,
tree_result, saved_tree_result, tree_run_arguments, tree_notes, install_tree_result and pick_segment are copies of
code that the napari modules (scripts.view_netflow_napari, scripts.oxygen_napari) still keep as their own methods
(kept there so that the merge stays mechanical); make the napari modules use these and delete their copies.
check_tree and tree_summary already hold the region check and lines of the nerve regions support that
netflow-oxygen-solvers adds to its own (moved) copies: at the merge keep these and drop those edits.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import json
import os
import subprocess
import sys
import zipfile
from ctypes import wintypes
from pathlib import Path

import greens
import netflow
import numpy as np

from scripts.oxygen_defaults import CAPILLARY_PARAMS, INLET_PO2, NERVE_PARAMS
from scripts.solver_worker import MAX_LENGTH

SIDES = 8
VERTICES_PER_TUBE = 2 * SIDES
# Arrays a whole-tree file must hold, and the ones a file with capillary territories holds besides.
TREE_ARRAYS = ("po2", "origin", "spacing", "tissue", "lumen", "piece_segment", "piece_position", "piece_po2",
               "segment_diameter", "summary")  # fmt: skip
TIP_ARRAYS = ("capillary_source", "tip_node", "tip_flow", "tip_po2_in", "tip_po2_venous", "tip_uptake", "tip_volume",
              "tip_cells")  # fmt: skip
# key, layer name (also the colorbar label), log10 color scale
QUANTITIES = (
    ("flow", "flow, log10 [nl/min]", True),
    ("pressure", "pressure [mmHg]", False),
    ("hematocrit", "hematocrit", False),
    ("shear", "shear, log10 [dyn/cm2]", True),
    ("velocity", "velocity, log10 [mm/s]", True),
    ("viscosity", "viscosity [cP]", False),
    ("diameter", "diameter [um]", False),
)
INFLOW_COLOR, OUTFLOW_COLOR, NO_FLOW_COLOR = "#2ecc71", "#e74c3c", "#95a5a6"
TREE_FOLDER = "whole_tree_results"  # next to the tree's Network.dat
TREE_MARGIN = 100.0  # um of tissue around the vessels in a whole-tree run (the runner's default, passed explicitly)
# Options of a whole-tree run that the viewers never set: the runner's value when absent (None, or False for a switch).
TREE_UNSET = (
    "regions", "m0", "km", "box_like", "perfusion", "length_density", "shape", "sizing", "territories_from",
)  # fmt: skip
# Whole tree at 50 um on the CPU, measured once (capillaries, band 150 um, 4 threads on a shared 32-core machine):
# 1055 s, 13 iterations, of which 1016 s in the tissue solves. The same run on the RTX 5090 takes about 51 s.
CPU_TIME = "about 18 minutes at 50 um (the GPU needs about a minute)"
REASONS = {  # why a saved whole-tree result is not offered
    "damaged": "Result files with this name exist but are incomplete: a new run replaces them.",
    "older": "A result with this name is older than the tree's files and is not offered.",
    "parameters": "An older result with other options or parameters exists under this name: a new run replaces it.",
    "flow": "The NetFlow result of this viewer was replaced: saved results are not offered as current.",
}
WARN_SECONDS = 120.0  # an estimate above this is shown in orange; the solve may still be started and cancelled
# Rough UPPER estimate of the solve seconds for nv vessel points and nt tissue points: base + per_vessel * nv +
# per_pair * nv * nt + per_tissue2 * nt ** 2, by device. The coefficients were fitted to solves of the real largest
# tree (RTX 5090, 32 cores) that do NOT converge (50 iterations, brain consumption). Each case is (nv, nt: seconds):
#   gpu: (29, 923: 0.9) (29, 7.6e3: 1.0) (141, 750: 1.1) (141, 5.8e3: 1.3) (141, 2.7e4: 2.4) (2282, 1.4e3: 8.2)
#        (2282, 1.1e4: 12.9) (2282, 2.7e4: 13.8) (2282, 2.1e5: 205) (5171, 3.0e3: 20.4) (5171, 1.0e4: 24.2); the whole
#        tree at 300 um spacing (4.2e5 grid points) took 230 s.
#   cpu: (29, 923: 2.1) (29, 7.6e3: 135) (141, 750: 1.5) (141, 5.8e3: 81) (2282, 1.4e3: 28 after 32 iterations);
#        a two-vessel synthetic network, box 200 x 150 x 200 um at 8 um, consumption 0.5: 178 s.
# It is neither a worst case nor tight: it was 3 to 10 times too high for later gpu solves of the real tree that
# stopped earlier (36 to 84 s measured against 168 to 207 s estimated), and a solve that converges is 10 to 40 times
# faster than the estimate (gpu, 1500 um box at 20 um, consumption 0.000125: 3.9 s against 93 s). The tissue points
# are known only after the solve (the vessel hull cut by the box); they were 0.2 to 0.72 of the grid points, so the
# estimate takes TISSUE_FRACTION of the grid.
TISSUE_FRACTION = 0.75
COEFFICIENTS = {"gpu": (1.0, 4e-3, 2e-7, 2.4e-9), "cpu": (1.0, 1.6e-2, 0.0, 2.4e-6)}
MODEL_LIMIT = (
    "Territory values are fed by fresh tip blood in every cell: hypoxia inside a territory cannot appear in this model."
)


def tube_mesh(
    start: np.ndarray, end: np.ndarray, start_radius: np.ndarray, end_radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build one open tube (a prism or cone frustum with SIDES sides) per segment.

    Tube i owns vertices [i * VERTICES_PER_TUBE, (i + 1) * VERTICES_PER_TUBE) (the ring around its
    start, then the ring around its end) and triangles [2 * SIDES * i, 2 * SIDES * (i + 1)).

    Args:
        start: (N, 3) segment start points.
        end: (N, 3) segment end points.
        start_radius: (N,) tube radius around the start point.
        end_radius: (N,) tube radius around the end point.

    Returns:
        (N * VERTICES_PER_TUBE, 3) vertices and (2 * SIDES * N, 3) triangle vertex indices.
    """
    axis = end - start
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.where(length > 0, axis / np.where(length > 0, length, 1.0), [1.0, 0.0, 0.0])
    helper = np.where(np.abs(axis[:, :1]) > 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angle = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)[None, :, None]
    ring = np.cos(angle) * u[:, None, :] + np.sin(angle) * v[:, None, :]
    vertices = np.concatenate(
        [
            start[:, None, :] + start_radius[:, None, None] * ring,
            end[:, None, :] + end_radius[:, None, None] * ring,
        ],
        axis=1,
    ).reshape(-1, 3)
    side = np.arange(SIDES)
    following = (side + 1) % SIDES
    local = np.concatenate(
        [
            np.stack([side, following, SIDES + side], axis=1),
            np.stack([following, SIDES + following, SIDES + side], axis=1),
        ]
    )
    offsets = VERTICES_PER_TUBE * np.arange(len(start))
    return vertices, (local[None] + offsets[:, None, None]).reshape(-1, 3)


def segment_ends(network: netflow.Network) -> tuple[np.ndarray, np.ndarray]:
    """Find the start and end point of every segment.

    Args:
        network: Any network (xyz um).

    Returns:
        (N, 3) start points and (N, 3) end points, one row per segment.
    """
    index = {int(name): i for i, name in enumerate(network.nodname)}
    start = network.cnode[[index[int(n)] for n in network.segnodname[:, 0]]]
    end = network.cnode[[index[int(n)] for n in network.segnodname[:, 1]]]
    return start, end


def vessel_tubes(
    cut: netflow.Network, result: greens.OxygenResult, low: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the tube mesh of the cut network colored by blood PO2 along each vessel.

    The solver cuts a segment into n equal pieces and reports one point (the piece center) per piece, so each
    piece becomes one tube whose end values are the means of neighboring points (the segment's end values at
    the segment ends). Points are ordered along their segment from its start node by their position.

    Args:
        cut: Cut network (xyz um, origin at the box minimum).
        result: Solver result for it (vessel point positions ax, segments mainseg, blood PO2 pv).
        low: Box minimum in the viewer's (z, y, x) um.

    Returns:
        Vertices (z, y, x um), triangle indices and one PO2 per vertex.
    """
    start, end = segment_ends(cut)
    axis = (end - start)[result.mainseg]
    along = np.einsum("ij,ij->i", result.ax - start[result.mainseg], axis) / np.einsum("ij,ij->i", axis, axis)
    order = np.lexsort((along, result.mainseg))
    segment, pv = result.mainseg[order], result.pv[order]
    count = np.bincount(segment, minlength=len(cut.segname))
    piece = np.arange(len(pv)) - (np.cumsum(count) - count)[segment]
    n = count[segment]
    a, b = start[segment], end[segment]
    vertices, faces = tube_mesh(
        (a + (b - a) * (piece / n)[:, None])[:, ::-1] + low,
        (a + (b - a) * ((piece + 1) / n)[:, None])[:, ::-1] + low,
        cut.diam[segment] / 2,
        cut.diam[segment] / 2,
    )
    first = np.where(piece > 0, (pv + np.roll(pv, 1)) / 2, pv)
    last = np.where(piece < n - 1, (pv + np.roll(pv, -1)) / 2, pv)
    values = np.concatenate([np.repeat(first[:, None], SIDES, axis=1), np.repeat(last[:, None], SIDES, axis=1)], axis=1)
    return vertices, faces, values.ravel()


def contrast_limits(values: np.ndarray) -> tuple[float, float]:
    """Choose color limits from the robust 1-99 percentile range of the finite values.

    Args:
        values: Any array of values; non-finite entries are ignored.

    Returns:
        (low, high) with low < high; equal percentiles are widened by 10 percent of the value
        (0.5 if the value is 0), and (0, 1) is returned when no value is finite.
    """
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    low, high = (float(x) for x in np.percentile(finite, (1, 99)))
    if low == high:
        padding = 0.1 * abs(low) or 0.5
        return low - padding, high + padding
    return low, high


def quantity_values(result: netflow.FlowResult) -> dict[str, np.ndarray]:
    """Give the value of every quantity of QUANTITIES on the flowing segments (before any log10).

    Args:
        result: A flow result.

    Returns:
        Quantity key to one value per flowing segment, in segment order.
    """
    net, flowing = result.network, result.flowing
    return {
        "flow": np.abs(net.q[flowing]),
        "pressure": result.segpress[flowing],
        "hematocrit": net.hd[flowing],
        "shear": np.abs(result.tau[flowing]),
        "velocity": result.velocity[flowing],
        "viscosity": result.viscosity[flowing],
        "diameter": net.diam[flowing],
    }


def describe_segment(result: netflow.FlowResult, segment: int, separator: str) -> str:
    """Describe one segment of a flow result.

    Args:
        result: The flow result.
        segment: Index into the network's segment arrays.
        separator: Text placed between the fields.

    Returns:
        Name, end nodes, diameter, length, signed flow, velocity, pressure, hematocrit, shear and viscosity with
        units.
    """
    net = result.network
    return separator.join(
        [
            f"segment {net.segname[segment]}",
            f"nodes {net.nodname[result.ista[segment]]} -> {net.nodname[result.iend[segment]]}",
            f"diameter {net.diam[segment]:.2f} um",
            f"length {result.lseg[segment]:.1f} um",
            f"flow {net.q[segment]:+.3f} nl/min",
            f"velocity {result.velocity[segment]:.3f} mm/s",
            f"pressure {result.segpress[segment]:.2f} mmHg",
            f"hematocrit {net.hd[segment]:.3f}",
            f"shear {abs(result.tau[segment]):.2f} dyn/cm2",
            f"viscosity {result.viscosity[segment]:.2f} cP",
        ]
    )


def estimate_seconds(start: np.ndarray, end: np.ndarray, grid_points: int, device: str) -> float:
    """Roughly estimate the solve time (an upper estimate, see COEFFICIENTS) from the size of the problem.

    The solver places int(L / MAX_LENGTH + 1) vessel points on a segment of length L.

    Args:
        start: (N, 3) start points (um) of the cut network's segments.
        end: (N, 3) end points (um) of the segments.
        grid_points: Points of the tissue grid; TISSUE_FRACTION of them are assumed to be tissue points.
        device: "gpu" or "cpu".

    Returns:
        Seconds.
    """
    vessels = int((np.linalg.norm(end - start, axis=1) / MAX_LENGTH + 1).astype(int).sum())
    base, per_vessel, per_pair, per_tissue2 = COEFFICIENTS[device]
    tissue = TISSUE_FRACTION * grid_points
    return base + per_vessel * vessels + per_pair * vessels * tissue + per_tissue2 * tissue**2


def pick_segment(
    start: np.ndarray,
    end: np.ndarray,
    radius: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    reach: float,
    ahead: bool = False,
) -> int | None:
    """Find the tube under a line through the mouse with plain NumPy geometry.

    The line runs through origin along direction: along the view direction in 3D, along the non-displayed
    axis in 2D (an infinite line through the whole depth). It is intersected exactly with the wall of each
    finite open cylinder (the drawn tube) and the tube where it enters first wins. Only when the line pierces
    no tube, the tube whose axis passes closest to it within its radius plus reach wins (smallest distance
    minus radius), so thin vessels can still be hit slightly off-center or along their axis.

    Args:
        start: (N, 3) start points of the tube axes.
        end: (N, 3) end points of the axes.
        radius: (N,) tube radii.
        origin: (3,) a point on the line.
        direction: (3,) direction of the line, any non-zero vector.
        reach: How far beyond a tube's radius the closest-axis fallback still picks (same units as the coordinates).
        ahead: Only the half line from origin along direction counts (a 3D view's ray from its camera), not the
            whole line (a 2D view, which draws the vessels of the whole depth).

    Returns:
        Row index into start of the picked tube, or None if no tube is hit.
    """
    start = np.asarray(start, dtype=float)
    if not len(start):
        return None
    end = np.asarray(end, dtype=float)
    radius = np.asarray(radius, dtype=float)
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    axis = end - start
    length = np.linalg.norm(axis, axis=1)
    unit = axis / np.where(length > 0, length, 1.0)[:, None]

    # |origin - start + t * direction| across the axis equals the radius: a * t^2 + 2 * b * t + c = 0
    offset = origin - start
    offset_across = offset - np.einsum("ij,ij->i", offset, unit)[:, None] * unit
    direction_across = direction - (unit @ direction)[:, None] * unit
    a = np.einsum("ij,ij->i", direction_across, direction_across)
    b = np.einsum("ij,ij->i", offset_across, direction_across)
    c = np.einsum("ij,ij->i", offset_across, offset_across) - radius**2
    discriminant = b * b - a * c
    crosses = (length > 0) & (a > 1e-12) & (discriminant >= 0)
    root, divisor = np.sqrt(np.where(crosses, discriminant, 0.0)), np.where(crosses, a, 1.0)
    entry = np.full(len(length), np.inf)
    for sign in (-1.0, 1.0):
        t = (-b + sign * root) / divisor
        along = np.einsum("ij,ij->i", offset + t[:, None] * direction, unit)
        valid = crosses & (along >= 0) & (along <= length) & ((t >= 0) | (not ahead))
        entry = np.where(valid, np.minimum(entry, t), entry)
    if np.isfinite(entry).any():
        return int(np.argmin(entry))

    start_across = -offset - (-offset @ direction)[:, None] * direction
    axis_across = axis - (axis @ direction)[:, None] * direction
    axis_across_squared = np.einsum("ij,ij->i", axis_across, axis_across)
    fraction = np.where(
        axis_across_squared > 1e-12,
        np.clip(-np.einsum("ij,ij->i", start_across, axis_across) / np.maximum(axis_across_squared, 1e-12), 0, 1),
        0.0,
    )
    distance = np.linalg.norm(start_across + fraction[:, None] * axis_across, axis=1)
    closest = start + fraction[:, None] * axis  # the axis point nearest the line, at line parameter t below
    near = np.flatnonzero((distance <= radius + reach) & (((closest - origin) @ direction >= 0) | (not ahead)))
    if not len(near):
        return None
    return int(near[np.argmin(distance[near] - radius[near])])


def number(value: float | None, spec: str = ".3g") -> str:
    """Format a number of a result summary, which holds null where a run diverged.

    Args:
        value: The number, or None.
        spec: Format specification.

    Returns:
        The formatted number, or "n/a" for None.
    """
    return "n/a" if value is None else format(value, spec)


def check_tree(data: dict, network: netflow.Network) -> None:
    """Refuse a whole-tree result that is incomplete or does not belong to the network.

    The file must hold the arrays of TREE_ARRAYS (and TIP_ARRAYS with territories), the segment count and diameters
    must equal the network's, the region labels (if any) must have the field's shape, and every blood piece must lie
    on its segment within a quarter of the cell size (a shifted or moved copy of the tree is refused).

    Args:
        data: Result of scripts.oxygen_whole_tree.load.
        network: The network of the viewer.

    Returns:
        None.

    Raises:
        ValueError: With a one-line reason.
    """
    needed = TREE_ARRAYS + (TIP_ARRAYS if "territory" in data else ())
    if missing := [name for name in needed if name not in data]:
        raise ValueError(f"the file lacks {', '.join(missing)} (written by another version of the runner?)")
    if "regions" in data and data["regions"].shape != data["po2"].shape:
        raise ValueError("its region labels do not have the shape of its tissue field")
    saved, diameters = data["segment_diameter"], network.diam
    if saved.shape != diameters.shape:
        raise ValueError(
            f"it belongs to another tree: {len(saved)} segments in the file, {len(diameters)} in this viewer's network"
        )
    if not np.array_equal(saved, diameters):
        raise ValueError("it belongs to another tree: its segment diameters differ from this viewer's network")
    start, end = segment_ends(network)
    segment, position = data["piece_segment"], data["piece_position"]
    axis = (end - start)[segment]
    length2 = np.maximum(np.einsum("ij,ij->i", axis, axis), 1e-12)
    along = np.einsum("ij,ij->i", position - start[segment], axis) / length2
    nearest = start[segment] + np.clip(along, 0.0, 1.0)[:, None] * axis
    if (np.linalg.norm(position - nearest, axis=1) > 0.25 * data["spacing"]).any():
        raise ValueError("it belongs to another tree: its vessels do not lie where this viewer's segments are")


def tree_summary(data: dict) -> str:
    """Describe a whole-tree result in a few lines, from its JSON summary and its tip arrays; numbers that a diverged
    run left null read n/a.

    Args:
        data: Result of scripts.oxygen_whole_tree.load.

    Returns:
        The text: convergence, spacing, band, the parameters used (inlet PO2, maximum consumption, Michaelis constant,
        and with capillaries perfusion, length density, shape and sizing), consuming volume, extraction, oxygen
        uptake of the vessels and of the capillaries, tension statistics of the consuming cells (all, territory
        cells, band cells outside territories), venous tension of the tips (5th percentile, median, 95th), the
        solver's warnings and the fixed model limit.
    """
    summary, stats = data["summary"], data["summary"]["tissue"]
    options, solute, capillary = summary["options"], summary["solute_params"], summary["capillary_params"]
    if summary["converged"]:
        lines = [f"converged after {summary['iterations']} iterations"]
    else:
        lines = [f"NOT CONVERGED after {summary['iterations']} iterations: do not interpret these values"]
    consuming = "every cell outside vessels consumes"
    if options["tissue_distance"] is not None:
        consuming = f"cells within {options['tissue_distance']:g} um of a vessel consume"
    lines.append(f"grid spacing {data['spacing']:g} um; {consuming}")
    lines.append(
        f"inlet PO2 {options['inlet_po2']:g} mmHg, maximum consumption {number(solute['tissparam'][0])} cm3 O2/cm3/s, "
        f"Michaelis constant {number(solute['tissparam'][1])} mmHg"
    )
    if capillary is not None:
        lines.append(
            f"capillaries: perfusion {capillary['perfusion']:g} ml/100 ml/min, length density "
            f"{capillary['length_density']:g} mm/mm3, shape {capillary['shape']}, sizing {capillary['sizing']}"
        )
    lines.append(f"consuming volume {number(stats['all']['volume_mm3'], '.1f')} mm3 ({stats['all']['count']:,} cells)")
    extraction = None if summary["extraction"] is None else 100 * summary["extraction"]
    lines.append(f"extraction {number(extraction, '.1f')} % of the inflowing oxygen")
    lines.append(
        f"oxygen uptake by the vessels {number(summary['uptake'])} cm3 O2/s, by the capillaries "
        f"{number(summary['capillary_uptake'])} cm3 O2/s"
    )
    labels = {"all": "tissue", "territory": "territory cells", "band": "band cells outside territories"}
    for group, values in stats.items():
        below = None if values["fraction_below_10"] is None else 100 * values["fraction_below_10"]
        lines.append(
            f"{labels[group]}: no cell"
            if values["count"] == 0
            else f"{labels[group]}: mean {number(values['mean'], '.1f')}, median {number(values['median'], '.1f')} "
            f"mmHg, {number(below, '.1f')} % below 10 mmHg"
        )
    regions = summary.get("regions") or {}  # a run with --regions (nerve regions, direction A)
    for name, values in ((n, v) for n, v in regions.items() if n != "nerve_inflow"):
        below = None if values["fraction_below_10"] is None else 100 * values["fraction_below_10"]
        fraction = None if values["fraction_of_demand"] is None else 100 * values["fraction_of_demand"]
        lines.append(
            f"region {name}: {number(values['volume_mm3'], '.1f')} mm3, "
            + ("no cell" if values["count"] == 0 else f"mean {number(values['mean'], '.1f')}, median "
               f"{number(values['median'], '.1f')} mmHg, {number(below, '.1f')} % below 10 mmHg")
            + f"; uses {number(values['consumption'])} cm3 O2/s ({number(fraction, '.0f')} % of its demand)"
        )  # fmt: skip
        if "depth_below_1" in values:
            lines.append(f"core PO2 falls below 1 mmHg at {number(values['depth_below_1'], '.0f')} um depth")
            if "depth_below_1_reliable" in values:
                excluded = values.get("surface_excluded_fraction")
                lines.append(
                    f"  without the excluded outline ({number(None if excluded is None else 100 * excluded, '.0f')} % "
                    f"of the core surface): {number(values['depth_below_1_reliable'], '.0f')} um"
                )
    for name, values in regions.get("nerve_inflow", {}).items():
        union, flow = name.replace("_", " + "), values["inflow"]
        lines.append(
            f"oxygen entering {union} by diffusion: n/a" if flow is None
            else f"oxygen entering {union} by diffusion: {number(flow)} cm3 O2/s" if flow >= 0
            else f"net oxygen outflow from {union} by diffusion: {number(-flow)} cm3 O2/s"
        )  # fmt: skip
    if "tip_po2_venous" in data:
        venous = data["tip_po2_venous"][np.isfinite(data["tip_po2_venous"])]
        if venous.size:
            p5, median, p95 = np.percentile(venous, [5, 50, 95])
            lines.append(
                f"venous PO2 of {venous.size} tips: 5th percentile {p5:.1f}, median {median:.1f}, 95th {p95:.1f} mmHg"
            )
        if not data["tip_flow"].size or not data["tip_flow"].max() > 0:
            lines.append("no tip carries flow: there is no tips layer")
    if summary["warnings"]:
        lines.append(f"{len(summary['warnings'])} solver warning(s):")
        lines += [f"- {warning}" for warning in summary["warnings"]]
    return "\n".join([*lines, MODEL_LIMIT])


@functools.lru_cache(maxsize=1)
def grid_solver_has_gpu() -> bool:
    """Tell whether the grid solver can run on a GPU: cupy imports and sees a device.

    This is asked of a throwaway process (once per viewer process, the answer is cached), so that the viewer
    process itself never imports cupy or creates a CUDA context.

    Returns:
        True if `import cupy` works and reports at least one device in the viewer's own Python environment.
    """
    code = "import cupy; raise SystemExit(0 if cupy.cuda.runtime.getDeviceCount() > 0 else 1)"
    try:
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, stdin=subprocess.DEVNULL, timeout=120, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def tree_result(tree: Path, spacing: float, band: float, capillary: bool) -> Path:
    """Name the saved result of whole-tree options.

    Args:
        tree: Folder of the tree's Network.dat.
        spacing: Grid spacing, um.
        band: Band distance from the vessel walls, um.
        capillary: Whether the run has capillaries.

    Returns:
        TREE/whole_tree_results/spacing_S_band_B_capillary.npz (or _vessels without capillaries).
    """
    return tree / TREE_FOLDER / f"spacing_{spacing:g}_band_{band:g}_{'capillary' if capillary else 'vessels'}.npz"


def saved_tree_result(tree: Path, spacing: float, band: float, capillary: bool) -> tuple[dict | None, str]:
    """Look for a reusable saved result of whole-tree options.

    It is reusable if the .npz opens as an archive with the arrays, the .json parses, both are newer than the tree's
    Network.dat and RheolParams.dat, and the options and the solute and capillary parameters in the JSON equal what a
    run would use now (the device is not compared).

    Args:
        tree: Folder of the tree's Network.dat.
        spacing: Grid spacing, um.
        band: Band distance from the vessel walls, um.
        capillary: Whether the run has capillaries.

    Returns:
        The JSON summary of the reusable result and "", or None and why there is none: "" (no result files),
        "damaged", "older" (than the tree's files) or "parameters" (other options or parameters).
    """
    npz = tree_result(tree, spacing, band, capillary)
    js = npz.with_suffix(".json")
    if not (npz.is_file() or js.is_file()):
        return None, ""
    try:
        with np.load(npz) as file:
            complete = "po2" in file.files
        summary = json.loads(js.read_text(encoding="utf-8"))
        options, solute, capillaries = summary["options"], summary["solute_params"], summary["capillary_params"]
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
        return None, "damaged"
    if not complete or not isinstance(options, dict):
        return None, "damaged"
    inputs = (tree / "Network.dat", tree / "RheolParams.dat")
    if not all(file.is_file() for file in inputs):
        return None, "older"
    if min(npz.stat().st_mtime, js.stat().st_mtime) <= max(file.stat().st_mtime for file in inputs):
        return None, "older"
    wanted = {
        "spacing": spacing, "tissue_distance": band, "capillary": capillary, "margin": TREE_MARGIN,
        "inlet_po2": INLET_PO2, "float32": False, "advected": False, **dict.fromkeys(TREE_UNSET),
    }  # fmt: skip
    parameters = json.loads(json.dumps(dataclasses.asdict(NERVE_PARAMS)))
    capillary_wanted = json.loads(json.dumps(dataclasses.asdict(CAPILLARY_PARAMS))) if capillary else None
    if (
        any(options.get(key, "missing") != value for key, value in wanted.items())
        or solute != parameters
        or capillaries != capillary_wanted
    ):
        return None, "parameters"
    return summary, ""


def tree_run_arguments(out: Path, tree: Path, spacing: float, band: float, capillary: bool, device: str) -> list[str]:
    """Write the command line of a whole-tree run (scripts.oxygen_whole_tree) with the viewers' fixed choices: the
    runner's margin, the default inlet PO2 and the folder's own RheolParams.dat.

    Args:
        out: The .npz the run writes.
        tree: Folder of the tree's Network.dat.
        spacing: Grid spacing, um.
        band: Band distance from the vessel walls, um.
        capillary: Whether the run has capillaries.
        device: "gpu" or "cpu".

    Returns:
        The arguments after the program name.
    """
    return [
        str(out), "--tree", str(tree), "--spacing", f"{spacing:g}", "--tissue-distance", f"{band:g}",
        "--margin", f"{TREE_MARGIN:g}", "--inlet-po2", f"{INLET_PO2:g}", "--device", device,
        *(["--capillary"] if capillary else []),
    ]  # fmt: skip


def tree_notes(runnable: bool, gpu: bool, summary: dict | None, reason: str, box: bool = False) -> str:
    """Write the note under the whole-tree controls.

    Args:
        runnable: Whether the viewer knows the tree's folder with the RheolParams.dat it was started with.
        gpu: Whether the grid solver can use a GPU.
        summary: The reusable saved result's JSON summary, or None.
        reason: Why there is none (see saved_tree_result, plus "flow": the viewer's flow result was replaced).
        box: Whether the viewer also offers a box solve with its own fields (the napari panel), which the run ignores.

    Returns:
        One note per line.
    """
    notes = [
        "The run uses the folder's own RheolParams.dat and the default inlet PO2 and consumption of "
        "scripts/oxygen_defaults.py" + (", not the fields of the box group." if box else ".")
        if runnable
        else "Running needs the folder of Network.dat to hold the RheolParams.dat the viewer was started with "
        "(--params). Load result... still works."
    ]
    if not gpu:
        notes.append(
            f"No GPU for the grid solver (cupy is not installed or sees no device): it runs on the CPU, {CPU_TIME}."
        )
    if summary is not None:
        notes.append(
            "A result for these options exists: it is shown, not computed again. Recompute runs the solver."
            + ("" if summary["converged"] else " The saved result did NOT CONVERGE.")
        )
    notes.append(REASONS.get(reason, ""))
    return "\n".join(note for note in notes if note)


def install_tree_result(staged: Path, final: Path) -> None:
    """Move a finished run's two files into place. The old JSON of the same name goes first, the new JSON comes last,
    so a crash in between leaves no pair that does not belong together.

    Args:
        staged: The .npz the solver wrote in its staging folder (its .json next to it).
        final: Where the result belongs (tree_result).

    Returns:
        None.

    Raises:
        OSError: If the solver wrote no files or they cannot be moved.
    """
    if not (staged.is_file() and staged.with_suffix(".json").is_file()):
        raise FileNotFoundError("the solver wrote no result files")
    final.with_suffix(".json").unlink(missing_ok=True)
    os.replace(staged, final)
    os.replace(staged.with_suffix(".json"), final.with_suffix(".json"))


if sys.platform == "win32":
    # A job object with kill-on-close: every process in it dies when the last handle to it closes, which Windows
    # does for a viewer process that is killed without any cleanup. Descendants of a member join the job.
    _JOB_KILL_ON_CLOSE, _JOB_EXTENDED_LIMITS, _CREATE_SUSPENDED = 0x2000, 9, 0x4
    _OPEN_PROCESS_RIGHTS = 0x0100 | 0x0001 | 0x0800  # set quota, terminate, suspend and resume
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = ctypes.c_int32  # NTSTATUS: negative means failure

    class _BasicLimits(ctypes.Structure):
        """JOBOBJECT_BASIC_LIMIT_INFORMATION."""

        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        """JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""

        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


def spawn(command: list[str], **popen_arguments) -> tuple[subprocess.Popen, int | None]:
    """Start a process that dies with this one, even if this one is killed (on Windows; elsewhere only on kill).

    The process is created suspended, put into a new job object with kill-on-close and then resumed, so that it
    and everything it starts belong to the job from its first instruction.

    Args:
        command: Program and arguments.
        **popen_arguments: Further subprocess.Popen arguments (no creationflags).

    Returns:
        The process and its job handle (None if not on Windows).
    """
    if sys.platform != "win32":
        return subprocess.Popen(command, **popen_arguments), None
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _JOB_KILL_ON_CLOSE
        if not _kernel32.SetInformationJobObject(
            job, _JOB_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        process = subprocess.Popen(
            command, creationflags=subprocess.CREATE_NO_WINDOW | _CREATE_SUSPENDED, **popen_arguments
        )
        handle = _kernel32.OpenProcess(_OPEN_PROCESS_RIGHTS, False, process.pid)
        try:
            if not handle or not _kernel32.AssignProcessToJobObject(job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
            status = _ntdll.NtResumeProcess(handle)
            if status < 0:
                raise OSError(f"NtResumeProcess failed with NTSTATUS 0x{status & 0xFFFFFFFF:08X}: the child cannot run")
        except OSError:
            process.kill()
            process.wait()
            raise
        finally:
            if handle:
                _kernel32.CloseHandle(handle)
    except OSError:
        _kernel32.CloseHandle(job)
        raise
    return process, job


def terminate(process: subprocess.Popen, job: int | None) -> None:
    """Kill a process started by spawn together with everything it started, and wait until it is gone.

    Args:
        process: The process.
        job: Its job handle from spawn (closed here).

    Returns:
        None.
    """
    if job is not None:
        _kernel32.TerminateJobObject(job, 1)
        _kernel32.CloseHandle(job)
    process.kill()
    process.wait()
