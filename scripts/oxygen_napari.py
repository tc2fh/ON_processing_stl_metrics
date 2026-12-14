"""Dock panel of the napari viewer that computes tissue oxygen around the vessels of the displayed NetFlow solution
and shows the grid solver's result on the whole tree.

All layers are in um, (z, y, x) order. The panel scrolls inside its dock, so no amount of text changes the size of
the window. Its box parameters come from scripts.oxygen_defaults.

Box solve (first group): OxygenPanel takes the box of the 2D view (scripts.ims_napari.view_box), cuts the flow result
displayed by the NetFlow panel to it and solves oxygen transport with Secomb's Green's function method (package
greens) in a separate killable process (scripts.solver_worker, scripts.viewer_common.SolverRun). Results are three
overlay layers, replaced as a whole (built first, then swapped in at the old layers' places) on every run:
  "tissue PO2 [mmHg]": Image of the grid, cell (i, j, k) centered at box minimum + (index + 0.5) * spacing.
    NaN (outside the tissue domain, inside vessel lumens, negative PO2) is transparent: napari draws NaN pixels of
    a float image as nothing in 2D and in the mip, attenuated_mip and minip volume renderings (checked by reading
    back rendered pixels in the tests); the translucent and average renderings draw NaN as a color and must not be
    used.
  "vessel PO2 [mmHg]": tubes of the cut network (also the vessels kept outside the box), colored by blood PO2.
  "oxygen box": the outline of the box.
Grid points inside a vessel lumen are masked because the line-source model puts a PO2 above the blood value there;
negative PO2 is not physical and is masked too (the summary counts both).

Whole tree (second group): runs the grid solver scripts.oxygen_whole_tree on the folder of the tree, in the same kind
of killable process (job kind "whole_tree" of scripts.solver_worker), or loads a saved OUT.npz. A run writes into a
staging folder inside TREE_FOLDER and the panel moves the two files into place only after success, so a cancelled or
killed run cannot damage a saved result; a saved result is reused only if it is newer than the tree's files and its
JSON holds exactly the options and parameters the panel would run now. The layers are named "whole tree ..." and
replaced as a whole by the next result:
  tissue PO2: Image on a view (no copy) of the result's array (x, y, z), NaN in every cell that does not consume
    (lumens and the cells beyond the band), cell (i, j, k) centered at origin + (index + 0.5) * spacing.
  vessel PO2: tubes colored by the blood PO2 of each piece of a segment (the tubes of the box solve).
  territories (hidden): Labels, tip index + 1, 0 outside every territory.
  capillary source (hidden): Image of the oxygen the capillary blood gives to each cell, NaN outside territories.
  tips (hidden): Points colored by venous PO2, sized by tip flow, with the values of the tip as features.
  nerve regions (hidden, only for a result of a run with --regions, kept apart from the layers above): Labels of
    the regions, 3 core, 2 gap, 1 sheath, 0 surroundings, on a view of the saved array; replaced as a whole by the next
    result, and the summary then lists the statistics of each region.

Convergence: the layer names of a result that did not converge end in NOT CONVERGED, and the viewer's corner text then
carries the line OXYGEN NOT CONVERGED (the layers' metadata flag "not_converged"; Labels cannot carry it). Colorbars:
all PO2 layers (box tissue and vessels, whole-tree tissue, vessels and tips) share one (PO2_BAR, drawn by the first
visible one) and the limits 0 to the highest inlet PO2 (their metadata "inlet") among those in the viewer, so that a
colour means the same PO2 everywhere; the limits are set when such a layer is shown or removed, not when it is hidden.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import greens
import napari
import netflow
import numpy as np
from napari.components import LayerList
from napari.utils.colormaps import Colormap, ensure_colormap
from napari.utils.events import Event
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from scripts.ims_napari import view_box
from scripts.netflow_to_greens import MAX_GRID_POINTS
from scripts.oxygen_defaults import CAPILLARY_PARAMS, INLET_PO2, NERVE_PARAMS
from scripts.solver_worker import MAX_LENGTH
from scripts.viewer_common import SIDES, SolverRun, colorbar_of, tube_mesh

TISSUE, VESSEL, BOX = "tissue PO2 [mmHg]", "vessel PO2 [mmHg]", "oxygen box"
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
# Viridis without its darkest tenth, so that low values stay visible on the black canvas.
COLORMAP = Colormap(ensure_colormap("viridis").map(np.linspace(0.1, 1.0, 256)), name="viridis-trim")
PO2_BAR = "PO2 [mmHg]"  # the colorbar label of all PO2 layers: short, so that it fits a narrow canvas corner
INLET_RANGE = (1.0, 760.0)  # mmHg; no oxygen at the inlet is no model, and the color range needs 0 < inlet
NOT_CONVERGED = " - NOT CONVERGED"
TOOLTIP_LINES, TOOLTIP_WIDTH = 10, 160  # the most solver warnings (and characters of each) a tooltip carries
RED = "color: #e74c3c"
ORANGE = "color: #e67e22"
TREE_PREFIX = "whole tree "
TREE_LAYERS = (TISSUE, VESSEL, "territories", "capillary source", "tips")  # in this order
REGION_LAYER = "nerve regions"  # layer of the region labels (not one of TREE_LAYERS: it exists only with regions)
TREE_FOLDER = "whole_tree_results"  # next to the tree's Network.dat
SOURCE_BAR = "capillary source [cm3 O2/s per cell]"
TREE_MARGIN = 100.0  # um of tissue around the vessels in a whole-tree run (the runner's default, passed explicitly)
# Options of a whole-tree run that the panel never sets: the runner's value when absent (None, or False for a switch).
TREE_UNSET = (
    "regions", "m0", "km", "box_like", "perfusion", "length_density", "shape", "sizing", "territories_from",
)  # fmt: skip
# Arrays a whole-tree file must hold, and the ones a file with capillary territories holds besides.
TREE_ARRAYS = ("po2", "origin", "spacing", "tissue", "lumen", "piece_segment", "piece_position", "piece_po2",
               "segment_diameter", "summary")  # fmt: skip
TIP_ARRAYS = ("capillary_source", "tip_node", "tip_flow", "tip_po2_in", "tip_po2_venous", "tip_uptake", "tip_volume",
              "tip_cells")  # fmt: skip
# Whole tree at 50 um on the CPU, measured once (capillaries, band 150 um, 4 threads on a shared 32-core machine):
# 1055 s, 13 iterations, of which 1016 s in the tissue solves. The same run on the RTX 5090 takes about 51 s.
CPU_TIME = "about 18 minutes at 50 um (the GPU needs about a minute)"
MODEL_LIMIT = (
    "Territory values are fed by fresh tip blood in every cell: hypoxia inside a territory cannot appear in this model."
)


class TextLabel(QLabel):
    """Word-wrapped label that takes no space while its text is empty."""

    def __init__(self) -> None:
        """Create an empty, hidden label.

        Returns:
            None.
        """
        super().__init__()
        self.setWordWrap(True)
        self.setVisible(False)

    def setText(self, text: str) -> None:
        """Set the text and show the label only if the text is not empty.

        Args:
            text: New text.

        Returns:
            None.
        """
        super().setText(text)
        self.setVisible(bool(text))


def spin_box(low: float, high: float, decimals: int, step: float, value: float) -> QDoubleSpinBox:
    """Create a spin box.

    Args:
        low: Minimum value.
        high: Maximum value.
        decimals: Displayed decimals.
        step: Arrow step.
        value: Initial value.

    Returns:
        The spin box.
    """
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    return box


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


def swap_layers(
    layers: LayerList, old: dict[int, napari.layers.Layer], new: list[napari.layers.Layer], names: list[str]
) -> None:
    """Replace the old layers by the new ones at the old places, or leave the layer list as it was.

    Each new layer is inserted in front of the old layer of its role (at the end if the user deleted that one)
    and takes its visibility (a layer without an old one keeps the visibility it was built with); then the old
    layers are removed, the new ones get their names (napari renamed them while an old layer still held the name)
    and the selection is kept: a replaced selected layer is replaced in the selection, the rest stays. If anything
    raises, including a listener of the layer list, the new layers are removed again, the old ones that went missing
    are put back at their places, the selection is restored and the exception is raised again.

    Args:
        layers: The viewer's layer list.
        old: The layers to replace, by role (index in new); every one is in the list. An old layer whose role has no
            new layer is only removed.
        new: The new layers (box solve: tissue, vessel, box; whole tree: the layers of TREE_LAYERS), none in the
            list.
        names: The final name of each new layer.

    Returns:
        None.
    """
    selection = set(layers.selection)
    positions = {role: layers.index(layer) for role, layer in old.items()}
    try:
        for role, layer in enumerate(new):
            layer.visible = old[role].visible if role in old else layer.visible
            layers.insert(layers.index(old[role]) if role in old else len(layers), layer)
        for layer in old.values():
            layers.remove(layer)
        for layer, name in zip(new, names, strict=True):
            layer.name = name
        kept = {new[role] for role, layer in old.items() if layer in selection and role < len(new)}
        layers.selection = (selection - set(old.values())) | kept
    except Exception:
        # a listener may raise although the change happened, so every step of the restoration is tried regardless
        for layer in new:
            with contextlib.suppress(Exception):
                if layer in layers:
                    layers.remove(layer)
        for role, layer in sorted(old.items()):
            with contextlib.suppress(Exception):
                if layer not in layers:
                    layers.insert(min(positions[role], len(layers)), layer)
        with contextlib.suppress(Exception):
            layers.selection = selection & set(layers)
        raise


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


def empty_layer(layer: napari.layers.Layer) -> None:
    """Give an Image or Labels layer a one-voxel array: napari keeps removed layers alive (their Qt controls refer to
    them), so their big arrays would stay in memory.

    Args:
        layer: Any layer; others are left as they are.

    Returns:
        None.
    """
    if isinstance(layer, napari.layers.Image | napari.layers.Labels):
        layer.data = np.zeros((1, 1, 1), dtype=layer.data.dtype)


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


def whole_tree_layers(data: dict, network: netflow.Network) -> tuple[list[napari.layers.Layer], list[str]]:
    """Build the layers of a whole-tree result, one per entry of TREE_LAYERS (the last three only for a run with
    capillaries, the tips only if some tip carries flow). The tissue and vessel layers are visible, the others hidden.

    The big arrays are used without copying: `po2` and `territory` are changed in place (cells that do not consume
    become NaN, territory indices are shifted by one so that 0 means outside) and the layers view them with the axes
    reversed to (z, y, x); only the capillary source is converted to float32 (a copy; the float64 array is freed
    as soon as the copy exists). `data` must not be used again.

    Args:
        data: Result of scripts.oxygen_whole_tree.load that passed check_tree (arrays x, y, z; mmHg, um, nl/min,
            cm3 O2/s).
        network: The network the result belongs to (positions of the tips).

    Returns:
        The layers (none in a viewer yet) and their final names.
    """
    summary, h = data["summary"], data["spacing"]
    inlet, ok = summary["options"]["inlet_po2"], summary["converged"]
    low, high = data["origin"][::-1], np.array(summary["box"]["high"])[::-1]
    names = [TREE_PREFIX + name + ("" if ok else NOT_CONVERGED) for name in TREE_LAYERS]
    flag = {"not_converged": not ok}
    units = ("um",) * 3
    cells = {"scale": (h, h, h), "translate": low + h / 2, "units": units}  # a pixel is centered on its grid point
    bar = {
        "colormap": COLORMAP, "contrast_limits": (0.0, inlet),
        "metadata": {"colorbar": PO2_BAR, "inlet": float(inlet), **flag},
    }  # fmt: skip

    np.copyto(data["po2"], np.float32(np.nan), where=~data["tissue"])
    pieces = SimpleNamespace(ax=data["piece_position"], mainseg=data["piece_segment"], pv=data["piece_po2"])
    layers = [
        napari.layers.Image(
            data["po2"].transpose(2, 1, 0), name=names[0], **bar, **cells,
            interpolation2d="nearest", interpolation3d="nearest", rendering="mip", projection_mode="none",
        ),
        napari.layers.Surface(
            vessel_tubes(network, pieces, np.zeros(3)), name=names[1], **bar,
            shading="smooth", projection_mode="all", units=units,
        ),
    ]  # fmt: skip
    if "territory" in data:
        territory = data["territory"]
        territory += 1
        source = data.pop("capillary_source").astype(np.float32)
        source[territory == 0] = np.nan
        sample = np.abs(source[::3, ::3, ::3])  # the limits come from a sample: the full volume is large
        sample = sample[np.isfinite(sample)]
        limit = float(np.percentile(sample, 99.5)) if sample.size else 0.0
        limit = limit if limit > 0 else 1.0
        layers += [  # Labels carry no not_converged flag: the corner text watches a colorbar of each flagged layer
            napari.layers.Labels(territory.transpose(2, 1, 0), name=names[2], visible=False, **cells),
            napari.layers.Image(
                source.transpose(2, 1, 0), name=names[3], metadata={"colorbar": SOURCE_BAR, **flag}, colormap="RdBu",
                contrast_limits=(-limit, limit), interpolation2d="nearest", interpolation3d="nearest",
                rendering="mip", projection_mode="none", visible=False, **cells,
            ),
        ]  # fmt: skip
        flow = data["tip_flow"]
        if flow.size and flow.max() > 0:
            features = {
                "tip flow [nl/min]": flow,
                "entering PO2 [mmHg]": data["tip_po2_in"],
                "venous PO2 [mmHg]": data["tip_po2_venous"],
                "uptake [cm3 O2/s]": data["tip_uptake"],
                "territory volume [mm3]": data["tip_volume"] * 1e-9,
                "territory cells": data["tip_cells"],
            }
            layers.append(
                napari.layers.Points(
                    network.cnode[data["tip_node"]][:, ::-1], name=names[4], features=features,
                    metadata=bar["metadata"],
                    face_color="venous PO2 [mmHg]", face_colormap=COLORMAP, face_contrast_limits=(0.0, inlet),
                    border_width=0, projection_mode="all", visible=False, units=units,
                    size=0.015 * (high - low).max() * np.maximum(np.sqrt(flow / flow.max()), 0.1),
                )
            )  # fmt: skip
    for layer in layers:
        if "colorbar" in layer.metadata:  # Labels have none
            colorbar_of(layer).visible = True
    return layers, names[: len(layers)]


def regions_layer(data: dict) -> napari.layers.Labels | None:
    """Build the hidden Labels layer of the nerve regions of a whole-tree result (a view of its array, no copy).

    Args:
        data: Result of scripts.oxygen_whole_tree.load that passed check_tree.

    Returns:
        The layer, or None for a result without the `regions` array (a run without --regions).
    """
    if "regions" not in data:
        return None
    h, ok = data["spacing"], data["summary"]["converged"]
    return napari.layers.Labels(
        data["regions"].transpose(2, 1, 0), name=TREE_PREFIX + REGION_LAYER + ("" if ok else NOT_CONVERGED),
        scale=(h, h, h), translate=data["origin"][::-1] + h / 2, units=("um",) * 3, opacity=0.5, visible=False,
    )  # fmt: skip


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
    regions = summary.get("regions") or {}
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
                excluded = values["surface_excluded_fraction"]
                lines.append(
                    f"  without the excluded outline ({number(None if excluded is None else 100 * excluded, '.0f')} % "
                    f"of the core surface): {number(values['depth_below_1_reliable'], '.0f')} um"
                )
    for name, values in regions.get("nerve_inflow", {}).items():
        union, flow = name.replace("_", " + "), values["inflow"]
        lines.append(
            f"oxygen entering {union} by diffusion: {number(flow)} cm3 O2/s"
            if flow >= 0
            else f"net oxygen outflow from {union} by diffusion: {number(-flow)} cm3 O2/s"
        )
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


class OxygenPanel(QScrollArea):
    """Dock panel that solves tissue oxygen in the 2D view's box and shows it as layers.

    The controls sit in a frameless vertical scroll area (no horizontal scrolling), so the panel can be as small as
    the dock and every wrapped line can still be read, and the text never resizes the window.

    The Run button solves in a separate process (the button then reads Cancel) from the flow result that the
    NetFlow panel shows now. It is disabled while the NetFlow panel runs. The status line above the summary
    tells what the last Run did (running, cancelled, failed); the summary below always describes the oxygen
    layers that are shown, and says so when the flow they were computed from has been replaced.

    The whole-tree group below it runs the grid solver on the folder of the tree (its own status line and summary),
    or loads a saved run. Results are kept in TREE_FOLDER next to Network.dat, named by their options. A run writes
    into a staging folder there and the two result files are moved into place only after it succeeded. When a saved
    result exists that is newer than the tree's files and was made with exactly the options and parameters of the
    panel (and the NetFlow result is still the one the viewer started with) the Run button shows it instead of
    computing again, and Recompute runs the solver anyway. The run always uses the folder's own RheolParams.dat and
    the default inlet PO2 and consumption of scripts.oxygen_defaults, not the fields of the box group. A shown
    result is marked OUTDATED when the NetFlow panel has produced a new flow result since it was shown.
    """

    def __init__(self, viewer: napari.Viewer, flow_panel: QWidget, tree: Path | None = None) -> None:
        """Build the controls.

        Args:
            viewer: Viewer that receives the oxygen layers.
            flow_panel: The NetFlowPanel whose network, result and run state this panel uses.
            tree: Folder of the network that holds its Network.dat and the RheolParams.dat the viewer was started
                with, for the whole-tree run; None if the viewer has no such folder (Load still works).

        Returns:
            None.
        """
        super().__init__()
        self.viewer, self.flow, self.tree = viewer, flow_panel, tree
        self.region, self.status, self.summary, self.note = TextLabel(), TextLabel(), TextLabel(), TextLabel()
        self.tree_note, self.tree_status, self.tree_summary = TextLabel(), TextLabel(), TextLabel()
        self.tree_layers: list[napari.layers.Layer] = []  # the layers of the displayed whole-tree result
        self.region_layer: napari.layers.Labels | None = None  # its nerve regions layer, if it has regions
        self.tree_base, self.tree_converged = "", True  # its summary text and convergence
        self.tree_flow, self.tree_used = flow_panel.result, None  # the first flow; the flow shown with the result
        self.staging: Path | None = None  # the folder the running whole-tree solver writes into
        self.swapping = False  # whether layers are being replaced (a removal is then not the user's)
        tick = functools.partial(self.show_elapsed, self.tree_status, "Running whole tree")
        self.tree_job = SolverRun(self, tick, self.end_tree_run)
        weak = weakref.WeakMethod(self.discard_staging)  # a strong reference would keep the panel alive
        self.destroyed.connect(lambda *_: weak() and weak()())  # after the job's own handler, which kills the solver
        self.layers: list[napari.layers.Layer] = []  # tissue, vessel and box layer of the displayed result
        self.box: tuple[np.ndarray, np.ndarray] | None = None  # (z, y, x) corners of the accepted box
        self.used = self.pending = None  # the flow result of the displayed and of the running oxygen run
        self.base, self.tooltip = "", ""  # description and solver warnings of the displayed result
        self.refusal = ""  # the status text of a refused Run, which goes away when the inputs change
        self.result: greens.OxygenResult | None = None  # the displayed solver result
        self.shown_box = (np.zeros(3), INLET_PO2)  # box minimum (z, y, x) and inlet PO2 of the running or last run
        self.job = SolverRun(self, functools.partial(self.show_elapsed, self.status, "Running"), self.end_run)

        self.spacing = spin_box(1.0, 1000.0, 1, 5.0, 50.0)
        self.inlet = spin_box(*INLET_RANGE, 1, 5.0, INLET_PO2)
        self.consumption = spin_box(1e-6, 1.0, 6, 1e-4, NERVE_PARAMS.tissparam[0])
        self.device = QComboBox()
        self.device.addItems(["gpu", "cpu"] if greens.has_gpu() else ["cpu"])
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run)
        self.tree_spacing = spin_box(1.0, 1000.0, 1, 5.0, 50.0)
        self.band = spin_box(0.0, 10000.0, 0, 10.0, 150.0)
        self.capillaries = QCheckBox("Capillaries")
        self.capillaries.setChecked(True)
        self.tree_run_button, self.recompute_button = QPushButton("Run whole tree"), QPushButton("Recompute")
        self.load_button = QPushButton("Load result...")
        self.tree_device = QComboBox()
        self.tree_device.addItems(["gpu", "cpu"] if grid_solver_has_gpu() else ["cpu"])
        self.tree_run_button.clicked.connect(lambda: self.run_tree(False))
        self.recompute_button.clicked.connect(lambda: self.run_tree(True))
        self.load_button.clicked.connect(self.choose_result)
        body = QWidget()
        layout = QVBoxLayout(body)
        heading = QLabel("Box: the 2D view by a z thickness equal to its larger side")
        heading.setWordWrap(True)
        for widget in (
            heading,
            self.region,
            QLabel("Grid spacing [um]"),
            self.spacing,
            QLabel("Inlet PO2 [mmHg]"),
            self.inlet,
            QLabel("Maximum O2 consumption [cm3 O2/cm3/s]"),
            self.consumption,
            QLabel("Device"),
            self.device,
            self.run_button,
            self.note,
            self.status,
            self.summary,
        ):
            layout.addWidget(widget)
        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        tree_heading = QLabel("Whole tree: the grid solver on the whole network")
        tree_heading.setWordWrap(True)
        for widget in (
            rule,
            tree_heading,
            QLabel("Grid spacing [um]"),
            self.tree_spacing,
            QLabel("Band distance from the vessel walls [um]"),
            self.band,
            self.capillaries,
            QLabel("Device of the grid solver"),
            self.tree_device,
            self.tree_run_button,
            self.recompute_button,
            self.load_button,
            self.tree_note,
            self.tree_status,
            self.tree_summary,
        ):
            layout.addWidget(widget)
        layout.addStretch()
        self.setWidget(body)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.spacing.valueChanged.connect(self.update_region)
        self.device.currentIndexChanged.connect(self.update_region)
        self.inlet.valueChanged.connect(self.update_region)  # a refusal of the parameters goes away when they change
        self.consumption.valueChanged.connect(self.update_region)
        camera = viewer.scene.camera
        for emitter in (
            viewer.dims.events.ndisplay, viewer.dims.events.point, camera.events.zoom, camera.events.center
        ):  # fmt: skip
            emitter.connect(self.update_region)
        for signal in (self.tree_spacing.valueChanged, self.band.valueChanged, self.capillaries.toggled):
            signal.connect(self.update_tree)
        flow_panel.changed.connect(self.refresh)
        flow_panel.changed.connect(self.update_tree)  # a saved result is offered only for the viewer's first flow
        flow_panel.changed.connect(self.update_region)  # the box's vessel estimate follows the flow result
        viewer.layers.events.removed.connect(self.refresh)  # the user may delete the oxygen layers
        viewer.layers.events.removed.connect(self.release_removed)
        self.update_region()
        self.update_tree()
        self.refresh()

    def update_region(self, event: Event | None = None) -> str:
        """Show the box of the current view with its grid size and cost estimate, and name why it cannot be solved.

        Args:
            event: Napari event or spin box value that triggered the update (unused).

        Returns:
            The reason the box is refused, or "" if it is acceptable (self.box then holds it).
        """
        self.box = None
        if self.refusal and self.status.text() == self.refusal:  # the user changed the inputs: it may no longer hold
            self.status.setText("")
        self.refusal = ""
        problem = text = ""
        warn = False
        try:
            low, high = view_box(self.viewer)
        except ValueError as error:
            problem = text = str(error)
        else:
            size, spacing, device = high - low, self.spacing.value(), self.device.currentText()
            grid = np.floor(size / spacing + 0.5).astype(int)
            text = (
                f"{size[2]:.0f} x {size[1]:.0f} x {size[0]:.0f} um (x, y, z), grid {grid[2]} x {grid[1]} x {grid[0]}"
                f" = {grid.prod():,} points (the tissue points inside the vessel hull are fewer)"
            )
            if (grid < 2).any():
                problem = f"The box is too small for spacing {spacing:g} um: at least 2 grid points per axis."
            elif grid.prod() > MAX_GRID_POINTS:
                problem = (
                    f"The grid has more than the {MAX_GRID_POINTS:,.0f} points the solver accepts: raise the spacing "
                    "or zoom in."
                )
            else:
                flow = self.flow.result
                carrying = flow.flowing & (flow.network.q != 0)
                start, end = flow.network.cnode[flow.ista[carrying]], flow.network.cnode[flow.iend[carrying]]
                touching = (np.minimum(start, end) <= high[::-1]).all(axis=1)
                touching &= (np.maximum(start, end) >= low[::-1]).all(axis=1)
                seconds = estimate_seconds(start[touching], end[touching], grid.prod(), device)
                text += (
                    f"\nrough upper estimate of the solve time: about {seconds:.0f} s on the {device}. It can be "
                    "several times lower if the solve converges, and higher if the cut keeps vessels outside the "
                    "box. The run can be cancelled at any time."
                )
                warn = seconds > WARN_SECONDS
                self.box = (low, high)
            text += f"\n{problem}" if problem else ""
        self.region.setStyleSheet(RED if problem else ORANGE if warn else "")
        self.region.setText(text)
        return problem

    def refresh(self, event: Event | None = None) -> None:
        """Enable or disable Run for the state of both panels and describe the shown layers, outdated or not.

        Args:
            event: Napari layer-list event (unused).

        Returns:
            None.
        """
        blocked = self.job.process is None and self.flow.job.process is not None
        self.note.setText("The NetFlow solver is running: wait for it or cancel it." if blocked else "")
        self.run_button.setToolTip(self.note.text())
        self.run_button.setEnabled(not blocked)
        shown = bool(self.layers) and self.layers[0] in self.viewer.layers  # the summary describes the tissue layer
        outdated = shown and self.used is not self.flow.result
        self.summary.setText(
            self.base + ("\nOUTDATED: the NetFlow result has changed since this run." if outdated else "")
            if shown
            else ""
        )
        self.summary.setStyleSheet(f"{ORANGE}; font-weight: bold" if shown and not self.result.converged else "")
        self.summary.setToolTip(self.tooltip if shown else "")
        tree_shown = bool(self.tree_layers) and self.tree_layers[0] in self.viewer.layers
        outdated = tree_shown and self.tree_used is not self.flow.result
        mark = "\nOUTDATED: the NetFlow result has changed since this result was shown."
        self.tree_summary.setText(self.tree_base + (mark if outdated else "") if tree_shown else "")
        flagged = tree_shown and not self.tree_converged
        self.tree_summary.setStyleSheet(f"{ORANGE}; font-weight: bold" if flagged else "")

    def run(self) -> None:
        """Start the cut and solve for the current box in a separate process, or cancel the running one.

        Returns:
            None.
        """
        if self.job.process is not None:
            self.job.stop()
            self.end_run(None, "", "")
            return
        problem = self.update_region()
        solute = dataclasses.replace(NERVE_PARAMS, tissparam=(self.consumption.value(), *NERVE_PARAMS.tissparam[1:]))
        try:
            solute.validate()
        except ValueError as error:
            problem = problem or f"Invalid parameters: {error}"
        if problem:
            self.fail(self.status, problem, "")
            self.refusal = problem
            return
        low, high = (corner[::-1] for corner in self.box)  # the network is xyz, the viewer zyx
        self.pending, self.shown_box = self.flow.result, (self.box[0], self.inlet.value())
        if not self.job.start(
            "oxygen",
            (self.flow.network, self.flow.result, low, high, self.spacing.value(), self.inlet.value(), solute,
             self.device.currentText()),
        ):  # fmt: skip
            return  # the failure is shown already
        for widget in (self.spacing, self.inlet, self.consumption, self.device):
            widget.setEnabled(False)
        self.run_button.setText("Cancel")
        self.show_elapsed(self.status, "Running", 0)

    def fail(self, status: TextLabel, text: str, tooltip: str) -> None:
        """Show a message in red in a status line.

        Args:
            status: The status line (self.status or self.tree_status).
            text: One-line message.
            tooltip: Tooltip of the message.

        Returns:
            None.
        """
        status.setStyleSheet(RED)
        status.setToolTip(tooltip)
        status.setText(text)

    def show_elapsed(self, status: TextLabel, what: str, seconds: int) -> None:
        """Show how long a solver process has been running.

        Args:
            status: The status line (self.status or self.tree_status).
            what: Text before the dots, for example "Running".
            seconds: Elapsed whole seconds.

        Returns:
            None.
        """
        status.setStyleSheet("")
        status.setToolTip("")
        status.setText(f"{what}... {seconds} s")

    def finish(
        self, status: TextLabel, outcome: object, error: str, tooltip: str, show: Callable[[Any], None]
    ) -> None:
        """Report how a solver run ended in its status line: show the outcome, the error or the cancellation.

        Args:
            status: The status line (self.status or self.tree_status).
            outcome: The worker's outcome, or None if the run failed or was cancelled.
            error: One-line failure message; empty for a success or a cancellation.
            tooltip: Tooltip of the failure message.
            show: Called with the outcome of a successful run to show it.

        Returns:
            None.
        """
        status.setStyleSheet("")
        status.setToolTip("")
        status.setText("" if outcome is not None or error else "Cancelled")
        if outcome is not None:
            show(outcome)
        elif error:
            self.fail(status, error, tooltip)

    def end_run(self, outcome: tuple | None, error: str, tooltip: str) -> None:
        """Enable the controls again and show the finished result, the error, or the cancellation.

        Args:
            outcome: The worker's oxygen outcome, or None if the run failed or was cancelled.
            error: One-line failure message; empty for a success or a cancellation.
            tooltip: Tooltip of the failure message.

        Returns:
            None.
        """
        for widget in (self.spacing, self.inlet, self.consumption, self.device):
            widget.setEnabled(True)
        self.run_button.setText("Run")
        self.finish(self.status, outcome, error, tooltip, self.show_result)
        self.refresh()

    def show_result(self, outcome: tuple) -> None:
        """Replace the oxygen layers by a finished run and describe it in the summary, or change nothing.

        The new layers are built first and inserted at the places of the old ones before those are removed, so
        the viewer's slice position stays and a failure at any step leaves the previous layers and summary and
        shows a one-line error in the status line.

        Args:
            outcome: (cut network, boundary PO2, OxygenResult, lumen mask, solve seconds) of the worker.

        Returns:
            None.
        """
        try:
            cut, _, result, inside, seconds = outcome
            low, inlet = self.shown_box
            size = np.array(cut.box)[::-1]  # (z, y, x) um
            scale = size / np.array(cut.grid)[::-1]
            domain = np.isfinite(result.po2) & ~inside
            values = result.po2[domain]
            negative = int((values < 0).sum())
            po2 = np.where(domain & (result.po2 >= 0), result.po2, np.nan).transpose(2, 1, 0).astype(np.float32)
            names = [name + ("" if result.converged else NOT_CONVERGED) for name in (TISSUE, VESSEL, BOX)]
            vertices, faces, vertex_values = vessel_tubes(cut, result, low)
            corners = low + size * np.array(list(itertools.product((0, 1), repeat=3)))
            edges = np.array([(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit])
            thin = np.full(len(edges), 0.003 * size.max())
            outline = tube_mesh(corners[edges[:, 0]], corners[edges[:, 1]], thin, thin)

            units = {"units": ("um",) * 3}
            flag = {"not_converged": not result.converged}
            new = [
                napari.layers.Image(
                    po2,
                    name=names[0],
                    metadata={"colorbar": PO2_BAR, "inlet": float(inlet), **flag},
                    colormap=COLORMAP,
                    contrast_limits=(0.0, inlet),
                    interpolation2d="nearest",
                    interpolation3d="nearest",
                    rendering="mip",
                    scale=scale,
                    translate=low + scale / 2,  # a pixel is centered on its grid point
                    projection_mode="none",
                    **units,
                ),
                napari.layers.Surface(
                    (vertices, faces, vertex_values),
                    name=names[1],
                    metadata={"colorbar": PO2_BAR, "inlet": float(inlet), **flag},
                    colormap=COLORMAP,
                    contrast_limits=(0.0, inlet),
                    shading="smooth",
                    projection_mode="all",
                    **units,
                ),
                napari.layers.Surface(
                    (*outline, np.ones(len(outline[0]))),
                    name=names[2],
                    metadata=flag,
                    colormap="gray",
                    contrast_limits=(0, 1),
                    projection_mode="all",
                    **units,
                ),
            ]

            lines = [f"converged after {result.iterations} iterations"]
            if not result.converged:
                lines = [f"NOT CONVERGED after {result.iterations} iterations: do not interpret these values"]
            lines.append(f"solve time {seconds:.1f} s on the {self.device.currentText()}")
            lines.append(
                f"hemoglobin P50 {NERVE_PARAMS.p50:g} mmHg, Hill exponent {NERVE_PARAMS.fn:g}; "
                f"tissue D*alpha {NERVE_PARAMS.diff:g} cm3 O2/cm/s/mmHg"
            )
            lines.append(
                f"{len(result.pt)} tissue points; {int((inside & np.isfinite(result.po2)).sum())} of them inside "
                "vessel lumens are masked (not shown, not in the statistics: the line-source model has no tissue "
                "PO2 there)"
            )
            if negative:
                lines.append(
                    f"{negative} of the {values.size} remaining tissue points have a negative PO2, which is not "
                    "physical (shown empty, counted in the statistics): the demand exceeds what these vessels can "
                    "supply"
                )
            if values.size:
                lines.append(
                    f"tissue PO2 mean {values.mean():.1f}, min {values.min():.1f}, max {values.max():.1f} mmHg; "
                    f"{100 * np.mean(values < 1):.1f} % of the tissue below 1 mmHg"
                )
            else:
                lines.append("no tissue point is left outside the vessel lumens")
            lines.append(f"blood PO2 {result.pv.min():.1f} to {result.pv.max():.1f} mmHg")
            tooltip = [
                line if len(line) <= TOOLTIP_WIDTH else line[: TOOLTIP_WIDTH - 3] + "..."
                for line in result.warnings[:TOOLTIP_LINES]
            ]
            if result.warnings:
                lines.append(f"{len(result.warnings)} solver warning(s)")
            if len(result.warnings) > TOOLTIP_LINES:
                tooltip.append(f"... and {len(result.warnings) - TOOLTIP_LINES} more not shown")

            shown = {role: layer for role, layer in enumerate(self.layers) if layer in self.viewer.layers}
            point = self.viewer.dims.point[0]
            self.swapping = True
            try:
                swap_layers(self.viewer.layers, shown, new, names)
            finally:
                self.swapping = False
        except Exception as error:  # noqa: BLE001 - whatever fails, the panel must keep its previous state
            self.fail(self.status, f"The result could not be shown: {error}", type(error).__name__)
            self.refresh()  # the removals during the swap hid the summary of the layers that were put back
            return
        self.layers, self.used, self.result = new, self.pending, result
        for layer in new[:2]:
            layer.events.visible.connect(self.share_colorbar)
        self.share_colorbar()
        self.viewer.dims.set_point(0, point)  # the new z range made napari's slider snap the slice to its new grid
        self.base, self.tooltip = "\n".join(lines), "\n".join(tooltip)
        self.refresh()

    def po2_layers(self) -> list[napari.layers.Layer]:
        """List the PO2 layers that are in the viewer, hidden or not.

        Returns:
            Box tissue, box vessels, whole-tree tissue, whole-tree vessels, whole-tree tips (those that exist).
        """
        group = [*self.layers[:2], *self.tree_layers[:2], *self.tree_layers[4:]]
        return [layer for layer in group if layer in self.viewer.layers]

    def share_colorbar(self, event: Event | None = None) -> None:
        """Draw one colorbar for all PO2 layers, on the first visible one. Without an event (a PO2 layer was shown or
        removed) also give all of them the limits 0 to the highest inlet PO2 among them (hidden ones count); a
        visibility event leaves the limits alone, so that a contrast the user set survives hiding and showing.

        Args:
            event: Napari visibility event of one of the layers (unused), or None.

        Returns:
            None.
        """
        group, first = self.po2_layers(), True
        limits = (0.0, max((layer.metadata["inlet"] for layer in group), default=0.0))
        for layer in group:
            if event is None:
                if isinstance(layer, napari.layers.Points):
                    layer.face_contrast_limits = limits
                else:
                    layer.contrast_limits = limits
            colorbar_of(layer).visible = layer.visible and first
            first = first and not layer.visible

    def release_removed(self, event: Event) -> None:
        """Empty a whole-tree layer that the user removed (napari keeps removed layers alive) and, if it was a PO2
        layer, recompute the limits of the others. Nothing is done while layers are being swapped.

        Args:
            event: Napari layer-list removal event.

        Returns:
            None.
        """
        if self.swapping:
            return
        if event.value in self.tree_layers:
            empty_layer(event.value)
        if "inlet" in event.value.metadata:  # only the PO2 layers carry it
            self.share_colorbar()

    def tree_path(self) -> Path:
        """Name the result file of the whole-tree options in the panel.

        Returns:
            TREE/whole_tree_results/spacing_S_band_B_capillary.npz (or _vessels without capillaries).
        """
        kind = "capillary" if self.capillaries.isChecked() else "vessels"
        return self.tree / TREE_FOLDER / f"spacing_{self.tree_spacing.value():g}_band_{self.band.value():g}_{kind}.npz"

    def saved_result(self) -> tuple[dict | None, str]:
        """Look for a reusable saved result of the panel's whole-tree options.

        It is reusable if the .npz opens as an archive with the arrays, the .json parses, both are newer than the
        tree's Network.dat and RheolParams.dat, the options and the solute and capillary parameters in the JSON equal
        what the panel would run now (the device is not compared), and the NetFlow result is still the one the viewer
        started with.

        Returns:
            The JSON summary of the reusable result and "", or None and why there is none: "" (no result files),
            "damaged", "older" (than the tree's files), "parameters" (other options or parameters) or "flow" (the
            NetFlow result of the viewer has been replaced).
        """
        npz = self.tree_path()
        js = npz.with_suffix(".json")
        if not (npz.is_file() or js.is_file()):
            return None, ""
        try:
            with np.load(npz) as file:
                complete = "po2" in file.files
            summary = json.loads(js.read_text(encoding="utf-8"))
            options, solute, capillary = summary["options"], summary["solute_params"], summary["capillary_params"]
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
            return None, "damaged"
        if not complete or not isinstance(options, dict):
            return None, "damaged"
        inputs = (self.tree / "Network.dat", self.tree / "RheolParams.dat")
        if not all(file.is_file() for file in inputs):
            return None, "older"
        if min(npz.stat().st_mtime, js.stat().st_mtime) <= max(file.stat().st_mtime for file in inputs):
            return None, "older"
        wanted = {
            "spacing": self.tree_spacing.value(), "tissue_distance": self.band.value(),
            "capillary": self.capillaries.isChecked(), "margin": TREE_MARGIN, "inlet_po2": INLET_PO2,
            "float32": False, "advected": False, **dict.fromkeys(TREE_UNSET),
        }  # fmt: skip
        parameters = json.loads(json.dumps(dataclasses.asdict(NERVE_PARAMS)))
        capillary_wanted = json.loads(json.dumps(dataclasses.asdict(CAPILLARY_PARAMS))) if wanted["capillary"] else None
        if (
            any(options.get(key, "missing") != value for key, value in wanted.items())
            or solute != parameters
            or capillary != capillary_wanted
        ):
            return None, "parameters"
        return (summary, "") if self.flow.result is self.tree_flow else (None, "flow")

    def update_tree(self, *_: object) -> None:
        """Set the whole-tree buttons, option controls and note for the state of the run and of the saved results.

        Args:
            *_: Value of the control or event that triggered the update (unused).

        Returns:
            None.
        """
        running = self.tree_job.process is not None
        summary, reason = self.saved_result() if self.tree is not None and not running else (None, "")
        self.tree_run_button.setText("Cancel" if running else "Show saved result" if summary else "Run whole tree")
        self.tree_run_button.setEnabled(self.tree is not None)
        self.recompute_button.setVisible(summary is not None)
        for widget in (self.tree_spacing, self.band, self.capillaries, self.tree_device):
            widget.setEnabled(not running)
        notes = []
        if self.tree is None:
            notes.append(
                "Running needs the folder of Network.dat to hold the RheolParams.dat the viewer was started with "
                "(--params). Load result... still works."
            )
        else:
            notes.append(
                "The run uses the folder's own RheolParams.dat and the default inlet PO2 and consumption of "
                "scripts/oxygen_defaults.py, not the fields of the box group."
            )
        if self.tree_device.count() == 1:
            notes.append(
                f"No GPU for the grid solver (cupy is not installed or sees no device): it runs on the CPU, {CPU_TIME}."
            )
        if summary is not None:
            notes.append(
                "A result for these options exists: it is shown, not computed again. Recompute runs the solver."
                + ("" if summary["converged"] else " The saved result did NOT CONVERGE.")
            )
        notes.append(
            {
                "damaged": "Result files with this name exist but are incomplete: a new run replaces them.",
                "older": "A result with this name is older than the tree's files and is not offered.",
                "parameters": "An older result with other options or parameters exists under this name: a new run "
                "replaces it.",
                "flow": "The NetFlow result of this viewer was replaced: saved results are not offered as current.",
            }.get(reason, "")
        )
        self.tree_note.setText("\n".join(note for note in notes if note))

    def run_tree(self, recompute: bool) -> None:
        """Show the saved result of the whole-tree options, or start the solver on the tree in a separate process, or
        cancel the running one.

        The solver writes into a new staging folder inside TREE_FOLDER (removed when the run ends in any way).

        Args:
            recompute: Run the solver even if a reusable saved result exists.

        Returns:
            None.
        """
        if self.tree_job.process is not None:
            self.tree_job.stop()
            self.end_tree_run(None, "", "")
            return
        out = self.tree_path()
        if not recompute and self.saved_result()[0] is not None:
            self.open_result(out)
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(tempfile.mkdtemp(prefix=".running_", dir=out.parent))
        argv = [
            str(self.staging / out.name), "--tree", str(self.tree), "--spacing", f"{self.tree_spacing.value():g}",
            "--tissue-distance", f"{self.band.value():g}", "--margin", f"{TREE_MARGIN:g}",
            "--inlet-po2", f"{INLET_PO2:g}", "--device", self.tree_device.currentText(),
        ]  # fmt: skip
        if self.capillaries.isChecked():
            argv.append("--capillary")
        if self.tree_job.start("whole_tree", argv):  # a failure to start is reported by end_tree_run at once
            self.update_tree()
            self.show_elapsed(self.tree_status, "Running whole tree", 0)

    def discard_staging(self) -> None:
        """Delete the staging folder of the whole-tree run, if there is one.

        Returns:
            None.
        """
        if self.staging is not None:
            shutil.rmtree(self.staging, ignore_errors=True)
            self.staging = None

    def end_tree_run(self, outcome: str | None, error: str, tooltip: str) -> None:
        """Move a finished run's files into place and show the result, or show the error or the cancellation.

        The old result files of the same name are replaced only now, the JSON last (the old JSON is removed before
        the arrays are replaced, so a crash in between leaves no pair that does not belong together).

        Args:
            outcome: Path of the .npz the solver wrote in the staging folder (also for a run that did not converge),
                or None if the run failed or was cancelled.
            error: One-line failure message; empty for a success or a cancellation.
            tooltip: Tooltip of the failure message.

        Returns:
            None.
        """
        try:
            if outcome is not None:
                staged, final = Path(outcome), self.tree_path()
                if not (staged.is_file() and staged.with_suffix(".json").is_file()):
                    raise FileNotFoundError("the solver wrote no result files")
                final.with_suffix(".json").unlink(missing_ok=True)
                os.replace(staged, final)
                os.replace(staged.with_suffix(".json"), final.with_suffix(".json"))
                outcome = final
        except OSError as problem:
            outcome, error, tooltip = None, f"The result could not be saved: {problem}", type(problem).__name__
        finally:
            self.discard_staging()
        self.finish(self.tree_status, outcome, error, tooltip, self.open_result)
        self.update_tree()

    def choose_result(self) -> None:
        """Ask for a result file written by scripts.oxygen_whole_tree and show it.

        Returns:
            None.
        """
        start = self.tree / TREE_FOLDER if self.tree is not None else Path()
        path, _ = QFileDialog.getOpenFileName(self, "Load a whole-tree result", str(start), "Whole-tree result (*.npz)")
        if path:
            self.open_result(Path(path))

    def open_result(self, path: Path) -> None:
        """Load a whole-tree result and replace the whole-tree layers and summary by it, or change nothing.

        A result that is incomplete or belongs to another tree (see check_tree) is refused with the reason. The
        new layers are built first and inserted at the places of the old ones before those are removed; the old
        Image and Labels layers are then emptied.

        Args:
            path: OUT.npz written by scripts.oxygen_whole_tree.

        Returns:
            None.
        """
        # imported here: it imports the solver package, which the viewer needs only here
        from scripts.oxygen_whole_tree import load

        self.tree_status.setStyleSheet("")
        self.tree_status.setToolTip("")
        self.tree_status.setText(f"Loading {path.name}...")
        old = {role: layer for role, layer in enumerate(self.tree_layers) if layer in self.viewer.layers}
        try:
            data = load(path)
            check_tree(data, self.flow.network)
            layers, names = whole_tree_layers(data, self.flow.network)
            region = regions_layer(data)
            text = f"{path.name}\n{tree_summary(data)}"
            point = self.viewer.dims.point[0]
            self.swapping = True
            try:
                swap_layers(self.viewer.layers, old, layers, names)
            finally:
                self.swapping = False
            before = self.region_layer if self.region_layer in self.viewer.layers else None
            if region is not None:
                name, place = region.name, len(self.viewer.layers)
                self.viewer.layers.insert(self.viewer.layers.index(before) if before else place, region)
            if before is not None:
                self.viewer.layers.remove(before)
            if region is not None:
                region.name = name  # napari renamed it while the old layer held the name
        except Exception as error:  # noqa: BLE001 - whatever fails, the panel must keep its previous state
            reason = f"the file lacks the entry {error}" if isinstance(error, KeyError) else str(error)
            self.fail(self.tree_status, f"{path.name} cannot be shown: {reason}", type(error).__name__)
            self.refresh()
            return
        for layer in (*self.tree_layers, *([self.region_layer] if self.region_layer else [])):
            empty_layer(layer)
        self.region_layer = region
        self.tree_layers, self.tree_base, self.tree_converged = layers, text, data["summary"]["converged"]
        self.tree_used = self.flow.result
        for layer in (*layers[:2], *layers[4:]):
            layer.events.visible.connect(self.share_colorbar)
        self.share_colorbar()
        self.viewer.dims.set_point(0, point)  # the new z range made napari's slider snap the slice to its new grid
        self.tree_status.setText("")
        self.refresh()
