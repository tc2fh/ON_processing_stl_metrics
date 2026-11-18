"""Dock panel of the napari viewer that computes tissue oxygen around the vessels of the displayed NetFlow solution.

OxygenPanel takes the box of the 2D view (scripts.ims_napari.view_box), cuts the flow result displayed by the
NetFlow panel to it and solves oxygen transport with Secomb's Green's function method (package greens) in a
separate killable process (scripts.solver_worker, scripts.viewer_common.SolverRun). Results are three overlay layers
in um, (z, y, x) order, replaced as a whole (built first, then swapped in at the old layers' places) on every run:
  "tissue PO2 [mmHg]": Image of the grid, cell (i, j, k) centered at box minimum + (index + 0.5) * spacing.
    NaN (outside the tissue domain, inside vessel lumens, negative PO2) is transparent: napari draws NaN pixels of
    a float image as nothing in 2D and in the mip, attenuated_mip and minip volume renderings (checked by reading
    back rendered pixels in the tests); the translucent and average renderings draw NaN as a color and must not be
    used.
  "vessel PO2 [mmHg]": tubes of the cut network (also the vessels kept outside the box), colored by blood PO2.
  "oxygen box": the outline of the box.
The layer names of a run that did not converge end in NOT CONVERGED, and the viewer's corner text then carries the
line OXYGEN NOT CONVERGED (the layers' metadata flag "not_converged"). Tissue and vessel layers share one colorbar
(PO2_BAR, on the tissue layer; on the vessel layer while the tissue layer is hidden).
The panel scrolls inside its dock, so no amount of text changes the size of the window. Its parameters come from
scripts.oxygen_defaults.
Grid points inside a vessel lumen are masked because the line-source model puts a PO2 above the blood value there;
negative PO2 is not physical and is masked too (the summary counts both).
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools

import greens
import napari
import numpy as np
from napari.components import LayerList
from napari.utils.colormaps import Colormap, ensure_colormap
from napari.utils.events import Event
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from scripts.ims_napari import view_box
from scripts.netflow_to_greens import MAX_GRID_POINTS
from scripts.oxygen_defaults import INLET_PO2, NERVE_PARAMS
from scripts.solver_worker import MAX_LENGTH
from scripts.viewer_common import SIDES, SolverRun, tube_mesh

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
PO2_BAR = "PO2 tissue+vessel [mmHg]"  # the shared colorbar label: short, so that it fits a narrow canvas corner
INLET_RANGE = (1.0, 760.0)  # mmHg; no oxygen at the inlet is no model, and the color range needs 0 < inlet
NOT_CONVERGED = " - NOT CONVERGED"
TOOLTIP_LINES, TOOLTIP_WIDTH = 10, 160  # the most solver warnings (and characters of each) a tooltip carries
RED = "color: #e74c3c"
ORANGE = "color: #e67e22"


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


def vessel_tubes(cut, result: greens.OxygenResult, low: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    index = {int(name): i for i, name in enumerate(cut.nodname)}
    start = cut.cnode[[index[int(n)] for n in cut.segnodname[:, 0]]]
    end = cut.cnode[[index[int(n)] for n in cut.segnodname[:, 1]]]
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
    and takes its visibility; then the old layers are removed, the new ones get their names (napari renamed them
    while an old layer still held the name) and the selection is kept: a replaced selected layer is replaced in
    the selection, the rest stays. If anything raises, including a listener of the layer list, the new layers are
    removed again, the old ones that went missing are put back at their places, the selection is restored and
    the exception is raised again.

    Args:
        layers: The viewer's layer list.
        old: The layers to replace, by role (index in new); every one is in the list.
        new: The new layers (tissue, vessel, box), none in the list.
        names: The final name of each new layer.

    Returns:
        None.
    """
    selection = set(layers.selection)
    positions = {role: layers.index(layer) for role, layer in old.items()}
    try:
        for role, layer in enumerate(new):
            layer.visible = old[role].visible if role in old else True
            layers.insert(layers.index(old[role]) if role in old else len(layers), layer)
        for layer in old.values():
            layers.remove(layer)
        for layer, name in zip(new, names, strict=True):
            layer.name = name
        layers.selection = (selection - set(old.values())) | {new[role] for role, layer in old.items() if layer in selection}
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


class OxygenPanel(QScrollArea):
    """Dock panel that solves tissue oxygen in the 2D view's box and shows it as layers.

    The controls sit in a frameless vertical scroll area (no horizontal scrolling), so the panel can be as small as
    the dock and every wrapped line can still be read, and the text never resizes the window.

    The Run button solves in a separate process (the button then reads Cancel) from the flow result that the
    NetFlow panel shows now. It is disabled while the NetFlow panel runs. The status line above the summary
    tells what the last Run did (running, cancelled, failed); the summary below always describes the oxygen
    layers that are shown, and says so when the flow they were computed from has been replaced.
    """

    def __init__(self, viewer: napari.Viewer, flow_panel: QWidget) -> None:
        """Build the controls.

        Args:
            viewer: Viewer that receives the oxygen layers.
            flow_panel: The NetFlowPanel whose network, result and run state this panel uses.

        Returns:
            None.
        """
        super().__init__()
        self.viewer, self.flow = viewer, flow_panel
        self.layers: list[napari.layers.Layer] = []  # tissue, vessel and box layer of the displayed result
        self.box: tuple[np.ndarray, np.ndarray] | None = None  # (z, y, x) corners of the accepted box
        self.used = self.pending = None  # the flow result of the displayed and of the running oxygen run
        self.base, self.tooltip = "", ""  # description and solver warnings of the displayed result
        self.refusal = ""  # the status text of a refused Run, which goes away when the inputs change
        self.result: greens.OxygenResult | None = None  # the displayed solver result
        self.shown_box = (np.zeros(3), INLET_PO2)  # box minimum (z, y, x) and inlet PO2 of the running or last run
        self.job = SolverRun(self, self.show_elapsed, self.end_run)

        self.spacing = spin_box(1.0, 1000.0, 1, 5.0, 50.0)
        self.inlet = spin_box(*INLET_RANGE, 1, 5.0, INLET_PO2)
        self.consumption = spin_box(1e-6, 1.0, 6, 1e-4, NERVE_PARAMS.tissparam[0])
        self.device = QComboBox()
        self.device.addItems(["gpu", "cpu"] if greens.has_gpu() else ["cpu"])
        self.region, self.status, self.summary, self.note = TextLabel(), TextLabel(), TextLabel(), TextLabel()
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run)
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
        for emitter in (viewer.dims.events.ndisplay, viewer.dims.events.point, camera.events.zoom, camera.events.center):
            emitter.connect(self.update_region)
        flow_panel.changed.connect(self.refresh)
        flow_panel.changed.connect(self.update_region)  # the box's vessel estimate follows the flow result
        viewer.layers.events.removed.connect(self.refresh)  # the user may delete the oxygen layers
        self.update_region()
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
                problem = f"The grid has more than the {MAX_GRID_POINTS:,.0f} points the solver accepts: raise the spacing or zoom in."
            else:
                flow = self.flow.result
                carrying = flow.flowing & (flow.network.q != 0)
                start, end = flow.network.cnode[flow.ista[carrying]], flow.network.cnode[flow.iend[carrying]]
                touching = (np.minimum(start, end) <= high[::-1]).all(axis=1) & (np.maximum(start, end) >= low[::-1]).all(axis=1)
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
            self.fail(problem, "")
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
        self.show_elapsed(0)

    def fail(self, text: str, tooltip: str) -> None:
        """Show a message in red in the status line.

        Args:
            text: One-line message.
            tooltip: Tooltip of the message.

        Returns:
            None.
        """
        self.status.setStyleSheet(RED)
        self.status.setToolTip(tooltip)
        self.status.setText(text)

    def show_elapsed(self, seconds: int) -> None:
        """Show how long the solver process has been running.

        Args:
            seconds: Elapsed whole seconds.

        Returns:
            None.
        """
        self.status.setStyleSheet("")
        self.status.setToolTip("")
        self.status.setText(f"Running... {seconds} s")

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
        self.status.setStyleSheet("")
        self.status.setToolTip("")
        self.status.setText("" if outcome is not None or error else "Cancelled")
        if outcome is not None:
            self.show_result(outcome)
        elif error:
            self.fail(error, tooltip)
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
                    metadata={"colorbar": PO2_BAR, **flag},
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
                    metadata={"colorbar": PO2_BAR, **flag},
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
            new[0].colorbar.visible = True  # one bar for both layers; share_colorbar moves it when the tissue is hidden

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
            swap_layers(self.viewer.layers, shown, new, names)
            self.viewer.dims.set_point(0, point)  # the new z range made napari's slider snap the slice to its new grid
        except Exception as error:  # noqa: BLE001 - whatever fails, the panel must keep its previous state
            self.fail(f"The result could not be shown: {error}", type(error).__name__)
            self.refresh()  # the removals during the swap hid the summary of the layers that were put back
            return
        self.layers, self.used, self.result = new, self.pending, result
        for layer in new[:2]:
            layer.events.visible.connect(self.share_colorbar)
        self.share_colorbar()
        self.base, self.tooltip = "\n".join(lines), "\n".join(tooltip)
        self.refresh()

    def share_colorbar(self, event: Event | None = None) -> None:
        """Show one PO2 colorbar for the tissue and vessel layers: the tissue layer's, or the vessel layer's while the
        tissue layer is hidden.

        Args:
            event: Napari visibility event of one of the two layers (unused).

        Returns:
            None.
        """
        tissue, vessel = self.layers[:2]
        vessel.colorbar.visible = vessel.visible and not tissue.visible
