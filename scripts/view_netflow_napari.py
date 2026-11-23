#!/usr/bin/env python3
"""Napari viewer for Imaris volumes, vessel meshes, SWC skeletons and NetFlow blood-flow simulations.

All layers share one coordinate system in um with napari's (z, y, x) axis order: every
xyz coordinate read from a file is reversed once on loading. Imaris (.ims) images and label volumes
are lazy multiscale layers read in place (scripts.ims_io, scripts.ims_napari). Meshes are translucent Surface
layers, skeletons are thin colored centerline tubes (color = SWC radius), and a NetFlow network
is simulated and shown as one tube Surface layer per output quantity plus two Points layers,
controlled by the NetFlowPanel dock widget (summary, hover/click segment details, re-run in a killable
solver process). The OxygenPanel dock widget (scripts.oxygen_napari) computes tissue oxygen around the shown flow
solution in the box of the 2D view. SWC files are read by scripts.swc_to_netflow.read_swc.
"""

from __future__ import annotations

import argparse
import dataclasses
import faulthandler
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import napari
import netflow
import numpy as np
import trimesh
from napari.utils.colormaps import Colormap, ensure_colormap
from napari.utils.events import Event
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from scripts.ims_io import ImsFile
from scripts.ims_napari import ImagingPanel, add_ims_labels, enable_async_slicing
from scripts.oxygen_napari import OxygenPanel
from scripts.swc_to_netflow import read_swc
from scripts.viewer_common import (
    SIDES,
    VERTICES_PER_TUBE,
    SolverRun,
    colorbar_of,
    tube_mesh,
)

CLICK_TOLERANCE_PIXELS = 3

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
# Turbo without its darkest tenth, so that low values stay clearly visible on the black canvas.
COLORMAP = Colormap(ensure_colormap("turbo").map(np.linspace(0.1, 1.0, 256)), name="turbo-trim")
INFLOW_COLOR, OUTFLOW_COLOR, NO_FLOW_COLOR = "#2ecc71", "#e74c3c", "#95a5a6"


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


class NetFlowPanel(QWidget):
    """Dock panel that owns the NetFlow layers of a viewer, shows segment details and re-runs the simulation.

    Hovering a vessel shows its values in the status bar, clicking one shows them in the panel and
    the Run button re-simulates with the chosen parameters in a separate process (the button then cancels it)
    and rewrites the data of the same layers. Closing the viewer kills a running solver process. The changed
    signal fires when a run starts or ends and when a result is shown.
    """

    changed = Signal()

    def __init__(
        self,
        viewer: napari.Viewer,
        network: netflow.Network,
        params: netflow.RheolParams,
        solver: str,
        result: netflow.FlowResult,
    ) -> None:
        """Build the controls and add the NetFlow layers for a first result.

        Args:
            viewer: Viewer that receives the NetFlow layers and the mouse callbacks.
            network: Network to simulate (coordinates and diameters in um).
            params: Rheology parameters that initialize the controls.
            solver: Solver that produced the result, "sor" or "direct".
            result: Simulation result of the network with these parameters.

        Returns:
            None.
        """
        super().__init__()
        self.viewer, self.network, self.params = viewer, network, params
        self.layers: dict[str, napari.layers.Surface] = {}
        self.boundary_layer: napari.layers.Points | None = None
        self.node_layer: napari.layers.Points | None = None
        self.hovered: int | None = None
        self.shown = ""
        self.job = SolverRun(self, self.show_elapsed, self.end_run)
        self.summary, self.details = QLabel(), QLabel("Click a vessel to show its details.")
        self.solver = QComboBox()
        self.solver.addItems(["sor", "direct"])
        self.solver.setCurrentText(solver)
        self.viscosity = QCheckBox("Diameter-dependent viscosity")
        self.viscosity.setChecked(params.varyviscosity)
        self.phase_separation = QCheckBox("Phase separation")
        self.phase_separation.setChecked(params.phaseseparation)
        self.hematocrit = QDoubleSpinBox()
        self.hematocrit.setRange(0.01, 0.95)
        self.hematocrit.setSingleStep(0.05)
        self.hematocrit.setDecimals(3)
        self.hematocrit.setValue(params.consthd)
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run)
        layout = QVBoxLayout(self)
        for widget in (
            self.summary,
            QLabel("Solver"),
            self.solver,
            self.viscosity,
            self.phase_separation,
            QLabel("Constant hematocrit (used without phase separation)"),
            self.hematocrit,
            self.run_button,
            QLabel("Last clicked segment"),
            self.details,
        ):
            layout.addWidget(widget)
        layout.addStretch()
        for label in (self.summary, self.details):
            label.setWordWrap(True)

        self.node_index = {int(name): i for i, name in enumerate(network.nodname)}
        self.show_result(result)
        for layer in self.layers.values():
            layer.events.visible.connect(self.on_visibility)
        viewer.mouse_move_callbacks.append(self.on_hover)
        viewer.events.status.connect(self.on_status)
        viewer.mouse_drag_callbacks.append(self.on_click)

    def run(self) -> None:
        """Start a re-simulation with the panel's settings in a separate process, or cancel the running one.

        The solver may never converge, so it runs as a killable subprocess (scripts.solver_worker, see
        scripts.viewer_common.SolverRun); this method returns at once and a timer polls the process, so the GUI
        thread never blocks. While it runs the controls are disabled and the Run button reads Cancel.

        Returns:
            None.
        """
        if self.job.process is not None:
            self.job.stop()
            self.end_run(None, "", "")
            return
        params = dataclasses.replace(
            self.params,
            varyviscosity=self.viscosity.isChecked(),
            phaseseparation=self.phase_separation.isChecked(),
            consthd=self.hematocrit.value(),
        )
        if not self.job.start("netflow", (self.network, params, self.solver.currentText())):
            return  # the failure is shown already
        for widget in (self.solver, self.viscosity, self.phase_separation, self.hematocrit):
            widget.setEnabled(False)
        self.run_button.setText("Cancel")
        self.summary.setStyleSheet("")
        self.summary.setToolTip("")
        self.show_elapsed(0)
        self.changed.emit()

    def show_elapsed(self, seconds: int) -> None:
        """Show how long the solver process has been running.

        Args:
            seconds: Elapsed whole seconds.

        Returns:
            None.
        """
        self.summary.setText(f"Running... {seconds} s")

    def end_run(self, outcome: netflow.FlowResult | None, error: str, tooltip: str) -> None:
        """Enable the controls again and show the finished result, the error, or the cancellation.

        Args:
            outcome: The simulation result, or None if the run failed or was cancelled.
            error: One-line failure message shown in red; empty for a success or a cancellation.
            tooltip: Tooltip of the failure message.

        Returns:
            None.
        """
        for widget in (self.solver, self.viscosity, self.phase_separation, self.hematocrit):
            widget.setEnabled(True)
        self.run_button.setText("Run")
        if outcome is not None:
            self.show_result(outcome)
        else:
            self.summary.setStyleSheet("color: #e74c3c" if error else "")
            self.summary.setToolTip(tooltip)
            self.summary.setText(error or f"Cancelled\n{self.shown}")
        self.changed.emit()

    def show_result(self, result: netflow.FlowResult) -> None:
        """Make a result the displayed state: summary, picking table and the data of every NetFlow layer.

        All arrays are computed first, then each layer is created (first call) or has its whole data
        replaced (later calls, which may have a different set of flowing segments).

        Args:
            result: Simulation result for self.network.

        Returns:
            None.
        """
        net, flowing = result.network, result.flowing
        segments = np.flatnonzero(flowing)
        coordinates = net.cnode[:, ::-1]
        start, end, radius = coordinates[result.ista[flowing]], coordinates[result.iend[flowing]], net.diam[flowing] / 2
        vertices, faces = tube_mesh(start, end, radius, radius)
        values = {
            "flow": np.abs(net.q[flowing]),
            "pressure": result.segpress[flowing],
            "hematocrit": net.hd[flowing],
            "shear": np.abs(result.tau[flowing]),
            "velocity": result.velocity[flowing],
            "viscosity": result.viscosity[flowing],
            "diameter": net.diam[flowing],
        }
        extent = np.ptp(coordinates, axis=0).max()

        nodes = len(net.nodname)
        flow_in = np.bincount(result.ista[flowing], net.q[flowing], nodes) - np.bincount(
            result.iend[flowing], net.q[flowing], nodes
        )
        boundary = np.array([self.node_index[int(name)] for name in net.bcnodname], dtype=np.int64)
        direction = np.where(flow_in[boundary] > 1e-9, "inflow", np.where(flow_in[boundary] < -1e-9, "outflow", "none"))
        boundary_features = {
            "node": net.bcnodname,
            "type": np.where(net.bctyp == 0, "pressure", "flow"),
            "value": net.bcprfl,
            "direction": direction,
        }
        boundary_colors = np.select(
            [direction == "inflow", direction == "outflow"], [INFLOW_COLOR, OUTFLOW_COLOR], NO_FLOW_COLOR
        )
        boundary_symbols = np.where(net.bctyp == 0, "square", "disc")
        active = np.unique(np.concatenate([result.ista[flowing], result.iend[flowing]]))
        node_features = {"node": net.nodname[active], "pressure": result.nodpress[active]}
        node_limits = contrast_limits(node_features["pressure"])

        for key, name, log in QUANTITIES:
            data = np.log10(np.maximum(values[key], 1e-12)) if log else values[key]
            surface = (vertices, faces, np.repeat(data, VERTICES_PER_TUBE))
            if key in self.layers:
                self.layers[key].data = surface
                self.layers[key].contrast_limits = contrast_limits(data)
            else:
                self.layers[key] = self.viewer.add_surface(
                    surface,
                    name=name,
                    metadata={"colorbar": name},
                    colormap=COLORMAP,
                    contrast_limits=contrast_limits(data),
                    shading="smooth",
                    units=("um",) * 3,
                    projection_mode="all",
                    visible=key == "flow",
                )
                self.layers[key].colorbar.visible = True

        if self.boundary_layer is None:
            self.boundary_layer = self.viewer.add_points(
                coordinates[boundary],
                name="boundary nodes",
                features=boundary_features,
                face_color=boundary_colors,
                symbol=boundary_symbols,
                size=0.012 * extent,
                border_width=0,
                units=("um",) * 3,
            )
            self.node_layer = self.viewer.add_points(
                coordinates[active],
                name="node pressure [mmHg]",
                metadata={"colorbar": "node pressure [mmHg]"},
                features=node_features,
                face_color="pressure",
                face_colormap=COLORMAP,
                face_contrast_limits=node_limits,
                size=0.004 * extent,
                border_width=0,
                units=("um",) * 3,
                visible=False,
            )
            self.node_layer.face_colorbar.visible = True
        else:
            self.boundary_layer.data = coordinates[boundary]
            self.boundary_layer.features = boundary_features
            self.boundary_layer.face_color = boundary_colors
            self.boundary_layer.symbol = boundary_symbols
            self.node_layer.data = coordinates[active]
            self.node_layer.features = node_features
            self.node_layer.face_contrast_limits = node_limits
            self.node_layer.face_color = "pressure"

        self.result, self.segments = result, segments
        self.start, self.end, self.radius = start, end, radius
        self.hovered = None
        warnings = getattr(result, "warnings", None) or []
        self.summary.setStyleSheet("" if result.converged else "color: #e67e22")
        self.summary.setToolTip("\n".join(warnings))
        self.summary.setText(
            f"{np.count_nonzero(net.q[flowing])} / {len(flowing)} segments flowing\n"
            f"{'converged' if result.converged else 'NOT converged'} after {result.iterations} iterations\n"
            f"solver: {self.solver.currentText()}" + (f"\n{len(warnings)} solver warning(s)" if warnings else "")
        )
        self.shown = self.summary.text()

    def describe(self, segment: int, separator: str) -> str:
        """Describe one segment of the current result.

        Args:
            segment: Index into the network's segment arrays.
            separator: Text placed between the fields.

        Returns:
            Name, end nodes, diameter, length, signed flow, velocity, pressure, hematocrit, shear and viscosity with
            units.
        """
        result, net = self.result, self.result.network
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

    def pick(self, event: Event) -> int | None:
        """Find the flowing segment under the mouse with plain NumPy geometry.

        Napari's own picking (Surface.get_value) must not be called here: napari's status thread runs
        it concurrently and the two calls crash the process. The mouse defines a view line through
        event.position: along event.view_direction (pointing from the camera into the scene) in 3D,
        along the non-displayed axis in 2D. The line is intersected exactly with the wall of each finite open
        cylinder (the displayed tube) and the segment where it enters first wins. Only when the line pierces no
        tube, the segment whose axis passes closest to it within its radius plus two screen pixels wins (smallest
        distance minus radius), so thin vessels can still be hit slightly off-center or along their axis.

        Args:
            event: Napari mouse event with position, view_direction and dims_displayed.

        Returns:
            Index into the network's segment arrays, or None if no vessel is under the mouse.
        """
        if not any(layer.visible for layer in self.layers.values()) or not len(self.segments):
            return None
        if len(event.dims_displayed) == 3:
            direction = np.asarray(event.view_direction, dtype=float)
        else:
            direction = np.eye(3)[next(axis for axis in range(3) if axis not in event.dims_displayed)]
        direction = direction / np.linalg.norm(direction)
        origin = np.asarray(event.position, dtype=float)
        axis = self.end - self.start
        length = np.linalg.norm(axis, axis=1)
        unit = axis / np.where(length > 0, length, 1.0)[:, None]

        # |origin - start + t * direction| across the axis equals the radius: a * t^2 + 2 * b * t + c = 0
        offset = origin - self.start
        offset_across = offset - np.einsum("ij,ij->i", offset, unit)[:, None] * unit
        direction_across = direction - (unit @ direction)[:, None] * unit
        a = np.einsum("ij,ij->i", direction_across, direction_across)
        b = np.einsum("ij,ij->i", offset_across, direction_across)
        c = np.einsum("ij,ij->i", offset_across, offset_across) - self.radius**2
        discriminant = b * b - a * c
        crosses = (length > 0) & (a > 1e-12) & (discriminant >= 0)
        root, divisor = np.sqrt(np.where(crosses, discriminant, 0.0)), np.where(crosses, a, 1.0)
        entry = np.full(len(length), np.inf)
        for sign in (-1.0, 1.0):
            t = (-b + sign * root) / divisor
            along = np.einsum("ij,ij->i", offset + t[:, None] * direction, unit)
            entry = np.where(crosses & (along >= 0) & (along <= length), np.minimum(entry, t), entry)
        if np.isfinite(entry).any():
            return int(self.segments[np.argmin(entry)])

        start_across = -offset - (-offset @ direction)[:, None] * direction
        axis_across = axis - (axis @ direction)[:, None] * direction
        axis_across_squared = np.einsum("ij,ij->i", axis_across, axis_across)
        fraction = np.where(
            axis_across_squared > 1e-12,
            np.clip(-np.einsum("ij,ij->i", start_across, axis_across) / np.maximum(axis_across_squared, 1e-12), 0, 1),
            0.0,
        )
        distance = np.linalg.norm(start_across + fraction[:, None] * axis_across, axis=1)
        reach = self.radius + 2.0 / self.viewer.scene.camera.zoom
        near = np.flatnonzero(distance <= reach)
        if not len(near):
            return None
        return int(self.segments[near[np.argmin(distance[near] - self.radius[near])]])

    def on_visibility(self, event: Event) -> None:
        """Keep at most one quantity layer visible, select it and forget the hovered segment.

        Args:
            event: Napari visibility event of a quantity layer.

        Returns:
            None.
        """
        self.hovered = None
        if event.source.visible:
            self.viewer.layers.selection.active = event.source
            for layer in self.layers.values():
                if layer is not event.source:
                    layer.visible = False

    def on_hover(self, viewer: napari.Viewer, event: Event) -> None:
        """Remember the segment under the mouse (not while the camera is being dragged).

        Args:
            viewer: The viewer that emitted the event.
            event: Napari mouse-move event.

        Returns:
            None.
        """
        self.hovered = None if event.is_dragging else self.pick(event)

    def on_status(self, event: Event) -> None:
        """Replace napari's status bar text by the hovered segment's values.

        Napari computes its own status text in a background thread and writes it after the mouse
        callbacks ran, so the hovered text is put back whenever that happens.

        Args:
            event: Napari status event carrying the new status.

        Returns:
            None.
        """
        if self.hovered is not None:
            text = self.describe(self.hovered, ",  ")
            if event.value != text:
                self.viewer.status = text

    def on_click(self, viewer: napari.Viewer, event: Event) -> Iterator[None]:
        """Show the clicked segment's details in the panel (press and release within a few pixels).

        Args:
            viewer: The viewer that emitted the event.
            event: Napari mouse-press event.

        Returns:
            Generator that napari drives through the press, move and release events.
        """
        pressed = np.asarray(event.pos, dtype=float)
        yield
        while event.type == "mouse_move":
            yield
        if np.linalg.norm(np.asarray(event.pos, dtype=float) - pressed) <= CLICK_TOLERANCE_PIXELS:
            segment = self.pick(event)
            if segment is not None:
                self.details.setText(self.describe(segment, "\n"))


def build_viewer(
    meshes: list[Path],
    skeletons: list[Path],
    network: Path | None,
    params: Path | None,
    solver: str,
    show: bool,
    images: Sequence[ImsFile] = (),
    labels: Sequence[ImsFile] = (),
) -> tuple[napari.Viewer, NetFlowPanel | None]:
    """Load all inputs, simulate, then create a 3D viewer in um showing images, meshes, skeletons and NetFlow results.

    Nothing is created on screen if any input fails to load or the simulation fails.

    Args:
        meshes: STL (or other trimesh) files, one translucent Surface layer each.
        skeletons: SWC files, one thin colored tube Surface layer each.
        network: NetFlow Network.dat, or None to skip the simulation layers and dock widget.
        params: RheolParams.dat, or None for the defaults.
        solver: "sor" or "direct".
        show: Whether to show the window.
        images: Open Imaris image files, one lazy Image layer per channel plus the Imaging dock panel;
            the caller keeps them open while the viewer exists and closes them afterwards.
        labels: Open Imaris label files, one lazy Labels layer each (same ownership).

    Returns:
        The viewer and its NetFlow panel (None without a network).

    Raises:
        ValueError: If an input file is malformed, a skeleton has no edges, a label file is not integer
            or the network cannot be simulated.
        OSError: If an input file cannot be read.
    """
    mesh_data = [trimesh.load(path, force="mesh") for path in meshes]
    skeleton_data = []
    for path in skeletons:
        skeleton_data.append(read_swc(path))
        if (skeleton_data[-1][2] < 0).all():
            raise ValueError(f"{path}: skeleton has no edges")
    if network is not None:
        flow_network = netflow.Network.from_file(network)
        rheology = netflow.RheolParams.from_file(params) if params else netflow.RheolParams()
        first_result = netflow.simulate(flow_network, rheology, solver=solver)

    for ims in labels:
        if ims.level(0, 0).dtype.kind not in "iu":
            raise ValueError(f"{ims.path}: a label file must hold integer voxels, not {ims.level(0, 0).dtype}")

    viewer = napari.Viewer(show=show, ndisplay=3, title="NetFlow viewer")
    viewer.theme = "dark"
    if images:  # added first, so that the additive image channels lie below every overlay
        viewer.window.add_dock_widget(ImagingPanel(viewer, images), name="Imaging", area="right")
    for ims in labels:
        add_ims_labels(viewer, ims)
    for path, mesh in zip(meshes, mesh_data, strict=True):
        viewer.add_surface(
            (mesh.vertices[:, ::-1], mesh.faces[:, ::-1]),
            name=path.stem,
            colormap="gray",
            contrast_limits=(0, 1),
            opacity=0.3,
            shading="smooth",
            units=("um",) * 3,
            projection_mode="all",
        )
    for path, (coordinates, radius, parent) in zip(skeletons, skeleton_data, strict=True):
        child = np.flatnonzero(parent >= 0)
        limits = contrast_limits(radius)
        shown = np.where(np.isfinite(radius), radius, limits[0])
        tube_radius = np.full(len(child), 0.0015 * max(np.ptp(coordinates, axis=0).max(), 1.0))
        vertices, faces = tube_mesh(coordinates[parent[child]], coordinates[child], tube_radius, tube_radius)
        vertex_values = np.concatenate(
            [np.repeat(shown[parent[child]][:, None], SIDES, axis=1), np.repeat(shown[child][:, None], SIDES, axis=1)],
            axis=1,
        ).ravel()
        viewer.add_surface(
            (vertices, faces, vertex_values),
            name=f"skeleton: {path.stem}",
            metadata={"colorbar": "skeleton radius [um]"},
            colormap=COLORMAP,
            contrast_limits=limits,
            shading="smooth",
            units=("um",) * 3,
            projection_mode="all",
        ).colorbar.visible = True
    panel = None
    if network is not None:
        panel = NetFlowPanel(viewer, flow_network, rheology, solver, first_result)
        flow_dock = viewer.window.add_dock_widget(panel, name="NetFlow", area="right")
        viewer.layers.selection.active = panel.layers["flow"]
        # a tab behind the NetFlow panel: stacked, the two panels do not fit the window height
        # the whole-tree run solves the files of the folder: only if the viewer shows that Network.dat and params
        folder = network.resolve().parent  # absolute: the solver process starts in the repository folder
        tree = folder if params is not None and params.resolve() == folder / "RheolParams.dat" else None
        viewer.window.add_dock_widget(OxygenPanel(viewer, panel, tree), name="Oxygen", area="right", tabify=True)
        flow_dock.raise_()  # the NetFlow tab stays in front

    def label_colorbars(event: Event | None = None) -> None:
        """Name every visible colorbar on the canvas, top to bottom in layer-list order (= bars left to right).

        The first line names the leftmost bar and the layer at the top of the layer list. A last line says
        OXYGEN NOT CONVERGED while a visible layer carries the metadata flag "not_converged".

        Args:
            event: Napari visibility event (unused).

        Returns:
            None.
        """
        shown = [layer for layer in reversed(viewer.layers) if layer.visible]
        labels = [
            layer.metadata["colorbar"] for layer in shown if "colorbar" in layer.metadata and colorbar_of(layer).visible
        ]
        if any(layer.metadata.get("not_converged") for layer in shown):
            labels.append("OXYGEN NOT CONVERGED")
        viewer.canvas.overlays.text.text = "\n".join(labels)
        viewer.canvas.overlays.text.visible = bool(labels)

    def watch(layer: napari.layers.Layer) -> None:
        """Follow the visibility and colorbar of a layer that has a colorbar label (or a not converged flag).

        Args:
            layer: The layer.

        Returns:
            None.
        """
        if "colorbar" in layer.metadata or "not_converged" in layer.metadata:
            layer.events.visible.connect(label_colorbars)
            colorbar_of(layer).events.visible.connect(label_colorbars)

    def watch_inserted(event: Event) -> None:
        """Follow a layer added later (the Oxygen panel replaces its layers on every run).

        Args:
            event: Napari layer-list insertion event.

        Returns:
            None.
        """
        watch(event.value)
        label_colorbars()

    for layer in viewer.layers:
        watch(layer)
    viewer.layers.events.inserted.connect(watch_inserted)
    viewer.layers.events.removed.connect(label_colorbars)
    label_colorbars()
    viewer.dims.axis_labels = ("z", "y", "x")
    depth = float(np.ptp(viewer.layers.extent.world[:, 0]))
    viewer.dims.margin_left = viewer.dims.margin_right = (depth, 0, 0)  # 2D view projects along z
    viewer.canvas.overlays.scale_bar.visible = True
    viewer.reset_view()
    return viewer, panel


def main() -> None:
    """Parse the command line, show the viewer and run the napari event loop (or save a screenshot).

    Input errors end with a one-line message and exit code 2 before any window is created.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, action="append", default=[], help="Imaris .ims image (repeatable)")
    parser.add_argument("--labels", type=Path, action="append", default=[], help="Imaris .ims labels (repeatable)")
    parser.add_argument("--mesh", type=Path, action="append", default=[], help="surface mesh (repeatable)")
    parser.add_argument("--skeleton", type=Path, action="append", default=[], help="SWC skeleton (repeatable)")
    parser.add_argument("--network", type=Path, help="NetFlow Network.dat")
    parser.add_argument("--params", type=Path, help="NetFlow RheolParams.dat")
    parser.add_argument(
        "--solver", choices=("sor", "direct"), default="direct",
        help="flow solver (default direct: sor does not converge on the largest tree, 101 iterations in 70 s)",
    )  # fmt: skip
    parser.add_argument("--screenshot", type=Path, help="save a PNG and exit without opening the event loop")
    args = parser.parse_args()
    if sys.__stderr__ is not None:  # a native crash (OpenGL, Qt, NetFlow extension) then prints the Python stack
        faulthandler.enable(sys.__stderr__)

    volumes: list[ImsFile] = []
    try:
        try:
            if args.image or args.labels:
                enable_async_slicing()  # scrolling must not wait for disk reads
            for path in (*args.image, *args.labels):
                volumes.append(ImsFile(path))
            viewer, _ = build_viewer(
                args.mesh,
                args.skeleton,
                args.network,
                args.params,
                args.solver,
                show=True,
                images=volumes[: len(args.image)],
                labels=volumes[len(args.image) :],
            )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            parser.error(" ".join(str(error).split()))
        if args.screenshot:
            # A window that was never shown renders nothing on this platform, so it is shown briefly.
            for resize in (False, True):  # the window ignores a resize until its first layout has settled
                if resize:
                    viewer.window.resize(1700, 1000)
                for _ in range(20):
                    QApplication.processEvents()
                    time.sleep(0.05)
            viewer.reset_view()
            QApplication.processEvents()  # lets the new view request its slices
            deadline = time.time() + 60  # asynchronous slices (Imaris layers) must have arrived
            while not all(getattr(layer, "loaded", True) for layer in viewer.layers) and time.time() < deadline:
                QApplication.processEvents()
                time.sleep(0.05)
            viewer.screenshot(args.screenshot, canvas_only=True, flash=False)
            viewer.close()
        else:
            napari.run()
    finally:
        for volume in volumes:
            volume.close()


if __name__ == "__main__":
    main()
