"""Tests for scripts/oxygen_napari.py and the oxygen job of scripts/solver_worker.py.

All viewers are hidden (show=False) and no test moves the mouse. A small synthetic network (two straight vessels
of 30 and 20 um diameter) solves in well under a second on the CPU, so no test needs a GPU.
"""

import dataclasses
import gc
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path

import greens
import napari
import netflow
import numpy as np
import pytest
from qtpy import sip
from qtpy.QtWidgets import QApplication, QWidget

from scripts import oxygen_napari, viewer_common
from scripts.ims_napari import view_box
from scripts.netflow_to_greens import cut_box
from scripts.oxygen_defaults import INLET_PO2, NERVE_PARAMS
from scripts.oxygen_napari import (
    BOX,
    NOT_CONVERGED,
    PO2_BAR,
    TISSUE,
    VESSEL,
    OxygenPanel,
    estimate_seconds,
)
from scripts.solver_worker import lumen_mask
from scripts.view_netflow_napari import NetFlowPanel, build_viewer, colorbar_of
from scripts.viewer_common import SIDES, VERTICES_PER_TUBE
from tests.test_view_netflow_napari import hand_network, wait_until

ROOT = Path(__file__).resolve().parents[1]
REAL_TREE = ROOT / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
LOW_CONSUMPTION = 6.25e-5  # a twentieth of the brain value: the two thin vessels can supply it, so the solve converges
CANVAS, ZOOM, CENTER, SLICE = (150, 200), 1.0, (0.0, 100.0, 120.0), 85.0  # canvas (y, x) pixels, camera, z slice
BOX_LOW, BOX_HIGH = np.array([-15.0, 25.0, 20.0]), np.array([185.0, 175.0, 220.0])  # (z, y, x) um of that view
SPACING = 20.0


def two_vessels() -> netflow.Network:
    """Build two straight vessels along x, 30 um wide at (y, z) = (60, 50) and 20 um wide at (140, 120)."""
    return hand_network(
        [[0, 60, 50], [300, 60, 50], [0, 140, 120], [300, 140, 120]],
        [[1, 2], [3, 4]],
        [30.0, 20.0],
        [1, 2, 3, 4],
        [0, 0, 0, 0],
        [40.0, 10.0, 40.0, 10.0],
    )


def frame_view(viewer: napari.Viewer) -> None:
    """Show the 2D view of the box BOX_LOW to BOX_HIGH."""
    viewer.dims.ndisplay = 2
    viewer.canvas.size = CANVAS
    viewer.scene.camera.zoom = ZOOM
    viewer.scene.camera.center = CENTER
    viewer.dims.set_point(0, SLICE)


def run_and_wait(panel: OxygenPanel) -> None:
    """Press Run and wait until the worker process has delivered, failed or been cancelled."""
    panel.run()
    wait_until(lambda: panel.job.process is None)


@pytest.fixture
def make_viewer(tmp_path: Path) -> Iterator[Callable[..., tuple[napari.Viewer, NetFlowPanel, OxygenPanel]]]:
    """Provide a function that builds a hidden viewer framed on the test box; every viewer is closed afterwards."""
    viewers: list[napari.Viewer] = []

    def make(network: netflow.Network | None = None) -> tuple[napari.Viewer, NetFlowPanel, OxygenPanel]:
        """Build the viewer, the NetFlow panel and the Oxygen panel (cpu, spacing 20 um, low consumption)."""
        path = tmp_path / f"network{len(viewers)}.dat"
        (network or two_vessels()).to_file(path)
        viewer, flow = build_viewer([], [], path, None, "direct", show=False)
        viewers.append(viewer)
        panel = viewer.window.dock_widgets["Oxygen"]
        frame_view(viewer)
        panel.device.setCurrentText("cpu")
        panel.spacing.setValue(SPACING)
        panel.consumption.setValue(LOW_CONSUMPTION)
        return viewer, flow, panel

    yield make
    for viewer in viewers:
        viewer.close()


@pytest.fixture(scope="module")
def solved(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[napari.Viewer, NetFlowPanel, OxygenPanel]]:
    """One viewer with a finished, converged oxygen run, shared by the tests that only read it."""
    path = tmp_path_factory.mktemp("solved") / "network.dat"
    two_vessels().to_file(path)
    viewer, flow = build_viewer([], [], path, None, "direct", show=False)
    panel = viewer.window.dock_widgets["Oxygen"]
    frame_view(viewer)
    panel.device.setCurrentText("cpu")
    panel.spacing.setValue(SPACING)
    panel.consumption.setValue(LOW_CONSUMPTION)
    run_and_wait(panel)
    yield viewer, flow, panel
    viewer.close()


def test_the_panel_is_docked_and_has_documented_defaults(make_viewer) -> None:
    """build_viewer adds the Oxygen dock with the placeholder defaults; the gpu entry exists only with a GPU."""
    viewer, _, panel = make_viewer()
    assert isinstance(panel, OxygenPanel)
    items = [panel.device.itemText(i) for i in range(panel.device.count())]
    assert items == (["gpu", "cpu"] if greens.has_gpu() else ["cpu"])
    assert panel.run_button.text() == "Run" and panel.run_button.isEnabled()
    default = OxygenPanel(viewer, viewer.window.dock_widgets["NetFlow"])
    assert default.spacing.value() == 50.0 and default.inlet.value() == 75.0 == INLET_PO2
    assert default.consumption.value() == 3.75e-4 == NERVE_PARAMS.tissparam[0]
    assert NERVE_PARAMS.p50 == 26.7 and NERVE_PARAMS.fn == 2.7 and NERVE_PARAMS.diff == 6e-10
    assert greens.SoluteParams().tissparam[0] == 0.00125 and greens.SoluteParams().p50 == 40.2  # package unchanged
    assert default.device.currentText() == ("gpu" if greens.has_gpu() else "cpu")
    default.deleteLater()


def test_the_box_is_the_2d_view_with_the_imaging_roi_rule(make_viewer) -> None:
    """The box is the visible area by a z thickness of its larger side, centered on the slice, and is shown."""
    viewer, _, panel = make_viewer()
    low, high = view_box(viewer)
    assert np.allclose(low, BOX_LOW) and np.allclose(high, BOX_HIGH)
    assert panel.update_region() == ""
    assert np.allclose(panel.box[0], BOX_LOW) and np.allclose(panel.box[1], BOX_HIGH)
    assert panel.region.text().startswith(
        "200 x 150 x 200 um (x, y, z), grid 10 x 8 x 10 = 800 points "
        "(the tissue points inside the vessel hull are fewer)\n"
        "rough upper estimate of the solve time: about "
    )
    viewer.scene.camera.zoom = 2.0  # the label follows the view without a click
    assert panel.region.text().startswith("100 x 75 x 100 um (x, y, z), grid 5 x 4 x 5 = 100 points")
    viewer.dims.set_point(0, 40.0)
    assert np.allclose(panel.box[0][0], 40.0 - 50.0)


def test_the_box_is_refused_in_3d_when_too_small_and_when_the_grid_is_too_large(make_viewer) -> None:
    """A clear red message names the reason, and Run starts nothing."""
    viewer, _, panel = make_viewer()
    viewer.dims.ndisplay = 3
    assert panel.box is None
    assert panel.region.text() == "Switch to the 2D view (z, y, x order) and zoom to the region first."
    panel.run_button.click()
    assert panel.job.process is None and panel.status.text() == panel.region.text()
    assert "e74c3c" in panel.status.styleSheet()

    viewer.dims.ndisplay = 2
    panel.spacing.setValue(1000.0)
    assert "too small for spacing 1000 um: at least 2 grid points per axis" in panel.region.text() and panel.box is None
    panel.spacing.setValue(1.0)  # 200 x 150 x 200 = 6e6 points: a huge estimate is a warning, not a refusal
    assert panel.box is not None and "e67e22" in panel.region.styleSheet() and "refuse" not in panel.region.text()
    viewer.scene.camera.zoom = ZOOM / 10  # a box of 1500 x 2000 x 2000 um: 6e9 grid points, more than the cut accepts
    problem = panel.update_region()
    assert "points the solver accepts: raise the spacing or zoom in" in problem and panel.box is None
    assert "e74c3c" in panel.region.styleSheet()
    panel.run_button.click()
    assert panel.job.process is None and panel.status.text() == problem
    panel.spacing.setValue(1000.0)  # the inputs changed: the refusal text goes away at once
    assert panel.status.text() == ""
    viewer.scene.camera.zoom = ZOOM
    panel.spacing.setValue(SPACING)
    assert panel.box is not None and panel.region.styleSheet() == ""


def test_parameter_ranges_are_enforced_by_the_controls(make_viewer) -> None:
    """The spin boxes clamp values the solver could not take."""
    _, _, panel = make_viewer()
    panel.spacing.setValue(0.0)
    assert panel.spacing.value() == panel.spacing.minimum() > 0
    panel.inlet.setValue(-5.0)
    assert panel.inlet.value() == panel.inlet.minimum() == 1.0  # the color range needs an inlet above 0
    panel.consumption.setValue(0.0)
    assert panel.consumption.value() == panel.consumption.minimum() > 0
    panel.inlet.setValue(1e6)
    assert panel.inlet.value() == panel.inlet.maximum() == 760.0


def test_the_worker_serves_both_job_kinds(tmp_path: Path) -> None:
    """scripts.solver_worker returns a FlowResult for a netflow job and the cut and solve for an oxygen job."""
    network = two_vessels()
    jobs = {
        "netflow": (network, netflow.RheolParams(), "direct"),
    }
    flow = netflow.simulate(network, netflow.RheolParams(), solver="direct")
    solute = greens.SoluteParams()
    jobs["oxygen"] = (network, flow, BOX_LOW[::-1], BOX_HIGH[::-1], SPACING, 80.0, solute, "cpu")
    outcomes = {}
    for kind, arguments in jobs.items():
        job, result = tmp_path / f"{kind}.pkl", tmp_path / f"{kind}.out"
        job.write_bytes(pickle.dumps((kind, arguments)))
        done = subprocess.run(
            [sys.executable, "-m", "scripts.solver_worker", str(job), str(result)], cwd=ROOT, check=True
        )
        assert done.returncode == 0 and not (tmp_path / f"{kind}.out.part").exists()
        succeeded, outcomes[kind] = pickle.loads(result.read_bytes())
        assert succeeded
    assert isinstance(outcomes["netflow"], netflow.FlowResult) and outcomes["netflow"].converged
    cut, boundary_po2, solved_result, inside, seconds = outcomes["oxygen"]
    assert cut.grid == (10, 8, 10) and solved_result.po2.shape == (10, 8, 10) == inside.shape and seconds > 0
    assert len(boundary_po2) == len(cut.bcnodname)


def test_the_worker_reports_errors_as_type_and_message(tmp_path: Path) -> None:
    """A job that raises (a box without vessels) is answered with (False, (type, one-line message))."""
    network = two_vessels()
    flow = netflow.simulate(network, netflow.RheolParams(), solver="direct")
    job, result = tmp_path / "job.pkl", tmp_path / "result.pkl"
    far = np.array([1e4, 1e4, 1e4])
    request = (network, flow, far, far + 100, SPACING, 80.0, greens.SoluteParams(), "cpu")
    job.write_bytes(pickle.dumps(("oxygen", request)))
    subprocess.run([sys.executable, "-m", "scripts.solver_worker", str(job), str(result)], cwd=ROOT, check=True)
    succeeded, (kind, message) = pickle.loads(result.read_bytes())
    assert not succeeded and kind == "ValueError" and message == "no flowing segment lies inside the box"


def test_the_lumen_mask_matches_an_independent_distance_computation() -> None:
    """lumen_mask marks exactly the cell centers closer to a segment axis than its radius (brute force)."""
    network = two_vessels()
    flow = netflow.simulate(network, netflow.RheolParams(), solver="direct")
    cut, _ = cut_box(network, flow, BOX_LOW[::-1], BOX_HIGH[::-1], SPACING, 80.0)
    axes = tuple((np.arange(n) + 0.5) * s / n for n, s in zip(cut.grid, cut.box, strict=True))
    mask = lumen_mask(cut, axes)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    expected = np.zeros(len(grid), dtype=bool)
    for name, diameter in zip(cut.segnodname, cut.diam, strict=True):
        a, b = (cut.cnode[list(cut.nodname).index(n)] for n in name)
        t = np.clip(((grid - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        expected |= np.linalg.norm(grid - (a + t[:, None] * (b - a)), axis=1) < diameter / 2
    assert expected.sum() > 20  # the test is not vacuous: the 30 um vessel holds many 20 um grid cells
    assert np.array_equal(mask.reshape(-1), expected)


def test_run_adds_three_layers_with_correct_placement_and_limits(solved) -> None:
    """Tissue PO2 sits at the box with cell-centered pixels, units, fixed limits and a colorbar label."""
    viewer, _, panel = solved
    tissue = viewer.layers[TISSUE]
    assert [layer.name for layer in panel.layers] == [TISSUE, VESSEL, BOX]
    assert all(layer.name in viewer.layers for layer in panel.layers)
    assert tissue.data.shape == (10, 8, 10) and tissue.data.dtype == np.float32
    assert np.allclose(tissue.scale, [20.0, 18.75, 20.0]) and np.allclose(tissue.translate, BOX_LOW + tissue.scale / 2)
    assert tuple(tissue.contrast_limits) == (0.0, INLET_PO2) and tissue.projection_mode.value == "none"
    assert tuple(tissue.units) == ("um",) * 3 and tissue.metadata["colorbar"] == PO2_BAR and tissue.rendering == "mip"
    assert tissue.colormap.name == viewer.layers[VESSEL].colormap.name and tissue.colorbar.visible
    vessels = viewer.layers[VESSEL]
    assert tuple(vessels.contrast_limits) == (0.0, INLET_PO2) and vessels.metadata["colorbar"] == PO2_BAR
    assert tissue.metadata["inlet"] == vessels.metadata["inlet"] == float(INLET_PO2)
    assert not vessels.colorbar.visible  # one shared bar, on the tissue layer
    assert tuple(vessels.units) == ("um",) * 3 and viewer.layers[BOX].colorbar.visible is False


def test_every_grid_point_is_registered_to_its_solver_coordinates(solved) -> None:
    """The world position of each valid pixel equals the solver's own coordinates (axt, ayt, azt) plus the box
    minimum."""
    viewer, _, panel = solved
    tissue, result = viewer.layers[TISSUE], panel.result
    valid = np.argwhere(np.isfinite(tissue.data))
    assert len(valid) > 100
    world = np.array([tissue.data_to_world(index) for index in valid])
    expected = np.column_stack([result.azt[valid[:, 0]], result.ayt[valid[:, 1]], result.axt[valid[:, 2]]]) + BOX_LOW
    assert np.allclose(world, expected, atol=1e-4)
    # (x, y, z) to (z, y, x)
    assert np.allclose(tissue.data[tuple(valid.T)], result.po2.transpose(2, 1, 0)[tuple(valid.T)])


def test_the_mask_matches_the_displayed_vessel_geometry(solved) -> None:
    """Pixels inside a displayed vessel tube are NaN and every other NaN pixel is outside the tissue domain."""
    viewer, _, panel = solved
    tissue, vessels = viewer.layers[TISSUE], viewer.layers[VESSEL]
    vertices = vessels.data[0].reshape(-1, VERTICES_PER_TUBE, 3)
    start, end = vertices[:, :SIDES].mean(axis=1), vertices[:, SIDES:].mean(axis=1)
    radius = np.linalg.norm(vertices[:, 0] - start, axis=1)
    pixels = np.argwhere(np.ones(tissue.data.shape, dtype=bool))
    points = np.array([tissue.data_to_world(index) for index in pixels])
    axis = end - start
    t = np.clip(np.einsum("pti,ti->pt", points[:, None] - start[None], axis) / np.einsum("ti,ti->t", axis, axis), 0, 1)
    distance = np.linalg.norm(points[:, None] - (start[None] + t[..., None] * axis[None]), axis=2)
    inside = (distance < radius[None] - 1e-3).any(axis=1)
    flat = tissue.data[tuple(pixels.T)]
    assert inside.sum() > 20 and np.isnan(flat[inside]).all()
    domain = np.isfinite(panel.result.po2.transpose(2, 1, 0))[tuple(pixels.T)]
    assert np.array_equal(np.isnan(flat) & ~inside, ~domain & ~inside)
    assert not np.isnan(flat[domain & ~inside]).any()


def test_vessel_colors_follow_the_blood_po2_along_each_vessel(solved) -> None:
    """The vessel layer values lie between the neighboring solver points and cover all vessels in true diameters."""
    viewer, _, panel = solved
    vessels, result = viewer.layers[VESSEL], panel.result
    values = vessels.vertex_values.reshape(-1, VERTICES_PER_TUBE)
    assert len(values) == len(result.pv) and np.allclose(values[:, :SIDES], values[:, :1])
    assert values.min() >= result.pv.min() - 1e-6 and values.max() <= result.pv.max() + 1e-6
    vertices = vessels.data[0].reshape(-1, VERTICES_PER_TUBE, 3)
    radius = np.linalg.norm(vertices[:, 0] - vertices[:, :SIDES].mean(axis=1), axis=1)
    assert np.allclose(np.unique(np.round(radius, 3)), [10.0, 15.0])
    middle = (vertices[:, :SIDES].mean(axis=1) + vertices[:, SIDES:].mean(axis=1)) / 2
    points = result.ax[:, ::-1] + BOX_LOW  # the solver's vessel points are the piece centers (zyx)
    assert np.allclose(
        np.sort(np.linalg.norm(middle - BOX_LOW, axis=1)), np.sort(np.linalg.norm(points - BOX_LOW, axis=1))
    )
    # clipped at the faces
    assert vertices[..., 2].min() == pytest.approx(20.0) and vertices[..., 2].max() == pytest.approx(220.0)
    outline = viewer.layers[BOX].data[0]
    assert len(outline) == 12 * VERTICES_PER_TUBE
    assert np.allclose(outline.min(axis=0), BOX_LOW - 0.6, atol=1e-6)
    assert np.allclose(outline.max(axis=0), BOX_HIGH + 0.6, atol=1e-6)


def test_summary_reports_a_converged_run(solved) -> None:
    """The panel states convergence, iterations, solve time, point counts, statistics and the blood range."""
    _, _, panel = solved
    text, result = panel.summary.text(), panel.result
    assert result.converged and text.startswith(f"converged after {result.iterations} iterations")
    assert re.search(r"solve time \d+\.\d s on the cpu", text)
    masked = int((np.isfinite(result.po2) & np.isnan(panel.layers[0].data.transpose(2, 1, 0))).sum())
    assert f"{len(result.pt)} tissue points; {masked} of them inside vessel lumens are masked" in text
    data = panel.layers[0].data
    valid = data[np.isfinite(data)]
    assert (valid >= 0).all() and "negative PO2" not in text
    assert f"tissue PO2 mean {valid.mean():.1f}, min {valid.min():.1f}, max {valid.max():.1f} mmHg" in text
    assert f"{100 * np.mean(valid < 1):.1f} % of the tissue below 1 mmHg" in text
    assert f"blood PO2 {result.pv.min():.1f} to {result.pv.max():.1f} mmHg" in text
    assert "NOT CONVERGED" not in text and panel.summary.styleSheet() == "" and panel.status.text() == ""
    assert panel.summary.toolTip() == "\n".join(result.warnings)


def test_summary_warns_prominently_when_not_converged_and_names_the_reason(make_viewer) -> None:
    """A consumption that two thin vessels cannot supply does not converge and gives negative tissue PO2."""
    viewer, _, panel = make_viewer()
    panel.consumption.setValue(0.5)
    run_and_wait(panel)
    result = panel.result
    assert not result.converged
    text = panel.summary.text()
    assert text.startswith(f"NOT CONVERGED after {result.iterations} iterations: do not interpret these values")
    assert "e67e22" in panel.summary.styleSheet() and "bold" in panel.summary.styleSheet()
    assert viewer.layers[TISSUE + NOT_CONVERGED] is panel.layers[0]


def test_rerun_replaces_the_layers_and_keeps_the_selection(make_viewer) -> None:
    """A second run swaps the three layers (no duplicates), keeps visibility and the user's selected layer."""
    viewer, flow, panel = make_viewer()
    run_and_wait(panel)
    first = list(panel.layers)
    viewer.layers[VESSEL].visible = False
    viewer.layers.selection = {flow.layers["pressure"]}
    n_layers = len(viewer.layers)
    panel.inlet.setValue(60.0)
    run_and_wait(panel)
    assert all(layer not in viewer.layers for layer in first) and len(viewer.layers) == n_layers
    assert [layer.name for layer in viewer.layers].count(TISSUE) == 1
    assert tuple(viewer.layers[TISSUE].contrast_limits) == (0.0, 60.0)
    assert viewer.layers[VESSEL].visible is False and viewer.layers[TISSUE].visible
    assert set(viewer.layers.selection) == {flow.layers["pressure"]}
    viewer.layers.selection = {viewer.layers[TISSUE]}
    run_and_wait(panel)
    assert set(viewer.layers.selection) == {viewer.layers[TISSUE]}


def test_run_happens_in_a_child_process_and_cancel_cleans_up(make_viewer) -> None:
    """The solve runs in another process; Cancel kills it, deletes its temp folder and keeps the old layers."""
    _, _, panel = make_viewer()
    run_and_wait(panel)
    layers, summary = list(panel.layers), panel.summary.text()
    panel.run()
    process, folder = panel.job.process, panel.job.folder
    assert process.poll() is None and process.pid != os.getpid() and folder.is_dir()
    assert panel.run_button.text() == "Cancel" and not panel.spacing.isEnabled()
    assert re.fullmatch(r"Running\.\.\. \d+ s", panel.status.text()) and panel.summary.text() == summary
    panel.run_button.click()
    assert panel.job.process is None and process.poll() is not None
    wait_until(lambda: not folder.exists(), timeout=10.0)
    assert panel.run_button.text() == "Run" and panel.spacing.isEnabled() and panel.run_button.isEnabled()
    assert panel.status.text() == "Cancelled" and panel.summary.text() == summary and panel.layers == layers
    for _ in range(30):  # a late timer tick must not resurrect anything
        QApplication.processEvents()
        time.sleep(0.01)
    assert panel.status.text() == "Cancelled" and panel.layers == layers


def test_closing_the_viewer_during_a_run_kills_the_process(make_viewer) -> None:
    """No solver process or temp folder is left behind when the window is closed during a solve."""
    viewer, _, panel = make_viewer()
    panel.run()
    process, folder = panel.job.process, panel.job.folder
    viewer.close()
    wait_until(lambda: process.poll() is not None, timeout=60.0)
    assert panel.job.process is None and not folder.exists()


def test_errors_of_the_cut_are_shown_in_the_panel_without_dialogs(make_viewer) -> None:
    """A box without vessels shows the one-line ValueError in red and leaves the old layers."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    layers, folder = list(panel.layers), None
    viewer.scene.camera.center = (0.0, 5000.0, 5000.0)
    panel.run()
    folder = panel.job.folder
    wait_until(lambda: panel.job.process is None)
    assert panel.status.text() == "Run failed: no flowing segment lies inside the box"
    assert "e74c3c" in panel.status.styleSheet() and panel.status.toolTip() == "ValueError"
    assert not folder.exists() and panel.layers == layers and panel.run_button.text() == "Run"
    assert panel.spacing.isEnabled() and "\n" not in panel.status.text()


def test_a_dying_solver_process_is_reported_with_its_exit_code(make_viewer) -> None:
    """A worker killed from outside shows a failure with its exit code and cleans up."""
    _, _, panel = make_viewer()
    panel.run()
    folder = panel.job.folder
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(panel.job.process.pid)], capture_output=True, check=True)
    wait_until(lambda: panel.job.process is None)
    assert not folder.exists()
    assert re.fullmatch(r"Run failed: solver process exited with code -?\d+", panel.status.text())


def test_oxygen_and_netflow_runs_exclude_each_other_and_a_new_flow_marks_oxygen_outdated(make_viewer) -> None:
    """Oxygen Run is disabled with a reason while the flow runs; a changed flow outdates the oxygen result."""
    _, flow, panel = make_viewer()
    run_and_wait(panel)
    assert "OUTDATED" not in panel.summary.text()
    flow.run()
    assert not panel.run_button.isEnabled()
    assert panel.note.text() == "The NetFlow solver is running: wait for it or cancel it."
    assert panel.run_button.toolTip() == panel.note.text()
    panel.run_button.click()  # a disabled button does nothing
    assert panel.job.process is None
    wait_until(lambda: flow.job.process is None)
    assert panel.run_button.isEnabled() and panel.note.text() == ""
    assert panel.summary.text().endswith("OUTDATED: the NetFlow result has changed since this run.")
    run_and_wait(panel)
    assert "OUTDATED" not in panel.summary.text()
    panel.run()
    assert flow.run_button.isEnabled()  # the flow may be re-run meanwhile; the oxygen job holds its own copy
    panel.run_button.click()
    assert panel.job.process is None


def render(viewer: napari.Viewer) -> tuple[np.ndarray, np.ndarray]:
    """Render the canvas offscreen (a hidden window cannot be screenshot) and classify its pixels.

    Args:
        viewer: Viewer to render.

    Returns:
        Masks of the pure red pixels (the underlay shows) and of the colored pixels left of the colorbar (viridis
        colors are saturated; the white colorbar frame, text and scale bar are not).
    """
    for _ in range(5):
        QApplication.processEvents()
    image = viewer.window._qt_viewer.canvas._scene_canvas.render(alpha=True)[..., :3].astype(int)
    red = (image[..., 0] == 255) & (image[..., 1] == 0) & (image[..., 2] == 0)
    colored = (image.max(axis=-1) - image.min(axis=-1) > 40) & ~red & (np.arange(image.shape[1])[None, :] < 500)
    return red, colored


def test_nan_cells_are_transparent_in_2d_and_3d_renderings(make_viewer) -> None:
    """Reading back rendered pixels: cells without a value show the red layer beneath, valid cells their color."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    for layer in list(viewer.layers):
        layer.visible = layer.name == TISSUE
    tissue = viewer.layers[TISSUE]
    extent = np.array(tissue.data.shape) * tissue.scale  # a red slab exactly as large as the tissue box
    viewer.add_image(
        np.full((2, 2, 2), 255.0, dtype=np.float32), colormap="red", contrast_limits=(0, 255),
        scale=extent / 2, translate=BOX_LOW + extent / 4, projection_mode="none", rendering="mip", units=("um",) * 3,
    )  # fmt: skip
    viewer.layers.move(len(viewer.layers) - 1, 0)

    slice_z = 50.0  # the 30 um vessel lies here, so this slice holds masked cells
    viewer.canvas.size = (600, 800)  # as large as the offscreen render, or the view is not placed as asked
    viewer.dims.set_point(0, slice_z)
    viewer.scene.camera.zoom = 2.0  # the 800 x 600 render shows the 200 x 150 um box as 400 x 300 px
    viewer.scene.camera.center = CENTER
    red, colored = render(viewer)
    cells = tissue.data[int((slice_z - BOX_LOW[0]) // tissue.scale[0])]
    assert np.isnan(cells).any() and np.isfinite(cells).any()
    assert abs(red.sum() / (red.sum() + colored.sum()) - np.isnan(cells).mean()) < 0.03
    assert abs(red.sum() + colored.sum() - 400 * 300) < 0.03 * 400 * 300  # the whole box is drawn, nothing outside

    viewer.dims.ndisplay = 3
    viewer.reset_view()
    viewer.scene.camera.perspective = 0.0
    viewer.scene.camera.angles = (0.0, 90.0, 0.0)  # looking along x, the direction of both vessels
    red_3d, colored_3d = render(viewer)
    columns = np.isnan(tissue.data).all(axis=2).mean()  # (z, y) columns without any value along the view
    assert 0.15 < red_3d.sum() / (red_3d.sum() + colored_3d.sum()) < 0.45 and abs(columns - 0.3125) < 1e-9
    viewer.layers[TISSUE].visible = False
    red_alone, colored_alone = render(viewer)
    assert colored_alone.sum() == 0
    assert abs(red_alone.sum() - (red_3d.sum() + colored_3d.sum())) < 0.06 * red_alone.sum()


@pytest.mark.skipif(not REAL_TREE.exists(), reason="the real netflow_largest_tree files are not present")
def test_real_tree_box_on_the_cpu_or_gpu(tmp_path: Path) -> None:
    """On the real tree a 1500 um box at 100 um spacing solves in the worker and shows its layers."""
    viewer, flow = build_viewer([], [], REAL_TREE / "Network.dat", REAL_TREE / "RheolParams.dat", "direct", show=False)
    try:
        panel = viewer.window.dock_widgets["Oxygen"]
        centre = flow.network.cnode[flow.result.ista[flow.result.flowing][0]][::-1]
        viewer.dims.ndisplay = 2
        viewer.canvas.size = (1500, 1500)
        viewer.scene.camera.zoom = 1.0
        viewer.scene.camera.center = centre
        viewer.dims.set_point(0, float(centre[0]))
        panel.spacing.setValue(100.0)
        panel.consumption.setValue(0.1 * 0.00125)
        started = time.perf_counter()
        panel.run()
        assert time.perf_counter() - started < 0.5
        wait_until(lambda: panel.job.process is None)
        assert TISSUE in viewer.layers and panel.result.converged
    finally:
        viewer.close()


def capture_outcome(panel: OxygenPanel, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Record every outcome that the panel is asked to show (the real show_result still runs)."""
    outcomes: list[tuple] = []
    original = panel.show_result

    def record(outcome: tuple) -> None:
        """Remember the outcome and show it."""
        outcomes.append(outcome)
        original(outcome)

    monkeypatch.setattr(panel, "show_result", record)
    return outcomes


def test_deleting_oxygen_layers_does_not_break_later_runs(make_viewer) -> None:
    """Layers deleted by the user (some or all) are simply created again by the next run."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    del viewer.layers[VESSEL]
    assert panel.summary.text() != ""  # the tissue layer is still shown and described
    run_and_wait(panel)
    assert panel.status.text() == "" and [layer.name for layer in panel.layers] == [TISSUE, VESSEL, BOX]
    assert all(layer in viewer.layers for layer in panel.layers)
    assert [layer.name for layer in viewer.layers].count(TISSUE) == 1
    for layer in list(panel.layers):
        del viewer.layers[layer.name]
    assert panel.summary.text() == "" and panel.summary.toolTip() == ""  # nothing is shown, nothing is described
    run_and_wait(panel)
    assert panel.status.text() == "" and all(layer in viewer.layers for layer in panel.layers)
    assert panel.summary.text().startswith("converged after")


def test_inlet_zero_cannot_be_chosen_and_a_failing_display_changes_nothing(make_viewer, monkeypatch) -> None:
    """The inlet range starts at 1 mmHg; if showing a result fails at any step the old layers and text stay."""
    viewer, _, panel = make_viewer()
    panel.inlet.setValue(0.0)
    assert panel.inlet.value() == 1.0
    run_and_wait(panel)
    assert tuple(viewer.layers[TISSUE].contrast_limits) == (0.0, 1.0) and panel.status.text() == ""
    before = (list(viewer.layers), list(panel.layers), panel.summary.text(), panel.result)
    calls = []
    insert = viewer.layers.insert

    def failing_insert(index: int, layer) -> None:
        """Insert the first new layer, then fail."""
        calls.append(layer)
        if len(calls) == 2:
            raise RuntimeError("boom")
        insert(index, layer)

    monkeypatch.setattr(viewer.layers, "insert", failing_insert)
    run_and_wait(panel)
    assert len(calls) == 2
    assert panel.status.text() == "The result could not be shown: boom" and "e74c3c" in panel.status.styleSheet()
    assert (list(viewer.layers), list(panel.layers), panel.summary.text(), panel.result) == before
    assert panel.run_button.text() == "Run" and panel.spacing.isEnabled()


def test_a_rerun_keeps_the_slice_when_the_box_sticks_out_of_the_other_layers(make_viewer) -> None:
    """With thin flow layers the oxygen layers set the z range; replacing them must not move the slice or the box."""
    thin = hand_network(
        [[0, 60, 100], [300, 60, 100], [0, 140, 101], [300, 140, 101]],
        [[1, 2], [3, 4]], [30.0, 20.0], [1, 2, 3, 4], [0, 0, 0, 0], [40.0, 10.0, 40.0, 10.0],
    )  # fmt: skip
    viewer, _, panel = make_viewer(thin)
    viewer.dims.set_point(0, 100.0)
    run_and_wait(panel)
    viewer.dims.set_point(0, 190.0)  # inside the oxygen layers' z range only
    point = viewer.dims.point[0]
    assert point > 150.0  # napari snaps to its slice steps but did not clamp to the thin flow layers
    corner = panel.box[0].copy()
    run_and_wait(panel)
    # the old layers' z range is gone afterwards, so napari may snap the point to a one um step: no more than that
    assert panel.status.text() == "" and abs(viewer.dims.point[0] - point) <= 1.0
    assert np.allclose(panel.box[0], corner, atol=1.0)


def test_the_summary_always_states_whether_the_shown_layers_are_outdated(make_viewer) -> None:
    """Cancel and failure change the status line, never the description or the staleness of the layers."""
    viewer, flow, panel = make_viewer()
    outdated = "OUTDATED: the NetFlow result has changed since this run."
    run_and_wait(panel)
    flow.run()
    wait_until(lambda: flow.job.process is None)
    assert panel.summary.text().endswith(outdated)
    panel.run()
    panel.run_button.click()  # cancel
    assert panel.status.text() == "Cancelled" and panel.summary.text().endswith(outdated)
    run_and_wait(panel)  # a new run on the new flow clears it
    assert outdated not in panel.summary.text()
    panel.run()
    panel.run_button.click()
    flow.run()
    wait_until(lambda: flow.job.process is None)
    assert panel.summary.text().endswith(outdated)  # cancelled run, then a new flow
    run_and_wait(panel)
    viewer.scene.camera.center = (0.0, 5000.0, 5000.0)  # a box without vessels fails
    run_and_wait(panel)
    assert panel.status.text().startswith("Run failed") and panel.summary.text().startswith("converged after")
    assert outdated not in panel.summary.text()
    flow.run()
    wait_until(lambda: flow.job.process is None)
    assert panel.summary.text().endswith(outdated)  # after a failed run, a new flow


def lumen_cells(panel: OxygenPanel) -> np.ndarray:
    """Recompute which solver grid cells of the displayed result lie in a vessel lumen, from the displayed tubes."""
    result, tissue, vessels = panel.result, panel.layers[0], panel.layers[1]
    vertices = vessels.data[0].reshape(-1, VERTICES_PER_TUBE, 3)
    start, end = vertices[:, :SIDES].mean(axis=1), vertices[:, SIDES:].mean(axis=1)
    radius = np.linalg.norm(vertices[:, 0] - start, axis=1)
    cells = np.argwhere(np.ones(result.po2.shape, dtype=bool))  # (x, y, z) cell indices
    points = np.array([tissue.data_to_world(index[::-1]) for index in cells])
    axis = end - start
    t = np.clip(np.einsum("pti,ti->pt", points[:, None] - start[None], axis) / np.einsum("ti,ti->t", axis, axis), 0, 1)
    distance = np.linalg.norm(points[:, None] - (start[None] + t[..., None] * axis[None]), axis=2)
    return (distance < radius[None] - 1e-3).any(axis=1).reshape(result.po2.shape)


def test_a_non_converged_result_stays_marked_on_screen(make_viewer) -> None:
    """The text keeps its orange bold style after a cancel, and layer names, colorbar labels and values mark it."""
    viewer, _, panel = make_viewer()
    panel.consumption.setValue(0.5)
    run_and_wait(panel)
    result = panel.result
    assert not result.converged
    names = [TISSUE + NOT_CONVERGED, VESSEL + NOT_CONVERGED, BOX + NOT_CONVERGED]
    assert [layer.name for layer in panel.layers] == names
    assert all(layer in viewer.layers for layer in panel.layers)
    assert all(layer.metadata["not_converged"] for layer in panel.layers)
    lines = viewer.canvas.overlays.text.text.splitlines()
    assert PO2_BAR in lines and lines[-1] == "OXYGEN NOT CONVERGED"
    negative = int((result.po2[np.isfinite(result.po2) & ~lumen_cells(panel)] < 0).sum())
    assert negative > 0 and np.nanmin(panel.layers[0].data) >= 0  # negative PO2 is not drawn as if it were 0
    assert f"{negative} of the" in panel.summary.text()
    assert "negative PO2, which is not physical" in panel.summary.text()
    style = panel.summary.styleSheet()
    assert "e67e22" in style and "bold" in style
    panel.run()
    panel.run_button.click()
    assert panel.status.text() == "Cancelled" and panel.summary.styleSheet() == style
    panel.consumption.setValue(LOW_CONSUMPTION)
    run_and_wait(panel)
    assert [layer.name for layer in panel.layers] == [TISSUE, VESSEL, BOX] and panel.summary.styleSheet() == ""
    assert "NOT CONVERGED" not in viewer.canvas.overlays.text.text


def test_the_hard_killed_viewer_takes_its_solver_with_it() -> None:
    """A process started by spawn dies when its parent is killed without any cleanup."""
    code = (
        "import sys, time\n"
        "from scripts.viewer_common import spawn\n"
        "child, job = spawn([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(600)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())

    def alive() -> bool:
        """Tell whether the child process exists."""
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {child}"], check=False, capture_output=True, text=True)
        return str(child) in listing.stdout

    try:
        assert alive()
        subprocess.run(["taskkill", "/F", "/PID", str(parent.pid)], capture_output=True, check=True)  # no /T
        wait_until(lambda: not alive(), timeout=20.0)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(child)], capture_output=True, check=False)
        parent.kill()


def test_cancel_during_the_solve_leaves_no_process_and_no_folder(make_viewer) -> None:
    """Cancelling a long solve deletes the temp folder, including the solver's own work folder, soon after."""
    _, _, panel = make_viewer()
    panel.consumption.setValue(0.5)
    panel.spacing.setValue(10.0)  # a few thousand grid points: seconds on the cpu
    panel.run()
    process, folder = panel.job.process, panel.job.folder
    wait_until(lambda: any((folder / "tmp").glob("greens_*")), timeout=60.0)  # the solver is working
    started = time.perf_counter()
    panel.run_button.click()
    assert time.perf_counter() - started < 1.0 and process.poll() is not None and panel.job.process is None
    wait_until(lambda: not folder.exists(), timeout=10.0)
    assert panel.status.text() == "Cancelled"


def test_the_estimate_is_shown_as_a_rough_upper_figure_and_never_blocks_a_run(make_viewer, monkeypatch) -> None:
    """The region text gives the estimate for the chosen device; above the warning limit it is orange, not a refusal."""
    _, _, panel = make_viewer()
    assert re.search(r"\nrough upper estimate of the solve time: about \d+ s on the cpu", panel.region.text())
    assert "several times lower if the solve converges" in panel.region.text() and panel.region.styleSheet() == ""
    monkeypatch.setattr(oxygen_napari, "WARN_SECONDS", 0.0)
    assert panel.update_region() == "" and panel.box is not None and "e67e22" in panel.region.styleSheet()
    panel.run()  # started although the estimate is above the limit
    assert panel.job.process is not None
    panel.run_button.click()
    assert panel.job.process is None and panel.status.text() == "Cancelled"


def test_the_estimate_follows_the_device_combo(make_viewer, monkeypatch) -> None:
    """Every device in the combo gets its own estimate (a planted bug computed it for the gpu only)."""
    _, _, panel = make_viewer()
    devices = []
    monkeypatch.setattr(
        oxygen_napari, "estimate_seconds", lambda start, end, points, device: devices.append(device) or 1.0
    )
    for index in range(panel.device.count()):
        if index == panel.device.currentIndex():
            panel.update_region()  # choosing the chosen device changes nothing (the only case without a GPU)
        else:
            panel.device.setCurrentIndex(index)
        assert devices[-1] == panel.device.currentText()
        assert f"on the {panel.device.currentText()}" in panel.region.text()
    assert "cpu" in devices
    assert estimate_seconds(np.zeros((1, 3)), np.array([[100.0, 0, 0]]), 1000, "gpu") != estimate_seconds(
        np.zeros((1, 3)), np.array([[100.0, 0, 0]]), 1000, "cpu"
    )


def test_solver_errors_become_one_line_with_the_log_in_the_tooltip(tmp_path: Path) -> None:
    """An exception with several lines and a log (as greens raises) is reported on one line, its log as tooltip."""
    job, result = tmp_path / "job.pkl", tmp_path / "result.pkl"
    code = (
        "import sys\n"
        "import scripts.solver_worker as w\n"
        "class Boom(RuntimeError):\n"
        "    log = 'line a\\nline b'\n"
        "def fail(*a, **k):\n"
        "    raise Boom('first\\n  second\\n')\n"
        "w.netflow.simulate = fail\n"
        "w.main()\n"
    )
    job.write_bytes(pickle.dumps(("netflow", (two_vessels(), netflow.RheolParams(), "direct"))))
    subprocess.run([sys.executable, "-c", code, str(job), str(result)], cwd=ROOT, check=True)
    assert pickle.loads(result.read_bytes()) == (False, ("Boom\nline a\nline b", "first; second"))


def test_many_solver_warnings_are_capped_in_the_tooltip(make_viewer, monkeypatch) -> None:
    """Only the first lines, each shortened, reach the tooltip, and the number omitted is stated."""
    _, _, panel = make_viewer()
    outcomes = capture_outcome(panel, monkeypatch)
    run_and_wait(panel)
    cut, boundary, result, inside, seconds = outcomes[0]
    warnings = [f"*** Warning: {i} " + "x" * 400 for i in range(25)]
    panel.show_result((cut, boundary, dataclasses.replace(result, warnings=warnings), inside, seconds))
    lines = panel.summary.toolTip().splitlines()
    assert len(lines) == 11 and all(len(line) <= 160 for line in lines[:10])
    assert lines[10] == "... and 15 more not shown"
    assert lines[0].startswith("*** Warning: 0 ") and lines[0].endswith("...")
    assert "25 solver warning(s)" in panel.summary.text()


def test_a_result_computed_from_a_flow_that_was_replaced_meanwhile_is_outdated_at_once(make_viewer) -> None:
    """The flow may be re-run while the oxygen solve works; the result that arrives is marked as outdated."""
    _, flow, panel = make_viewer()
    panel.consumption.setValue(0.5)
    panel.spacing.setValue(12.0)  # a solve of several seconds
    panel.run()
    flow.run()
    wait_until(lambda: flow.job.process is None, still_valid=lambda: panel.job.process is not None)
    wait_until(lambda: panel.job.process is None, timeout=120.0)
    assert panel.summary.text().endswith("OUTDATED: the NetFlow result has changed since this run.")


@pytest.mark.parametrize(
    "failure", ["insert 1", "insert 3", "remove 1", "remove 3", "listener 1", "listener 3", "selection"]
)
def test_a_failure_at_any_step_of_the_swap_leaves_viewer_panel_and_summary_consistent(make_viewer, failure) -> None:
    """Failing calls, failing listeners of the layer list and a failing selection change do not half-update."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    viewer.layers.selection = {viewer.layers[VESSEL]}
    before = (list(viewer.layers), list(panel.layers), panel.summary.text(), panel.result, set(viewer.layers.selection))
    names = [layer.name for layer in viewer.layers]
    kind, _, number = failure.partition(" ")
    calls = {"n": 0, "removed": 0, "done": False}

    def boom(*_) -> None:
        """Raise at the wanted call of the injected kind, once."""
        calls["n"] += 1
        if calls["n"] == int(number or 1) and not calls["done"]:
            calls["done"] = True
            raise RuntimeError("boom")

    def after_the_removals(*_) -> None:
        """Raise at the first selection change after the third removal."""
        if calls["removed"] >= 3:
            boom()

    def count_removals(*_) -> None:
        """Count the layers removed from the list."""
        calls["removed"] += 1

    def wrap(method: Callable) -> Callable:
        """Return method with boom in front of it."""

        def wrapped(*args):
            """Fail at the wanted call, else do the real thing."""
            boom()
            return method(*args)

        return wrapped

    if kind in ("insert", "remove"):
        setattr(viewer.layers, kind, wrap(getattr(viewer.layers, kind)))
    elif kind == "listener":
        viewer.layers.events.removed.connect(boom)  # called after the layer is already gone
    else:
        viewer.layers.events.removed.connect(count_removals)
        viewer.layers.selection.events.changed.connect(after_the_removals)
    run_and_wait(panel)
    assert panel.status.text() == "The result could not be shown: boom"
    assert list(viewer.layers) == before[0] and [layer.name for layer in viewer.layers] == names
    assert panel.layers == before[1] and all(layer in viewer.layers for layer in panel.layers)
    assert panel.summary.text() == before[2] and panel.result is before[3] and set(viewer.layers.selection) == before[4]
    assert panel.run_button.text() == "Run" and panel.spacing.isEnabled()
    assert not any(layer.name.endswith("[1]") for layer in viewer.layers)
    run_and_wait(panel)  # nothing is stuck: the next run works (the failure was one-off)
    assert panel.status.text() == "" and all(layer in viewer.layers for layer in panel.layers)
    assert [layer.name for layer in viewer.layers].count(TISSUE) == 1 and panel.layers != before[1]


def test_a_rerun_puts_the_layers_where_the_old_ones_were(make_viewer) -> None:
    """The order among the user's layers is kept (a planted bug appended the oxygen layers at the end)."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    mine = napari.layers.Points(np.zeros((1, 3)), name="mine")
    viewer.layers.insert(viewer.layers.index(viewer.layers[VESSEL]), mine)
    order = [layer.name for layer in viewer.layers]
    run_and_wait(panel)
    assert panel.status.text() == "" and [layer.name for layer in viewer.layers] == order


def test_an_unchanged_view_gives_the_same_box_run_after_run(make_viewer) -> None:
    """Showing a result changes napari's z range, which re-snapped the slice and so moved the next box."""
    viewer, _, panel = make_viewer()
    viewer.dims.set_point(0, 84.4)  # between two slider steps
    point = viewer.dims.point[0]
    boxes = []
    for _ in range(3):
        panel.update_region()
        boxes.append([corner.copy() for corner in panel.box])
        run_and_wait(panel)
    assert viewer.dims.point[0] == point
    assert all(np.array_equal(box[k], boxes[0][k]) for box in boxes for k in (0, 1))


def test_a_solver_that_cannot_be_started_is_a_one_line_error_and_leaves_no_folder(make_viewer, monkeypatch) -> None:
    """A failing spawn does not raise out of the Run slot and does not leave the empty run folder behind."""
    _, _, panel = make_viewer()
    folders = []
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda prefix: folders.append(real_mkdtemp(prefix=prefix)) or folders[-1])

    def refuse(*_, **__) -> None:
        """Fail like a process that cannot be created."""
        raise OSError("no process for you")

    monkeypatch.setattr(viewer_common, "spawn", refuse)
    panel.run_button.click()
    assert panel.status.text() == "Run failed: the solver could not be started: no process for you"
    assert panel.job.process is None and panel.run_button.text() == "Run" and panel.spacing.isEnabled()
    wait_until(lambda: not Path(folders[0]).exists(), timeout=10.0)


@pytest.mark.skipif(sys.platform != "win32", reason="job objects exist on Windows only")
@pytest.mark.parametrize("failing", ["SetInformationJobObject", "AssignProcessToJobObject"])
def test_spawn_leaks_neither_the_job_handle_nor_a_suspended_process_when_it_fails(monkeypatch, failing: str) -> None:
    """A job that cannot be configured or joined is closed again, and the suspended child is killed and waited for."""
    closed, started = [], []
    real_close, real_popen = viewer_common._kernel32.CloseHandle, subprocess.Popen
    monkeypatch.setattr(
        viewer_common._kernel32, "CloseHandle", lambda handle: closed.append(handle) or real_close(handle)
    )
    monkeypatch.setattr(viewer_common._kernel32, failing, lambda *_: 0)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(real_popen(*a, **k)) or started[-1])
    created = []
    real_create = viewer_common._kernel32.CreateJobObjectW
    monkeypatch.setattr(
        viewer_common._kernel32, "CreateJobObjectW", lambda *a: created.append(real_create(*a)) or created[-1]
    )
    with pytest.raises(OSError):
        viewer_common.spawn([sys.executable, "-c", "import time; time.sleep(60)"])
    assert created[0] in closed  # the job handle
    assert all(process.poll() is not None for process in started)  # killed and reaped, not left suspended


@pytest.mark.skipif(sys.platform != "win32", reason="job objects exist on Windows only")
def test_spawn_kills_the_child_and_raises_when_it_cannot_be_resumed(monkeypatch) -> None:
    """A failed NtResumeProcess (negative NTSTATUS) raises OSError and leaves no suspended child behind."""
    started = []
    real_popen = subprocess.Popen
    monkeypatch.setattr(viewer_common._ntdll, "NtResumeProcess", lambda handle: -1073741823)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(real_popen(*a, **k)) or started[-1])
    with pytest.raises(OSError, match="NtResumeProcess failed with NTSTATUS 0xC0000001"):
        viewer_common.spawn([sys.executable, "-c", "import time; time.sleep(60)"])
    assert len(started) == 1 and started[0].poll() is not None  # killed and reaped, not left suspended


def test_an_unreadable_result_file_ends_the_run_with_an_error(make_viewer, monkeypatch) -> None:
    """If unpickling the result raises, the timer stops and the status shows one line (it raised forever before)."""
    _, _, panel = make_viewer()

    def unreadable(file) -> None:
        """Fail like a result that cannot be unpickled."""
        raise ValueError("garbled")

    monkeypatch.setattr(viewer_common.pickle, "load", unreadable)
    run_and_wait(panel)
    assert panel.status.text() == "Run failed: the result could not be read: garbled"
    assert not panel.job.timer.isActive() and panel.run_button.text() == "Run" and panel.spacing.isEnabled()


def test_the_summary_describes_only_a_shown_tissue_layer(make_viewer) -> None:
    """With only the box or only the vessel layer left there is no tissue to describe."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    assert panel.summary.text() != ""
    del viewer.layers[TISSUE]
    assert panel.summary.text() == "" and panel.summary.toolTip() == ""
    del viewer.layers[BOX]
    assert panel.summary.text() == ""  # only the vessel layer is left
    run_and_wait(panel)
    assert panel.summary.text().startswith("converged after")


def test_the_exit_cleanup_does_not_keep_a_destroyed_panel_alive(make_viewer) -> None:
    """The exit cleanup holds the runners weakly (an atexit hook per runner kept every panel until the interpreter
    exit)."""
    make_viewer()  # makes sure the Qt application exists
    owner = QWidget()
    run = viewer_common.SolverRun(owner, lambda seconds: None, lambda *_: None)
    reference = weakref.ref(run)
    assert run in viewer_common._runs
    del run
    sip.delete(owner)
    gc.collect()
    assert reference() is None


def bars_and_labels(viewer: napari.Viewer) -> tuple[list[str], list[str]]:
    """Return the labels of the colorbars that are drawn (layer and bar visible) and the lines of the corner text."""
    drawn = [
        layer.metadata["colorbar"]
        for layer in reversed(viewer.layers)
        if layer.visible and "colorbar" in layer.metadata and colorbar_of(layer).visible
    ]
    lines = [line for line in viewer.canvas.overlays.text.text.splitlines() if line != "OXYGEN NOT CONVERGED"]
    return drawn, lines


def test_one_po2_colorbar_serves_both_layers_and_matches_the_corner_text(make_viewer) -> None:
    """Tissue and vessel layers draw one bar; hiding the tissue moves it to the vessels; the text follows the bars."""
    viewer, _, panel = make_viewer()
    run_and_wait(panel)
    tissue, vessel = panel.layers[:2]
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and drawn.count(PO2_BAR) == 1
    assert tissue.colorbar.visible and not vessel.colorbar.visible
    tissue.visible = False
    drawn, lines = bars_and_labels(viewer)
    assert vessel.colorbar.visible and drawn == lines and drawn.count(PO2_BAR) == 1
    vessel.visible = False
    drawn, lines = bars_and_labels(viewer)
    assert PO2_BAR not in drawn and drawn == lines
    tissue.visible = vessel.visible = True
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and drawn.count(PO2_BAR) == 1 and not vessel.colorbar.visible
    run_and_wait(panel)  # new layers: still one bar
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and drawn.count(PO2_BAR) == 1


def test_a_non_converged_map_always_shows_a_short_warning_line_in_the_corner(make_viewer) -> None:
    """Layer names keep the suffix; the corner has short labels plus OXYGEN NOT CONVERGED while a layer is visible."""
    viewer, _, panel = make_viewer()
    panel.consumption.setValue(0.5)
    run_and_wait(panel)
    assert not panel.result.converged
    lines = viewer.canvas.overlays.text.text.splitlines()
    assert lines[-1] == "OXYGEN NOT CONVERGED" and all(len(line) <= 26 for line in lines)
    for layer in panel.layers:
        layer.visible = False
    assert "OXYGEN NOT CONVERGED" not in viewer.canvas.overlays.text.text  # nothing of the map is drawn
    panel.layers[1].visible = True
    assert "OXYGEN NOT CONVERGED" in viewer.canvas.overlays.text.text  # the vessels alone are still marked
    panel.consumption.setValue(LOW_CONSUMPTION)
    run_and_wait(panel)
    assert "NOT CONVERGED" not in viewer.canvas.overlays.text.text


def test_empty_labels_take_no_space_and_text_never_resizes_the_dock(make_viewer) -> None:
    """Note and status are hidden while empty, the panel's size hints do not depend on its text, and no line is
    clipped."""
    _, _, panel = make_viewer()
    assert panel.note.isHidden() and panel.status.isHidden() and panel.summary.isHidden()
    assert not panel.region.isHidden()
    hints = (panel.minimumSizeHint(),)
    run_and_wait(panel)
    assert not panel.summary.isHidden() and panel.status.isHidden() and panel.note.isHidden()
    assert panel.minimumSizeHint() == hints[0]
    body = panel.widget()
    assert panel.widgetResizable() and panel.horizontalScrollBarPolicy().name == "ScrollBarAlwaysOff"
    layout = body.layout()
    assert layout.hasHeightForWidth()  # the scroll area then gives the wrapped labels their full height
    for width in (200, 300, 600):
        inner = width - sum(layout.getContentsMargins()[::2])
        needed = sum(label.heightForWidth(inner) for label in (panel.region, panel.summary))
        assert layout.heightForWidth(width) >= needed > 0


def test_the_solve_uses_the_nerve_parameters_and_the_summary_says_so(make_viewer, monkeypatch) -> None:
    """The solver gets the human hemoglobin curve and the nerve diffusivity with the panel's consumption."""
    _, _, panel = make_viewer()
    sent = []
    start = panel.job.start
    monkeypatch.setattr(panel.job, "start", lambda kind, arguments: sent.append(arguments[6]) or start(kind, arguments))
    run_and_wait(panel)
    assert sent == [dataclasses.replace(NERVE_PARAMS, tissparam=(panel.consumption.value(), 10.5, 0.0))]
    assert "hemoglobin P50 26.7 mmHg, Hill exponent 2.7; tissue D*alpha 6e-10" in panel.summary.text()
