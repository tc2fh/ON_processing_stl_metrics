"""Tests for scripts/view_netflow_napari.py: tube geometry, coordinate order, layers, picking and the solver process."""

import copy
import dataclasses
import os
import re
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("napari")

import napari
import netflow
import numpy as np
import trimesh
from qtpy.QtWidgets import QApplication

from scripts import viewer_common
from scripts.ims_io import ImsFile, ImsLevel
from scripts.view_netflow_napari import (
    SIDES,
    VERTICES_PER_TUBE,
    NetFlowPanel,
    build_viewer,
    contrast_limits,
    main,
    tube_mesh,
)
from tests.test_ims_io import virtual, write_ims
from tests.test_ims_napari import settle

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "NetFlowV2" / "network.dat"
REAL_TREE = ROOT / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
SWC_TEXT = "# test\n5 0 10 20 30 2.0 -1\n7 0 10 20 50 3.0 5\n9 0 10 40 50 1.0 7\n"
FLOW = "flow, log10 [nl/min]"
TRIANGLES = 2 * SIDES
WAIT_SECONDS = 240.0  # generous: a busy machine may need long to start the solver process


def wait_until(
    condition: Callable[[], bool], timeout: float = WAIT_SECONDS, still_valid: Callable[[], bool] = lambda: True
) -> None:
    """Run the Qt event loop until a condition holds, polling instead of sleeping a fixed time.

    Args:
        condition: Called between event loop passes.
        timeout: Seconds after which the test fails.
        still_valid: Called between passes too; the test fails at once when it returns False.
    """
    deadline = time.monotonic() + timeout
    while not condition():
        assert still_valid(), "the awaited state can no longer be reached"
        assert time.monotonic() < deadline, f"timed out after {timeout} s"
        QApplication.processEvents()
        time.sleep(0.02)


def run_and_wait(panel: NetFlowPanel) -> None:
    """Press the Run button of a panel and wait until its solver process has delivered or failed."""
    panel.run()
    wait_until(lambda: panel.job.process is None)


def hand_network(
    cnode: list[list[float]],
    segments: list[list[int]],
    diameters: list[float],
    boundary: list[int],
    kinds: list[int],
    values: list[float],
) -> netflow.Network:
    """Build a constant-hematocrit Network from node xyz (um), 1-based segment node pairs and boundary conditions.

    Args:
        cnode: Node coordinates (x, y, z) in um; node names are 1..N.
        segments: Node name pair of each segment.
        diameters: Segment diameters in um.
        boundary: Names of the boundary nodes.
        kinds: Boundary type of each boundary node, 0 pressure and 2 flow.
        values: Boundary pressure (mmHg) or flow (nl/min) of each boundary node.

    Returns:
        The network.
    """
    count = len(segments)
    return netflow.Network(
        title="hand made",
        box=(100.0, 100.0, 100.0),
        grid=(1, 1, 1),
        lb=100.0,
        maxl=150.0,
        nodsegm=int(np.bincount(np.ravel(segments)).max()),
        segname=np.arange(1, count + 1),
        segtyp=np.full(count, 5),
        segnodname=np.array(segments),
        diam=np.array(diameters, dtype=float),
        q=np.zeros(count),
        hd=np.full(count, 0.4),
        nodname=np.arange(1, len(cnode) + 1),
        cnode=np.array(cnode, dtype=float),
        bcnodname=np.array(boundary),
        bctyp=np.array(kinds),
        bcprfl=np.array(values, dtype=float),
        bchd=np.full(len(boundary), 0.4),
    )


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    """Write a 2 x 4 x 6 um box centered at xyz = (100, 200, 300) and a three node SWC file."""
    mesh = tmp_path / "box.stl"
    trimesh.creation.box(extents=(2, 4, 6)).apply_translation((100, 200, 300)).export(mesh)
    swc = tmp_path / "tree.swc"
    swc.write_text(SWC_TEXT)
    return mesh, swc


@pytest.fixture
def viewer_and_panel(files: tuple[Path, Path]) -> Iterator[tuple[napari.Viewer, NetFlowPanel]]:
    """Build a headless viewer with the example network, the box mesh and the SWC skeleton."""
    viewer, panel = build_viewer([files[0]], [files[1]], NETWORK, None, "sor", show=False)
    yield viewer, panel
    viewer.close()


@pytest.fixture
def gap_viewer(tmp_path: Path) -> Iterator[tuple[napari.Viewer, NetFlowPanel]]:
    """Build a headless viewer for the example network in which segments 3 and 4 (names) do not flow."""
    network = netflow.Network.from_file(NETWORK)
    network.segtyp[[2, 3]] = 0
    path = tmp_path / "gap.dat"
    network.to_file(path)
    viewer, panel = build_viewer([], [], path, None, "sor", show=False)
    yield viewer, panel
    viewer.close()


@pytest.fixture
def make_panel(tmp_path: Path) -> Iterator[Callable[..., tuple[napari.Viewer, NetFlowPanel]]]:
    """Provide a function that builds a headless viewer for a Network and closes every viewer it built afterwards."""
    viewers: list[napari.Viewer] = []

    def make(network: netflow.Network, solver: str = "sor") -> tuple[napari.Viewer, NetFlowPanel]:
        """Write the network to a file and build a headless viewer for it."""
        path = tmp_path / f"network{len(viewers)}.dat"
        network.to_file(path)
        viewer, panel = build_viewer([], [], path, None, solver, show=False)
        viewers.append(viewer)
        return viewer, panel

    yield make
    for viewer in viewers:
        viewer.close()


@pytest.fixture
def slow_panel(make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]]) -> tuple[napari.Viewer, NetFlowPanel]:
    """Build a viewer whose Run button starts a solve that does not finish within minutes.

    A chain of 3000 nodes with the sor solver, a tolerance of zero and the largest possible iteration limit.
    """
    count = 3000
    nodes = np.arange(1, count + 1)
    network = hand_network(
        [[10.0 * i, 0.0, 0.0] for i in range(count)],
        np.column_stack([nodes[:-1], nodes[1:]]).tolist(),
        [8.0] * (count - 1),
        [1, count],
        [2, 0],
        [1.0, 0.0],
    )
    viewer, panel = make_panel(network)
    panel.params = dataclasses.replace(panel.params, tol=0.0, qtol=0.0, nitmax=2**31 - 1)
    panel.viscosity.setChecked(False)
    panel.phase_separation.setChecked(False)
    return viewer, panel


def middle_event(panel: NetFlowPanel, tube: int, dims: int = 3) -> SimpleNamespace:
    """Make a mouse event just above (3D) or exactly on (2D) the middle of tube number `tube`."""
    middle = (panel.start[tube] + panel.end[tube]) / 2
    if dims == 3:
        return SimpleNamespace(
            position=middle + [5.0, 0.0, 0.0], view_direction=np.array([-1.0, 0.0, 0.0]), dims_displayed=[0, 1, 2]
        )
    return SimpleNamespace(position=middle, view_direction=None, dims_displayed=[1, 2])


def test_tube_mesh_counts_radii_and_triangle_mapping() -> None:
    """Tubes have the documented vertex and triangle counts, radii, and triangle-to-tube mapping."""
    start = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    end = np.array([[0.0, 0.0, 5.0], [10.0, 7.0, 0.0]])
    vertices, faces = tube_mesh(start, end, np.array([1.0, 2.0]), np.array([3.0, 2.0]))

    assert vertices.shape == (2 * VERTICES_PER_TUBE, 3)
    assert faces.shape == (2 * TRIANGLES, 3)
    assert faces.min() == 0 and faces.max() == len(vertices) - 1
    first_ring, second_ring = vertices[:SIDES], vertices[SIDES:VERTICES_PER_TUBE]
    assert np.allclose(np.linalg.norm(first_ring[:, :2], axis=1), 1.0) and np.allclose(first_ring[:, 2], 0.0)
    assert np.allclose(np.linalg.norm(second_ring[:, :2], axis=1), 3.0) and np.allclose(second_ring[:, 2], 5.0)
    third_ring = vertices[VERTICES_PER_TUBE : VERTICES_PER_TUBE + SIDES]
    assert np.allclose(np.linalg.norm(third_ring - start[1], axis=1), 2.0)
    for triangle, face in enumerate(faces):
        assert (face // VERTICES_PER_TUBE == triangle // TRIANGLES).all()


def test_contrast_limits_are_robust_and_never_degenerate() -> None:
    """Limits are the 1-99 percentiles of the finite values and are widened when they coincide."""
    values = np.r_[np.linspace(0, 1, 101), 1e6, np.nan]
    low, high = contrast_limits(values)
    assert 0 <= low < 0.1 and 0.9 < high < 1e5
    assert contrast_limits(np.full(5, 2.0)) == pytest.approx((1.8, 2.2))
    assert contrast_limits(np.zeros(3)) == (-0.5, 0.5)
    assert contrast_limits(np.array([np.nan])) == (0.0, 1.0)


def test_xyz_is_zyx_in_every_layer(viewer_and_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """A known xyz point lands at the same zyx place in mesh, skeleton, tube and point layers."""
    viewer, panel = viewer_and_panel
    box = viewer.layers["box"].data[0]
    assert np.allclose(box.min(axis=0), [297, 198, 99]) and np.allclose(box.max(axis=0), [303, 202, 101])

    skeleton = viewer.layers["skeleton: tree"].data[0]
    assert skeleton[:, 0].min() == pytest.approx(30, abs=0.1) and skeleton[:, 0].max() == pytest.approx(50, abs=0.1)
    assert skeleton[:, 1].min() == pytest.approx(20, abs=0.1) and skeleton[:, 1].max() == pytest.approx(40, abs=0.1)
    assert skeleton[:, 2].min() == pytest.approx(10, abs=0.1) and skeleton[:, 2].max() == pytest.approx(10, abs=0.1)

    network = panel.network
    boundary = viewer.layers["boundary nodes"].data
    xyz = network.cnode[list(network.nodname).index(int(network.bcnodname[0]))]
    assert np.allclose(boundary[0], xyz[::-1])
    segment = int(panel.segments[0])
    tube = viewer.layers[FLOW].data[0][:VERTICES_PER_TUBE]
    start_xyz = network.cnode[list(network.nodname).index(network.segnodname[segment, 0])]
    assert np.allclose(tube[:SIDES].mean(axis=0), start_xyz[::-1])
    nodes = viewer.layers["node pressure [mmHg]"].data
    assert np.allclose(nodes.max(axis=0), network.cnode.max(axis=0)[::-1])


def test_viewer_layers_defaults_values_and_selection(viewer_and_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """Layer names, types, visibility, selection, colorbars, canvas text and values match the FlowResult."""
    viewer, panel = viewer_and_panel
    result = netflow.simulate(panel.network, netflow.RheolParams(), solver="sor")
    flowing, net = result.flowing, result.network

    assert [layer.name for layer in viewer.layers] == [
        "box",
        "skeleton: tree",
        FLOW,
        "pressure [mmHg]",
        "hematocrit",
        "shear, log10 [dyn/cm2]",
        "velocity, log10 [mm/s]",
        "viscosity [cP]",
        "diameter [um]",
        "boundary nodes",
        "node pressure [mmHg]",
    ]
    assert viewer.dims.ndisplay == 3 and viewer.theme == "dark"
    assert tuple(viewer.dims.axis_labels) == ("z", "y", "x")
    assert viewer.canvas.overlays.scale_bar.visible
    assert [layer.name for layer in viewer.layers if layer.visible] == ["box", "skeleton: tree", FLOW, "boundary nodes"]
    assert viewer.layers.selection.active is viewer.layers[FLOW]
    assert viewer.layers["box"].opacity == pytest.approx(0.3)
    assert all(
        type(layer).__name__ == "Surface"
        for layer in viewer.layers
        if layer.name not in ("boundary nodes", "node pressure [mmHg]")
    )
    assert all(layer.colorbar.visible for layer in panel.layers.values())
    assert viewer.canvas.overlays.text.text == f"{FLOW}\nskeleton radius [um]"

    def per_segment(name: str) -> np.ndarray:
        """Return the per-tube values of a quantity layer."""
        return viewer.layers[name].vertex_values[::VERTICES_PER_TUBE]

    assert np.allclose(per_segment(FLOW), np.log10(np.abs(net.q[flowing])))
    assert np.allclose(per_segment("pressure [mmHg]"), result.segpress[flowing])
    assert np.allclose(per_segment("hematocrit"), net.hd[flowing])
    assert np.allclose(per_segment("shear, log10 [dyn/cm2]"), np.log10(np.abs(result.tau[flowing])))
    assert np.allclose(per_segment("velocity, log10 [mm/s]"), np.log10(result.velocity[flowing]))
    assert np.allclose(per_segment("viscosity [cP]"), result.viscosity[flowing])
    assert np.allclose(per_segment("diameter [um]"), net.diam[flowing])
    tube = viewer.layers["diameter [um]"].data[0][:VERTICES_PER_TUBE]
    assert np.allclose(np.linalg.norm(tube[:SIDES] - tube[:SIDES].mean(axis=0), axis=1), net.diam[flowing][0] / 2)

    boundary = viewer.layers["boundary nodes"]
    assert set(boundary.features.columns) >= {"node", "type", "value", "direction"}
    assert len(boundary.data) == len(net.bcnodname)
    active = np.unique(np.r_[result.ista[flowing], result.iend[flowing]])
    nodes = viewer.layers["node pressure [mmHg]"]
    assert not nodes.visible and np.allclose(nodes.features["pressure"], result.nodpress[active])
    assert f"{flowing.sum()} / {len(flowing)}" in panel.summary.text() and "converged" in panel.summary.text()


def test_quantity_layers_are_mutually_exclusive_and_labelled(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """Showing a quantity layer hides the others, and the canvas text lists the visible colorbars in order."""
    viewer, panel = viewer_and_panel
    viewer.layers["pressure [mmHg]"].visible = True
    assert [name for name, layer in panel.layers.items() if layer.visible] == ["pressure"]
    assert viewer.layers.selection.active is viewer.layers["pressure [mmHg]"]
    assert viewer.canvas.overlays.text.text == "pressure [mmHg]\nskeleton radius [um]"
    viewer.layers["node pressure [mmHg]"].visible = True
    assert viewer.canvas.overlays.text.text == "node pressure [mmHg]\npressure [mmHg]\nskeleton radius [um]"
    viewer.layers["skeleton: tree"].visible = False
    assert viewer.canvas.overlays.text.text == "node pressure [mmHg]\npressure [mmHg]"


def test_mesh_and_skeleton_only_have_no_netflow(files: tuple[Path, Path]) -> None:
    """Without --network there are no NetFlow layers and no dock widget."""
    viewer, panel = build_viewer([files[0]], [files[1]], None, None, "sor", show=False)
    try:
        assert panel is None
        assert [layer.name for layer in viewer.layers] == ["box", "skeleton: tree"]
        assert "NetFlow" not in viewer.window.dock_widgets
    finally:
        viewer.close()


def test_skeleton_is_a_thin_centerline_colored_by_radius(tmp_path: Path) -> None:
    """Skeleton tubes have one constant radius; uniform, single-edge and non-finite radii all build."""
    cases = {
        "uniform": "1 0 0 0 0 2 -1\n2 0 100 0 0 2 1\n3 0 100 1000 0 2 2\n",
        "single_edge": "1 0 0 0 0 5 -1\n2 0 0 0 400 7 1\n",
        "nan": "1 0 0 0 0 nan -1\n2 0 0 0 400 7 1\n3 0 0 100 400 inf 2\n",
    }
    for name, text in cases.items():
        path = tmp_path / f"{name}.swc"
        path.write_text(text)
        viewer, _ = build_viewer([], [path], None, None, "sor", show=False)
        try:
            layer = viewer.layers[f"skeleton: {name}"]
            vertices, _, values = layer.data
            assert np.isfinite(values).all() and layer.contrast_limits[0] < layer.contrast_limits[1]
            if name == "single_edge":
                ring = vertices[:SIDES]
                assert np.allclose(np.linalg.norm(ring[:, 1:] - ring[:, 1:].mean(axis=0), axis=1), 0.0015 * 400)
        finally:
            viewer.close()


def test_skeleton_without_edges_is_rejected(tmp_path: Path) -> None:
    """A skeleton of a single node cannot be drawn and raises before any window exists."""
    path = tmp_path / "one.swc"
    path.write_text("1 0 0 0 0 2 -1\n")
    with pytest.raises(ValueError, match="no edges"):
        build_viewer([], [path], None, None, "sor", show=False)


def test_run_happens_in_a_child_process_and_updates_existing_layers_in_place(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """Run keeps the GUI responsive while a solver subprocess works, then rewrites the data of the same layers."""
    viewer, panel = viewer_and_panel
    layers_before = list(viewer.layers)
    flow_before = viewer.layers[FLOW].vertex_values.copy()
    viewer.layers["hematocrit"].visible = True

    panel.viscosity.setChecked(False)
    panel.phase_separation.setChecked(False)
    panel.hematocrit.setValue(0.3)
    panel.solver.setCurrentText("direct")
    panel.run()

    assert panel.job.process is not None and panel.job.process.poll() is None and panel.job.process.pid != os.getpid()
    folder = panel.job.folder
    assert folder.is_dir()
    assert panel.run_button.text() == "Cancel" and panel.run_button.isEnabled()
    assert not any(w.isEnabled() for w in (panel.solver, panel.viscosity, panel.phase_separation, panel.hematocrit))
    assert re.fullmatch(r"Running\.\.\. \d+ s", panel.summary.text())
    wait_until(lambda: panel.job.process is None)

    assert not folder.exists()
    assert panel.run_button.text() == "Run"
    assert all(w.isEnabled() for w in (panel.solver, panel.viscosity, panel.phase_separation, panel.hematocrit))
    assert list(viewer.layers) == layers_before
    assert np.allclose(viewer.layers["hematocrit"].vertex_values, 0.3)
    assert viewer.layers["hematocrit"].contrast_limits == pytest.approx([0.27, 0.33])
    assert np.allclose(viewer.layers["viscosity [cP]"].vertex_values, 3.0)
    assert viewer.layers["viscosity [cP]"].contrast_limits == pytest.approx([2.7, 3.3])
    assert not np.allclose(viewer.layers[FLOW].vertex_values, flow_before)
    assert viewer.layers["hematocrit"].visible and not viewer.layers[FLOW].visible
    nodes = viewer.layers["node pressure [mmHg]"]
    assert np.allclose(nodes.features["pressure"], panel.result.nodpress[nodes.features["node"].map(panel.node_index)])
    assert "solver: direct" in panel.summary.text()


def test_the_summary_counts_only_segments_that_carry_flow(tmp_path: Path) -> None:
    """Equal pressures at all boundary nodes give no flow: no segment is reported as flowing."""
    network = hand_network(
        [[0, 60, 50], [300, 60, 50], [0, 140, 120], [300, 140, 120]],
        [[1, 2], [3, 4]], [30.0, 20.0], [1, 2, 3, 4], [0, 0, 0, 0], [25.0] * 4,
    )  # fmt: skip
    network.to_file(tmp_path / "network.dat")
    viewer, panel = build_viewer([], [], tmp_path / "network.dat", None, "direct", show=False)
    try:
        assert panel.summary.text().startswith("0 / 2 segments flowing")
    finally:
        viewer.close()


def test_run_with_a_different_flowing_set_keeps_everything_consistent(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """Dropping segments between runs rebuilds tubes, picking table and Points layers without errors."""
    viewer, panel = viewer_and_panel
    panel.network.segtyp[[2, 3, 50]] = 0
    run_and_wait(panel)

    flowing = int(panel.result.flowing.sum())
    assert flowing < 1130 and len(panel.segments) == flowing
    assert panel.summary.text().startswith(f"{flowing} / 1130 segments flowing")
    for layer in panel.layers.values():
        assert len(layer.data[0]) == flowing * VERTICES_PER_TUBE and len(layer.data[2]) == len(layer.data[0])
    active = np.unique(np.r_[panel.result.ista[panel.result.flowing], panel.result.iend[panel.result.flowing]])
    nodes = viewer.layers["node pressure [mmHg]"]
    assert len(nodes.data) == len(active) == len(nodes.features) == len(nodes.face_color)
    boundary = viewer.layers["boundary nodes"]
    assert len(boundary.data) == len(boundary.features) == len(boundary.face_color)
    tube = flowing - 1
    assert panel.pick(middle_event(panel, tube)) == panel.segments[tube]
    assert panel.describe(panel.segments[tube], "|").startswith(
        f"segment {panel.result.network.segname[panel.segments[tube]]}|"
    )


def test_run_failure_in_the_child_is_reported_in_the_panel(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A simulation that raises in the child shows its message in red, leaves the data and re-enables the controls."""
    viewer, panel = viewer_and_panel
    before = viewer.layers[FLOW].vertex_values.copy()
    result = panel.result
    panel.solver.addItem("bogus")
    panel.solver.setCurrentText("bogus")

    panel.run()
    folder = panel.job.folder
    wait_until(lambda: panel.job.process is None)

    assert not folder.exists()

    assert panel.summary.text() == "Run failed: solver must be 'sor' or 'direct', not 'bogus'"
    assert "e74c3c" in panel.summary.styleSheet() and panel.summary.toolTip() == "ValueError"
    assert panel.run_button.isEnabled() and panel.run_button.text() == "Run" and panel.solver.isEnabled()
    assert panel.result is result and np.array_equal(viewer.layers[FLOW].vertex_values, before)


def test_cancel_kills_a_slow_run_and_keeps_the_previous_result(
    slow_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """Cancel during a solve that runs for minutes terminates the process and leaves the old result displayed."""
    viewer, panel = slow_panel
    before, result, summary = viewer.layers[FLOW].vertex_values.copy(), panel.result, panel.summary.text()

    panel.run()
    process, folder = panel.job.process, panel.job.folder
    # Past three seconds the elapsed time shown must have counted up and the solve must still be going.
    wait_until(
        lambda: re.fullmatch(r"Running\.\.\. ([3-9]|\d\d+) s", panel.summary.text()) is not None,
        still_valid=lambda: panel.job.process is not None and panel.job.process.poll() is None,
    )
    assert panel.run_button.text() == "Cancel"
    panel.run_button.click()

    assert panel.summary.text() == f"Cancelled\n{summary}" and "segments flowing" in summary
    assert panel.job.process is None
    assert process.poll() is not None
    wait_until(lambda: not folder.exists(), timeout=10.0)  # a killed process may still hold a file for a moment
    assert panel.run_button.text() == "Run" and panel.run_button.isEnabled() and panel.solver.isEnabled()
    assert panel.result is result and np.array_equal(viewer.layers[FLOW].vertex_values, before)
    for _ in range(20):  # a late timer tick must not resurrect anything
        QApplication.processEvents()
    assert panel.summary.text().startswith("Cancelled\n")


def test_a_crashed_solver_process_is_reported_with_its_exit_code(
    slow_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A solver process that dies without answering shows a failure with its exit code."""
    _, panel = slow_panel
    panel.run()
    folder = panel.job.folder
    # A venv python.exe is a launcher around the real interpreter: kill the whole tree like the panel does.
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(panel.job.process.pid)], capture_output=True, check=True)
    wait_until(lambda: panel.job.process is None)
    assert not folder.exists()
    assert re.fullmatch(r"Run failed: solver process exited with code -?\d+", panel.summary.text())
    assert "e74c3c" in panel.summary.styleSheet() and panel.run_button.text() == "Run" and panel.solver.isEnabled()


def test_a_solver_that_cannot_be_started_is_reported_without_a_traceback(
    make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the process cannot be created, the summary shows one red line and the panel stays usable."""
    _, panel = make_panel(hand_network([[0, 0, 0], [100, 0, 0]], [[1, 2]], [8.0], [1, 2], [2, 0], [1.0, 0.0]))
    summary = panel.summary.text()

    def refuse(*_, **__) -> None:
        """Fail like a process that cannot be created."""
        raise OSError("no process for you")

    monkeypatch.setattr(viewer_common, "spawn", refuse)
    panel.run()
    assert panel.summary.text() == "Run failed: the solver could not be started: no process for you" != summary
    assert "e74c3c" in panel.summary.styleSheet() and panel.job.process is None
    assert panel.run_button.text() == "Run" and panel.solver.isEnabled()


def test_closing_the_viewer_during_a_run_kills_the_solver_process(
    slow_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """No solver process is left behind when the viewer window is closed while a solve is running."""
    viewer, panel = slow_panel
    panel.run()
    process, folder = panel.job.process, panel.job.folder
    assert process.poll() is None

    viewer.close()

    wait_until(lambda: process.poll() is not None, timeout=60.0)
    assert panel.job.process is None and not folder.exists()


def test_the_worker_module_imports_no_gui_code() -> None:
    """The solver process starts fast: scripts.solver_worker imports neither napari, Qt nor the viewer."""
    code = (
        "import sys, scripts.solver_worker\n"
        "bad = [n for n in sys.modules if n.split('.')[0] in ('napari', 'qtpy', 'PyQt6') or 'view_netflow' in n]\n"
        "sys.exit(len(bad))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT).returncode == 0


def test_run_returns_at_once_on_the_real_tree_and_cleans_its_temp_folder() -> None:
    """On the real tree panel.run() returns in under 0.5 s (the solve happens in a subprocess) and the folder goes."""
    network, params = REAL_TREE / "Network.dat", REAL_TREE / "RheolParams.dat"
    if not (network.exists() and params.exists()):
        pytest.skip("the real netflow_largest_tree files are not present")
    viewer, panel = build_viewer([], [], network, params, "direct", show=False)
    try:
        started = time.perf_counter()
        panel.run()
        returned = time.perf_counter() - started
        folder = panel.job.folder
        wait_until(lambda: panel.job.process is None)
        print(f"run() returned after {returned:.3f} s, result after {time.perf_counter() - started:.1f} s")
        assert returned < 0.5 and not folder.exists() and "segments flowing" in panel.summary.text()
    finally:
        viewer.close()


def test_solver_warnings_are_counted_in_the_summary_and_listed_in_the_tooltip(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A result with warnings adds their count to the summary and their text to its tooltip; none adds nothing."""
    _, panel = viewer_and_panel
    result = copy.copy(panel.result)
    result.warnings = ["*** first problem", "*** second problem"]
    panel.show_result(result)
    assert panel.summary.text().endswith("\n2 solver warning(s)")
    assert panel.summary.toolTip() == "*** first problem\n*** second problem"
    result.warnings = []
    panel.show_result(result)
    assert "warning" not in panel.summary.text() and panel.summary.toolTip() == ""


def test_picking_uses_segment_names_after_non_flowing_segments(gap_viewer: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """With non-flowing segments in the network a tube index is not a segment index; picking maps it back."""
    viewer, panel = gap_viewer
    net = panel.result.network
    assert panel.segments.tolist() == np.flatnonzero(panel.result.flowing).tolist()
    assert 2 not in panel.segments and 3 not in panel.segments and panel.segments[1] != 1
    for tube in (0, 1, 500):
        segment = int(panel.segments[tube])
        for dims in (3, 2):
            if dims == 2:
                viewer.dims.ndisplay = 2
            assert panel.pick(middle_event(panel, tube, dims)) == segment
        viewer.dims.ndisplay = 3
        assert panel.describe(segment, "|").startswith(f"segment {net.segname[segment]}|")
        assert net.segname[segment] == segment + 1


def test_hover_text_pick_and_status_for_a_known_segment(viewer_and_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """Hovering shows the described segment in the status bar, and nothing once the mouse leaves vessels."""
    viewer, panel = viewer_and_panel
    result, net = panel.result, panel.result.network
    segment = int(panel.segments[0])
    text = panel.describe(segment, "|")
    assert text.split("|")[:5] == [
        f"segment {net.segname[segment]}",
        f"nodes {net.segnodname[segment, 0]} -> {net.segnodname[segment, 1]}",
        f"diameter {net.diam[segment]:.2f} um",
        f"length {result.lseg[segment]:.1f} um",
        f"flow {net.q[segment]:+.3f} nl/min",
    ]
    assert f"viscosity {result.viscosity[segment]:.2f} cP" in text and "dyn/cm2" in text and "mmHg" in text

    for _ in range(10):
        QApplication.processEvents()
    assert panel.pick(middle_event(panel, 0)) == segment
    viewer.dims.ndisplay = 2
    event_2d = middle_event(panel, 0, 2)
    assert panel.pick(event_2d) == segment
    far = SimpleNamespace(position=event_2d.position + [0.0, 1e5, 0.0], view_direction=None, dims_displayed=[1, 2])
    assert panel.pick(far) is None

    panel.on_hover(viewer, SimpleNamespace(is_dragging=False, **vars(event_2d)))
    viewer.status = "napari status"
    assert viewer.status == panel.describe(segment, ",  ")
    panel.on_hover(viewer, SimpleNamespace(is_dragging=True, **vars(event_2d)))
    assert panel.hovered is None
    viewer.status = "napari status"
    assert viewer.status == "napari status"

    panel.on_hover(viewer, SimpleNamespace(is_dragging=False, **vars(event_2d)))
    viewer.layers["pressure [mmHg]"].visible = True
    assert panel.hovered is None


def test_click_within_three_pixels_fills_the_details_but_a_drag_does_not(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A press and release up to 3 px apart is a click; a longer movement is a camera drag."""
    viewer, panel = viewer_and_panel
    viewer.dims.ndisplay = 2
    segment = int(panel.segments[3])
    for moved, expected in ((1.0, panel.describe(segment, "\n")), (10.0, "Click a vessel to show its details.")):
        panel.details.setText("Click a vessel to show its details.")
        event = SimpleNamespace(type="mouse_press", pos=(100.0, 100.0), **vars(middle_event(panel, 3, 2)))
        click = panel.on_click(viewer, event)
        next(click)
        event.type, event.pos = "mouse_release", (100.0 + moved, 100.0)
        with pytest.raises(StopIteration):
            next(click)
        assert panel.details.text() == expected


def test_boundary_direction_and_colors_for_a_hand_made_network(
    make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]],
) -> None:
    """Flow entering at a flow boundary is green inflow, flow leaving at a pressure boundary is red outflow."""
    network = hand_network(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]],
        [[1, 2], [2, 3]],
        [10.0, 10.0],
        [1, 3],
        [2, 0],
        [1.0, 20.0],
    )
    viewer, _ = make_panel(network)
    boundary = viewer.layers["boundary nodes"]
    assert boundary.features["direction"].tolist() == ["inflow", "outflow"]
    assert boundary.features["type"].tolist() == ["flow", "pressure"]
    assert boundary.face_color[0] == pytest.approx([0x2E / 255, 0xCC / 255, 0x71 / 255, 1.0], abs=1e-3)
    assert boundary.face_color[1] == pytest.approx([0xE7 / 255, 0x4C / 255, 0x3C / 255, 1.0], abs=1e-3)
    assert boundary.symbol.tolist() == ["disc", "square"]


def test_a_dead_end_has_no_flow_direction_and_log_layers_show_it_far_below_the_data(
    make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]],
) -> None:
    """A boundary node without flow is gray "none"; zero flow, shear and velocity sit at log10(1e-12) = -12."""
    network = hand_network(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [100.0, 50.0, 0.0]],
        [[1, 2], [2, 3], [2, 4]],
        [10.0, 10.0, 10.0],
        [1, 3, 4],
        [2, 0, 2],
        [1.0, 0.0, 0.0],
    )
    viewer, panel = make_panel(network, solver="direct")
    assert np.abs(panel.result.network.q[2]) < 1e-12

    boundary = viewer.layers["boundary nodes"]
    assert boundary.features["direction"].tolist() == ["inflow", "outflow", "none"]
    assert boundary.face_color[2] == pytest.approx([0x95 / 255, 0xA5 / 255, 0xA6 / 255, 1.0], abs=1e-3)
    for name in (FLOW, "shear, log10 [dyn/cm2]", "velocity, log10 [mm/s]"):
        values = viewer.layers[name].vertex_values.reshape(3, VERTICES_PER_TUBE)[:, 0]
        assert values[2] == pytest.approx(-12.0) and values[0] > -5.0


def test_main_reports_input_errors_before_creating_a_window(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    """A missing or malformed input file ends with exit code 2 and a one-line message, without a viewer."""
    created = []
    monkeypatch.setattr(napari, "Viewer", lambda *args, **kwargs: created.append(1))
    malformed = tmp_path / "bad.swc"
    malformed.write_text("1 0 0 0 0 1\n2 0 1 0 0 1\n")
    for option, path, message in (
        ("--network", tmp_path / "missing.dat", ""),
        ("--skeleton", tmp_path / "missing.swc", "missing.swc"),
        ("--skeleton", malformed, "need 7 columns"),
    ):
        monkeypatch.setattr(sys, "argv", ["view", option, str(path)])
        with pytest.raises(SystemExit) as exit_info:
            main()
        error = capsys.readouterr().err
        assert exit_info.value.code == 2 and not created and "Traceback" not in error
        assert message in error.strip().splitlines()[-1]


@pytest.fixture
def crossing_panel(
    make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]],
) -> tuple[napari.Viewer, NetFlowPanel]:
    """Build a headless viewer of two 20 um tubes: A along x at z = 0 and B along y at z = 100, crossing at x = 50."""
    network = hand_network(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [50.0, -50.0, 100.0], [50.0, 50.0, 100.0]],
        [[1, 2], [3, 4]],
        [20.0, 20.0],
        [1, 2, 3, 4],
        [2, 0, 2, 0],
        [1.0, 20.0, 1.0, 20.0],
    )
    return make_panel(network)


@pytest.fixture
def thin_front_panel(
    make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]],
) -> tuple[napari.Viewer, NetFlowPanel]:
    """Build a viewer of a thin tube A (4 um, along x from -100 to 200 at z = 0) in front of a fat B (60 um,
    z = 100)."""
    network = hand_network(
        [[-100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [0.0, 0.0, 100.0], [100.0, 0.0, 100.0]],
        [[1, 2], [3, 4]],
        [4.0, 60.0],
        [1, 2, 3, 4],
        [2, 0, 2, 0],
        [1.0, 20.0, 1.0, 20.0],
    )
    return make_panel(network)


@pytest.fixture
def bumpy_panel(
    make_panel: Callable[..., tuple[napari.Viewer, NetFlowPanel]],
) -> tuple[napari.Viewer, NetFlowPanel]:
    """Build a viewer of short fat segments (6 to 12 um long, 20 um wide): a zigzag chain with a junction at node 3."""
    network = hand_network(
        [[0, 0, 0], [6, 3, 1], [12, 0, 4], [18, 5, 2], [13, -8, 9], [20, -14, 12], [26, 4, 0]],
        [[1, 2], [2, 3], [3, 4], [4, 7], [3, 5], [5, 6]],
        [20.0] * 6,
        [1, 6, 7],
        [2, 0, 0],
        [1.0, 0.0, 0.0],
    )
    return make_panel(network)


def ray(position: list[float], direction: list[float], shown: tuple[int, ...] = (0, 1, 2)) -> SimpleNamespace:
    """Make a fake mouse event with a view line through `position` (zyx) along `direction` (zyx).

    `shown` are the displayed dims; in 2D (two of them) the direction is ignored and the line runs along the third axis.
    """
    return SimpleNamespace(
        position=np.asarray(position, float), view_direction=np.asarray(direction, float), dims_displayed=list(shown)
    )


def first_tube_hit(panel: NetFlowPanel, origin: np.ndarray, direction: np.ndarray) -> int | None:
    """Ground truth: the segment index of the tube mesh a line enters first, by Moller-Trumbore on every triangle.

    Args:
        panel: Panel whose segment geometry (start, end, radius) defines the displayed tubes.
        origin: A point on the line (zyx).
        direction: Line direction (zyx), unit length.

    Returns:
        The index into the network's segment arrays, or None if the line misses every tube.
    """
    vertices, faces = tube_mesh(panel.start, panel.end, panel.radius, panel.radius)
    corner = vertices[faces[:, 0]]
    edge1, edge2 = vertices[faces[:, 1]] - corner, vertices[faces[:, 2]] - corner
    cross = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, cross)
    parallel = np.abs(det) < 1e-12
    inverse = 1.0 / np.where(parallel, 1.0, det)
    offset = origin - corner
    u = np.einsum("ij,ij->i", offset, cross) * inverse
    q = np.cross(offset, edge1)
    v = (q @ direction) * inverse
    t = np.einsum("ij,ij->i", edge2, q) * inverse
    hit = ~parallel & (u >= 0) & (v >= 0) & (u + v <= 1)
    if not hit.any():
        return None
    return int(panel.segments[np.flatnonzero(hit)[np.argmin(t[hit])] // TRIANGLES])


def pick_agreement(panel: NetFlowPanel, lines: int, seed: int) -> tuple[int, int]:
    """Count how often pick returns the segment whose tube mesh a random view line enters first.

    Each line passes through the inside of a random segment (at most 0.6 radius from its axis) in a random
    direction at a random distance from the camera, so lines are oblique and many cross several tubes.

    Args:
        panel: Panel to test.
        lines: Number of random lines to draw.
        seed: Seed of the random generator.

    Returns:
        (number of lines where pick equals the ground truth, number of lines that hit at least one tube mesh).
    """
    rng = np.random.default_rng(seed)
    agree = total = 0
    for _ in range(lines):
        tube = rng.integers(len(panel.segments))
        axis = panel.end[tube] - panel.start[tube]
        length = np.linalg.norm(axis)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        across = np.cross(axis / length, direction)
        if np.linalg.norm(across) < 0.3:
            continue
        across /= np.linalg.norm(across)
        point = (
            panel.start[tube] + rng.uniform(0.2, 0.8) * axis + 0.6 * rng.uniform(-1, 1) * panel.radius[tube] * across
        )
        origin = point - direction * rng.uniform(-300, 300)
        truth = first_tube_hit(panel, origin, direction)
        if truth is None:
            continue
        total += 1
        agree += panel.pick(ray(origin, direction)) == truth
    return agree, total


def test_pick_3d_hits_the_segment_from_axis_aligned_and_oblique_views(
    crossing_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A view line through the middle of tube A selects A from along z, along y and obliquely, from both sides."""
    _, panel = crossing_panel
    middle_a = [0.0, 0.0, 25.0]
    for direction in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [1, -2, 0.5], [-0.3, 1, -0.2]):
        assert panel.pick(ray(middle_a, direction)) == 0, direction
    assert panel.pick(ray([100.0, 30.0, 50.0], [1, 0, 0])) == 1
    assert panel.pick(ray([0.0, 500.0, 25.0], [1, 0, 0])) is None


def test_pick_3d_near_miss_reach_is_radius_plus_two_pixels(crossing_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """With a known zoom, a view line 0.1 um inside radius plus two pixels hits tube A and 0.1 um outside misses."""
    viewer, panel = crossing_panel
    for zoom, reach in ((4.0, 10.5), (0.5, 14.0)):  # 2 px are 2 / zoom um in world units: 0.5 um and 4 um
        viewer.scene.camera.zoom = zoom
        assert viewer.scene.camera.zoom == zoom
        assert panel.pick(ray([0.0, reach - 0.1, 25.0], [1, 0, 0])) == 0
        assert panel.pick(ray([0.0, -(reach - 0.1), 25.0], [1, 0, 0])) == 0
        assert panel.pick(ray([0.0, reach + 0.1, 25.0], [1, 0, 0])) is None


def test_pick_3d_returns_the_tube_nearest_to_the_camera(crossing_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """Where two tubes overlap in projection, the one with the smaller coordinate along the view direction wins."""
    _, panel = crossing_panel
    crossing = [50.0, 0.0, 50.0]
    assert panel.pick(ray(crossing, [1, 0, 0])) == 0  # camera on the -z side: A at z = 0 is in front
    assert panel.pick(ray(crossing, [-1, 0, 0])) == 1  # camera on the +z side: B at z = 100 is in front


def test_pick_direct_hit_behind_beats_a_near_miss_in_front(
    thin_front_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A line that just misses thin tube A (inside the pixel tolerance) but pierces fat tube B behind it picks B."""
    viewer, panel = thin_front_panel
    viewer.scene.camera.zoom = 0.5  # the tolerance of 2 px is 4 um, so A is "hit" up to 6 um from its axis
    assert panel.pick(ray([0.0, 3.0, 50.0], [1, 0, 0])) == 1  # 1 um outside A, 3 um from B's axis
    assert panel.pick(ray([200.0, 3.0, 50.0], [-1, 0, 0])) == 1
    assert panel.pick(ray([0.0, 1.0, 50.0], [1, 0, 0])) == 0  # a direct hit of A is still in front
    assert panel.pick(ray([0.0, 20.0, 50.0], [1, 0, 0])) == 1  # only B is hit
    assert panel.pick(ray([0.0, 3.0, 150.0], [1, 0, 0])) == 0  # beyond B's end A is the only candidate: tolerance
    assert panel.pick(ray([0.0, 7.0, 150.0], [1, 0, 0])) is None


def test_pick_2d_uses_the_plane_projection(crossing_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """In 2D the view line runs along z, so the tube at the smaller z of two overlapping ones wins."""
    viewer, panel = crossing_panel
    viewer.dims.ndisplay = 2
    assert panel.pick(ray([30.0, 0.0, 25.0], [0, 0, 0], shown=(1, 2))) == 0
    assert panel.pick(ray([30.0, 30.0, 50.0], [0, 0, 0], shown=(1, 2))) == 1
    assert panel.pick(ray([30.0, 500.0, 50.0], [0, 0, 0], shown=(1, 2))) is None


def test_pick_2d_looks_along_the_axis_that_is_not_displayed(crossing_panel: tuple[napari.Viewer, NetFlowPanel]) -> None:
    """With rolled dims the view line runs along the undisplayed axis: y for dims [0, 2], x for dims [0, 1]."""
    _, panel = crossing_panel
    # dims [0, 2] shows (z, x), looks along y: tube A (along x at z = 0, y = 0) is pierced across at x = 25,
    # while along z (the old fixed choice) the line at y = 40 would pass 30 um beside it.
    assert panel.pick(ray([0.0, 40.0, 25.0], [0, 0, 0], shown=(0, 2))) == 0
    assert panel.pick(ray([100.0, 40.0, 50.0], [0, 0, 0], shown=(0, 2))) == 1  # along B's axis, within its radius
    # dims [0, 1] shows (z, y), looks along x: at (z = 100, y = 30) it pierces B across.
    assert panel.pick(ray([100.0, 30.0, 500.0], [0, 0, 0], shown=(0, 1))) == 1
    assert panel.pick(ray([0.0, 0.0, 500.0], [0, 0, 0], shown=(0, 1))) == 0  # along A's axis, within its radius
    assert panel.pick(ray([50.0, 0.0, 500.0], [0, 0, 0], shown=(0, 1))) is None


def test_pick_returns_none_while_no_quantity_layer_is_visible(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """Hiding every quantity layer leaves nothing to pick, even right on a vessel."""
    _, panel = viewer_and_panel
    assert panel.pick(middle_event(panel, 0)) == panel.segments[0]
    for layer in panel.layers.values():
        layer.visible = False
    assert panel.pick(middle_event(panel, 0)) is None


def test_pick_handles_parallel_and_zero_length_segments_silently(
    crossing_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """A view line along a tube axis and a zero-length segment give valid answers without warnings or NaN."""
    _, panel = crossing_panel
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert panel.pick(ray([0.0, 0.0, -20.0], [0, 0, 1])) == 0
        assert panel.pick(ray([0.0, 5.0, -20.0], [0, 0, 1])) == 0
        panel.end[0] = panel.start[0]
        assert panel.pick(ray([0.0, 0.0, 0.0], [1, 0, 0])) == 0
        assert panel.pick(ray([0.0, 0.0, 25.0], [1, 0, 0])) is None


def test_pick_matches_the_exact_tube_intersection_for_short_fat_segments(
    bumpy_panel: tuple[napari.Viewer, NetFlowPanel],
) -> None:
    """Obliquely viewed short fat tubes in a chain and at a junction: pick is the first tube the line enters.

    The tubes are 8-sided prisms but pick intersects the circumscribed cylinders, so a line grazing a tube can
    enter its cylinder (or only that) before it enters its prism, which decides between overlapping neighbours.
    Here every tube overlaps its neighbours and the lines are oblique, an adversarial case: the measured agreement
    is 87 percent (1131 of 1297 lines; 43 disagreements are lines that miss the picked prism) while the capsule
    based pick of before reached 36 percent. 80 percent is required.
    """
    viewer, panel = bumpy_panel
    viewer.scene.camera.zoom = 1e6  # no pixel tolerance: only the exact intersection decides
    assert np.all(np.linalg.norm(panel.end - panel.start, axis=1) < 2 * panel.radius)
    agree, total = pick_agreement(panel, lines=1500, seed=7)
    assert total > 1000 and agree / total >= 0.8, (agree, total)


def test_pick_on_the_real_tree_is_fast_and_matches_the_first_tube_entered() -> None:
    """On the real 7785 segment tree pick agrees with the exact mesh intersection in at least 93 percent of lines."""
    network, params = REAL_TREE / "Network.dat", REAL_TREE / "RheolParams.dat"
    if not (network.exists() and params.exists()):
        pytest.skip("the real netflow_largest_tree files are not present")
    viewer, panel = build_viewer([], [], network, params, "direct", show=False)
    try:
        agree, total = pick_agreement(panel, lines=600, seed=1)  # measured 539 of 564 (95.6 percent) at any zoom
        assert total > 500 and agree / total >= 0.93, (agree, total)
        event = ray(panel.start[0], [0.3, 0.5, 0.8])
        started = time.perf_counter()
        for _ in range(100):
            panel.pick(event)
        assert (time.perf_counter() - started) / 100 < 0.02  # about 1 ms on a quiet machine
    finally:
        viewer.close()


def test_pick_never_calls_napari_picking(
    viewer_and_panel: tuple[napari.Viewer, NetFlowPanel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Surface.get_value runs in napari's status thread and must not be called from pick, in 3D or 2D."""
    viewer, panel = viewer_and_panel

    def forbidden(*args: object, **kwargs: object) -> None:
        """Fail the test if napari's picking is used."""
        raise AssertionError("pick must not call Surface.get_value")

    monkeypatch.setattr(napari.layers.Surface, "get_value", forbidden)
    assert panel.pick(middle_event(panel, 0)) == panel.segments[0]
    viewer.dims.ndisplay = 2
    assert panel.pick(middle_event(panel, 0, 2)) == panel.segments[0]


def test_imaging_2d_slices_read_one_plane_under_the_z_margins(
    files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With build_viewer's z margins every 2D slice of an image or label layer requests one plane and shows it."""
    image_truth = write_ims(tmp_path / "image.ims")
    label_truth = write_ims(tmp_path / "labels.ims", channels=1)
    image, labels = ImsFile(tmp_path / "image.ims"), ImsFile(tmp_path / "labels.ims")
    requests: list[tuple[ImsLevel, object]] = []
    original = ImsLevel.__getitem__
    monkeypatch.setattr(ImsLevel, "__getitem__", lambda self, key: requests.append((self, key)) or original(self, key))
    viewer, _ = build_viewer([], [files[1]], None, None, "sor", show=False, images=[image], labels=[labels])
    try:
        assert viewer.dims.margin_left[0] > 0  # the 2D view projects surfaces along z
        viewer.dims.ndisplay = 2
        volumes = [(viewer.layers[f"image: channel {c}"], image_truth[0, c]) for c in range(2)]
        volumes.append((viewer.layers["labels: labels"], label_truth[0, 0]))
        viewer.dims.set_point(0, volumes[1][0].translate[0] + 10 * volumes[1][0].scale[0])
        for layer, truth in volumes:
            layer.locked_data_level = 0
            requests.clear()
            settle(layer)
            planes = [key[0] for array, key in requests if array is layer.data[0]]
            assert planes and all(isinstance(z, int) or z.stop - z.start == 1 for z in planes)
            assert layer._slice.image.raw.dtype == np.uint16
            assert np.array_equal(layer._slice.image.raw, virtual(truth, 0)[10])
    finally:
        viewer.close()
        image.close()
        labels.close()


def test_a_non_integer_label_file_is_a_clear_error_before_any_viewer_and_main_closes_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """build_viewer raises a ValueError naming a float label file; main exits with code 2 and closes every file."""
    write_ims(tmp_path / "floats.ims", channels=1, dtype=np.float32)
    created, closed = [], []
    monkeypatch.setattr(napari, "Viewer", lambda *args, **kwargs: created.append(1))
    monkeypatch.setattr("scripts.view_netflow_napari.enable_async_slicing", lambda: None)  # settings exist already
    floats = ImsFile(tmp_path / "floats.ims")
    with pytest.raises(ValueError, match=r"floats\.ims.*integer"):
        build_viewer([], [], None, None, "sor", show=False, labels=[floats])
    floats.close()
    assert not created
    original = ImsFile.close
    monkeypatch.setattr(ImsFile, "close", lambda self: closed.append(self.path.name) or original(self))
    arguments = ["--image", str(write_one(tmp_path)), "--labels", str(tmp_path / "floats.ims")]
    monkeypatch.setattr(sys, "argv", ["view", *arguments])
    with pytest.raises(SystemExit) as exit_info:
        main()
    error = capsys.readouterr().err
    assert exit_info.value.code == 2 and not created and "Traceback" not in error and "floats.ims" in error
    assert sorted(closed) == ["floats.ims", "one.ims"]

    closed.clear()
    monkeypatch.setattr("scripts.view_netflow_napari.build_viewer", lambda *args, **kwargs: 1 / 0)
    monkeypatch.setattr(sys, "argv", ["view", "--image", str(tmp_path / "one.ims")])
    with pytest.raises(ZeroDivisionError):  # an unexpected failure still closes the files
        main()
    assert closed == ["one.ims"]


def write_one(tmp_path: Path) -> Path:
    """Write a one-channel synthetic image file.

    Args:
        tmp_path: Directory for the file.

    Returns:
        Path of one.ims.
    """
    write_ims(tmp_path / "one.ims", channels=1)
    return tmp_path / "one.ims"
