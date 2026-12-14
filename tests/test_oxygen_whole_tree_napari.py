"""Tests for the whole-tree group of the Oxygen panel (scripts/oxygen_napari.py) and the "whole_tree" worker job.

All viewers are hidden (show=False) and no test moves the mouse. The tree is two straight, wide vessels; the grid
solver (scripts.oxygen_whole_tree) solves it on the CPU in about a second, at 20 um, so the results are made once per
module by the runner itself (or by the panel's own Run button) and every test works on a small real result. Variants of
a result (spread values, a diverged run, damaged files) are written from it into temporary folders.
"""

import dataclasses
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import napari
import netflow
import numpy as np
import pytest

from scripts import oxygen_napari, oxygen_whole_tree, viewer_core
from scripts.oxygen_defaults import CAPILLARY_PARAMS, NERVE_PARAMS
from scripts.oxygen_napari import (
    NOT_CONVERGED,
    PO2_BAR,
    SOURCE_BAR,
    TREE_FOLDER,
    OxygenPanel,
)
from scripts.view_netflow_napari import build_viewer
from scripts.viewer_core import MODEL_LIMIT
from tests.test_oxygen_napari import (
    LOW_CONSUMPTION,
    ROOT,
    SPACING,
    bars_and_labels,
    frame_view,
    run_and_wait,
)
from tests.test_view_netflow_napari import hand_network, wait_until

NAMES = [
    "whole tree tissue PO2 [mmHg]",
    "whole tree vessel PO2 [mmHg]",
    "whole tree territories",
    "whole tree capillary source",
    "whole tree tips",
]
BASELINE_MIN_WIDTH = 280  # pixels: the minimum width of the panel's body measured before the whole-tree group existed
RUN_OPTIONS = ["--tree", "{tree}", "--spacing", "20", "--margin", "300", "--tissue-distance", "60", "--device", "cpu"]
PANEL_FILE = "spacing_20_band_150_capillary.npz"  # what the panel's default options at 20 um are called
RTOL = {"rtol": 1e-6, "atol": 0}  # small numbers (1e-13 oxygen rates) must be compared relatively


def wide_vessels() -> netflow.Network:
    """Build two straight vessels along x, 70 um wide at (y, z) = (60, 50) and 40 um wide at (140, 120).

    They are wide enough to hold lumen cells of the 20 um grid, and the band of 60 um leaves the corners of the box
    without consumption.

    Returns:
        The network.
    """
    return hand_network(
        [[0, 60, 50], [300, 60, 50], [0, 140, 120], [300, 140, 120]], [[1, 2], [3, 4]], [70.0, 40.0], [1, 2, 3, 4],
        [0, 0, 0, 0], [40.0, 10.0, 40.0, 10.0],
    )  # fmt: skip


def write_tree(folder: Path, network: netflow.Network | None = None) -> Path:
    """Write Network.dat (the wide vessels unless given) and the default RheolParams.dat into a folder.

    Args:
        folder: The folder (created).
        network: The network to write, or None for the wide vessels.

    Returns:
        The folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (network or wide_vessels()).to_file(folder / "Network.dat")
    netflow.RheolParams().to_file(folder / "RheolParams.dat")
    return folder


def solve_into(out: Path, tree: Path, *extra: str) -> None:
    """Run the runner in this process on the tree at 20 um on the CPU (a run that does not converge exits with 1).

    Args:
        out: The OUT.npz to write.
        tree: The tree folder.
        *extra: More runner options.

    Returns:
        None.
    """
    arguments = [str(out), *(a.format(tree=tree) for a in RUN_OPTIONS), *extra]
    try:
        oxygen_whole_tree.main(arguments)
    except SystemExit as stop:
        assert stop.code == 1


def variant(source: Path, target: Path, arrays: Callable[[dict], None], summary: Callable[[dict], None]) -> Path:
    """Write a changed copy of a saved result.

    Args:
        source: The OUT.npz to start from.
        target: The OUT.npz to write (OUT.json beside it).
        arrays: Called with the dict of arrays to change them in place.
        summary: Called with the JSON dict to change it in place.

    Returns:
        target.
    """
    data = oxygen_whole_tree.load(source)
    changes = data.pop("summary")
    arrays(data)
    summary(changes)
    np.savez_compressed(target, **data)
    target.with_suffix(".json").write_text(json.dumps(changes), encoding="utf-8")
    return target


def spread(data: dict) -> None:
    """Replace the tip arrays by 40 tips with distinct random values (volume not proportional to flow).

    Args:
        data: The arrays of a capillary result, changed in place.

    Returns:
        None.
    """
    rng, n = np.random.default_rng(1), 40
    data["tip_node"] = np.resize(data["tip_node"], n)
    data["tip_flow"] = rng.uniform(0.1, 5.0, n)
    data["tip_po2_in"] = rng.uniform(60, 90, n)
    data["tip_po2_venous"] = rng.uniform(5, 45, n)
    data["tip_uptake"] = rng.uniform(1, 9, n) * 1e-13
    data["tip_volume"] = rng.uniform(1e6, 9e6, n)
    data["tip_capillaries"] = rng.uniform(1, 9, n)
    data["tip_cells"] = rng.integers(5, 50, n)
    data["piece_po2"] = rng.uniform(20, 70, len(data["piece_po2"]))  # the blood tension of every piece is distinct


def spread_summary(summary: dict) -> None:
    """Give a JSON summary distinct numbers everywhere the panel reads one, and another inlet tension.

    Args:
        summary: The JSON dict of a capillary result, changed in place.

    Returns:
        None.
    """
    summary["options"]["inlet_po2"] = 90.0
    summary["iterations"], summary["uptake"], summary["capillary_uptake"] = 7, 1.5e-6, 2.5e-6
    summary["consumption"], summary["extraction"] = 9e-6, 0.43
    summary["solute_params"]["tissparam"] = [9.9e-5, 7.7, 0.0]
    summary["capillary_params"] |= {"perfusion": 11.0, "length_density": 222.0, "shape": "balls", "sizing": "anatomy"}
    summary["warnings"] = ["first warning", "second warning"]
    for k, group in enumerate(("all", "territory", "band")):
        summary["tissue"][group] = {
            "count": 1000 * (k + 1) + 234, "volume_mm3": 5.5 * (k + 1), "mean": 11.1 + k, "median": 22.2 + k,
            "p5": 3.3 + k, "fraction_below_1": 0.01 * (k + 1), "fraction_below_10": 0.22 + 0.1 * k,
        }  # fmt: skip


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Saved results of the wide-vessel tree and variants of them.

    Args:
        tmp_path_factory: Pytest's factory of temporary folders.

    Returns:
        By name: capillary and vessels (real runs at 20 um, band 60), bad (the capillary run flagged not converged:
        this tiny tree converges for every option), spread (40 tips with distinct values, distinct summary numbers,
        inlet 90), diverged (null numbers, NaN tension), zero_flow (every tip flow 0), no_tips (a capillary file
        without tip arrays), zero_source (the capillary source is 0 everywhere).
    """
    folder = tmp_path_factory.mktemp("results")
    tree = write_tree(folder / "tree")
    paths = {name: folder / f"{name}.npz" for name in ("capillary", "vessels")}
    solve_into(paths["capillary"], tree, "--capillary", "--m0", str(LOW_CONSUMPTION))
    solve_into(paths["vessels"], tree, "--m0", str(LOW_CONSUMPTION))
    assert json.loads(paths["capillary"].with_suffix(".json").read_text())["converged"]
    source = paths["capillary"]

    def not_converged(summary: dict) -> None:
        """Clear the convergence flag and add a warning.

        Args:
            summary: The JSON dict, changed in place.

        Returns:
            None.
        """
        summary |= {"converged": False, "warnings": ["the outer iteration stalled"]}

    def diverge(data: dict) -> None:
        """Make the tension NaN everywhere and half of the venous tensions too.

        Args:
            data: The arrays, changed in place.

        Returns:
            None.
        """
        data["po2"] = np.full_like(data["po2"], np.nan)
        data["tip_po2_venous"] = np.where(np.arange(len(data["tip_po2_venous"])) % 2, np.nan, data["tip_po2_venous"])

    def null_numbers(summary: dict) -> None:
        """Write null where a diverged run leaves it.

        Args:
            summary: The JSON dict, changed in place.

        Returns:
            None.
        """
        summary |= {"converged": False, "uptake": None, "capillary_uptake": None, "extraction": None}
        summary["tissue"]["all"] = dict.fromkeys(summary["tissue"]["all"]) | {"count": 5, "volume_mm3": None}
        summary["solute_params"]["tissparam"] = [None, None, 0.0]

    def nothing(_: dict) -> None:
        """Change nothing.

        Args:
            _: The dict (unused).

        Returns:
            None.
        """

    def no_tips(data: dict) -> None:
        """Drop the tip arrays.

        Args:
            data: The arrays, changed in place.

        Returns:
            None.
        """
        for name in [name for name in data if name.startswith("tip_")]:
            del data[name]

    paths["bad"] = variant(source, folder / "bad.npz", nothing, not_converged)
    paths["spread"] = variant(source, folder / "spread.npz", spread, spread_summary)
    paths["diverged"] = variant(source, folder / "diverged.npz", diverge, null_numbers)
    paths["zero_flow"] = variant(
        source, folder / "zero_flow.npz", lambda d: d.update(tip_flow=d["tip_flow"] * 0), nothing
    )
    paths["no_tips"] = variant(source, folder / "no_tips.npz", no_tips, nothing)
    paths["zero_source"] = variant(
        source, folder / "zero_source.npz", lambda d: d.update(capillary_source=d["capillary_source"] * 0), nothing
    )
    return paths


@pytest.fixture
def make_panel(tmp_path: Path) -> Iterator[Callable[..., tuple[napari.Viewer, OxygenPanel]]]:
    """Provide a function that builds a hidden viewer on a tree folder; viewers are closed afterwards.

    Args:
        tmp_path: Pytest's temporary folder of the test.

    Returns:
        The function make(network, params, folder) -> (viewer, panel): a new tree folder of the network (the wide
        vessels by default) or the given existing one, with its RheolParams.dat given to the viewer or not.
    """
    viewers: list[napari.Viewer] = []

    def make(
        network: netflow.Network | None = None, params: bool = True, folder: Path | None = None
    ) -> tuple[napari.Viewer, OxygenPanel]:
        """Build the viewer of a tree folder and return it and its Oxygen panel (20 um).

        Args:
            network: The network of a new folder (the wide vessels by default).
            params: Whether the viewer is given the folder's RheolParams.dat.
            folder: An existing tree folder to use instead of a new one.

        Returns:
            The viewer and its Oxygen panel.
        """
        tree = folder or write_tree(tmp_path / f"tree{len(viewers)}", network)
        params_file = tree / "RheolParams.dat" if params else None
        viewer, _ = build_viewer([], [], tree / "Network.dat", params_file, "direct", show=False)
        viewers.append(viewer)
        panel = viewer.window.dock_widgets["Oxygen"]
        panel.tree_spacing.setValue(SPACING)
        panel.tree_device.setCurrentText("cpu")  # the default is the GPU where usable: runs must not depend on it
        return viewer, panel

    yield make
    for viewer in viewers:
        viewer.close()


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tree folder whose whole_tree_results holds the result of the panel's own Run button at the default options.

    Args:
        tmp_path_factory: Pytest's factory of temporary folders.

    Returns:
        The folder (tests copy it before changing anything).
    """
    folder = write_tree(tmp_path_factory.mktemp("ran") / "tree")
    viewer, _ = build_viewer([], [], folder / "Network.dat", folder / "RheolParams.dat", "direct", show=False)
    panel = viewer.window.dock_widgets["Oxygen"]
    panel.tree_spacing.setValue(SPACING)
    panel.tree_device.setCurrentText("cpu")  # the default is the GPU where usable
    panel.tree_run_button.click()
    wait_until(lambda: panel.tree_job.process is None, timeout=180.0)
    assert (folder / TREE_FOLDER / PANEL_FILE).is_file(), panel.tree_status.text()
    viewer.close()
    return folder


@pytest.fixture
def copy_of_ran(ran: Path, tmp_path: Path) -> Path:
    """Copy the tree folder with its saved result (file times kept, so the result stays newer than the tree files).

    Args:
        ran: The folder of the `ran` fixture.
        tmp_path: Pytest's temporary folder of the test.

    Returns:
        The copy.
    """
    return Path(shutil.copytree(ran, tmp_path / "copy"))


def fingerprint(folder: Path) -> dict[str, str]:
    """Hash the files of a folder tree.

    Args:
        folder: The folder.

    Returns:
        The SHA-256 of every file by relative path.
    """
    return {
        str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(folder.rglob("*"))
        if f.is_file()
    }


def test_loading_a_result_shows_the_layers_with_names_shapes_and_values(make_panel, results) -> None:
    """Five layers with the prefix, the grid's shape in (z, y, x), the values of consuming cells, the limits.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["capillary"])
    expected = oxygen_whole_tree.load(results["capillary"])
    assert panel.tree_status.text() == "" and [layer.name for layer in panel.tree_layers] == NAMES
    assert all(layer in viewer.layers for layer in panel.tree_layers)
    assert [layer.visible for layer in panel.tree_layers] == [True, True, False, False, False]
    tissue, vessels, labels, source, tips = panel.tree_layers
    h, origin = expected["spacing"], expected["origin"]
    shape = expected["po2"].shape[::-1]
    assert tissue.data.shape == labels.data.shape == source.data.shape == shape and tissue.data.dtype == np.float32
    for layer in (tissue, labels, source):  # all three volumes sit on the same cell centers
        assert np.allclose(layer.scale, h, rtol=1e-12, atol=0) and np.allclose(layer.translate, origin[::-1] + h / 2)
        assert tuple(layer.units) == ("um",) * 3
    masked = np.where(expected["tissue"], expected["po2"], np.nan).transpose(2, 1, 0)
    assert np.array_equal(tissue.data, masked, equal_nan=True)
    assert np.isnan(tissue.data[expected["lumen"].transpose(2, 1, 0)]).all() and np.isfinite(tissue.data).any()
    assert (
        tuple(tissue.contrast_limits)
        == (0.0, 75.0)
        == tuple(vessels.contrast_limits)
        == tuple(tips.face_contrast_limits)
    )
    assert tissue.metadata["colorbar"] == vessels.metadata["colorbar"] == tips.metadata["colorbar"] == PO2_BAR
    assert tissue.metadata["inlet"] == vessels.metadata["inlet"] == tips.metadata["inlet"] == 75.0
    assert tissue.projection_mode.value == "none" and tissue.rendering == "mip"
    assert np.array_equal(labels.data, (expected["territory"] + 1).transpose(2, 1, 0)) and labels.data.min() == 0
    assert labels.data.max() == len(expected["tip_node"]) > 0
    limits = tuple(source.contrast_limits)
    assert limits[0] == -limits[1] < 0 and source.colormap.name == "RdBu" and source.metadata["colorbar"] == SOURCE_BAR
    finite = np.isfinite(source.data)
    assert np.array_equal(finite, (expected["territory"] >= 0).transpose(2, 1, 0))
    np.testing.assert_allclose(source.data[finite], expected["capillary_source"].transpose(2, 1, 0)[finite], **RTOL)


def test_cells_beyond_the_band_are_transparent(make_panel, results) -> None:
    """Cells outside the band and outside the lumen hold the conductor's value in the file but are NaN in the layer.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["vessels"])  # with capillaries the territories add consuming cells, so no capillaries
    data = oxygen_whole_tree.load(results["vessels"])
    beyond = ~data["tissue"] & ~data["lumen"]
    assert beyond.any() and np.isfinite(data["po2"][beyond]).all()
    assert np.isnan(panel.tree_layers[0].data[beyond.transpose(2, 1, 0)]).all()
    assert np.isfinite(panel.tree_layers[0].data[data["tissue"].transpose(2, 1, 0)]).all()


def test_a_known_cell_lands_on_its_world_position_and_the_lumen_on_the_vessel_layer(make_panel, results) -> None:
    """The world position of every cell is origin + (index + 0.5) * spacing, in (z, y, x) like the vessel tubes.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["capillary"])
    data = oxygen_whole_tree.load(results["capillary"])
    tissue, vessels = panel.tree_layers[:2]
    h, origin = data["spacing"], data["origin"]
    cell = np.argwhere(data["tissue"] & np.isfinite(data["po2"]))[17]  # (i, j, k): x, y, z
    world = tissue.data_to_world(cell[::-1])
    assert np.allclose(world, (origin + (cell + 0.5) * h)[::-1], atol=1e-6)
    assert tissue.data[tuple(cell[::-1])] == data["po2"][tuple(cell)]
    near = np.abs((np.arange(data["po2"].shape[1]) + 0.5) * h + origin[1] - 60.0) < 40  # y of the 70 um vessel
    lumen = np.argwhere(data["lumen"] & near[None, :, None])
    assert len(lumen) > 5  # cells of the 70 um vessel along x at (y, z) = (60, 50)
    z, y = np.array([tissue.data_to_world(c[::-1]) for c in lumen])[:, :2].T
    assert np.isnan(tissue.data[tuple(lumen.T[::-1])]).all()
    assert (np.hypot(z - 50.0, y - 60.0) <= 35.0 + h).all()  # on the vessel of the vessel layer, not on a mirrored one
    tubes = vessels.data[0].reshape(-1, 16, 3)
    assert np.hypot(tubes[..., 0].mean(axis=1) - 50.0, tubes[..., 1].mean(axis=1) - 60.0).min() < 1e-6


def test_the_big_arrays_are_viewed_not_copied(make_panel, results, monkeypatch) -> None:
    """Tissue PO2 and territories view the loaded arrays with the axes reversed (no transposed copy is made).

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    _, panel = make_panel()
    loaded = []
    load = oxygen_whole_tree.load
    monkeypatch.setattr(oxygen_whole_tree, "load", lambda path: loaded.append(load(path)) or loaded[-1])
    panel.open_result(results["capillary"])
    tissue, labels = panel.tree_layers[0], panel.tree_layers[2]
    assert np.shares_memory(tissue.data, loaded[0]["po2"]) and np.shares_memory(labels.data, loaded[0]["territory"])
    assert tissue.data.dtype == np.float32 and labels.data.dtype == np.int32


def test_vessels_are_colored_by_the_blood_po2_of_their_pieces_in_order(make_panel, results) -> None:
    """Each tube's end values are the piece's value averaged with its neighbor along the segment (segment ends: own).

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["spread"])
    data = oxygen_whole_tree.load(results["spread"])
    vessels = panel.tree_layers[1]
    values = vessels.vertex_values.reshape(-1, 16)
    assert len(values) == len(data["piece_po2"]) and np.allclose(values[:, :8], values[:, :1])
    vertices = vessels.data[0].reshape(-1, 16, 3)
    radius = np.linalg.norm(vertices[:, 0] - vertices[:, :8].mean(axis=1), axis=1)
    assert np.allclose(np.unique(np.round(radius, 3)), [20.0, 35.0])
    middle = (vertices[:, :8].mean(axis=1) + vertices[:, 8:].mean(axis=1)) / 2  # (z, y, x) of each tube's center
    position, pv, segment = data["piece_position"], data["piece_po2"], data["piece_segment"]
    assert len(np.unique(np.round(pv, 6))) == len(pv)  # every piece has its own value, so the order matters
    tube = 0
    for s in np.unique(segment):  # tubes are ordered by segment, then along it (x grows along both vessels)
        mine = np.flatnonzero(segment == s)
        order = mine[np.argsort(position[mine, 0])]
        count = len(order)
        assert np.allclose(middle[tube : tube + count, 2], position[order, 0])
        ahead, behind = np.roll(pv[order], -1), np.roll(pv[order], 1)
        first = np.where(np.arange(count) > 0, (pv[order] + behind) / 2, pv[order])
        last = np.where(np.arange(count) < count - 1, (pv[order] + ahead) / 2, pv[order])
        np.testing.assert_allclose(values[tube : tube + count, 0], first, **RTOL)
        np.testing.assert_allclose(values[tube : tube + count, 8], last, **RTOL)
        tube += count
    assert tube == len(values)


def test_the_tips_carry_their_values_and_sit_on_their_nodes(make_panel, results) -> None:
    """Points at the tip nodes, colored by venous PO2 (not entering), sized by tip flow, with all six values.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["spread"])
    data = oxygen_whole_tree.load(results["spread"])
    tips = panel.tree_layers[4]
    assert np.allclose(tips.data, panel.flow.network.cnode[data["tip_node"]][:, ::-1])
    features = tips.features
    assert list(features.columns) == [
        "tip flow [nl/min]", "entering PO2 [mmHg]", "venous PO2 [mmHg]", "uptake [cm3 O2/s]",
        "territory volume [mm3]", "territory cells",
    ]  # fmt: skip
    np.testing.assert_allclose(features["tip flow [nl/min]"], data["tip_flow"], **RTOL)
    np.testing.assert_allclose(features["entering PO2 [mmHg]"], data["tip_po2_in"], **RTOL)
    np.testing.assert_allclose(features["venous PO2 [mmHg]"], data["tip_po2_venous"], **RTOL)
    np.testing.assert_allclose(features["uptake [cm3 O2/s]"], data["tip_uptake"], **RTOL)
    np.testing.assert_allclose(features["territory volume [mm3]"], data["tip_volume"] * 1e-9, **RTOL)
    assert np.array_equal(features["territory cells"], data["tip_cells"])
    assert tips.face_color_mode == "colormap" and tuple(tips.face_contrast_limits) == (0.0, 90.0)
    colors = oxygen_napari.COLORMAP.map(
        np.clip(data["tip_po2_venous"] / 90.0, 0, 1)
    )  # by venous tension, over the result's own inlet
    np.testing.assert_allclose(tips.face_color, colors, atol=1e-6)
    box = np.array(oxygen_whole_tree.load(results["spread"])["summary"]["box"]["high"]) - data["origin"]
    expected = 0.015 * box.max() * np.maximum(np.sqrt(data["tip_flow"] / data["tip_flow"].max()), 0.1)
    np.testing.assert_allclose(np.asarray(tips.size).reshape(len(expected), -1)[:, 0], expected, rtol=1e-6)


def test_the_limits_come_from_the_results_own_inlet_tension(make_panel, results) -> None:
    """A result made with inlet 90 gets the range 0 to 90 on every layer that shares the whole-tree bar.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["spread"])
    tissue, vessels, _, _, tips = panel.tree_layers
    assert (
        tuple(tissue.contrast_limits)
        == tuple(vessels.contrast_limits)
        == tuple(tips.face_contrast_limits)
        == (0.0, 90.0)
    )


def test_a_run_without_capillaries_shows_only_tissue_and_vessels(make_panel, results) -> None:
    """The capillary layers and the tips exist only for a capillary run; reloading swaps one kind for the other.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["capillary"])
    viewer.layers.selection = {panel.tree_layers[4]}
    panel.open_result(results["vessels"])
    assert [layer.name for layer in panel.tree_layers] == NAMES[:2]
    assert [layer.name for layer in viewer.layers].count(NAMES[4]) == 0
    assert len(viewer.layers.selection) <= 1 and "venous PO2" not in panel.tree_summary.text()
    assert panel.tree_summary.text().endswith(MODEL_LIMIT)


def test_reloading_replaces_the_layers_in_place_and_keeps_visibility(make_panel, results) -> None:
    """No duplicates, the order among the user's layers stays, a hidden layer stays hidden, old volumes are emptied.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["capillary"])
    first = list(panel.tree_layers)
    viewer.layers.insert(
        viewer.layers.index(viewer.layers[NAMES[1]]), napari.layers.Points(np.zeros((1, 3)), name="mine")
    )
    first[1].visible = False
    first[4].visible = True
    order = [layer.name for layer in viewer.layers]
    panel.open_result(results["capillary"])
    assert all(layer not in viewer.layers for layer in first)
    assert first[0].data.size == first[2].data.size == first[3].data.size == 1  # napari keeps removed layers alive
    assert [layer.name for layer in viewer.layers] == order
    assert [layer.visible for layer in panel.tree_layers] == [True, False, False, False, True]
    assert panel.tree_status.text() == "" and panel.tree_summary.text().startswith("capillary.npz\nconverged after")


def test_hidden_layers_are_inserted_hidden_and_a_removed_layer_is_emptied(make_panel, results, monkeypatch) -> None:
    """The volumes meant to be hidden never are visible (they would be sliced); removing a layer by hand empties it.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    seen = []
    insert = viewer.layers.insert
    monkeypatch.setattr(
        viewer.layers, "insert", lambda index, layer: seen.append((layer.name, layer.visible)) or insert(index, layer)
    )
    panel.open_result(results["capillary"])
    assert seen == [(name, name in NAMES[:2]) for name in NAMES]
    removed = panel.tree_layers[2]
    del viewer.layers[NAMES[2]]
    assert removed.data.size == 1
    others = [panel.tree_layers[0], panel.tree_layers[3]]  # the tissue and source volumes are untouched
    assert all(layer.data.size > 1 for layer in others)


def test_a_non_converged_result_is_flagged_everywhere(make_panel, results) -> None:
    """Names, the layers' flag, the corner text, the summary's first line and its style say NOT CONVERGED.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["bad"])
    assert [layer.name for layer in panel.tree_layers] == [name + NOT_CONVERGED for name in NAMES]
    flagged = [layer for layer in panel.tree_layers if "not_converged" in layer.metadata]
    assert len(flagged) == 4 and all(layer.metadata["not_converged"] for layer in flagged)  # all but the labels
    assert viewer.canvas.overlays.text.text.splitlines()[-1] == "OXYGEN NOT CONVERGED"
    text = panel.tree_summary.text()
    assert text.splitlines()[1].startswith("NOT CONVERGED after") and "do not interpret" in text
    assert "e67e22" in panel.tree_summary.styleSheet() and "bold" in panel.tree_summary.styleSheet()
    panel.open_result(results["capillary"])
    assert [layer.name for layer in panel.tree_layers] == NAMES and panel.tree_summary.styleSheet() == ""
    assert "NOT CONVERGED" not in viewer.canvas.overlays.text.text


def test_a_diverged_result_with_null_numbers_is_shown_with_na(make_panel, results) -> None:
    """Null totals and statistics read n/a, NaN tensions and tip values are drawn as nothing, nothing raises.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["diverged"])
    assert panel.tree_status.text() == "" and [layer.name for layer in panel.tree_layers] == [
        n + NOT_CONVERGED for n in NAMES
    ]
    text = panel.tree_summary.text()
    assert text.splitlines()[1].startswith("NOT CONVERGED after")
    assert "oxygen uptake by the vessels n/a cm3 O2/s, by the capillaries n/a cm3 O2/s" in text
    assert "extraction n/a %" in text and "consuming volume n/a mm3 (5 cells)" in text
    assert "tissue: mean n/a, median n/a mmHg, n/a % below 10 mmHg" in text and "maximum consumption n/a" in text
    assert np.isnan(panel.tree_layers[0].data).all() and viewer.canvas.overlays.text.text.splitlines()[-1].startswith(
        "OXYGEN"
    )


def test_zero_tip_flows_and_a_file_without_tip_arrays_give_clear_messages(make_panel, results) -> None:
    """All tip flows zero: shown without tips and says so; a capillary file lacking its tip arrays is refused by name.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["zero_flow"])
    assert panel.tree_status.text() == "" and [layer.name for layer in panel.tree_layers] == NAMES[:4]
    assert "no tip carries flow: there is no tips layer" in panel.tree_summary.text()
    shown, names = list(panel.tree_layers), [layer.name for layer in viewer.layers]
    panel.open_result(results["no_tips"])
    message = panel.tree_status.text()
    assert (
        message.startswith("no_tips.npz cannot be shown: the file lacks tip_node")
        and "e74c3c" in panel.tree_status.styleSheet()
    )
    assert "Error" not in message and panel.tree_layers == shown and [layer.name for layer in viewer.layers] == names


def test_the_source_limits_survive_a_source_without_a_value_above_zero(make_panel, results) -> None:
    """An all-zero capillary source (nothing to scale by) gets the range -1 to 1 instead of an empty range.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["zero_source"])
    assert tuple(panel.tree_layers[3].contrast_limits) == (-1.0, 1.0)


def test_a_result_of_another_tree_is_refused_and_changes_nothing(make_panel, results) -> None:
    """Other diameters, another number of segments or a shifted copy: a clear red message, the shown result stays.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(results["capillary"])
    shown, text = list(panel.tree_layers), panel.tree_summary.text()
    names = [layer.name for layer in viewer.layers]
    nodes = [[0, 60, 50], [300, 60, 50], [0, 140, 120], [300, 140, 120]]
    other = hand_network(nodes, [[1, 2], [3, 4]], [70.0, 45.0], [1, 2, 3, 4], [0] * 4, [40.0, 10.0, 40.0, 10.0])
    longer = hand_network(
        [*nodes, [0, 0, 0], [300, 0, 0]], [[1, 2], [3, 4], [5, 6]], [70.0, 40.0, 40.0], [1, 2, 3, 4, 5, 6], [0] * 6,
        [40.0, 10.0] * 3,
    )  # fmt: skip
    moved = hand_network(
        [[x + 50, y, z] for x, y, z in nodes],
        [[1, 2], [3, 4]],
        [70.0, 40.0],
        [1, 2, 3, 4],
        [0] * 4,
        [40.0, 10.0, 40.0, 10.0],
    )
    reasons = (
        (other, "segment diameters differ"),
        (longer, "2 segments in the file, 3 in this"),
        (moved, "do not lie where"),
    )
    for network, reason in reasons:
        viewer2, panel2 = make_panel(network)
        panel2.open_result(results["capillary"])
        message = panel2.tree_status.text()
        assert panel2.tree_layers == [] and "belongs to another tree" in message and reason in message
        assert "e74c3c" in panel2.tree_status.styleSheet() and panel2.tree_summary.text() == ""
        assert not any(layer.name.startswith("whole tree") for layer in viewer2.layers)
    panel.open_result(results["capillary"].with_name("missing.npz"))  # an unreadable file leaves the shown result too
    assert "cannot be shown" in panel.tree_status.text() and panel.tree_layers == shown
    assert [layer.name for layer in viewer.layers] == names and panel.tree_summary.text() == text


def test_the_summary_numbers_equal_the_json_and_name_the_parameters(make_panel, results) -> None:
    """Every number of a result with distinct values appears as the panel formats it, with the parameters used.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["spread"])
    data = oxygen_whole_tree.load(results["spread"])
    text = panel.tree_summary.text()
    p5, p50, p95 = np.percentile(data["tip_po2_venous"], [5, 50, 95])
    for line in (
        "spread.npz",
        "converged after 7 iterations",
        "grid spacing 20 um; cells within 60 um of a vessel consume",
        "inlet PO2 90 mmHg, maximum consumption 9.9e-05 cm3 O2/cm3/s, Michaelis constant 7.7 mmHg",
        "capillaries: perfusion 11 ml/100 ml/min, length density 222 mm/mm3, shape balls, sizing anatomy",
        "consuming volume 5.5 mm3 (1,234 cells)",
        "extraction 43.0 % of the inflowing oxygen",
        "oxygen uptake by the vessels 1.5e-06 cm3 O2/s, by the capillaries 2.5e-06 cm3 O2/s",
        "tissue: mean 11.1, median 22.2 mmHg, 22.0 % below 10 mmHg",
        "territory cells: mean 12.1, median 23.2 mmHg, 32.0 % below 10 mmHg",
        "band cells outside territories: mean 13.1, median 24.2 mmHg, 42.0 % below 10 mmHg",
        f"venous PO2 of 40 tips: 5th percentile {p5:.1f}, median {p50:.1f}, 95th {p95:.1f} mmHg",
        "2 solver warning(s):",
        "- first warning",
        "- second warning",
        MODEL_LIMIT,
    ):
        assert line in text.splitlines(), line
    assert text.splitlines()[-1] == (
        "Territory values are fed by fresh tip blood in every cell: "
        "hypoxia inside a territory cannot appear in this model."
    )


def test_a_vessels_only_summary_has_no_capillary_lines(make_panel, results) -> None:
    """The capillary parameters and the venous line appear only with capillaries.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["vessels"])
    text = panel.tree_summary.text()
    assert "capillaries: perfusion" not in text and "venous PO2" not in text and "inlet PO2 75 mmHg" in text


def box_and_tree(
    make_panel: Callable[..., tuple[napari.Viewer, OxygenPanel]], results: dict[str, Path], box_inlet: float
) -> tuple[napari.Viewer, OxygenPanel, list[napari.layers.Layer]]:
    """Show a box result at the given inlet and then the capillary tree result (inlet 75).

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.
        box_inlet: Inlet PO2 of the box solve, mmHg.

    Returns:
        (viewer, panel, the five PO2 layers: box tissue, box vessels, tree tissue, tree vessels, tree tips).
    """
    viewer, panel = make_panel()
    frame_view(viewer)
    panel.device.setCurrentText("cpu")
    panel.consumption.setValue(LOW_CONSUMPTION)
    panel.spacing.setValue(SPACING)
    panel.inlet.setValue(box_inlet)
    run_and_wait(panel)
    panel.open_result(results["capillary"])
    tree_tissue, tree_vessel, _, _, tips = panel.tree_layers
    return viewer, panel, [*panel.layers[:2], tree_tissue, tree_vessel, tips]


def po2_limits(layer: napari.layers.Layer) -> tuple[float, float]:
    """Read the colour limits of a PO2 layer, whatever its type.

    Args:
        layer: Image, Surface or Points layer.

    Returns:
        (low, high) in mmHg.
    """
    return tuple(layer.face_contrast_limits if isinstance(layer, napari.layers.Points) else layer.contrast_limits)


def test_all_po2_layers_share_one_colorbar_and_the_highest_inlet(make_panel, results) -> None:
    """Box inlet 100 next to a tree result at 75: all five layers 0-100, one bar drawn by the first visible layer,
    limits following the set of layers (removal, a higher tree inlet) but not the visibility.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, panel, group = box_and_tree(make_panel, results, 100.0)
    source = panel.tree_layers[3]
    assert [layer.metadata["inlet"] for layer in group] == [100.0, 100.0, 75.0, 75.0, 75.0]
    assert [po2_limits(layer) for layer in group] == [(0.0, 100.0)] * 5
    group[4].visible = True
    for first in range(len(group)):
        for index, layer in enumerate(group):
            layer.visible = index >= first
        drawn, lines = bars_and_labels(viewer)
        assert drawn == lines and drawn.count(PO2_BAR) == 1  # the flow layer's own bar may be there too
        assert [oxygen_napari.colorbar_of(layer).visible for layer in group] == [i == first for i in range(5)]
    for layer in group:
        layer.visible = False
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and PO2_BAR not in drawn
    assert not any(oxygen_napari.colorbar_of(layer).visible for layer in group)
    for layer in group:
        layer.visible = True
    source.visible = True  # its own bar next to the shared one
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and SOURCE_BAR in drawn and drawn.count(PO2_BAR) == 1
    source.visible = False

    group[2].contrast_limits = (5.0, 60.0)  # a hand-set contrast survives hiding and showing
    for layer in (group[2], group[0]):
        layer.visible = False
        layer.visible = True
    assert po2_limits(group[2]) == (5.0, 60.0) and po2_limits(group[0]) == (0.0, 100.0)

    group[0].visible = group[1].visible = False  # hidden layers still count: the box keeps the limits at 100
    viewer.layers.remove(group[4])
    assert [po2_limits(layer) for layer in group[:4]] == [(0.0, 100.0)] * 4

    viewer.layers.remove(group[0])
    viewer.layers.remove(group[1])
    assert [po2_limits(layer) for layer in group[2:4]] == [(0.0, 75.0)] * 2
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and drawn.count(PO2_BAR) == 1


def test_a_tree_result_with_a_higher_inlet_raises_the_box_limits(make_panel, results) -> None:
    """Box inlet 50 and a tree result at 75: all five layers 0-75; removing the tree layers returns the box to 0-50.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    viewer, _, group = box_and_tree(make_panel, results, 50.0)
    assert [layer.metadata["inlet"] for layer in group] == [50.0, 50.0, 75.0, 75.0, 75.0]
    assert [po2_limits(layer) for layer in group] == [(0.0, 75.0)] * 5
    for layer in group[2:]:
        viewer.layers.remove(layer)
    assert [po2_limits(layer) for layer in group[:2]] == [(0.0, 50.0)] * 2


def test_a_box_rerun_moves_the_limits_of_the_tree_layers(make_panel, results) -> None:
    """With a tree result at 75 shown, a box re-run at 100 raises the tree layers to 100; one at 40 lowers all to 75.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel, _ = box_and_tree(make_panel, results, 50.0)
    for inlet, high in ((100.0, 100.0), (40.0, 75.0)):
        panel.inlet.setValue(inlet)
        run_and_wait(panel)
        group = panel.po2_layers()
        assert len(group) == 5 and [layer.metadata["inlet"] for layer in panel.layers[:2]] == [inlet, inlet]
        assert [po2_limits(layer) for layer in group] == [(0.0, high)] * 5


def test_a_failed_box_swap_leaves_the_viewer_and_limits_as_before(make_panel, results, monkeypatch) -> None:
    """A box re-run at 50 whose swap fails after the old layers were removed restores box 0-100, tree 0-100, one bar.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.
        monkeypatch: Fixture patching the viewer's layer list.

    Returns:
        None.
    """
    viewer, panel, group = box_and_tree(make_panel, results, 100.0)
    remove = viewer.layers.remove
    calls: list[object] = []

    def failing_remove(layer: object) -> None:
        calls.append(layer)
        if len(calls) == 3:  # the first two removals took the old box layers out
            raise RuntimeError("boom")
        remove(layer)

    monkeypatch.setattr(viewer.layers, "remove", failing_remove)
    panel.inlet.setValue(50.0)
    run_and_wait(panel)
    monkeypatch.undo()
    assert "boom" in panel.status.text() and len(calls) >= 3 and not panel.swapping  # the rollback removes more
    restored = panel.po2_layers()
    assert [layer.name for layer in restored] == [layer.name for layer in group]
    assert all(layer in viewer.layers for layer in restored)
    assert [layer.metadata["inlet"] for layer in restored] == [100.0, 100.0, 75.0, 75.0, 75.0]
    assert [po2_limits(layer) for layer in restored] == [(0.0, 100.0)] * 5
    drawn, lines = bars_and_labels(viewer)
    assert drawn == lines and drawn.count(PO2_BAR) == 1


def test_the_panel_keeps_its_minimum_width(make_panel, results) -> None:
    """The new widgets and a long summary do not force a wider panel than before the group existed.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    body = panel.widget()
    assert body.minimumSizeHint().width() <= BASELINE_MIN_WIDTH
    before = panel.minimumSizeHint()
    panel.open_result(results["spread"])
    assert not panel.tree_summary.isHidden() and panel.minimumSizeHint() == before
    assert body.minimumSizeHint().width() <= BASELINE_MIN_WIDTH
    assert body.layout().hasHeightForWidth() and panel.horizontalScrollBarPolicy().name == "ScrollBarAlwaysOff"


def test_the_device_choice_offers_the_gpu_only_when_the_grid_solver_can_use_it(make_panel, monkeypatch) -> None:
    """Without cupy and a device the combo holds the CPU only and the note says so with the measured time.

    Args:
        make_panel: Fixture building viewers.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    for gpu in (False, True):
        monkeypatch.setattr(oxygen_napari, "grid_solver_has_gpu", lambda gpu=gpu: gpu)
        _, panel = make_panel()
        items = [panel.tree_device.itemText(i) for i in range(panel.tree_device.count())]
        assert items == (["gpu", "cpu"] if gpu else ["cpu"])
        fresh = oxygen_napari.OxygenPanel(panel.viewer, panel.flow)  # make_panel selects the CPU for its runs
        assert fresh.tree_device.currentText() == items[0]  # the GPU is the default where there is one
        fresh.deleteLater()
        assert ("No GPU for the grid solver" in panel.tree_note.text()) is not gpu
        if not gpu:
            assert oxygen_napari.CPU_TIME in panel.tree_note.text() and "about" in oxygen_napari.CPU_TIME


def test_the_gpu_check_runs_in_another_process(monkeypatch) -> None:
    """The check asks a throwaway process (exit code 0 means a device), caches the answer and fails closed.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    calls = []
    outcome = {"code": 0}

    def fake(command: list[str], **options: object) -> subprocess.CompletedProcess:
        """Record the command and answer with the planted exit code, or fail.

        Args:
            command: The command line.
            **options: The subprocess options (unused).

        Returns:
            The finished process.

        Raises:
            OSError: When the planted exit code is None.
        """
        calls.append(command)
        if outcome["code"] is None:
            raise OSError("no process")
        return subprocess.CompletedProcess(command, outcome["code"])

    monkeypatch.setattr(viewer_core.subprocess, "run", fake)
    for code, expected in ((0, True), (1, False), (None, False)):
        outcome["code"] = code
        oxygen_napari.grid_solver_has_gpu.cache_clear()
        assert oxygen_napari.grid_solver_has_gpu() is expected
        assert oxygen_napari.grid_solver_has_gpu() is expected and len(calls) == 1  # cached
        calls.clear()
    oxygen_napari.grid_solver_has_gpu.cache_clear()


def test_the_options_name_the_result_file_and_the_panel_runs_them(make_panel, monkeypatch) -> None:
    """The file name follows spacing, band and capillaries, and the run command carries exactly those options.

    Args:
        make_panel: Fixture building viewers.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    monkeypatch.setattr(oxygen_napari, "grid_solver_has_gpu", lambda: True)
    _, panel = make_panel()
    folder = panel.tree / TREE_FOLDER
    assert panel.tree_path() == folder / PANEL_FILE
    panel.tree_spacing.setValue(25.0)
    panel.band.setValue(80.0)
    panel.capillaries.setChecked(False)
    panel.tree_device.setCurrentText("gpu")
    assert panel.tree_path() == folder / "spacing_25_band_80_vessels.npz"
    commands = []
    monkeypatch.setattr(panel.tree_job, "start", lambda kind, argv: commands.append((kind, argv)) or False)
    panel.tree_run_button.click()
    ((kind, argv),) = commands

    def option(name: str) -> str:
        """Return the value that follows an option in the command.

        Args:
            name: The option, for example "--spacing".

        Returns:
            The value.
        """
        return argv[argv.index(name) + 1]

    assert kind == "whole_tree" and Path(argv[0]).name == "spacing_25_band_80_vessels.npz"
    assert Path(argv[0]).parent.parent == folder and Path(argv[0]).parent.name.startswith(".running_")
    assert (option("--spacing"), option("--tissue-distance"), option("--device")) == ("25", "80", "gpu")
    assert option("--tree") == str(panel.tree) and "--capillary" not in argv
    assert (option("--margin"), option("--inlet-po2")) == ("100", "75")
    panel.discard_staging()
    panel.capillaries.setChecked(True)
    panel.tree_device.setCurrentText("cpu")
    panel.tree_run_button.click()
    assert "--capillary" in commands[-1][1] and commands[-1][1][commands[-1][1].index("--device") + 1] == "cpu"
    panel.discard_staging()


def test_run_whole_tree_runs_in_a_child_process_and_the_json_holds_the_options(make_panel) -> None:
    """The button starts the runner in another process, shows the time, then the layers; the JSON shows what ran.

    Args:
        make_panel: Fixture building viewers.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.band.setValue(90.0)
    panel.capillaries.setChecked(False)
    assert panel.tree_run_button.text() == "Run whole tree" and panel.tree_run_button.isEnabled()
    panel.tree_run_button.click()
    process, folder = panel.tree_job.process, panel.tree_job.folder
    assert process.poll() is None and process.pid != os.getpid() and folder.is_dir()
    assert (
        panel.tree_run_button.text() == "Cancel" and not panel.tree_spacing.isEnabled() and not panel.band.isEnabled()
    )
    assert re.fullmatch(r"Running whole tree\.\.\. \d+ s", panel.tree_status.text())
    wait_until(lambda: panel.tree_job.process is None, timeout=180.0)
    out = panel.tree / TREE_FOLDER / "spacing_20_band_90_vessels.npz"
    assert out.is_file() and out.with_suffix(".json").is_file() and not folder.exists()
    assert not list(out.parent.glob(".running_*"))  # the staging folder is gone
    assert panel.tree_status.text() == "" and panel.tree_layers[0].name.startswith(NAMES[0])
    assert all(layer in viewer.layers for layer in panel.tree_layers)
    summary = json.loads(out.with_suffix(".json").read_text())
    options = summary["options"]
    assert (options["spacing"], options["tissue_distance"], options["capillary"], options["device"]) == (
        20.0,
        90.0,
        False,
        "cpu",
    )
    assert (options["margin"], options["inlet_po2"]) == (100.0, 75.0) and summary["capillary_params"] is None
    assert f"after {summary['iterations']} iterations" in panel.tree_summary.text()
    assert panel.tree_run_button.text() == "Show saved result" and panel.tree_spacing.isEnabled()


def test_a_saved_result_is_shown_without_a_run_and_recompute_runs(make_panel, copy_of_ran) -> None:
    """The saved result of the panel's own run is offered; Recompute starts a process and replaces the files.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.

    Returns:
        None.
    """
    _, panel = make_panel(folder=copy_of_ran)
    out = panel.tree / TREE_FOLDER / PANEL_FILE
    assert panel.tree_run_button.text() == "Show saved result" and not panel.recompute_button.isHidden()
    assert "exists" in panel.tree_note.text() and "NOT CONVERGE" not in panel.tree_note.text()
    panel.tree_run_button.click()
    assert panel.tree_job.process is None and [layer.name for layer in panel.tree_layers] == NAMES
    before = out.stat().st_mtime_ns
    panel.recompute_button.click()
    assert panel.tree_job.process is not None and panel.tree_run_button.text() == "Cancel"
    wait_until(lambda: panel.tree_job.process is None, timeout=180.0)
    assert out.stat().st_mtime_ns > before and panel.tree_status.text() == ""
    assert not list(out.parent.glob(".running_*"))


@pytest.mark.parametrize(
    "change",
    ["band", "margin", "inlet", "m0", "float32", "advected", "territories_from", "tree_params", "capillary_params",
     "capillary_flag"],
)  # fmt: skip
def test_a_saved_result_with_other_options_or_parameters_is_not_reused(make_panel, copy_of_ran, change) -> None:
    """Any difference of the options or parameters in the JSON makes the button say Run and the note say why.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.
        change: What to change in the JSON of the saved result.

    Returns:
        None.
    """
    js = copy_of_ran / TREE_FOLDER / PANEL_FILE.replace(".npz", ".json")
    summary = json.loads(js.read_text())
    edits = {
        "band": lambda: summary["options"].update(tissue_distance=100.0),
        "margin": lambda: summary["options"].update(margin=50.0),
        "inlet": lambda: summary["options"].update(inlet_po2=80.0),
        "m0": lambda: summary["options"].update(m0=0.1),
        "float32": lambda: summary["options"].update(float32=True),
        "advected": lambda: summary["options"].update(advected=True),
        "territories_from": lambda: summary["options"].update(territories_from="reference.npz"),
        "tree_params": lambda: summary["solute_params"].update(p50=40.0),
        "capillary_params": lambda: summary["capillary_params"].update(perfusion=7.0),
        "capillary_flag": lambda: summary.update(capillary_params=None),
    }
    edits[change]()
    js.write_text(json.dumps(summary), encoding="utf-8")
    _, panel = make_panel(folder=copy_of_ran)
    assert panel.saved_result() == (None, "parameters")
    assert panel.tree_run_button.text() == "Run whole tree" and panel.recompute_button.isHidden()
    assert "other options or parameters" in panel.tree_note.text()


def test_the_defaults_of_oxygen_defaults_are_what_a_saved_result_must_match(
    make_panel, copy_of_ran, monkeypatch
) -> None:
    """Changing the project's oxygen parameters after a run makes the saved result stale.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    _, panel = make_panel(folder=copy_of_ran)
    assert panel.saved_result()[0] is not None
    monkeypatch.setattr(oxygen_napari, "NERVE_PARAMS", dataclasses.replace(NERVE_PARAMS, tissparam=(1e-4, 10.5, 0.0)))
    assert panel.saved_result() == (None, "parameters")
    monkeypatch.setattr(oxygen_napari, "NERVE_PARAMS", NERVE_PARAMS)
    monkeypatch.setattr(oxygen_napari, "CAPILLARY_PARAMS", dataclasses.replace(CAPILLARY_PARAMS, length_density=100.0))
    assert panel.saved_result() == (None, "parameters")


def test_a_saved_result_older_than_the_tree_files_is_not_offered(make_panel, copy_of_ran) -> None:
    """Newer Network.dat, newer RheolParams.dat, or a JSON older than the tree's files: not reused.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.

    Returns:
        None.
    """
    _, panel = make_panel(folder=copy_of_ran)
    npz = panel.tree_path()
    js = npz.with_suffix(".json")
    assert panel.saved_result()[0] is not None
    base = max(f.stat().st_mtime for f in (npz, js))
    for name in ("Network.dat", "RheolParams.dat"):
        os.utime(panel.tree / name, (base + 100, base + 100))
        assert panel.saved_result() == (None, "older"), name
        os.utime(panel.tree / name, (base - 100, base - 100))
    assert panel.saved_result()[0] is not None
    os.utime(js, (base - 1000, base - 1000))  # the arrays are new but the JSON is older than the tree's files
    assert panel.saved_result() == (None, "older")
    os.utime(js, (base + 5, base + 5))
    os.utime(npz, (base - 1000, base - 1000))
    assert panel.saved_result() == (None, "older")


def test_a_non_converged_saved_result_is_offered_with_that_said(make_panel, copy_of_ran) -> None:
    """The note names NOT CONVERGE for a saved result that did not converge.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.

    Returns:
        None.
    """
    js = copy_of_ran / TREE_FOLDER / PANEL_FILE.replace(".npz", ".json")
    summary = json.loads(js.read_text())
    summary["converged"] = False
    js.write_text(json.dumps(summary), encoding="utf-8")
    base = (copy_of_ran / "Network.dat").stat().st_mtime
    os.utime(js, (base + 50, base + 50))
    _, panel = make_panel(folder=copy_of_ran)
    assert panel.tree_run_button.text() == "Show saved result" and "did NOT CONVERGE" in panel.tree_note.text()


@pytest.mark.parametrize(
    "damage", ["npz_only", "json_only", "empty_npz", "stub_npz", "garbage_json", "no_options", "orphan_staging"]
)
def test_leftovers_of_every_kind_are_not_offered_and_do_not_raise(make_panel, copy_of_ran, damage) -> None:
    """Truncated or missing files (what a killed writer leaves) never count as a saved result.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.
        damage: The kind of leftover to make of the saved result.

    Returns:
        None.
    """
    folder = copy_of_ran / TREE_FOLDER
    npz = folder / PANEL_FILE
    js = npz.with_suffix(".json")
    if damage == "npz_only":
        js.unlink()
    elif damage == "json_only":
        npz.unlink()
    elif damage == "empty_npz":
        npz.write_bytes(b"")
    elif damage == "stub_npz":
        npz.write_bytes(b"PK" * 66)
    elif damage == "garbage_json":
        js.write_text("{not json", encoding="utf-8")
    elif damage == "no_options":
        js.write_text("{}", encoding="utf-8")
    else:
        (folder / ".running_abc").mkdir()
        (folder / ".running_abc" / PANEL_FILE).write_bytes(b"PK" * 66)
    base = (copy_of_ran / "Network.dat").stat().st_mtime
    for f in folder.glob("*"):
        if f.is_file():
            os.utime(f, (base + 50, base + 50))
    _, panel = make_panel(folder=copy_of_ran)
    if damage == "orphan_staging":  # another run's staging folder next to a good result changes nothing
        assert panel.saved_result()[0] is not None and panel.tree_run_button.text() == "Show saved result"
        return
    summary, reason = panel.saved_result()
    assert summary is None and panel.tree_run_button.text() == "Run whole tree" and panel.recompute_button.isHidden()
    assert reason == "damaged" and "incomplete" in panel.tree_note.text()


@pytest.fixture
def slow_writer(tmp_path: Path, monkeypatch) -> Path:
    """Make every Python process started from now on write a wreck of an OUT.npz and then stall (a slow write).

    Args:
        tmp_path: Pytest's temporary folder of the test.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        The folder with the sitecustomize module that does it (put on PYTHONPATH).
    """
    folder = tmp_path / "slow"
    folder.mkdir()
    (folder / "sitecustomize.py").write_text(
        "import time\nfrom pathlib import Path\nimport numpy as np\n"
        "def slow(file, **arrays):\n    Path(file).write_bytes(b'PK' * 66)\n    time.sleep(300)\n"
        "np.savez_compressed = slow\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", f"{folder}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    return folder


def test_cancelling_while_the_result_is_written_leaves_the_saved_result_untouched(
    make_panel, copy_of_ran, slow_writer
) -> None:
    """A wreck written into the staging folder never reaches the saved result, and the staging folder is removed.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.
        slow_writer: Fixture that makes the solver's write slow.

    Returns:
        None.
    """
    _, panel = make_panel(folder=copy_of_ran)
    before = fingerprint(copy_of_ran)
    panel.recompute_button.click()
    staged = panel.staging / PANEL_FILE
    wait_until(lambda: staged.exists() and staged.stat().st_size == 132, timeout=120.0)  # the wreck is on disk
    process = panel.tree_job.process
    panel.tree_run_button.click()  # cancel
    assert process.poll() is not None and panel.tree_status.text() == "Cancelled" and panel.staging is None
    assert fingerprint(copy_of_ran) == before  # the result, its JSON and every other file are what they were
    assert panel.saved_result()[0] is not None and panel.tree_run_button.text() == "Show saved result"
    assert not list((copy_of_ran / TREE_FOLDER).glob(".running_*"))


def test_closing_the_viewer_while_the_result_is_written_leaves_the_saved_result_untouched(
    make_panel, copy_of_ran, slow_writer
) -> None:
    """The killed solver's wreck stays in the staging folder, never in the saved result.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.
        slow_writer: Fixture that makes the solver's write slow.

    Returns:
        None.
    """
    viewer, panel = make_panel(folder=copy_of_ran)
    saved = {name: digest for name, digest in fingerprint(copy_of_ran).items() if not name.startswith(".running_")}
    panel.recompute_button.click()
    staged = panel.staging / PANEL_FILE
    wait_until(lambda: staged.exists() and staged.stat().st_size == 132, timeout=120.0)
    process = panel.tree_job.process
    viewer.close()
    wait_until(lambda: process.poll() is not None, timeout=60.0)
    now = fingerprint(copy_of_ran)
    assert {name: digest for name, digest in now.items() if not name.startswith(".running_")} == saved
    wait_until(lambda: not list((copy_of_ran / TREE_FOLDER).glob(".running_*")), timeout=20.0)


def test_cancel_kills_the_run_keeps_the_old_layers_and_cleans_up(make_panel, results) -> None:
    """Cancel ends the process at once, deletes its folders, writes no result and leaves the shown result alone.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.

    Returns:
        None.
    """
    _, panel = make_panel()
    panel.open_result(results["vessels"])
    shown, text = list(panel.tree_layers), panel.tree_summary.text()
    panel.tree_run_button.click()
    process, folder = panel.tree_job.process, panel.tree_job.folder
    assert process.poll() is None
    panel.tree_run_button.click()
    assert panel.tree_job.process is None and process.poll() is not None
    wait_until(lambda: not folder.exists(), timeout=10.0)
    assert panel.tree_status.text() == "Cancelled" and panel.tree_layers == shown and panel.tree_summary.text() == text
    assert panel.tree_run_button.text() == "Run whole tree" and panel.tree_spacing.isEnabled()
    assert not list((panel.tree / TREE_FOLDER).glob("*"))


def test_a_failing_run_shows_the_runners_message_in_red_and_readable(make_panel) -> None:
    """A tree folder that lost its RheolParams.dat is rejected by the runner with one readable line.

    Args:
        make_panel: Fixture building viewers.

    Returns:
        None.
    """
    _, panel = make_panel()
    (panel.tree / "RheolParams.dat").unlink()
    panel.tree_run_button.click()
    wait_until(lambda: panel.tree_job.process is None, timeout=60.0)
    text = panel.tree_status.text()
    assert text.startswith("Run failed: the tree folder ") and text.endswith("has no RheolParams.dat")
    assert str(panel.tree) in text and "\\\\" not in text and "error:" not in text and "\n" not in text
    assert "e74c3c" in panel.tree_status.styleSheet()
    assert panel.tree_run_button.text() == "Run whole tree" and panel.tree_layers == []
    assert not list((panel.tree / TREE_FOLDER).glob("*"))  # the staging folder is gone


def test_a_viewer_without_its_params_file_cannot_run_but_can_load(make_panel, results, tmp_path) -> None:
    """The run needs the folder's RheolParams.dat to be the one of the viewer: the note says so, Load still works.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.
        tmp_path: Pytest's temporary folder of the test.

    Returns:
        None.
    """
    _, panel = make_panel(params=False)
    assert panel.tree is None and not panel.tree_run_button.isEnabled() and "--params" in panel.tree_note.text()
    assert panel.load_button.isEnabled()
    panel.open_result(results["capillary"])
    assert len(panel.tree_layers) == 5
    tree = write_tree(tmp_path / "other_tree")  # the viewer's params file is not the one beside its network
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.copy(tree / "RheolParams.dat", elsewhere / "RheolParams.dat")
    viewer, _ = build_viewer([], [], tree / "Network.dat", elsewhere / "RheolParams.dat", "direct", show=False)
    try:
        other = viewer.window.dock_widgets["Oxygen"]
        assert other.tree is None and not other.tree_run_button.isEnabled()
    finally:
        viewer.close()


def test_the_run_notes_say_what_the_run_uses(make_panel) -> None:
    """The note states the folder's own RheolParams.dat and the default inlet PO2 and consumption.

    Args:
        make_panel: Fixture building viewers.

    Returns:
        None.
    """
    _, panel = make_panel()
    note = panel.tree_note.text()
    assert "folder's own RheolParams.dat" in note and "default inlet PO2 and consumption" in note
    assert "scripts/oxygen_defaults.py" in note and "not the fields of the box group" in note


def test_a_new_netflow_result_outdates_the_tree_result_and_the_saved_one(make_panel, copy_of_ran) -> None:
    """Like the box result: OUTDATED after the flow ran again, and the saved result is no longer offered as current.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.

    Returns:
        None.
    """
    viewer, panel = make_panel(folder=copy_of_ran)
    flow = viewer.window.dock_widgets["NetFlow"]
    panel.tree_run_button.click()  # shows the saved result
    outdated = "OUTDATED: the NetFlow result has changed since this result was shown."
    assert outdated not in panel.tree_summary.text() and panel.tree_run_button.text() == "Show saved result"
    flow.run()
    wait_until(lambda: flow.job.process is None)
    assert panel.tree_summary.text().endswith(outdated)
    assert panel.tree_run_button.text() == "Run whole tree" and panel.recompute_button.isHidden()
    assert (
        panel.saved_result() == (None, "flow")
        and "NetFlow result of this viewer was replaced" in panel.tree_note.text()
    )
    assert "folder's own RheolParams.dat" in panel.tree_note.text()
    panel.open_result(copy_of_ran / TREE_FOLDER / PANEL_FILE)  # showing a result again clears the mark
    assert outdated not in panel.tree_summary.text()


def test_a_failure_between_the_two_moves_leaves_no_result_pair_that_does_not_belong_together(
    make_panel, copy_of_ran, monkeypatch
) -> None:
    """If the JSON cannot be moved after the arrays, the old JSON is gone too, so nothing is offered and it says so.

    Args:
        make_panel: Fixture building viewers.
        copy_of_ran: Fixture with a tree folder holding the panel's own result.
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    _, panel = make_panel(folder=copy_of_ran)
    calls = []
    replace = os.replace

    def second_fails(source: Path, target: Path) -> None:
        """Move the first file, fail on the second (the JSON).

        Args:
            source: The file to move.
            target: Where to.

        Returns:
            None.

        Raises:
            OSError: On the second call.
        """
        calls.append(source)
        if len(calls) == 2:
            raise OSError("disk full")
        replace(source, target)

    monkeypatch.setattr(oxygen_napari.os, "replace", second_fails)
    panel.recompute_button.click()
    wait_until(lambda: panel.tree_job.process is None, timeout=180.0)
    assert panel.tree_status.text() == "The result could not be saved: disk full"
    assert panel.saved_result() == (None, "damaged") and panel.tree_run_button.text() == "Run whole tree"
    assert not list((copy_of_ran / TREE_FOLDER).glob(".running_*"))


def test_the_worker_serves_the_whole_tree_job(tmp_path: Path) -> None:
    """The worker answers with the output path or the runner's one-line message.

    Args:
        tmp_path: Pytest's temporary folder of the test.

    Returns:
        None.
    """
    tree = write_tree(tmp_path / "tree")
    outcomes = {}
    for name, extra in {"good": ["--m0", str(LOW_CONSUMPTION)], "wrong": ["--spacing", "-1"]}.items():
        arguments = [str(tmp_path / f"{name}.npz"), *(a.format(tree=tree) for a in RUN_OPTIONS), *extra]
        job, result = tmp_path / f"{name}.job", tmp_path / f"{name}.out"
        job.write_bytes(pickle.dumps(("whole_tree", arguments)))
        subprocess.run([sys.executable, "-m", "scripts.solver_worker", str(job), str(result)], cwd=ROOT, check=True)
        outcomes[name] = pickle.loads(result.read_bytes())
    assert outcomes["good"] == (True, str(tmp_path / "good.npz")) and (tmp_path / "good.json").is_file()
    succeeded, (kind, message) = outcomes["wrong"]
    assert not succeeded and kind == "ValueError" and message == "--spacing must be a positive number, not -1.0"


def test_a_run_that_does_not_converge_counts_as_delivered(monkeypatch) -> None:
    """The runner exits with code 1 after writing its files: the worker still returns the path, other exits fail.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.

    Returns:
        None.
    """
    from scripts import solver_worker

    def exits(code: int) -> Callable[[list[str]], None]:
        """Return a runner that exits with a code.

        Args:
            code: The exit code.

        Returns:
            The function that stands in for the runner's main.
        """
        return lambda argv: sys.exit(code)

    monkeypatch.setattr(oxygen_whole_tree, "main", exits(1))
    assert solver_worker.whole_tree(["out.npz"]) == "out.npz"
    monkeypatch.setattr(oxygen_whole_tree, "main", exits(3))
    with pytest.raises(ValueError, match="exited with code 3"):
        solver_worker.whole_tree(["out.npz"])


@pytest.fixture(scope="module")
def regions_result(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real run (20 um, capillaries) with nerve regions: nested cubes around the middle of the tree.

    Args:
        tmp_path_factory: Pytest's factory of temporary folders.

    Returns:
        The OUT.npz.
    """
    folder = tmp_path_factory.mktemp("regions")
    tree = write_tree(folder / "tree")
    centre = (np.indices((70, 70, 70)) + 0.5).transpose(1, 2, 3, 0) * 20.0 - 500.0 - [150.0, 100.0, 85.0]
    cheb = np.abs(centre).max(axis=-1)
    labels = np.where(cheb < 40, 3, np.where(cheb < 70, 2, np.where(cheb < 100, 1, 0))).astype(np.uint8)
    path = folder / "regions.npz"
    np.savez_compressed(path, labels=labels, voxel_size=np.full(3, 20.0), origin=np.full(3, -500.0), axis_order="xyz")
    out = folder / "regions_run.npz"
    solve_into(out, tree, "--capillary", "--m0", str(LOW_CONSUMPTION), "--regions", str(path))
    return out


def test_the_core_depth_without_the_excluded_outline_is_listed_once_and_reads_n_a_when_null(regions_result) -> None:
    """The summary names the core depth without the excluded outline once, and a null excluded fraction reads n/a.

    Args:
        regions_result: Fixture with the run that has regions.

    Returns:
        None.
    """
    data = oxygen_whole_tree.load(regions_result)
    core = data["summary"]["regions"]["core"]
    core.update(depth_below_1=50.0, depth_below_1_reliable=75.0, surface_excluded_fraction=0.25)
    assert oxygen_napari.tree_summary(data).count("without the excluded outline (25 % of the core surface): 75 um") == 1
    core["surface_excluded_fraction"] = None
    assert oxygen_napari.tree_summary(data).count("without the excluded outline (n/a % of the core surface)") == 1


def test_a_regions_result_adds_a_hidden_labels_layer_and_the_region_table(make_panel, results, regions_result) -> None:
    """The nerve regions layer holds the saved labels (a view, hidden, placed in the grid like the tissue), the
    summary lists every region and the core depth, reloading keeps one such layer, a result without regions removes
    it, and labels of the wrong shape are refused with the panel unchanged.

    Args:
        make_panel: Fixture building viewers.
        results: Fixture with the saved results.
        regions_result: Fixture with the run that has regions.

    Returns:
        None.
    """
    viewer, panel = make_panel()
    panel.open_result(regions_result)
    layer = panel.region_layer
    saved = oxygen_whole_tree.load(regions_result)
    name = "whole tree nerve regions"
    assert layer is not None and layer.name == name and not layer.visible and name in viewer.layers
    assert np.array_equal(layer.data, saved["regions"].transpose(2, 1, 0))
    assert set(np.unique(layer.data)) == {0, 1, 2, 3}
    tissue = viewer.layers[NAMES[0]]
    assert np.allclose(layer.scale, tissue.scale) and np.allclose(layer.translate, tissue.translate)
    assert [layer.name for layer in panel.tree_layers] == NAMES  # the region layer is not one of the roles
    text = panel.tree_summary.text()
    for region in ("surroundings", "sheath", "gap", "core"):
        assert f"region {region}:" in text
    assert "% of its demand" in text and "oxygen entering gap + core by diffusion" in text
    first = layer
    panel.open_result(regions_result)
    assert [layer.name for layer in viewer.layers].count(name) == 1 and first not in viewer.layers
    assert first.data.size == 1
    panel.open_result(results["capillary"])
    assert panel.region_layer is None and name not in viewer.layers and "region core" not in panel.tree_summary.text()
    wrong = variant(
        regions_result,
        regions_result.with_name("wrong.npz"),
        lambda d: d.update(regions=d["regions"][:-1]),
        lambda s: None,
    )
    panel.open_result(regions_result)
    shown = panel.region_layer
    panel.open_result(wrong)
    assert "region labels" in panel.tree_status.text() and panel.region_layer is shown and shown in viewer.layers


def test_a_negative_nerve_inflow_reads_as_a_net_outflow(regions_result) -> None:
    """The summary never prints a negative amount as "entering": a negative inflow is a net outflow.

    Args:
        regions_result: Fixture with the run that has regions.

    Returns:
        None.
    """
    data = oxygen_whole_tree.load(regions_result)
    flows = data["summary"]["regions"]["nerve_inflow"]
    flows["gap_core"]["inflow"], flows["sheath_gap_core"]["inflow"] = 2e-7, -3e-7
    text = oxygen_napari.tree_summary(data)
    assert "oxygen entering gap + core by diffusion: 2e-07" in text
    assert "net oxygen outflow from sheath + gap + core by diffusion: 3e-07" in text
    assert "entering sheath + gap + core" not in text
