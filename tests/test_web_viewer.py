"""End-to-end tests of the web viewer (scripts/web_viewer.py): the real server in this process, its HTTP routes, the
panel state, flow re-runs, whole-tree results and, in headless Chromium, the rendered views and a click on a vessel.

The network is NetFlow's shipped example; the whole-tree results are small synthetic files that pass check_tree. The
server is started once per process (neuroglancer's server is global), so every test shares one viewer.
"""

from __future__ import annotations

import dataclasses
import gzip
import http.client
import io
import json
import logging
import math
import shutil
import sys
import threading
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import netflow
import neuroglancer
import numpy as np
import pytest
from neuroglancer.downsample import downsample_with_averaging, downsample_with_striding
from playwright.sync_api import Page, sync_playwright

from scripts.ims_io import ImsFile
from scripts.viewer_core import segment_ends
from scripts.web_layers import (
    NODE_BAR,
    PO2_BAR,
    REGION_LEGEND,
    SOURCE_BAR,
    TREE_PREFIX,
    ImsVolume,
    colour_table,
    lookup,
)
from scripts.web_viewer import OUTDATED, App, serve
from tests.test_ims_io import virtual, write_ims

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "NetFlowV2" / "network.dat"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
H = 100.0  # um, grid spacing of the synthetic results
TOKEN = "test-token-" + "t" * 30  # a valid token: at least 32 URL-safe characters


def write_result(
    path: Path, network: netflow.Network, converged: bool = True, diameter_scale: float = 1.0, regions: bool = False
) -> None:
    """Write a small whole-tree result (OUT.npz and OUT.json) that belongs to the network.

    Tissue PO2 rises linearly in x from 10 to 60 mmHg; cells with x index 0 are outside the tissue. Each segment holds
    three blood pieces; three tips carry flow; the first cells of the grid form the tips' territories.

    Args:
        path: The .npz to write (the .json goes next to it).
        network: The network.
        converged: The summary's convergence flag.
        diameter_scale: Scales the saved segment diameters (not 1: a result of another tree).
        regions: Add nerve regions as a run with --regions writes them: labels 1 sheath, 2 gap, 3 core in the cells of
            x index 1, 2 and 3 (0 elsewhere), and their statistics in the summary.

    Returns:
        None.
    """
    low, high = network.cnode.min(axis=0) - 2 * H, network.cnode.max(axis=0) + 2 * H
    shape = np.ceil((high - low) / H).astype(int)
    x = (np.arange(shape[0]) + 0.5) / shape[0]
    po2 = np.broadcast_to((10 + 50 * x)[:, None, None], shape).astype(np.float32).copy()
    tissue = np.ones(shape, bool)
    tissue[0] = False
    start, end = segment_ends(network)
    fraction = np.tile([1 / 6, 1 / 2, 5 / 6], len(start))
    segment = np.repeat(np.arange(len(start)), 3)
    territory = np.full(shape, -1, np.int32)
    territory[1:4, 1:3, :] = np.arange(3)[:, None, None]  # tip i owns the cells of x index i + 1
    data = {
        "spacing": H, "po2": po2, "origin": low, "tissue": tissue, "lumen": np.zeros(shape, bool),
        "piece_segment": segment, "piece_position": start[segment] + fraction[:, None] * (end - start)[segment],
        "piece_po2": np.linspace(1.0, 74.0, len(segment)), "piece_length": np.ones(len(segment)),
        "segment_diameter": network.diam * diameter_scale, "territory": territory,
        "capillary_source": np.where(territory >= 0, 1e-9, 0.0), "tip_node": np.array([0, 1, 2]),
        "tip_flow": np.array([1.0, 2.0, 4.0]), "tip_po2_in": np.full(3, 40.0),
        "tip_po2_venous": np.array([20.0, 30.0, 40.0]),
        "tip_uptake": np.full(3, 1e-9), "tip_volume": np.full(3, 1e6), "tip_cells": np.full(3, 2),
    }  # fmt: skip
    if regions:
        data["regions"] = np.zeros(shape, np.uint8)
        data["regions"][1:4] = np.arange(1, 4, dtype=np.uint8)[:, None, None]
    np.savez(path, **data)
    stats = {"count": 10, "volume_mm3": 0.01, "mean": 30.0, "median": 30.0, "fraction_below_10": 0.0}
    summary = {
        "options": {"inlet_po2": 75.0, "tissue_distance": 150.0}, "converged": converged, "iterations": 3,
        "solute_params": {"tissparam": [3.75e-4, 10.5, 0.0]},
        "capillary_params": {"perfusion": 14.0, "length_density": 300.0, "shape": "grown", "sizing": "perfusion"},
        "extraction": 0.5, "uptake": 1e-6, "capillary_uptake": 2e-6, "warnings": [],
        "tissue": {"all": stats, "territory": stats, "band": stats},
        "box": {"low": low.tolist(), "high": high.tolist()},
    }  # fmt: skip
    if regions:
        region = {**stats, "consumption": 1e-9, "demand": 2e-9, "fraction_of_demand": 0.5}
        summary["regions"] = {
            "sheath": region, "gap": region,
            "core": {**region, "depth_below_1": 150.0, "depth_below_1_reliable": 200.0,
                     "surface_excluded_fraction": 0.17},
            "nerve_inflow": {"gap_core": {"inflow": 3e-7}, "sheath_gap_core": {"inflow": -1e-8}},
        }  # fmt: skip
        summary["regions_source"] = {"file": "nerve_regions.npz"}
    path.with_suffix(".json").write_text(json.dumps(summary), encoding="utf-8")


@pytest.fixture(scope="module")
def viewer(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[App, str]]:
    """Start the viewer on a copy of the example network with two good results (one not converged) in its results
    folder and one result of another tree offered through --result.

    Args:
        tmp_path_factory: pytest's temp folders.

    Yields:
        The App and the panel URL.
    """
    tree = tmp_path_factory.mktemp("tree")
    shutil.copy(NETWORK, tree / "Network.dat")
    network = netflow.Network.from_file(NETWORK)
    (tree / "whole_tree_results").mkdir()
    write_result(tree / "whole_tree_results" / "good.npz", network)
    write_result(tree / "whole_tree_results" / "late.npz", network, converged=False)
    write_result(tree / "other.npz", network, diameter_scale=1.5)
    yield serve(tree / "Network.dat", extra=(tree / "other.npz",), token=TOKEN)


def wait(condition: Callable[[], bool], timeout: float = 30.0) -> None:
    """Wait until a condition holds.

    Args:
        condition: The condition.
        timeout: Seconds before the test fails.

    Returns:
        None.
    """
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def request(
    url: str, method: str = "GET", body: bytes | None = None, headers: dict | None = None
) -> tuple[int, dict, bytes]:
    """Send one HTTP request to the viewer.

    Args:
        url: Full URL on 127.0.0.1.
        method: HTTP method.
        body: Request body.
        headers: Request headers.

    Returns:
        Status, response headers (lower-case names) and body.
    """
    host, path = url.removeprefix("http://").split("/", 1)
    connection = http.client.HTTPConnection(host, timeout=10)
    connection.request(method, "/" + path, body=body, headers=headers or {})
    response = connection.getresponse()
    found = {key.lower(): value for key, value in response.getheaders()}
    data = response.read()
    connection.close()
    return response.status, found, data


def post(app_url: str, action: str, payload: object) -> tuple[int, dict]:
    """POST a panel action.

    Args:
        app_url: The panel URL.
        action: For example "oxygen/load".
        payload: JSON body (bytes are sent as they are).

    Returns:
        Status and the answer's JSON.
    """
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    status, _, data = request(f"{app_url}api/{action}", "POST", body, {"Content-Type": "application/json"})
    return status, json.loads(data)


def layers(app: App) -> dict[str, bool]:
    """List the viewer's layers with their visibility, in order.

    Args:
        app: The App.

    Returns:
        Layer name to visible.
    """
    return {layer.name: layer.visible is not False for layer in app.viewer.state.layers}


def load(app: App, url: str, name: str) -> None:
    """Load an offered result through the panel's route and wait until the load ended.

    Args:
        app: The App.
        url: The panel URL.
        name: The result name.

    Returns:
        None.
    """
    assert post(url, "oxygen/load", {"name": name}) == (200, {"ok": True})
    wait(lambda: not app.panel["oxygen"]["busy"])


def test_the_page_needs_the_token(viewer: tuple[App, str]) -> None:
    """The panel page answers under the viewer's token only, and its URL stays on 127.0.0.1."""
    _app, url = viewer
    assert url.startswith("http://127.0.0.1:") and url.endswith(f"/app/{TOKEN}/")
    status, headers, body = request(url)
    assert status == 200 and headers["content-type"].startswith("text/html") and b"static/panel.js" in body
    assert request(url.replace(TOKEN, "w" * 40))[0] == 404


def test_the_page_url_without_its_last_slash_leads_to_the_page(viewer: tuple[App, str]) -> None:
    """A link whose closing slash was dropped is sent on to the page; a wrong token or host gains nothing by it."""
    _app, url = viewer
    bare = url.removesuffix("/")
    status, headers, _ = request(bare)
    assert status == 302 and headers["location"] == f"/app/{TOKEN}/"
    assert request(bare.replace(TOKEN, "w" * 40))[0] == 404
    assert request(bare, headers={"Host": "elsewhere.example:80"})[0] == 403


def test_the_event_stream_sends_the_whole_state_at_once(viewer: tuple[App, str]) -> None:
    """The first event carries both sections and the colour bar of the visible flow layer."""
    app, url = viewer
    status, _, data = request(f"{url}api/state")
    state = json.loads(data)["state"]
    assert status == 200 and state["viewer_url"] == f"/v/{app.viewer.token}/" and app.viewer.token not in url
    assert state["view_only"] is False
    assert state["flow"]["summary"].startswith("1130 / 1130 segments flowing\nconverged")
    assert sorted(state["oxygen"]["results"]) == ["good.npz", "late.npz", "other.npz"]
    assert [bar["label"] for bar in state["colorbars"]][:1] == ["flow, log10 [nl/min]"]


def test_refused_actions_answer_400_with_a_reason(viewer: tuple[App, str]) -> None:
    """Unknown results, bodies that are not JSON objects, bad flow options and unknown actions are refused."""
    _, url = viewer
    assert post(url, "oxygen/load", {"name": "nothing.npz"})[0] == 400
    assert post(url, "oxygen/load", b"not json") == (400, {"error": "the request body is not a JSON object"})
    assert post(url, "oxygen/load", [1, 2])[0] == 400
    status, answer = post(url, "flow/run", {"solver": "sor", "viscosity": True, "phase_separation": True,
                                            "hematocrit": 2.0})  # fmt: skip
    assert status == 400 and "hematocrit" in answer["error"]
    assert post(url, "flow/run", {"solver": "lu"})[0] == 400
    assert post(url, "flow/load", {}) == (400, {"error": "no action flow/load"})


def test_a_result_of_another_tree_is_refused_and_changes_nothing(viewer: tuple[App, str]) -> None:
    """Loading a result whose diameters differ keeps the shown result and says why."""
    app, url = viewer
    load(app, url, "good.npz")
    before = layers(app)
    load(app, url, "other.npz")
    oxygen = app.panel["oxygen"]
    assert oxygen["current"] == "good.npz" and "other.npz cannot be shown" in oxygen["error"]
    assert "another tree" in oxygen["error"] and layers(app) == before


def test_a_loaded_result_shows_its_layers_summary_and_one_po2_bar(viewer: tuple[App, str]) -> None:
    """The whole-tree layers follow the flow layers, tissue and vessels visible; the PO2 layers share one bar."""
    app, url = viewer
    load(app, url, "good.npz")
    oxygen, shown = app.panel["oxygen"], layers(app)
    assert oxygen["current"] == "good.npz" and oxygen["converged"] is True and oxygen["error"] == ""
    assert oxygen["summary"].startswith("good.npz\nconverged after 3 iterations")
    tree = [name for name in shown if name.startswith(TREE_PREFIX)]
    assert tree == [TREE_PREFIX + name for name in ("tissue PO2 [mmHg]", "vessel PO2 [mmHg]", "territories",
                                                    "capillary source", "tips")]  # fmt: skip
    assert [shown[name] for name in tree] == [True, True, False, False, False]
    labels = [bar["label"] for bar in app.panel["colorbars"]]
    assert labels.count(PO2_BAR) == 1 and SOURCE_BAR not in labels
    bar = next(bar for bar in app.panel["colorbars"] if bar["label"] == PO2_BAR)
    assert (bar["low"], bar["high"], len(bar["stops"])) == (0.0, 75.0, len(colour_table("po2")))


def test_a_not_converged_result_marks_its_layer_names(viewer: tuple[App, str]) -> None:
    """The layers of a result that did not converge carry NOT CONVERGED and the panel flags it."""
    app, url = viewer
    load(app, url, "late.npz")
    assert app.panel["oxygen"]["converged"] is False
    assert all(name.endswith("NOT CONVERGED") for name in layers(app) if name.startswith(TREE_PREFIX))
    load(app, url, "good.npz")
    assert not any(name.endswith("NOT CONVERGED") for name in layers(app))


def test_colour_bars_follow_visibility_and_one_tube_layer_is_shown_at_a_time(viewer: tuple[App, str]) -> None:
    """A loaded result's vessel PO2 tubes replace the flow tubes (one tube layer, one tube colour map at a time);
    hiding every PO2 layer removes the PO2 bar and showing the capillary source adds its bar; showing a flow quantity
    hides the vessel PO2 tubes and showing a second quantity hides the first."""
    app, url = viewer
    with app.viewer.txn() as state:  # a fresh load (a reload keeps the visibility the user chose)
        for name in [layer.name for layer in state.layers if layer.name.startswith(TREE_PREFIX)]:
            del state.layers[name]
        state.layers["flow, log10 [nl/min]"].visible = True
    load(app, url, "good.npz")
    wait(lambda: not layers(app)["flow, log10 [nl/min]"] and layers(app)[TREE_PREFIX + "vessel PO2 [mmHg]"])
    with app.viewer.txn() as state:
        for layer in state.layers:
            if layer.name.startswith(TREE_PREFIX):
                layer.visible = layer.name == TREE_PREFIX + "capillary source"
    wait(lambda: [bar["label"] for bar in app.panel["colorbars"]] == [SOURCE_BAR])
    source = app.panel["colorbars"][0]
    assert source["low"] == -source["high"] < 0
    with app.viewer.txn() as state:
        state.layers[TREE_PREFIX + "vessel PO2 [mmHg]"].visible = True
    wait(lambda: layers(app)[TREE_PREFIX + "vessel PO2 [mmHg]"])
    with app.viewer.txn() as state:
        state.layers["pressure [mmHg]"].visible = True
    wait(lambda: not layers(app)[TREE_PREFIX + "vessel PO2 [mmHg]"] and layers(app)["pressure [mmHg]"])
    wait(lambda: app.panel["colorbars"][0]["label"] == "pressure [mmHg]")
    with app.viewer.txn() as state:
        state.layers["flow, log10 [nl/min]"].visible = True
        state.layers[TREE_PREFIX + "capillary source"].visible = False
        state.layers[TREE_PREFIX + "tissue PO2 [mmHg]"].visible = True
    wait(lambda: layers(app)["flow, log10 [nl/min]"] and not layers(app)["pressure [mmHg]"])


def test_a_flow_run_replaces_the_flow_layers_in_place_and_outdates_the_oxygen_result(viewer: tuple[App, str]) -> None:
    """Run with other settings: the controls are taken over, the layers keep their places and the shown oxygen
    result is marked OUTDATED; a cancelled run reports Cancelled."""
    app, url = viewer
    load(app, url, "good.npz")
    order = list(layers(app))
    options = {"solver": "direct", "viscosity": False, "phase_separation": False, "hematocrit": 0.3}
    assert post(url, "flow/run", options) == (200, {"ok": True})
    assert app.panel["flow"]["running"] and post(url, "flow/run", options)[0] == 400  # one run at a time
    wait(lambda: not app.panel["flow"]["running"], 120)
    flow = app.panel["flow"]
    assert flow["error"] == "" and flow["status"] == "" and "solver: direct" in flow["summary"]
    assert {key: flow[key] for key in options} == options
    assert list(layers(app)) == order
    assert app.panel["oxygen"]["summary"].endswith(OUTDATED)
    assert post(url, "flow/run", options) == (200, {"ok": True})
    assert post(url, "flow/cancel", {}) == (200, {"ok": True})
    wait(lambda: not app.panel["flow"]["running"], 60)
    assert app.panel["flow"]["status"] in ("Cancelled", "")  # a run may finish before the cancel arrives


def test_meshes_and_the_panel_state_are_gzipped(viewer: tuple[App, str]) -> None:
    """A vessel mesh and the panel state come gzip-encoded to a client that accepts it and decode to what is
    served."""
    app, url = viewer
    key = str(app.viewer.state.layers["flow, log10 [nl/min]"].source[0].url).removeprefix("python://volume/")
    volume = app.viewer.volume_manager.volumes[key.split(".", 1)[1]]
    segment = min(volume.meshes)
    base = url.split("/app/", 1)[0]
    status, headers, body = request(f"{base}/neuroglancer/mesh/{key}/{segment}", headers={"Accept-Encoding": "gzip"})
    assert status == 200 and headers.get("content-encoding") == "gzip"
    assert gzip.decompress(body) == volume.get_object_mesh(segment)
    status, headers, body = request(f"{url}api/state", headers={"Accept-Encoding": "gzip"})
    assert status == 200 and json.loads(gzip.decompress(body))["state"]["title"]


@pytest.fixture(scope="module")
def page(viewer: tuple[App, str]) -> Iterator[Page]:
    """Open the panel page in headless Chromium (on the machine's GPU where there is one).

    Args:
        viewer: The App and the panel URL.

    Yields:
        The page, after its first state arrived.
    """
    _, url = viewer
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"])
        tab = browser.new_page(viewport={"width": 1400, "height": 900})
        tab.errors = []
        tab.on("console", lambda message: message.type == "error" and tab.errors.append(message.text))
        tab.on("pageerror", lambda error: tab.errors.append(str(error)))
        tab.goto(url)
        tab.locator("#flow-summary").wait_for()
        yield tab
        browser.close()


def view(app: App, page: Page, layout: str, centre: np.ndarray, scale: float) -> tuple[np.ndarray, dict]:
    """Show one 2D view centred on a point and return a screenshot of that view once it settled.

    Args:
        app: The App.
        page: The panel page.
        layout: "xy", "xz" or "yz".
        centre: Point in um, x y z.
        scale: um per screen pixel.

    Returns:
        The view's pixels, (height, width, 3) uint8 (its centre is the point), and its box on the page.
    """
    from io import BytesIO

    from PIL import Image

    with app.viewer.txn() as state:
        state.layout = layout
        step = state.dimensions.scales[0] / 1e-6  # um per global unit
        state.position = np.asarray(centre) / step
        state.cross_section_scale = scale / step
    panel = page.frame_locator("#viewer").locator(".neuroglancer-panel").first
    previous = None
    for _ in range(100):  # until two shots in a row agree: chunks and meshes have arrived
        time.sleep(0.3)
        shot = np.asarray(Image.open(BytesIO(panel.screenshot())).convert("RGB"))
        if previous is not None and np.array_equal(shot, previous):
            break
        previous = shot
    return shot, panel.bounding_box()


def test_the_tissue_slice_shows_the_po2_colours_and_nan_as_black(viewer: tuple[App, str], page: Page) -> None:
    """In the xy view, a tissue cell has the colour of its PO2 in the PO2 table and a cell outside the tissue is
    black; the screenshot is kept for review."""
    app, url = viewer
    load(app, url, "good.npz")
    with app.viewer.txn() as state:
        for layer in state.layers:
            layer.visible = layer.name == TREE_PREFIX + "tissue PO2 [mmHg]"
    network = netflow.Network.from_file(NETWORK)
    low = network.cnode.min(axis=0) - 2 * H
    shape = np.ceil((network.cnode.max(axis=0) + 2 * H - low) / H).astype(int)
    for i, expected in ((5, lookup(colour_table("po2"), 10 + 50 * (5.5 / shape[0]), 0.0, 75.0)[0]), (0, np.zeros(3))):
        centre = low + (np.array([i, 3, 1]) + 0.5) * H
        shot, _ = view(app, page, "xy", centre, H / 60)  # a cell covers 60 x 60 pixels
        y, x = shot.shape[0] // 2, shot.shape[1] // 2
        middle = shot[y - 30 : y + 30, x - 30 : x + 30]
        colour = np.median(middle.reshape(-1, 3), axis=0)
        assert np.abs(colour - 255 * expected).max() <= 3, (i, colour, 255 * expected)
    ARTIFACTS.mkdir(exist_ok=True)
    with app.viewer.txn() as state:
        for layer in state.layers:
            layer.visible = layer.name in ("flow, log10 [nl/min]", "boundary nodes") or layer.name.startswith(
                TREE_PREFIX + "tissue") or layer.name.startswith(TREE_PREFIX + "vessel")  # fmt: skip
        step = state.dimensions.scales[0] / 1e-6
        state.position = (network.cnode.min(axis=0) + network.cnode.max(axis=0)) / 2 / step
        state.cross_section_scale = float(np.ptp(network.cnode, axis=0).max()) / 500 / step
    time.sleep(3)
    page.screenshot(path=str(ARTIFACTS / "web_viewer.png"))
    assert page.errors == []


def test_a_click_on_a_vessel_describes_it_in_the_panel(viewer: tuple[App, str], page: Page) -> None:
    """Clicking a vessel in the xy view puts that segment's description into the flow section, also with the slice
    500 um off the vessel: the 2D views draw the whole depth, so a click picks along the view's normal (as napari)."""
    app, _ = viewer
    network = app.flow.result.network
    start, end = segment_ends(network)
    segment = int(np.argmax(network.diam))
    with app.viewer.txn() as state:
        for layer in state.layers:
            layer.visible = layer.name == "flow, log10 [nl/min]"
    centre = (start[segment] + end[segment]) / 2 + [0.0, 0.0, 500.0]
    _, box = view(app, page, "xy", centre, network.diam[segment] / 40)
    page.mouse.move(box["x"] + box["width"] / 2 - 3, box["y"] + box["height"] / 2)
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    wait(lambda: app.panel["flow"]["details"].startswith(f"segment {network.segname[segment]}\n"), 10)
    page.locator("#flow-details").filter(has_text=f"segment {network.segname[segment]}").wait_for()
    assert NODE_BAR in layers(app)


def test_imaris_chunks_come_from_the_coarsest_level_that_divides_the_request(tmp_path: Path) -> None:
    """A chunk at a level's own factor is that level's data; a finer-than-stored factor is the next level down,
    averaged (images) or strided (labels); a chunk beyond a level's stored size is zero-padded; bad requests raise."""
    truth = write_ims(tmp_path / "a.ims", channels=1, levels=3)
    ims = ImsFile(tmp_path / "a.ims")
    try:
        for labels, reduce in ((False, downsample_with_averaging), (True, downsample_with_striding)):
            volume = ImsVolume(ims, 0, labels)
            for factor, level, ratio in (((1, 1, 1), 0, 1), ((2, 2, 2), 1, 1), ((4, 4, 4), 2, 1), ((2, 4, 4), 1, 2)):
                ratio = np.array(factor) // (2**level)
                stored = virtual(truth[(level, 0)], level)
                expected = reduce(stored, ratio) if (ratio > 1).any() else stored
                end = np.array(expected.shape)
                data, _ = volume.get_encoded_subvolume("npz", np.zeros(3, int), end, ",".join(map(str, factor)))
                chunk = np.load(io.BytesIO(zlib.decompress(data)))
                assert chunk.shape == tuple(end) and np.array_equal(chunk, expected[: end[0], : end[1], : end[2]])
            with pytest.raises(ValueError):
                volume.get_encoded_subvolume("npz", np.zeros(3, int), np.array([1000, 1, 1]), "1,1,1")
            with pytest.raises(ValueError):
                volume.get_encoded_subvolume("jpeg", np.zeros(3, int), np.ones(3, int), "1,1,1")
    finally:
        ims.close()


def test_a_viewer_of_imaris_files_alone_shows_their_layers_and_cache(tmp_path: Path) -> None:
    """Without a network the panel has only the imaging section; each image channel and the label file get a layer,
    placed at the file's minimum corner."""
    write_ims(tmp_path / "image.ims", channels=2, levels=3)
    write_ims(tmp_path / "labels.ims", channels=1, levels=3)  # integer voxels: usable as labels
    images, labels = (tmp_path / "image.ims",), (tmp_path / "labels.ims",)
    app, url = serve(None, images=images, labels=labels, token="imaging-" + "i" * 32)
    try:
        assert app.panel["flow"] is None and app.panel["oxygen"] is None
        assert [line.split(":")[0] for line in app.panel["imaging"]["files"]] == ["image.ims", "labels.ims"]
        wait(lambda: app.panel["imaging"]["cache"].startswith("Cache: "))
        state = app.viewer.state
        assert [layer.name for layer in state.layers] == ["channel 0: image", "channel 1: image", "labels: labels"]
        assert [layer.type for layer in state.layers] == ["image", "image", "segmentation"]
        translation = np.array(state.layers["channel 0: image"].source[0].transform.matrix)[:, 3]
        level = app.files[0].level(0, 0)
        assert np.allclose(translation * level.scale, app.files[0].extent_min)
        assert request(url)[0] == 200
        channels = ["channel 0: image", "channel 1: image"]
        slices = state.layout.children[0].layout  # the 3D view with the images' slice planes, by default
        assert isinstance(slices, neuroglancer.DataPanelLayout) and slices.cross_sections
        assert not any(state.layers[name].volume_rendering_mode for name in channels)
        assert post(url, "imaging/volume", {"on": True}) == (200, {"ok": True}) and app.panel["imaging"]["volume"]
        state = app.viewer.state  # the whole volume: every channel projected, no slice planes, no clipping
        assert [state.layers[name].volume_rendering_mode for name in channels] == ["max", "max"]
        assert state.layout.children[0].layout.type == "3d" and not state.layout.children[0].layout.cross_sections
        assert state.projection_depth == pytest.approx(app.depth) and app.depth > 0
        assert all("emitIntensity" in state.layers[name].shader for name in channels)
        assert post(url, "imaging/volume", {"on": "yes"})[0] == 400
        assert post(url, "imaging/volume", {"on": False}) == (200, {"ok": True})
        state = app.viewer.state
        assert [state.layers[name].volume_rendering_mode for name in channels] == ["off", "off"]
        assert state.layout.children[0].layout.cross_sections and state.projection_depth is None
    finally:
        for ims in app.files:
            ims.close()


@pytest.fixture(scope="module")
def runner(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[App, str, Path]]:
    """Start a viewer that can run the grid solver: the small synthetic tree of tests/test_oxygen_whole_tree.py with
    its RheolParams.dat (a CPU run takes seconds).

    Args:
        tmp_path_factory: pytest's temp folders.

    Yields:
        The App, the panel URL and the tree folder.
    """
    from tests.test_oxygen_field import make_vessels
    from tests.test_oxygen_whole_tree import DIAMETERS, POINTS, SEGMENTS

    folder = tmp_path_factory.mktemp("runtree")
    net, _ = make_vessels(POINTS, SEGMENTS, DIAMETERS, [2.4, 1.4, 1.0, 0.7, 0.7, 0.5, 0.5, 0.0])
    net = dataclasses.replace(net, bcnodname=np.array([1, 5, 6, 7, 8]), bctyp=np.array([2, 0, 0, 0, 0]),
                              bcprfl=np.array([2.4, 20, 20, 20, 20.0]), bchd=np.full(5, 0.4))  # fmt: skip
    net.to_file(folder / "Network.dat")
    netflow.RheolParams(consthd=0.4, phaseseparation=False).to_file(folder / "RheolParams.dat")
    app, url = serve(folder / "Network.dat", folder / "RheolParams.dat", solver="direct", token="treerun-" + "r" * 32)
    yield app, url, folder


def test_a_whole_tree_run_saves_shows_and_reuses_its_result(runner: tuple[App, str, Path]) -> None:
    """Options are checked; a run moves its files into the results folder and shows them; the same options then show
    the saved result without a run, Recompute runs again, and a cancelled run keeps the saved files."""
    app, url, folder = runner
    oxygen = app.panel["oxygen"]
    assert oxygen["can_run"] and "cpu" in oxygen["devices"] and not oxygen["saved"]
    options = {"spacing": 50.0, "band": 80.0, "capillaries": False, "device": "cpu"}
    assert post(url, "oxygen/options", {**options, "spacing": 0.5})[0] == 400
    assert post(url, "oxygen/options", {**options, "device": "tpu"})[0] == 400
    assert post(url, "oxygen/options", options) == (200, {"ok": True})
    assert app.panel["oxygen"]["band"] == 80.0 and "Result files" not in app.panel["oxygen"]["note"]
    assert post(url, "oxygen/run", {**options, "recompute": False}) == (200, {"ok": True})
    assert app.panel["oxygen"]["running"] and post(url, "oxygen/options", options)[0] == 400
    wait(lambda: not app.panel["oxygen"]["running"] and not app.panel["oxygen"]["busy"], 300)
    saved = folder / "whole_tree_results" / "spacing_50_band_80_vessels.npz"
    oxygen = app.panel["oxygen"]
    assert oxygen["error"] == "" and oxygen["current"] == saved.name and saved.is_file()
    assert saved.with_suffix(".json").is_file() and not list(saved.parent.glob(".running_*"))
    assert oxygen["saved"] and "A result for these options exists" in oxygen["note"]
    stamp = saved.stat().st_mtime_ns
    assert post(url, "oxygen/run", {**options, "recompute": False}) == (200, {"ok": True})  # shows the saved one
    assert not app.panel["oxygen"]["running"]
    wait(lambda: not app.panel["oxygen"]["busy"])
    assert saved.stat().st_mtime_ns == stamp
    assert post(url, "oxygen/run", {**options, "recompute": True}) == (200, {"ok": True})
    wait(lambda: not app.panel["oxygen"]["running"] and not app.panel["oxygen"]["busy"], 300)
    assert saved.stat().st_mtime_ns > stamp and app.panel["oxygen"]["error"] == ""
    stamp = saved.stat().st_mtime_ns
    assert post(url, "oxygen/run", {**options, "recompute": True}) == (200, {"ok": True})
    assert post(url, "oxygen/cancel", {}) == (200, {"ok": True})
    wait(lambda: not app.panel["oxygen"]["running"], 60)
    assert app.panel["oxygen"]["status"] in ("Cancelled", "")  # a run may finish before the cancel arrives
    assert saved.is_file() and not list(saved.parent.glob(".running_*"))
    if app.panel["oxygen"]["status"] == "Cancelled":
        assert saved.stat().st_mtime_ns == stamp


def test_hover_describes_the_vessel_under_the_mouse_in_one_line(viewer: tuple[App, str]) -> None:
    """The hover route names the vessel at a position given in global units (one solver cell each without images),
    and nothing away from vessels or for a malformed position."""
    app, url = viewer
    network = app.flow.result.network
    start, end = segment_ends(network)
    segment = int(np.argmax(network.diam))
    step = app.viewer.state.dimensions.scales[0] / 1e-6
    assert step == pytest.approx(50.0) and app.panel["flow"]["warnings"] == []
    middle = ((start[segment] + end[segment]) / 2 / step).tolist()
    status, answer = post(url, "flow/hover", {"position": middle})
    assert status == 200 and answer["text"].startswith(f"segment {network.segname[segment]},  nodes ")
    assert post(url, "flow/hover", {"position": [-1e6, -1e6, -1e6]}) == (200, {"text": ""})
    assert post(url, "flow/hover", {"position": "here"}) == (200, {"text": ""})


def test_a_box_solve_takes_the_xy_view_and_shows_its_layers(runner: tuple[App, str, Path]) -> None:
    """Without an xy view there is no box; the box is then the xy view's visible area (pixels times zoom around the
    view's centre) by a z thickness equal to its larger side, refused when its grid is too small; a run on the CPU
    shows the box layers and a summary; a cancelled run reports Cancelled."""
    from tests.test_oxygen_whole_tree import POINTS

    app, url, _ = runner
    assert post(url, "box/view", {"width": None, "height": None}) == (200, {"ok": True})
    assert app.panel["box"]["problem"].startswith("The box is the visible area of the xy view")
    centre = np.mean(POINTS, axis=0)
    with app.viewer.txn() as state:
        step = state.dimensions.scales[0] / 1e-6
        state.position = centre / step
        state.cross_section_scale = 2.0 / step  # 2 um per pixel
    assert post(url, "box/view", {"width": 200, "height": 150}) == (200, {"ok": True})
    wait(lambda: app.box.centre is not None and np.allclose(app.box.centre, centre) and app.box.pixel == 2.0)
    options = {"spacing": 40.0, "inlet": 75.0, "consumption": 1e-4, "device": "cpu"}
    assert post(url, "box/options", {**options, "inlet": 0.0})[0] == 400
    assert post(url, "box/options", {**options, "spacing": 300.0}) == (200, {"ok": True})
    assert app.panel["box"]["problem"].startswith("Zoom out to choose a box")
    assert post(url, "box/run", {**options, "spacing": 300.0})[0] == 400
    assert post(url, "box/options", options) == (200, {"ok": True})
    box = app.panel["box"]
    assert box["problem"] == "" and "estimate" in box["region"]
    assert box["region"].startswith("400 x 300 x 400 um (x, y, z)")
    low, high = app.box.box()
    assert np.allclose((low + high) / 2, centre)
    assert post(url, "box/run", options) == (200, {"ok": True})
    wait(lambda: not app.panel["box"]["running"], 300)
    box = app.panel["box"]
    assert box["error"] == "" and "iterations" in box["summary"].splitlines()[0]
    names = [name for name in layers(app) if name.startswith("box ")]
    assert [name.removesuffix(" - NOT CONVERGED") for name in names] == [
        "box tissue PO2 [mmHg]", "box vessel PO2 [mmHg]", "box outline"]  # fmt: skip
    assert post(url, "box/run", options) == (200, {"ok": True})
    assert post(url, "box/cancel", {}) == (200, {"ok": True})
    wait(lambda: not app.panel["box"]["running"], 60)
    assert app.panel["box"]["status"] in ("Cancelled", "")


def test_hovering_a_vessel_shows_its_values_over_the_viewer(viewer: tuple[App, str], page: Page) -> None:
    """With the mouse resting on a vessel in the xy view, the status line over the viewer names that segment."""
    app, _ = viewer
    network = app.flow.result.network
    start, end = segment_ends(network)
    segment = int(np.argsort(network.diam)[-2])  # another vessel than the click test's
    with app.viewer.txn() as state:
        for layer in state.layers:
            layer.visible = layer.name == "flow, log10 [nl/min]"
    _, box = view(app, page, "xy", (start[segment] + end[segment]) / 2, network.diam[segment] / 40)
    page.mouse.move(box["x"] + box["width"] / 2 - 3, box["y"] + box["height"] / 2)
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.locator("#hover").filter(has_text=f"segment {network.segname[segment]},").wait_for(timeout=10000)


def test_routes_refuse_a_wrong_token_host_or_content_type_and_bind_only_the_loopback(viewer: tuple[App, str]) -> None:
    """Every route (panel page, static files, event stream, actions, neuroglancer's page and data) refuses another
    Host; actions refuse another content type and oversized bodies; a wrong token finds nothing; the listening socket
    is bound to 127.0.0.1 only; responses carry Referrer-Policy no-referrer; a malformed token is refused at start."""
    import neuroglancer.server

    app, url = viewer
    base = url.split("/app/", 1)[0]
    key = str(app.viewer.state.layers["flow, log10 [nl/min]"].source[0].url).removeprefix("python://volume/")
    routes = [url, f"{url}static/panel.js", f"{url}api/state", f"{base}/v/{app.viewer.token}/",
              f"{base}/neuroglancer/mesh/{key}/1", f"{base}/neuroglancer/info/{key}"]  # fmt: skip
    for route in routes:
        assert request(route, headers={"Host": "attacker.example:80"})[0] == 403, route
        assert request(route)[1].get("referrer-policy") == "no-referrer", route
    wrong = url.replace(TOKEN, "w" * 40)
    other = "w" * 40
    assert [request(route)[0] for route in (wrong, f"{wrong}api/state", f"{base}/v/{other}/")] == [404] * 3
    action = f"{url}api/oxygen/load"
    body = json.dumps({"name": "good.npz"}).encode()
    assert request(action, "POST", body, {"Content-Type": "text/plain"})[0] == 415
    assert request(action, "POST", body, {"Content-Type": "application/json", "Host": "evil:1"})[0] == 403
    assert request(action, "POST", b" " * 70000, {"Content-Type": "application/json"})[0] == 413
    sockets = list(neuroglancer.server.global_server.http_server._sockets.values())
    assert sockets and all(sock.getsockname()[0] == "127.0.0.1" for sock in sockets)
    with pytest.raises(ValueError, match="token"):
        serve(NETWORK, token="short")
    with pytest.raises(ValueError, match="token"):
        serve(NETWORK, token="a.b" + "c" * 40)


def test_results_are_offered_by_path_and_spacing_is_rounded_as_the_name(runner: tuple[App, str, Path]) -> None:
    """A finished run's file is loaded by its path even when another offered file has the same name; options are
    rounded as the result's name and the runner's arguments write them, so a saved result is recognised."""
    app, url, folder = runner
    oxygen = app.oxygen
    name = "spacing_50_band_80_vessels.npz"
    target = folder / "whole_tree_results" / name
    oxygen.results[name] = folder / "elsewhere" / name  # a --result file with the standard name
    calls = []
    original = oxygen.request_load
    oxygen.request_load = lambda key: calls.append(oxygen.results[key]) or ""
    try:
        oxygen.offer_and_load(target)
        assert calls == [target] and oxygen.results[str(target)] == target
    finally:
        oxygen.request_load = original
        oxygen.results.pop(name)
        oxygen.results.pop(str(target), None)
    options = {"spacing": 50.0000001, "band": 80.00000004, "capillaries": False, "device": "cpu"}
    assert post(url, "oxygen/options", options) == (200, {"ok": True})
    assert (app.panel["oxygen"]["spacing"], app.panel["oxygen"]["band"]) == (50.0, 80.0)


def test_cancel_kills_a_running_worker_and_its_children(runner: tuple[App, str, Path], tmp_path: Path) -> None:
    """A flow run cancelled while its worker certainly still runs (a stand-in that waits) ends as Cancelled, and the
    worker, the process it started and the run's folder are gone."""
    import psutil

    app, url, _ = runner
    run = app.flow.run
    run.worker, run.parent = "tests.web_slow_worker", str(tmp_path)  # the run folder goes into this test's own
    found: list[Path] = []

    def started() -> bool:
        """Tell whether the stand-in wrote both process ids.

        Returns:
            True once the file holds two ids (it is then kept in `found`).
        """
        for path in tmp_path.glob("netflow_*/pids.txt"):
            if len(path.read_text(encoding="utf-8").split()) == 2:
                found.append(path)
                return True
        return False

    try:
        options = {"solver": "direct", "viscosity": True, "phase_separation": False, "hematocrit": 0.4}
        assert post(url, "flow/run", options) == (200, {"ok": True})
        wait(started, 60)
        pids = [int(pid) for pid in found[0].read_text(encoding="utf-8").split()]
        assert app.panel["flow"]["running"] and all(psutil.pid_exists(pid) for pid in pids)
        assert post(url, "flow/cancel", {}) == (200, {"ok": True})
        wait(lambda: not app.panel["flow"]["running"], 30)
        assert app.panel["flow"]["status"] == "Cancelled"
        wait(lambda: not any(psutil.pid_exists(pid) for pid in pids), 10)
        wait(lambda: not found[0].parent.exists(), 10)
    finally:
        run.worker, run.parent = "scripts.solver_worker", None


def test_po2_layers_share_the_highest_inlet_of_the_visible_ones(viewer: tuple[App, str]) -> None:
    """As napari's share_colorbar: with a whole-tree result at inlet 75 and a box result at inlet 100, every PO2 layer
    gets the limits 0 to 100 (colour bar, image shader, object colours), also while the box layers are hidden; removing
    the box result brings them back to 75."""
    from types import SimpleNamespace

    from scripts.web_layers import box_layers

    app, url = viewer
    load(app, url, "good.npz")
    with app.viewer.txn() as state:
        state.layers[TREE_PREFIX + "tissue PO2 [mmHg]"].visible = True
    names = app.flow.result.network.nodname[:2]
    cut = SimpleNamespace(nodname=names, cnode=np.array([[0.0, 0, 0], [100.0, 0, 0]]), segnodname=np.array([names]),
                          segname=np.array([1]), diam=np.array([10.0]), box=np.array([100.0, 100.0, 100.0]),
                          grid=np.array([2, 2, 2]))  # fmt: skip
    result = SimpleNamespace(
        po2=np.full((2, 2, 2), 50.0),
        pv=np.array([90.0]),
        ax=np.array([[50.0, 0, 0]]),
        mainseg=np.array([0]),
        pt=np.zeros((8, 3)),
        converged=True,
        iterations=1,
        warnings=[],
    )
    outcome = (cut, None, result, np.zeros((2, 2, 2), bool), 1.0)
    app.replace(lambda name: name.startswith("box "), box_layers(outcome, np.zeros(3), 100.0))

    def high() -> float:
        """Return the upper limit of the shown PO2 colour bar.

        Returns:
            mmHg.
        """
        return next(bar for bar in app.panel["colorbars"] if bar["label"] == PO2_BAR)["high"]

    wait(lambda: high() == 100.0 and "/ 100.0," in app.viewer.state.layers[TREE_PREFIX + "tissue PO2 [mmHg]"].shader)
    with app.viewer.txn() as state:
        for layer in state.layers:
            if layer.name.startswith("box "):
                layer.visible = False
    time.sleep(1)  # follow_state has seen the hidden layers
    assert high() == 100.0 and "/ 100.0," in app.viewer.state.layers[TREE_PREFIX + "tissue PO2 [mmHg]"].shader
    app.replace(lambda name: name.startswith("box "), [])
    wait(lambda: high() == 75.0 and "/ 75.0," in app.viewer.state.layers[TREE_PREFIX + "tissue PO2 [mmHg]"].shader)


def test_a_2d_pick_finds_a_vessel_off_the_slice_plane_along_the_view_normal(viewer: tuple[App, str]) -> None:
    """The 2D views draw the vessels of the whole depth, so a click or hover there picks along the view's normal (as
    napari does): a vessel 500 um below the slice is found with the normal and not without it (3D view picking)."""
    app, url = viewer
    network = app.flow.result.network
    start, end = segment_ends(network)
    segment = int(np.argmax(network.diam))
    step = app.viewer.state.dimensions.scales[0] / 1e-6
    above = ((start[segment] + end[segment]) / 2 + [0.0, 0.0, 500.0]) / step
    text = post(url, "flow/hover", {"position": above.tolist(), "normal": [0, 0, 1]})[1]["text"]
    assert text.startswith(f"segment {network.segname[segment]},")
    assert post(url, "flow/hover", {"position": above.tolist(), "normal": None}) == (200, {"text": ""})
    status, answer = post(url, "flow/pick", {"position": above.tolist(), "normal": [0, 0, -1]})
    assert status == 200 and answer["details"] == app.panel["flow"]["details"]
    assert app.panel["flow"]["details"].startswith(f"segment {network.segname[segment]}\n")
    assert post(url, "flow/pick", {"position": [0, 0, "x"], "normal": None})[0] == 400


def test_a_result_with_nerve_regions_shows_their_lines_and_a_hidden_labels_layer(viewer: tuple[App, str]) -> None:
    """A result of a run with --regions (direction A) loads: the summary lists each region, the core depth and the
    oxygen entering the nerve, as the napari panel does, plus the legend of the hidden nerve regions layer (labels 1
    sheath, 2 gap, 3 core); a result without regions then removes that layer."""
    app, url = viewer
    folder = app.oxygen.results["good.npz"].parent
    write_result(folder / "regions.npz", app.flow.result.network, regions=True)
    try:
        app.oxygen.offer_and_load(folder / "regions.npz")
        wait(lambda: app.panel["oxygen"]["current"] == "regions.npz" and not app.panel["oxygen"]["busy"])
        summary = app.panel["oxygen"]["summary"]
        assert app.panel["oxygen"]["error"] == ""
        sheath = "region sheath: 0.0 mm3, mean 30.0, median 30.0 mmHg, 0.0 % below 10 mmHg; uses 1e-09 cm3 O2/s"
        assert f"{sheath} (50 % of its demand)" in summary
        assert "core PO2 falls below 1 mmHg at 150 um depth" in summary
        assert "  without the excluded outline (17 % of the core surface): 200 um" in summary
        assert "oxygen entering gap + core by diffusion: 3e-07 cm3 O2/s" in summary
        assert "net oxygen outflow from sheath + gap + core by diffusion: 1e-08 cm3 O2/s" in summary
        assert summary.count("without the excluded outline") == 1 and REGION_LEGEND in summary
        layer = app.viewer.state.layers[TREE_PREFIX + "nerve regions"]
        assert not layer.visible and sorted(int(k) for k in layer.segments) == [1, 2, 3]
        load(app, url, "good.npz")
        assert TREE_PREFIX + "nerve regions" not in layers(app) and REGION_LEGEND not in app.panel["oxygen"]["summary"]
    finally:
        app.oxygen.results.pop("regions.npz", None)


def test_the_server_is_secured_before_it_listens_and_redacts_the_token(
    viewer: tuple[App, str], caplog: pytest.LogCaptureFixture
) -> None:
    """The neuroglancer server got the guard and an 8 MiB request limit in the call that started listening; a larger
    body is refused before any handler; a POST from another site's page (Origin) is refused, also on neuroglancer's
    own state route; the token never reaches the log (an uncaught error in neuroglancer's action route logs its
    URL)."""
    import neuroglancer.server

    from scripts.web_viewer import MAX_REQUEST_BYTES

    app, url = viewer
    token = app.viewer.token  # neuroglancer's own routes use the viewer's token
    server = neuroglancer.server.global_server
    assert neuroglancer.server.Server._attempt_to_start_server.secured
    assert server.http_server.max_buffer_size == server.http_server.conn_params.max_body_size == MAX_REQUEST_BYTES
    base = url.split("/app/", 1)[0]
    try:
        status = request(f"{base}/action/{token}", "POST", b" " * (MAX_REQUEST_BYTES + 1))[0]
    except (ConnectionError, http.client.HTTPException):
        status = 400  # tornado may also drop the connection
    assert status == 400
    json_post = {"Content-Type": "application/json", "Origin": "https://attacker.example"}
    assert request(f"{url}api/oxygen/load", "POST", b"{}", json_post)[0] == 403
    assert request(f"{base}/state/{token}", "POST", b"{}", {"Origin": "https://attacker.example"})[0] == 403
    same = {"Content-Type": "application/json", "Origin": base}
    assert request(f"{url}api/oxygen/load", "POST", b'{"name": "nothing"}', same)[0] == 400  # refused by the action
    with caplog.at_level(logging.ERROR, logger="tornado.application"):
        assert request(f"{base}/action/{token}", "POST", b"not json")[0] == 500
        wait(lambda: "Uncaught exception" in caplog.text, 10)
    assert "<token>" in caplog.text and token not in caplog.text


def test_chunks_of_the_vessel_meshes_and_hand_made_scales_are_refused(viewer: tuple[App, str]) -> None:
    """A tube layer's placeholder volume answers no chunk (400), and a whole-tree volume refuses scales the client
    never asks for (not powers of two, far from isotropic) and requests that read too much, but serves its own."""
    app, url = viewer
    base = url.split("/app/", 1)[0]
    tubes = str(app.viewer.state.layers["flow, log10 [nl/min]"].source[0].url).removeprefix("python://volume/")
    assert request(f"{base}/neuroglancer/npz/{tubes}/1,1,1/0,0,0/64,64,64")[0] == 400
    load(app, url, "good.npz")
    tissue = app.viewer.state.layers[TREE_PREFIX + "tissue PO2 [mmHg]"].source[0].url
    key = str(tissue).removeprefix("python://volume/")
    assert request(f"{base}/neuroglancer/npz/{key}/1,1,1/0,0,0/4,4,4")[0] == 200
    for scale in ("3,3,3", "1,64,64", "0,1,1"):
        assert request(f"{base}/neuroglancer/npz/{key}/{scale}/0,0,0/1,1,1")[0] == 400, scale


def test_a_3d_pick_follows_the_camera_ray_through_the_mouse(viewer: tuple[App, str], page: Page) -> None:
    """In the 3D view the page sends the ray from the camera through the mouse: it passes through the surface point
    under the mouse, and the vessel there is named; the server picks along the ray only forward of the camera, so a
    position on anything in front (an image slice) does not hide the vessel."""
    app, url = viewer
    network = app.flow.result.network
    start, end = segment_ends(network)
    segment = int(np.argsort(network.diam)[-3])
    with app.viewer.txn() as state:
        for layer in state.layers:
            layer.visible = layer.name == "flow, log10 [nl/min]"
        step = state.dimensions.scales[0] / 1e-6
        state.layout = "3d"
        state.position = (start[segment] + end[segment]) / 2 / step
        state.projection_scale = 20 * network.diam[segment] / step
    panel = page.frame_locator("#viewer").locator(".neuroglancer-panel").first
    time.sleep(3)
    page.evaluate("""() => { window.__picks = []; const original = window.fetch;
      window.fetch = (url, options) => { if (String(url).includes('flow/hover')) window.__picks.push(options.body);
        return original(url, options); }; }""")
    box = panel.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2 - 3, box["y"] + box["height"] / 2)
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.locator("#hover").filter(has_text=f"segment {network.segname[segment]},").wait_for(timeout=10000)
    sent = json.loads(page.evaluate("() => window.__picks[window.__picks.length - 1]"))
    ray, point = sent["ray"], np.array(sent["position"])
    assert sent["normal"] is None and ray["pixel"] > 0
    origin, direction = np.array(ray["origin"]), np.array(ray["direction"]) / np.linalg.norm(ray["direction"])
    offset = point - origin
    assert np.linalg.norm(offset - (offset @ direction) * direction) < 3 * ray["pixel"]  # the point lies on the ray
    ahead = {**sent, "position": (origin + 0.01 * (offset @ direction) * direction).tolist()}  # something in front
    assert post(url, "flow/hover", ahead)[1]["text"].startswith(f"segment {network.segname[segment]},")
    behind = {**sent, "ray": {**ray, "origin": (point + 5 * network.diam[segment] / step * direction).tolist()}}
    assert post(url, "flow/hover", behind)[1]["text"] != post(url, "flow/hover", sent)[1]["text"]


def test_the_view_only_link_looks_but_changes_nothing(viewer: tuple[App, str]) -> None:
    """The view-only token has its own panel page and event stream (state marked view_only), hover and pick answer
    there (a pick's details come back to the page only), and every other action route answers 403 and changes
    nothing; the iframe address is neuroglancer's own token, neither panel token."""
    app, url = viewer
    view = app.view_url
    assert view.startswith("http://127.0.0.1:") and view != url and app.viewer.token not in view
    assert request(view)[0] == 200
    state = json.loads(request(f"{view}api/state")[2])["state"]
    assert state["view_only"] is True and state["viewer_url"] == f"/v/{app.viewer.token}/"
    before = app.snapshot()[1]
    sections = {"oxygen": ("load", "options", "run", "cancel"), "box": ("options", "run", "cancel", "view"),
                "flow": ("run", "cancel"), "imaging": ("volume",)}  # fmt: skip
    for section, actions in sections.items():
        for action in actions:
            answer = post(view, f"{section}/{action}", {"name": "good.npz", "on": True})
            assert answer[0] == 403 and "view-only" in answer[1]["error"], (section, action)
    assert app.snapshot()[1] == before
    network = app.flow.result.network
    start, end = segment_ends(network)
    segment = int(np.argmax(network.diam))
    middle = ((start[segment] + end[segment]) / 2 / (app.viewer.state.dimensions.scales[0] / 1e-6)).tolist()
    assert post(view, "flow/hover", {"position": middle})[1]["text"].startswith(f"segment {network.segname[segment]},")
    status, answer = post(view, "flow/pick", {"position": middle, "normal": None})
    assert status == 200 and answer["details"].startswith(f"segment {network.segname[segment]}\n")
    assert app.snapshot()[1] == before  # the shared panel did not change
    with pytest.raises(ValueError, match="differ"):
        serve(NETWORK, token="s" * 32, view_token="s" * 32)


def test_the_view_only_page_hides_every_control_that_changes_something(viewer: tuple[App, str], page: Page) -> None:
    """Opened with the view-only token, the panel shows the shared-view note and hides the run, load, option and 3D
    switch controls; a click on a vessel shows its details on that page only."""
    app, _ = viewer
    page.goto(app.view_url)
    try:
        page.locator("#view-only").wait_for()
        assert "shared" in page.locator("#view-only").inner_text()
        for control in ("#flow-run", "#flow-solver", "#box-run", "#box-spacing", "#oxygen-load", "#oxygen-run",
                        "#oxygen-spacing"):  # fmt: skip
            assert not page.locator(control).is_visible(), control
        assert not page.locator("#box").is_visible()  # nothing to show there without a box result
        network = app.flow.result.network
        start, end = segment_ends(network)
        segment = int(np.argmax(network.diam))
        with app.viewer.txn() as state:
            for layer in state.layers:
                layer.visible = layer.name == "flow, log10 [nl/min]"
        shared = app.panel["flow"]["details"]
        _, box = view(app, page, "xy", (start[segment] + end[segment]) / 2, network.diam[segment] / 40)
        page.mouse.move(box["x"] + box["width"] / 2 - 3, box["y"] + box["height"] / 2)
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.locator("#flow-details").filter(has_text=f"segment {network.segname[segment]}").wait_for(timeout=10000)
        assert app.panel["flow"]["details"] == shared
    finally:
        page.goto(app.view_url.replace(app.view_url.split("/app/")[1].strip("/"), TOKEN))
        page.locator("#flow-summary").wait_for()


def test_the_panel_state_is_long_polled(viewer: tuple[App, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """api/state answers at once for another version, waits for a change of the page's own version (answering the
    new one), and answers the same version after POLL_SECONDS without news, so proxies never see an idle request."""
    import scripts.web_viewer as web

    app, url = viewer
    first = json.loads(request(f"{url}api/state?after=-1")[2])
    assert first["state"]["title"] and first["version"] == app.snapshot()[0]
    monkeypatch.setattr(web, "POLL_SECONDS", 1.0)
    for _ in range(10):  # the panel page of other tests may still change the state now and then
        version, start = app.snapshot()[0], time.monotonic()
        if json.loads(request(f"{url}api/state?after={version}")[2])["version"] == version:
            break
    assert 0.9 < time.monotonic() - start < 5
    monkeypatch.setattr(web, "POLL_SECONDS", 20.0)
    version = app.snapshot()[0]
    threading.Timer(0.5, lambda: app.update("flow", details="long poll test")).start()
    start = time.monotonic()
    while time.monotonic() - start < 5:  # each answer is a newer version; the test's change comes within 0.5 s
        answer = json.loads(request(f"{url}api/state?after={version}")[2])
        assert answer["version"] > version
        version = answer["version"]
        if answer["state"]["flow"]["details"] == "long poll test":
            break
    assert answer["state"]["flow"]["details"] == "long poll test" and time.monotonic() - start < 5
    app.update("flow", details="")


@pytest.mark.parametrize("mode", ["ok", "429"])
def test_a_quick_tunnel_gives_its_host_or_says_why_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """start_tunnel runs cloudflared (here a stand-in), takes the trycloudflare host from its log and leaves it running
    until terminated; a cloudflared that gives no address ends with its last message in the error."""
    import psutil

    import scripts.web_viewer as web
    from scripts.viewer_core import terminate

    program = tmp_path / "cloudflared.cmd"
    program.write_text(f'@"{sys.executable}" "{ROOT / "tests" / "fake_cloudflared.py"}" %*\n', encoding="utf-8")
    monkeypatch.setattr(web.shutil, "which", lambda name: str(program))
    monkeypatch.setenv("FAKE_CLOUDFLARED", mode)
    monkeypatch.setattr(web, "TUNNEL_SECONDS", 20.0)
    if mode == "429":
        with pytest.raises(RuntimeError, match="status 429"):
            web.start_tunnel(8899)
        return
    host, process, job = web.start_tunnel(8899)
    try:
        assert host == "fake-quick-tunnel.trycloudflare.com" and process.poll() is None
        started = psutil.Process(process.pid).children(recursive=True)  # the stand-in under its cmd.exe
        assert started
    finally:
        terminate(process, job)
    assert process.poll() is not None
    assert not psutil.wait_procs(started, timeout=10)[1]  # every process it started is gone too


def test_a_fresh_viewer_shows_its_data_without_any_interaction(tmp_path: Path, page: Page) -> None:
    """Opened and left alone, the default views fill: the vessel meshes and image chunks are requested and the 3D view
    and a 2D view hold coloured pixels. The waiting is done with Playwright's own wait_for_timeout: a Python
    time.sleep blocks Playwright's driver connection, and Chromium's chunk worker then stays paused, which looks like
    a viewer that never loads (the empty views seen 2026-11-23 were that)."""
    from io import BytesIO

    from PIL import Image

    write_ims(tmp_path / "image.ims", channels=1, levels=3)
    app, url = serve(NETWORK, images=(tmp_path / "image.ims",), token="fresh-" + "f" * 32)
    try:
        context = page.context.browser.new_context(viewport={"width": 1600, "height": 1000})  # a fresh browser tab
        fresh = context.new_page()
        kinds: Counter = Counter()
        fresh.on("response", lambda r: kinds.update([r.url.split("/neuroglancer/")[1].split("/")[0]])
                 if "/neuroglancer/" in r.url and r.status == 200 else None)  # fmt: skip
        fresh.goto(url, wait_until="domcontentloaded")
        panels = fresh.frame_locator("#viewer").locator(".neuroglancer-panel")
        filled = []
        for _ in range(60):
            fresh.wait_for_timeout(1000)
            if kinds["mesh"] and kinds["npz"] and panels.count() >= 4:
                shots = [np.asarray(Image.open(BytesIO(panels.nth(i).screenshot())).convert("RGB")) for i in range(4)]
                filled = [int(((shot.max(axis=2) - shot.min(axis=2)) > 40).sum()) for shot in shots]
                if filled[0] > 1000 and max(filled[1:]) > 1000:
                    break
        context.close()
        assert kinds["mesh"] and kinds["npz"], dict(kinds)
        assert filled and filled[0] > 1000 and max(filled[1:]) > 1000, filled  # coloured pixels in 3D and in 2D
    finally:
        for ims in app.files:
            ims.close()


def test_the_wheel_zooms_every_view_and_shift_wheel_steps_slices(viewer: tuple[App, str], page: Page) -> None:
    """As in napari: a wheel notch (100 px) zooms by 1.284 (about 2.8 notches per factor 2) in a 2D view, around the
    mouse, and in the 3D view; Ctrl+wheel zooms too; Shift+wheel moves one slice per notch and leaves the zoom; the
    panel shows the bindings."""
    app, _ = viewer
    step = math.exp(100 * 0.5 / 200)  # neuroglancer's exp(deltaY / 200) on half the delta (panel.js WHEEL_SCALE)
    assert page.locator("#keys").inner_text().startswith("Wheel: zoom")

    def settled(read: Callable[[], float], before: float) -> float:
        """Wait until a state value changed and stopped changing (Playwright waits keep the browser running).

        Args:
            read: Reads the value from the Python-side state.
            before: The value before the wheel.

        Returns:
            The settled value.
        """
        value = read()
        for _ in range(50):
            page.wait_for_timeout(200)
            if read() != before and read() == value:
                break
            value = read()
        return read()

    for layout, read in (("xy", lambda: float(app.viewer.state.cross_section_scale)),
                         ("3d", lambda: float(app.viewer.state.projection_scale))):  # fmt: skip
        with app.viewer.txn() as state:
            state.layout = layout
        page.wait_for_timeout(1500)
        box = page.frame_locator("#viewer").locator(".neuroglancer-panel").first.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2 + 40, box["y"] + box["height"] / 2 + 20)
        before, position = read(), np.array(app.viewer.state.position, float)
        for _ in range(3):
            page.mouse.wheel(0, -100)
            page.wait_for_timeout(100)
        zoomed = settled(read, before)
        assert zoomed / before == pytest.approx(step**-3, rel=0.02), layout
        moved = np.array(app.viewer.state.position, float) - position
        if layout == "xy":  # around the mouse: the centre moves towards it, in the plane only
            assert moved[0] > 0 and moved[1] > 0 and moved[2] == 0
        page.keyboard.down("Control")
        page.mouse.wheel(0, 100)
        page.keyboard.up("Control")
        assert settled(read, zoomed) / zoomed == pytest.approx(step, rel=0.02), layout
    # slices: in the xz view (the example network is flat in z), along y, one slice per notch, the zoom unchanged
    with app.viewer.txn() as state:
        state.layout = "xz"
    page.wait_for_timeout(1500)
    box = page.frame_locator("#viewer").locator(".neuroglancer-panel").first.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    y, scale = float(app.viewer.state.position[1]), float(app.viewer.state.cross_section_scale)
    page.keyboard.down("Shift")
    for _ in range(2):
        page.mouse.wheel(0, 100)
        page.wait_for_timeout(100)
    page.keyboard.up("Shift")
    settled(lambda: float(app.viewer.state.position[1]), y)
    assert 1 <= abs(float(app.viewer.state.position[1]) - y) <= 2.5  # snapped to slice centres
    assert float(app.viewer.state.cross_section_scale) == scale
