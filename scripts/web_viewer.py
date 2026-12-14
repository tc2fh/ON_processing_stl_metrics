#!/usr/bin/env python3
"""Web viewer of vessel networks, blood flow and oxygen results: neuroglancer for the views and a control panel.

The web counterpart of scripts/view_netflow_napari.py. One process: the neuroglancer Python server (tornado, bound to
127.0.0.1 only) serves the neuroglancer client, its python:// data sources and, through routes added to its own
application, the panel page under two tokens (each URL is its own key): /app/TOKEN/ controls everything, and
/app/VIEW_TOKEN/ is view-only (it can look, hover and click vessels; the actions that change, run or load answer 403
and its panel hides them). Both pages show the same neuroglancer viewer (its own token, in an iframe beside the
panel), so everyone sees and moves one shared view. The panel receives its whole state by long polling whenever it
changes (StateHandler) and acts through small POSTs; the page also sends the mouse position (hover and click) with
the line along which the view under the mouse picks a vessel, as napari does. Rotating, zooming and slicing run in the
browser without round trips, so the viewer stays usable over a slow, high-latency link (for example a tunnel to this
port; --tunnel cloudflare starts a Cloudflare quick tunnel and prints its public addresses).

Panel sections: "Blood flow" shows the network's flow solution (one tube layer per quantity, of which one is visible
at a time, boundary nodes and node pressures), describes the vessel clicked in the viewer and re-runs the simulation
in a separate, killable process (scripts.solver_worker); "Oxygen: whole tree" shows a saved result of
scripts.oxygen_whole_tree (the .npz files in TREE/whole_tree_results and the ones named with --result) or runs it on the
tree (when --params is the tree folder's RheolParams.dat); "Imaging" lists the Imaris files and switches the 3D view
between the images' slice planes and the whole volume with nothing clipped (App.set_whole_volume). Colour bars of the
visible layers sit above the sections; the PO2 layers share one.

Usage: python -m scripts.web_viewer --network TREE/Network.dat [--params RheolParams.dat] [--solver sor|direct]
    [--mesh STL]... [--skeleton SWC]... [--result OUT.npz]... [--image IMS]... [--labels IMS]... [--port 8800]
    [--token TOKEN] [--view-token TOKEN] [--allowed-host HOST]... [--tunnel cloudflare]
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import dataclasses
import json
import logging
import os
import pickle
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from urllib.parse import urlsplit

import greens
import netflow
import neuroglancer
import neuroglancer.server
import numpy as np
import tornado.iostream
import tornado.web

from scripts.ims_io import ImsFile
from scripts.netflow_to_greens import MAX_GRID_POINTS
from scripts.oxygen_defaults import INLET_PO2, NERVE_PARAMS
from scripts.viewer_core import (
    QUANTITIES,
    TREE_FOLDER,
    WARN_SECONDS,
    check_tree,
    describe_segment,
    estimate_seconds,
    grid_solver_has_gpu,
    install_tree_result,
    pick_segment,
    saved_tree_result,
    spawn,
    terminate,
    tree_notes,
    tree_result,
    tree_run_arguments,
    tree_summary,
)
from scripts.web_layers import (
    BOX_PREFIX,
    NODE_BAR,
    PO2_BAR,
    REGION_LEGEND,
    TREE_PREFIX,
    Shown,
    box_layers,
    box_summary,
    channel_range,
    colour_table,
    flow_layers,
    hex_colours,
    image_shader,
    ims_layers,
    key_colours,
    skeleton_layer,
    surface_layer,
    whole_tree_layers,
)

STATIC = Path(__file__).resolve().parent / "web_static"
POLL_SECONDS = 20.0  # a state request without news answers after this long (proxies drop idle requests at 100 s)
CLICK_PIXELS = 3.0  # a click this many pixels of a 2D view outside a vessel wall still picks it
FLOW_NAMES = [name for _, name, _ in QUANTITIES]
FLOW_LAYERS = (*FLOW_NAMES, "boundary nodes", NODE_BAR)
TUBES = (TREE_PREFIX + "vessel PO2", BOX_PREFIX + "vessel PO2")  # tube layers that take turns with the flow quantities
VIEW_PIXELS = 420  # the data's longest side spans this many pixels of a 2D view at the start
# The mouse wheel in every view: zoom (napari's wheel; neuroglancer's own wheel steps through slices and zooms only with
# Ctrl, which stays), Shift+wheel one slice per step (neuroglancer's: ten). ",", "." step slices too (its defaults).
WHEEL_BINDINGS = {"at:wheel": "zoom-via-wheel", "at:shift+wheel": "z+1-via-wheel"}
VIEW_ACTIONS = {("flow", "hover"), ("flow", "pick")}  # the actions a view-only link may use (they change nothing)
CLOUDFLARED = Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe")  # used when cloudflared is not on PATH
TUNNEL_SECONDS = 60.0  # the longest wait for a quick tunnel's address
VOLUME_SAMPLES = 512  # depth samples of the whole-volume 3D view's projections (finer levels for more)
STEP_UM = 50.0  # the 2D views' slice step without images: one cell of the default whole-tree grid
VIEWS = ("xy", "xz", "yz")  # the 2D views beside the large 3D view
ORIENTATIONS = {"xy": [0.0, 0.0, 0.0, 1.0], "xz": [0.5**0.5, 0.0, 0.0, 0.5**0.5], "yz": [0.0, 0.5**0.5, 0.0, 0.5**0.5]}
SECTION_PIXELS = 3 * VIEW_PIXELS  # an image slice in the 3D view spans three times the data's longest side
GIB = 2**30
LIST_PIXELS = 310  # width of neuroglancer's layer list on the left: one row per layer, as napari's
CACHE_SECONDS = 2.0  # how often the panel's Imaris cache line is refreshed
NO_XY_VIEW = "The box is the visible area of the xy view: show an xy view (the panel measures its size)."
INLET_RANGE = (1.0, 760.0)  # mmHg, as the napari panel: no oxygen at the inlet is no model
MAX_BODY_BYTES = 64 * 1024  # the largest action body accepted
MAX_REQUEST_BYTES = 8 * 1024 * 1024  # the largest request the server buffers (neuroglancer's state posts included)
ALLOWED_HOSTS: set[str] = set()  # Host headers the server answers (its own address and the allowed tunnel hosts)
TOKENS: set[str] = set()  # the viewers' tokens, redacted from logs
OUTDATED = "OUTDATED: the NetFlow result has changed since this result was shown."


class Compress(tornado.web.GZipContentEncoding):
    """Gzip text and mesh responses for clients that accept it, but not event streams (neuroglancer's own state stream
    must not be buffered) and not volume chunks (neuroglancer's npz chunks are zlib-compressed already)."""

    def __init__(self, request: tornado.httputil.HTTPServerRequest) -> None:
        """Decide per request.

        Args:
            request: The request.

        Returns:
            None.
        """
        super().__init__(request)
        self._gzipping = self._gzipping and not request.path.startswith("/neuroglancer/npz/")

    def _compressible_type(self, ctype: str) -> bool:
        """Tell whether a content type is compressed.

        Args:
            ctype: Content type without parameters.

        Returns:
            True for tornado's text types and application/octet-stream, False for text/event-stream.
        """
        if ctype == "text/event-stream":
            return False
        return ctype == "application/octet-stream" or super()._compressible_type(ctype)


class WorkerRun:
    """One job of scripts.solver_worker at a time in a separate process, fed and read through files in a fresh temp
    folder; a thread waits for it, so nothing blocks. The process dies with the viewer (scripts.viewer_core.spawn),
    and the folder (also the solver's own TEMP) is deleted after the run ended in any way."""

    worker = "scripts.solver_worker"  # the module run with -m (tests substitute one that waits)
    parent: str | None = None  # where the run folders go (None: the system's temp folder; tests use their own)

    def __init__(self) -> None:
        """Create an idle runner.

        Returns:
            None.
        """
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.job: int | None = None
        self.cancelled = False

    def start(
        self, kind: str, arguments: tuple, tick: Callable[[int], None], done: Callable[[object, str], None]
    ) -> str:
        """Start a job unless one runs.

        Args:
            kind: Job kind of scripts.solver_worker ("netflow", "oxygen", "whole_tree").
            arguments: Its picklable arguments.
            tick: Called about every second while the job runs, with the elapsed whole seconds (waiting thread).
            done: Called once when the job ended, with (outcome, "") on success, (None, one-line error) on failure
                and (None, "") when cancelled (waiting thread).

        Returns:
            "" if the job runs, else why not.
        """
        with self.lock:
            if self.process is not None:
                return "a run is in progress"
            folder = Path(tempfile.mkdtemp(prefix=f"{kind}_", dir=self.parent))
            command = [sys.executable, "-m", self.worker, str(folder / "job.pkl"),
                       str(folder / "result.pkl")]  # fmt: skip
            try:
                (folder / "tmp").mkdir()
                with open(folder / "job.pkl", "wb") as file:
                    pickle.dump((kind, arguments), file)
                environment = {**os.environ, "TEMP": str(folder / "tmp"), "TMP": str(folder / "tmp")}
                with open(folder / "stderr.txt", "wb") as errors:
                    self.process, self.job = spawn(
                        command, cwd=WORKSPACE, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=errors,
                    )  # fmt: skip
            except Exception as error:  # noqa: BLE001 - whatever fails here must become a message
                shutil.rmtree(folder, ignore_errors=True)
                return f"the solver could not be started: {error}"
            self.cancelled = False
            threading.Thread(target=self.wait, args=(folder, tick, done), daemon=True).start()
            return ""

    def wait(self, folder: Path, tick: Callable[[int], None], done: Callable[[object, str], None]) -> None:
        """Wait for the process, then take over its result, error or death and clean up (waiting thread).

        Args:
            folder: The run's temp folder.
            tick: See start.
            done: See start.

        Returns:
            None.
        """
        started, process = time.monotonic(), self.process
        while True:
            try:
                code = process.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                tick(int(time.monotonic() - started))
        outcome, error = None, ""
        if not self.cancelled:
            try:
                with open(folder / "result.pkl", "rb") as file:
                    succeeded, payload = pickle.load(file)  # written by the worker into this run's own folder
                outcome, error = (payload, "") if succeeded else (None, f"Run failed: {payload[1]}")
            except FileNotFoundError:
                lines = (folder / "stderr.txt").read_text(errors="replace").strip().splitlines()
                error = f"Run failed: solver process exited with code {code}" + (f": {lines[-1]}" if lines else "")
            except Exception as problem:  # noqa: BLE001 - an unreadable result must end the run with a message
                error = f"Run failed: the result could not be read: {problem}"
        with self.lock:
            job, self.process, self.job = self.job, None, None
        terminate(process, job)  # its descendants too, and closes the job handle
        for _ in range(100):  # a dying process may hold a file for a moment
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                break
            time.sleep(0.05)
        done(outcome, error)

    def cancel(self) -> None:
        """Kill the running job, if any; its done callback then reports the cancellation.

        Returns:
            None.
        """
        with self.lock:
            if self.process is not None:
                self.cancelled = True
                self.process.kill()


class App:
    """One viewer: the neuroglancer viewer and the panel state.

    The panel state is changed under `lock` by any thread; every change wakes the event streams on the server's
    event loop. Layers are replaced in single state transactions (replace), and every neuroglancer state change
    updates the colour bars of the visible layers (follow_state). A vessel under the mouse is found with vessel_at.
    """

    def __init__(self, viewer: neuroglancer.Viewer, title: str) -> None:
        """Set up an empty panel.

        Args:
            viewer: The neuroglancer viewer (its server runs).
            title: Panel title.

        Returns:
            None.
        """
        self.viewer, self.loop = viewer, neuroglancer.server.global_server.loop
        self.lock = threading.Lock()
        self.version = 0
        self.listeners: set[asyncio.Event] = set()  # one per waiting state request, used on the event loop only
        self.bars: dict[str, dict] = {}  # the colour bar of every layer that has one, by layer name
        self.bars_lock = threading.Lock()  # replace writes the bars on any thread, follow_state reads them
        self.visible: set[str] = set()
        self.hiding: set[str] = set()  # layers this App is about to hide
        self.flow: FlowSection | None = None
        self.oxygen: OxygenSection | None = None
        self.box: BoxSection | None = None
        self.files: list[ImsFile] = []  # open Imaris files whose layers are shown
        self.view_url = ""  # the view-only panel URL (serve)
        self.channels: list[str] = []  # the image channel layers, maximum projections in the whole-volume 3D view
        self.slices: object = "3d"  # the 3D view's layout with the images' slice planes (set_whole_volume)
        self.depth = 0.0  # the whole-volume 3D view's depth range, global units: the data's diagonal
        self.panel = {
            "title": title, "viewer_url": f"/v/{viewer.token}/", "colorbars": [], "flow": None, "box": None,
            "oxygen": None, "imaging": None,
        }  # fmt: skip
        viewer.shared_state.add_changed_callback(self.follow_state)
        with viewer.config_state.txn() as config:
            config.show_layer_panel = False  # the layers are listed in a side panel (state.layer_list_panel)
            for event, action in WHEEL_BINDINGS.items():  # wheel zooms, as in napari (neuroglancer's wheel slices)
                config.input_event_bindings.data_view[event] = action

    def update(self, section: str | None, **fields: object) -> None:
        """Change panel fields and wake the waiting state requests if anything changed.

        Args:
            section: "flow" or "oxygen" for fields of that section, None for top-level fields.
            **fields: New values.

        Returns:
            None.
        """
        with self.lock:
            target = self.panel if section is None else self.panel[section]
            changed = any(target[key] != value for key, value in fields.items())
            target.update(fields)
            self.version += changed
        if changed:
            self.loop.call_soon_threadsafe(lambda: [event.set() for event in self.listeners])

    def snapshot(self, view_only: bool = False) -> tuple[int, str]:
        """Return the panel state as JSON with its version.

        Args:
            view_only: For a page opened with the view-only token: the state says so ("view_only"), and the page then
                hides the controls that change anything.

        Returns:
            (version, JSON text).
        """
        with self.lock:
            return self.version, json.dumps({**self.panel, "view_only": view_only})

    def replace(self, old: Callable[[str], bool], shown: list[Shown]) -> None:
        """Replace layers in one state transaction: the new ones take the place of the first layer whose name passes
        `old` (or go to the end), those layers go, and a new layer named like a removed one keeps its visibility.
        Then all PO2 layers (whole tree and box, hidden ones too) get the limits 0 to the highest inlet PO2 among them,
        exactly as napari's share_colorbar sets them when a layer is added or removed (showing or hiding a layer
        changes nothing): tissue layers a new shader, vessel and tip layers new object colours.

        Args:
            old: Tells whether a layer (by name) goes.
            shown: The new layers.

        Returns:
            None.
        """
        with self.bars_lock:
            bars = {name: bar for name, bar in self.bars.items() if not old(name)}
            bars.update({name: bar for name, _, _, bar in shown if bar is not None})
            po2 = [bar for bar in bars.values() if bar["label"] == PO2_BAR]
            for bar in po2:  # napari's share_colorbar: 0 to the highest inlet of all PO2 layers, hidden ones too
                bar["high"] = max(other["inlet"] for other in po2)
            self.bars = bars
        with self.viewer.txn() as state:
            kept = list(state.layers)
            visible = {layer.name: layer.visible is not False for layer in kept}
            place = next((i for i, layer in enumerate(kept) if old(layer.name)), len(kept))
            new = [neuroglancer.ManagedLayer(name, layer, visible=visible.get(name, shown_visible))
                   for name, layer, shown_visible, _ in shown]  # fmt: skip
            state.layers.clear()
            state.layers.extend(
                [layer for layer in kept[:place] if not old(layer.name)]
                + new
                + [layer for layer in kept[place:] if not old(layer.name)]
            )
            names = [layer.name for layer in state.layers]
            for layer in state.layers:  # every PO2 layer gets the shared limits
                bar = bars.get(layer.name)
                if bar is not None and bar["label"] == PO2_BAR and bar.get("image"):
                    layer.shader = image_shader(colour_table("po2"), bar["low"], bar["high"])
                elif bar is not None and bar["label"] == PO2_BAR and "values" in bar:
                    layer.segment_colors = key_colours(bar["values"], "po2", bar["low"], bar["high"])
            groups = [state.layout] if isinstance(state.layout, neuroglancer.StackLayout) else []
            while groups:  # the views of a row or column layout list their layers; a plain layout shows them all
                group = groups.pop()
                for child in group.children:
                    if isinstance(child, neuroglancer.StackLayout):
                        groups.append(child)
                    else:
                        child.layers = names
        self.follow_state()

    def follow_state(self) -> None:
        """Keep at most one tube layer visible (the one shown last: a flow quantity or the vessel PO2 of a whole-tree
        or box result, as napari shows one flow quantity at a time) and show the colour bars of the visible layers in
        layer order, one per label (the PO2 layers share one). Called on every neuroglancer state change,
        so it reads the raw state only.

        Returns:
            None.
        """
        raw = self.viewer.shared_state.raw_state
        names = [layer.get("name", "") for layer in raw.get("layers", []) if layer.get("visible", True)]
        if self.box is not None and "position" in raw and "dimensions" in raw:  # the box follows the xy view
            scales = [raw["dimensions"][axis][0] / 1e-6 for axis in ("x", "y", "z")]
            centre = np.asarray(raw["position"][:3], dtype=float) * scales
            pixel = float(raw.get("crossSectionScale", 1.0)) * max(scales)
            if self.box.centre is None or not np.allclose(centre, self.box.centre) or pixel != self.box.pixel:
                self.box.refresh(centre, pixel)
        names = [name for name in names if name not in self.hiding]  # hidden already, the state just lags
        quantities = [name for name in names if name in FLOW_NAMES or name.startswith(TUBES)]
        if len(quantities) > 1:
            keep = next((name for name in quantities if name not in self.visible), quantities[0])
            hidden = [name for name in quantities if name != keep]
            self.hiding.update(hidden)
            names = [name for name in names if name not in self.hiding]
            self.loop.call_soon_threadsafe(self.hide, hidden)
        self.visible = set(names)
        bars, labels = [], set()
        with self.bars_lock:
            for name in names:
                bar = self.bars.get(name)
                if bar is not None and bar["label"] not in labels:
                    labels.add(bar["label"])
                    stops = hex_colours(colour_table(bar["table"]))
                    bars.append({"label": bar["label"], "low": bar["low"], "high": bar["high"], "stops": stops})
        self.update(None, colorbars=bars)

    def set_whole_volume(self, on: bool) -> None:
        """Switch the 3D view between the images' slice planes and the whole volume with nothing clipped.

        With slices (the default) the 3D view draws each image as three opaque planes through the cursor, like
        napari's slicing: whatever lies behind a plane, vessels included, is hidden, and the planes move with the
        cursor. The whole-volume view drops the planes and shows every image channel as a maximum intensity
        projection (additive, in the channel colours, dark voxels see-through) together with the vessel meshes;
        its depth range is set to the data's diagonal (absolute, not the default 50 zooms), so no part of the data
        falls outside the near and far planes as the camera turns or zooms, and the projection samples
        VOLUME_SAMPLES depths across it, which picks the resolution level it reads.

        Args:
            on: True for the whole volume, False for the slices.

        Returns:
            None.
        """
        with self.viewer.txn() as state:
            for name in self.channels:
                state.layers[name].volume_rendering_mode = "max" if on else "off"
                state.layers[name].volume_rendering_depth_samples = VOLUME_SAMPLES
            if isinstance(state.layout, neuroglancer.StackLayout):  # the 3D view is the first group of the row
                state.layout.children[0].layout = "3d" if on else self.slices
            state.projection_depth = self.depth if on else None

    def watch_cache(self) -> None:
        """Show how much of its budget each Imaris file's chunk cache uses, every CACHE_SECONDS (daemon thread).

        Returns:
            None.
        """
        while True:
            text = "Cache: " + ", ".join(f"{ims.cache_bytes / GIB:.1f} of {ims.cache_limit / GIB:.0f} GiB"
                                         for ims in self.files)  # fmt: skip
            self.update("imaging", cache=text)
            time.sleep(CACHE_SECONDS)

    def hide(self, names: list[str]) -> None:
        """Hide layers (event loop, after the state change that made them visible).

        Args:
            names: Layer names.

        Returns:
            None.
        """
        with self.viewer.txn() as state:
            for layer in state.layers:
                if layer.name in names:
                    layer.visible = False
        self.hiding.difference_update(names)

    def vessel_at(self, body: dict) -> int | None:
        """Find the flowing vessel under the mouse, as napari does (scripts.viewer_core.pick_segment): in a 2D view
        along the line through the mouse position along the view's normal (the 2D views draw the vessels of the whole
        depth), the vessel the line enters first, else the one passing within CLICK_PIXELS of it; in the 3D view along
        the ray from the camera through the mouse (image slices and other layers in front do not hide a vessel), the
        vessel the ray enters first, else the one passing within CLICK_PIXELS. Without normal or ray (an older page),
        the vessel whose wall is nearest the position, within CLICK_PIXELS of the 2D views' zoom.

        Args:
            body: {"position": three global coordinates, "normal": three numbers or null, "ray": null or {"origin":
                the camera's near point, "direction": three numbers, "pixel": global units per screen pixel at the
                mouse position}} from the panel page.

        Returns:
            The vessel's segment index, or None (also without a flow section or for a malformed body).
        """
        position, normal, ray = body.get("position"), body.get("normal"), body.get("ray")

        def numbers(value: object) -> bool:
            """Tell whether a value is a list of three finite numbers.

            Args:
                value: The value.

            Returns:
                True for [x, y, z].
            """
            return isinstance(value, list) and len(value) == 3 and all(
                isinstance(v, int | float) and np.isfinite(v) for v in value)  # fmt: skip

        if self.flow is None or not numbers(position) or not (normal is None or numbers(normal)):
            return None
        if ray is not None and not (isinstance(ray, dict) and numbers(ray.get("origin"))
                                    and numbers(ray.get("direction")) and isinstance(ray.get("pixel"), int | float)
                                    and np.isfinite(ray["pixel"]) and ray["pixel"] > 0):  # fmt: skip
            return None
        state = self.viewer.state
        um = np.array(state.dimensions.scales, dtype=float) / 1e-6  # um per global unit
        tolerance = CLICK_PIXELS * float(state.cross_section_scale or 1.0) * float(um.max())
        point = np.asarray(position, dtype=float) * um
        _, segments, start, end, radius = self.flow.shown
        if ray is not None and np.linalg.norm(ray["direction"]) > 0:
            origin, direction = np.asarray(ray["origin"], dtype=float) * um, np.asarray(ray["direction"], float) * um
            index = pick_segment(start, end, radius, origin, direction, CLICK_PIXELS * ray["pixel"] * float(um.max()),
                                 ahead=True)  # fmt: skip
        elif normal is not None and np.linalg.norm(normal) > 0:
            index = pick_segment(start, end, radius, point, np.asarray(normal, dtype=float), tolerance)
        else:
            return self.flow.pick(point, tolerance)
        return None if index is None else int(segments[index])


class FlowSection:
    """The "Blood flow" section: layers and summary of the shown flow result, clicked vessel details, re-runs."""

    def __init__(
        self, app: App, network: netflow.Network, params: netflow.RheolParams, solver: str, result: netflow.FlowResult
    ) -> None:
        """Show a first result.

        Args:
            app: The App.
            network: The network (um).
            params: Rheology parameters that initialise the controls.
            solver: Solver that produced the result, "sor" or "direct".
            result: Simulation result of the network with these parameters.

        Returns:
            None.
        """
        self.app, self.network, self.params, self.run = app, network, params, WorkerRun()
        app.panel["flow"] = {
            "solvers": ["sor", "direct"], "solver": solver, "viscosity": bool(params.varyviscosity),
            "phase_separation": bool(params.phaseseparation), "hematocrit": float(params.consthd), "running": False,
            "status": "", "error": "", "summary": "", "warnings": [], "not_converged": False, "details": "",
        }  # fmt: skip
        self.show(result, solver)

    @property
    def result(self) -> netflow.FlowResult:
        """The shown flow result.

        Returns:
            The result.
        """
        return self.shown[0]

    def show(self, result: netflow.FlowResult, solver: str) -> None:
        """Make a result the shown one: its layers (same visibility as before), summary and picking geometry.

        Args:
            result: The flow result.
            solver: The solver that produced it.

        Returns:
            None.
        """
        self.app.replace(lambda name: name in FLOW_LAYERS, flow_layers(result))
        net, flowing = result.network, result.flowing
        # one assignment: a pick on the event loop never sees half of the old result and half of the new
        self.shown = (result, np.flatnonzero(flowing), net.cnode[result.ista[flowing]],
                      net.cnode[result.iend[flowing]], net.diam[flowing] / 2)  # fmt: skip
        summary = (
            f"{np.count_nonzero(net.q[flowing])} / {len(flowing)} segments flowing\n"
            f"{'converged' if result.converged else 'NOT converged'} after {result.iterations} iterations\n"
            f"solver: {solver}"
        )
        warnings = [str(line) for line in getattr(result, "warnings", None) or []]
        self.app.update("flow", summary=summary, warnings=warnings, not_converged=not result.converged, details="")

    def request_run(self, options: dict) -> str:
        """Start a re-simulation with the panel's settings in a separate process.

        Args:
            options: {"solver": "sor" | "direct", "viscosity": bool, "phase_separation": bool, "hematocrit": float}.

        Returns:
            "" if it started, else why not.
        """
        try:
            solver, hematocrit = options["solver"], float(options["hematocrit"])
            viscosity, phase = options["viscosity"], options["phase_separation"]
        except (KeyError, TypeError, ValueError):
            return "the request lacks solver, viscosity, phase_separation or hematocrit"
        if solver not in ("sor", "direct") or not isinstance(viscosity, bool) or not isinstance(phase, bool):
            return "invalid solver or switches"
        if not 0.01 <= hematocrit <= 0.95:
            return "the hematocrit must lie between 0.01 and 0.95"
        params = dataclasses.replace(self.params, varyviscosity=viscosity, phaseseparation=phase, consthd=hematocrit)
        refusal = self.run.start(
            "netflow", (self.network, params, solver),
            lambda seconds: self.app.update("flow", status=f"Running... {seconds} s"),
            lambda outcome, error: self.finish(outcome, error, solver),
        )  # fmt: skip
        if not refusal:
            self.app.update("flow", running=True, status="Running... 0 s", error="", solver=solver,
                            viscosity=viscosity, phase_separation=phase, hematocrit=hematocrit)  # fmt: skip
        return refusal

    def finish(self, outcome: netflow.FlowResult | None, error: str, solver: str) -> None:
        """Show a finished re-simulation, its error or the cancellation (waiting thread).

        Args:
            outcome: The new result, or None.
            error: One-line failure, "" for success or cancellation.
            solver: The solver of the run.

        Returns:
            None.
        """
        if outcome is not None:
            try:
                self.show(outcome, solver)
            except Exception as problem:  # noqa: BLE001 - the previous result stays shown
                error = f"The result could not be shown: {problem}"
            else:
                for section in (self.app.oxygen, self.app.box):
                    if section is not None:
                        section.flow_changed()
        status = "" if outcome is not None or error else "Cancelled"
        self.app.update("flow", running=False, error=error, status=status)

    def pick(self, point: np.ndarray, tolerance: float) -> int | None:
        """Find the flowing vessel at a point: the one whose wall is nearest (inside counts as negative).

        Args:
            point: The point, um, x y z (on a 2D view's plane, or on a surface in the 3D view).
            tolerance: How far outside a wall (um) the vessel is still found.

        Returns:
            Its index into the network's segment arrays, or None.
        """
        _, segments, start, end, radius = self.shown
        axis = end - start
        length2 = np.maximum(np.einsum("ij,ij->i", axis, axis), 1e-12)
        along = np.clip(np.einsum("ij,ij->i", point - start, axis) / length2, 0.0, 1.0)
        outside = np.linalg.norm(point - (start + along[:, None] * axis), axis=1) - radius
        best = int(np.argmin(outside))
        return int(segments[best]) if outside[best] <= tolerance else None


class BoxSection:
    """The "Oxygen: box" section: tissue oxygen around the shown flow result in the box of the xy view, by Green's
    function method (package greens) in a separate, killable process, as the napari Oxygen panel's box group does.

    The box is the xy view's visible area (its size in pixels, which the panel page measures, times the zoom, around
    the view's centre) by a z thickness equal to its larger side, centred on the current slice. It follows the view:
    its size, grid and a rough upper estimate of the solve time (or why it cannot be solved) are shown before a run.
    A finished run replaces the "box ..." layers (tissue PO2, vessel PO2, outline) and the summary, which says
    OUTDATED once the flow result changes.
    """

    def __init__(self, app: App, flow: FlowSection) -> None:
        """Offer the box solve for the flow section's network and result.

        Args:
            app: The App.
            flow: The flow section (its network, shown result and running re-simulation).

        Returns:
            None.
        """
        self.app, self.flow, self.run = app, flow, WorkerRun()
        self.centre: np.ndarray | None = None  # um, x y z: the views' centre
        self.pixel = 1.0  # um per screen pixel of the 2D views
        self.view: np.ndarray | None = None  # the xy view's width and height in pixels, None without an xy view
        self.text = ""  # the summary of the shown result
        devices = ["gpu", "cpu"] if greens.has_gpu() else ["cpu"]
        app.panel["box"] = {
            "spacing": 50.0, "inlet": INLET_PO2, "consumption": NERVE_PARAMS.tissparam[0],
            "devices": devices, "device": devices[0], "region": "", "problem": "", "slow": False, "running": False,
            "status": "", "error": "", "summary": "", "not_converged": False, "warnings": [],
        }  # fmt: skip

    def box(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the xy view's visible area by a z thickness equal to its larger side, centred on the view.

        Returns:
            Minimum and maximum corners, um, x y z.
        """
        half = self.view * self.pixel / 2
        half = np.array([half[0], half[1], half.max()])
        return self.centre - half, self.centre + half

    def refresh(self, centre: np.ndarray | None = None, pixel: float | None = None, view: object = ()) -> None:
        """Describe the box (size, grid, estimate) and name why it cannot be solved, after the view or options changed.

        Args:
            centre: The views' centre in um (x y z), or None to keep the last one.
            pixel: um per screen pixel of the 2D views, or None to keep the last one.
            view: The xy view's (width, height) in pixels, None without an xy view, or () to keep the last one.

        Returns:
            None.
        """
        self.centre = self.centre if centre is None else np.asarray(centre, dtype=float)
        self.pixel = self.pixel if pixel is None else float(pixel)
        self.view = self.view if view == () else None if view is None else np.asarray(view, dtype=float)
        if self.centre is None or self.view is None:
            self.app.update("box", region="", problem=NO_XY_VIEW, slow=False)
            return
        state = self.app.panel["box"]
        low, high = self.box()
        size, spacing, device = high - low, state["spacing"], state["device"]
        grid = np.floor(size / spacing + 0.5).astype(int)
        text = (
            f"{size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} um (x, y, z) around ({self.centre[0]:.0f}, "
            f"{self.centre[1]:.0f}, {self.centre[2]:.0f}) um, grid {grid[0]} x {grid[1]} x {grid[2]} = "
            f"{grid.prod():,} points (the tissue points inside the vessel hull are fewer)"
        )
        problem, slow = "", False
        if (grid < 2).any():
            problem = (f"Zoom out to choose a box: at spacing {spacing:g} um it needs at least 2 grid points per "
                       "axis (or lower the spacing).")  # fmt: skip
        elif grid.prod() > MAX_GRID_POINTS:
            problem = (f"Zoom in to choose a box: the solver takes at most {MAX_GRID_POINTS:,.0f} grid points (or "
                       "raise the spacing).")  # fmt: skip
        else:
            result = self.flow.result
            carrying = result.flowing & (result.network.q != 0)
            start = result.network.cnode[result.ista[carrying]]
            end = result.network.cnode[result.iend[carrying]]
            touching = (np.minimum(start, end) <= high).all(axis=1) & (np.maximum(start, end) >= low).all(axis=1)
            seconds = estimate_seconds(start[touching], end[touching], grid.prod(), device)
            text += (
                f"\nrough upper estimate of the solve time: about {seconds:.0f} s on the {device}. It can be several "
                "times lower if the solve converges, and higher if the cut keeps vessels outside the box. The run "
                "can be cancelled at any time."
            )
            slow = bool(seconds > WARN_SECONDS)
        self.app.update("box", region=text, problem=problem, slow=slow)

    def choose(self, options: dict) -> str:
        """Take over box options from the panel.

        Args:
            options: {"spacing": um, "inlet": mmHg, "consumption": cm3 O2/cm3/s, "device": str}.

        Returns:
            "" if they are valid, else why not (nothing changes then).
        """
        try:
            values = {key: float(options[key]) for key in ("spacing", "inlet", "consumption")}
            device = options["device"]
        except (KeyError, TypeError, ValueError):
            return "the request lacks spacing, inlet, consumption or device"
        checks = (
            (1.0 <= values["spacing"] <= 1000.0, "the spacing must lie in 1 to 1000 um"),
            (INLET_RANGE[0] <= values["inlet"] <= INLET_RANGE[1], f"the inlet PO2 must lie in {INLET_RANGE} mmHg"),
            (1e-6 <= values["consumption"] <= 1.0, "the consumption must lie in 1e-6 to 1 cm3 O2/cm3/s"),
            (device in self.app.panel["box"]["devices"], f"no device {device!r}"),
            (not self.app.panel["box"]["running"], "a box solve is in progress"),
        )
        refusal = next((reason for ok, reason in checks if not ok), "")
        if not refusal:
            self.app.update("box", device=device, **values)
            self.refresh()
        return refusal

    def request_run(self, options: dict) -> str:
        """Start the cut and solve of the box in a separate process.

        Args:
            options: As for choose.

        Returns:
            "" if it started, else why not.
        """
        refusal = self.choose(options)
        state = self.app.panel["box"]
        if not refusal and self.flow.run.process is not None:
            refusal = "the NetFlow solver is running: wait for it or cancel it"
        if not refusal and state["problem"]:
            refusal = state["problem"]
        solute = dataclasses.replace(NERVE_PARAMS, tissparam=(state["consumption"], *NERVE_PARAMS.tissparam[1:]))
        try:
            solute.validate()
        except ValueError as error:
            refusal = refusal or f"Invalid parameters: {error}"
        if refusal:
            return refusal
        low, high = self.box()
        inlet, device, used = state["inlet"], state["device"], self.flow.result
        refusal = self.run.start(
            "oxygen", (self.flow.network, used, low, high, state["spacing"], inlet, solute, device),
            lambda seconds: self.app.update("box", status=f"Running... {seconds} s"),
            lambda outcome, error: self.finish(outcome, error, low, inlet, device, used),
        )  # fmt: skip
        if not refusal:
            self.app.update("box", running=True, status="Running... 0 s", error="")
        return refusal

    def finish(
        self, outcome: tuple | None, error: str, low: np.ndarray, inlet: float, device: str, used: netflow.FlowResult
    ) -> None:
        """Show a finished solve, its error or the cancellation (waiting thread).

        Args:
            outcome: The worker's (cut network, boundary PO2, OxygenResult, lumen mask, seconds), or None.
            error: One-line failure, "" for success or cancellation.
            low: The box minimum, um, x y z.
            inlet: The inlet PO2 of the run, mmHg.
            device: The device of the run.
            used: The flow result the run solved for.

        Returns:
            None.
        """
        if outcome is not None:
            try:
                self.app.replace(lambda name: name.startswith(BOX_PREFIX), box_layers(outcome, low, inlet))
                self.text = box_summary(outcome, device, NERVE_PARAMS)
                outdated = used is not self.flow.result
                result = outcome[2]
                summary = self.text + (f"\n{OUTDATED}" if outdated else "")
                warnings = [str(line) for line in result.warnings]
                self.app.update("box", summary=summary, not_converged=not result.converged, warnings=warnings)
            except Exception as problem:  # noqa: BLE001 - the previous result stays shown
                error = f"The result could not be shown: {problem}"
        status = "" if outcome is not None or error else "Cancelled"
        self.app.update("box", running=False, error=error, status=status)

    def flow_changed(self) -> None:
        """Mark the shown result as outdated and refresh the estimate (the flowing vessels changed).

        Returns:
            None.
        """
        if self.text:
            self.app.update("box", summary=f"{self.text}\n{OUTDATED}")
        self.refresh()


class OxygenSection:
    """The "Oxygen: whole tree" section: load a saved whole-tree result and show its layers and summary, or run the
    grid solver (scripts.oxygen_whole_tree) on the tree, as the napari Oxygen panel's whole-tree group does.

    A run writes into a staging folder inside the tree's results folder and its two files are moved into place only
    after it succeeded, so a cancelled or failed run cannot damage a saved result; a saved result of the chosen
    options is shown instead of computing again (unless Recompute) while it is newer than the tree's files, holds the
    options and parameters a run would use and the flow result is still the viewer's first.
    """

    def __init__(self, app: App, network: netflow.Network, results: dict[str, Path], tree: Path | None) -> None:
        """Offer results and run options.

        Args:
            app: The App.
            network: The network every result must belong to.
            results: Offered result files by the name shown in the panel.
            tree: Folder of the network that holds its Network.dat and the RheolParams.dat the viewer was started with,
                for runs; None if the viewer has no such folder (loading still works).

        Returns:
            None.
        """
        self.app, self.network, self.results, self.tree = app, network, results, tree
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.text = ""  # the summary of the shown result
        self.run, self.staging, self.flow_replaced = WorkerRun(), None, False
        devices = ["gpu", "cpu"] if grid_solver_has_gpu() else ["cpu"]
        app.panel["oxygen"] = {
            "results": list(results), "current": None, "busy": False, "status": "", "error": "", "converged": None,
            "summary": "", "spacing": 50.0, "band": 150.0, "capillaries": True, "devices": devices,
            "device": devices[0], "can_run": tree is not None, "running": False, "saved": False, "note": "",
        }  # fmt: skip
        self.refresh()

    def refresh(self) -> None:
        """Tell whether a saved result of the chosen options can be shown instead of a run, and update the note.

        Returns:
            None.
        """
        with self.app.lock:
            state = dict(self.app.panel["oxygen"])
        summary, reason = None, ""
        if self.tree is not None and not state["running"]:
            summary, reason = saved_tree_result(self.tree, state["spacing"], state["band"], state["capillaries"])
            if summary is not None and self.flow_replaced:
                summary, reason = None, "flow"
        note = tree_notes(self.tree is not None, "gpu" in state["devices"], summary, reason)
        self.app.update("oxygen", saved=summary is not None, note=note)

    def choose(self, options: dict) -> str:
        """Take over run options from the panel.

        Args:
            options: {"spacing": um, "band": um, "capillaries": bool, "device": one of the offered devices}.

        Returns:
            "" if they are valid, else why not (nothing changes then).
        """
        try:
            # as tree_result and tree_run_arguments write them (:g), so that a saved result is recognised
            spacing, band = float(f"{float(options['spacing']):g}"), float(f"{float(options['band']):g}")
            capillaries, device = options["capillaries"], options["device"]
        except (KeyError, TypeError, ValueError):
            return "the request lacks spacing, band, capillaries or device"
        if not (1.0 <= spacing <= 1000.0 and 0.0 <= band <= 10000.0 and isinstance(capillaries, bool)):
            return "the spacing must lie in 1 to 1000 um and the band in 0 to 10000 um"
        if device not in self.app.panel["oxygen"]["devices"]:
            return f"no device {device!r}"
        if self.app.panel["oxygen"]["running"]:
            return "a whole-tree run is in progress"
        self.app.update("oxygen", spacing=spacing, band=band, capillaries=capillaries, device=device)
        self.refresh()
        return ""

    def request_run(self, options: dict) -> str:
        """Show the saved result of the options (unless `recompute`), or start the grid solver in a separate process.

        Args:
            options: As for choose, plus "recompute": bool.

        Returns:
            "" if a load or run started, else why not.
        """
        if self.tree is None:
            return "running needs the folder of Network.dat with the RheolParams.dat the viewer was started with"
        refusal = self.choose(options)
        if refusal:
            return refusal
        state = self.app.panel["oxygen"]
        out = tree_result(self.tree, state["spacing"], state["band"], state["capillaries"])
        if not options.get("recompute") and state["saved"]:
            return self.offer_and_load(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(tempfile.mkdtemp(prefix=".running_", dir=out.parent))
        argv = tree_run_arguments(self.staging / out.name, self.tree, state["spacing"], state["band"],
                                  state["capillaries"], state["device"])  # fmt: skip
        refusal = self.run.start(
            "whole_tree", argv, lambda seconds: self.app.update("oxygen", status=f"Running whole tree... {seconds} s"),
            lambda outcome, error: self.finish(outcome, error, out),
        )  # fmt: skip
        if refusal:
            self.discard_staging()
            return refusal
        self.app.update("oxygen", running=True, saved=False, status="Running whole tree... 0 s", error="")
        return ""

    def finish(self, outcome: str | None, error: str, out: Path) -> None:
        """Move a finished run's files into place and show its result, or report the error or the cancellation
        (waiting thread).

        Args:
            outcome: The .npz the solver wrote in the staging folder, or None.
            error: One-line failure, "" for success or cancellation.
            out: Where the result belongs.

        Returns:
            None.
        """
        try:
            if outcome is not None:
                install_tree_result(Path(outcome), out)
        except OSError as problem:
            outcome, error = None, f"The result could not be saved: {problem}"
        finally:
            self.discard_staging()
        self.app.update("oxygen", running=False, error=error, status="" if outcome or error else "Cancelled")
        refusal = self.offer_and_load(out) if outcome is not None else ""
        if refusal:
            self.app.update("oxygen", error=f"The result was saved but cannot be shown now: {refusal}")
        self.refresh()

    def offer_and_load(self, path: Path) -> str:
        """Offer a result file in the list (if it is not there yet) and load it.

        Args:
            path: The result file.

        Returns:
            "" if the load started, else why not.
        """
        name = next((key for key, value in self.results.items() if value == path), None)
        if name is None:  # a name another file holds is not taken over: the new one is offered by its full path
            name = path.name if path.name not in self.results else str(path)
            self.results[name] = path
            self.app.update("oxygen", results=list(self.results))
        return self.request_load(name)

    def discard_staging(self) -> None:
        """Delete the staging folder of the whole-tree run, if there is one.

        Returns:
            None.
        """
        if self.staging is not None:
            shutil.rmtree(self.staging, ignore_errors=True)
            self.staging = None

    def request_load(self, name: str) -> str:
        """Start loading an offered result on the worker thread, unless one is loading.

        Args:
            name: Name of the result in the panel.

        Returns:
            "" if the load started, else why not.
        """
        if name not in self.results:
            return f"unknown result {name!r}"
        with self.app.lock:
            if self.app.panel["oxygen"]["busy"]:
                return "a result is loading: wait until it is shown"
            self.app.panel["oxygen"]["busy"] = True
        self.app.update("oxygen", status=f"Loading {name}...", error="")
        self.executor.submit(self.load, name)
        return ""

    def load(self, name: str) -> None:
        """Load a result, check that it belongs to the network and replace the whole-tree layers by it, or change
        nothing and report why (worker thread).

        Args:
            name: Name of the result in the panel.

        Returns:
            None.
        """
        # imported here: it imports the solver package, which only loading needs
        from scripts.oxygen_whole_tree import load

        try:
            data = load(self.results[name])
            check_tree(data, self.network)
            text = f"{name}\n{tree_summary(data)}" + (f"\n{REGION_LEGEND}" if "regions" in data else "")
            converged = bool(data["summary"]["converged"])
            self.app.replace(lambda layer: layer.startswith(TREE_PREFIX), whole_tree_layers(data, self.network))
        except Exception as error:  # noqa: BLE001 - whatever fails, the viewer keeps its previous result
            reason = f"the file lacks the entry {error}" if isinstance(error, KeyError) else str(error)
            self.app.update("oxygen", busy=False, status="", error=f"{name} cannot be shown: {reason}")
            return
        self.text = text
        self.app.update("oxygen", busy=False, status="", current=name, converged=converged, summary=text)

    def flow_changed(self) -> None:
        """Mark the shown result as outdated: the flow it was computed from is no longer the shown one.

        Returns:
            None.
        """
        self.flow_replaced = True
        if self.text:
            self.app.update("oxygen", summary=f"{self.text}\n{OUTDATED}")
        self.refresh()


def guard(handler: tornado.web.RequestHandler) -> None:
    """Refuse a request whose Host is not this server's own address or an allowed tunnel host (DNS rebinding) and a
    POST whose Origin is another site (cross-site requests: neuroglancer's client posts its state and actions as
    plain text, which a page of any site could send too), and keep the URL (which holds the token) out of any page a
    link leads to. Installed as `prepare` of every handler of the server, neuroglancer's included, before the server
    starts (secure_server).

    Args:
        handler: The request handler.

    Returns:
        None.

    Raises:
        tornado.web.HTTPError: 403 for another Host or a cross-site POST.
    """
    handler.set_header("Referrer-Policy", "no-referrer")
    if handler.request.host.lower() not in ALLOWED_HOSTS:
        raise tornado.web.HTTPError(403)
    origin = handler.request.headers.get("Origin")
    if handler.request.method == "POST" and origin is not None and urlsplit(origin).netloc.lower() not in ALLOWED_HOSTS:
        raise tornado.web.HTTPError(403)  # a page of another site (neuroglancer's own POSTs are plain text)


def secure_server() -> None:
    """Make the neuroglancer server safe before it accepts its first connection: its handlers get the guard, its
    request size limit drops from 1 GiB (meant for screenshots, which this viewer does not take) to MAX_REQUEST_BYTES
    (tornado buffers a body before any handler can refuse it), the token is redacted from tornado's logs and the
    responses are compressed (Compress). The limits are set on the server's own event loop, in the call that starts
    listening, so no connection is accepted before. Call before the first neuroglancer.Viewer; later calls do nothing.

    Returns:
        None.
    """
    start = neuroglancer.server.Server._attempt_to_start_server
    if getattr(start, "secured", False):
        return

    def secured(server: neuroglancer.server.Server) -> None:
        """Start the server, then set its limits and compression before its loop runs on.

        Args:
            server: The neuroglancer server.

        Returns:
            None.
        """
        start(server)
        server.http_server.max_buffer_size = MAX_REQUEST_BYTES
        server.http_server.conn_params.max_body_size = MAX_REQUEST_BYTES
        server.app.transforms.append(Compress)

    secured.secured = True
    neuroglancer.server.Server._attempt_to_start_server = secured
    neuroglancer.server.BaseRequestHandler.prepare = guard
    for name in ("tornado.access", "tornado.application", "tornado.general"):
        logging.getLogger(name).addFilter(Redact())


class StaticHandler(tornado.web.StaticFileHandler):
    """The panel's static files, behind the same guard as every other route."""

    def prepare(self) -> None:
        """Check the request (guard).

        Returns:
            None.
        """
        guard(self)


class Redact(logging.Filter):
    """Replace the viewer tokens in log records (tornado logs the URL of a failing request)."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact a record.

        Args:
            record: The record.

        Returns:
            True: the record is kept.
        """
        text = record.getMessage()
        for token in TOKENS:
            text = text.replace(token, "<token>")
        record.msg, record.args = text, ()
        return True


class AppHandler(tornado.web.RequestHandler):
    """Base of the panel's handlers: holds the App, whether the URL's token is the view-only one, and answers
    actions."""

    def prepare(self) -> None:
        """Check the request (guard).

        Returns:
            None.
        """
        guard(self)

    def initialize(self, app: App, view_only: bool = False) -> None:
        """Keep the app.

        Args:
            app: The App.
            view_only: Whether the route serves the view-only token (VIEW_ACTIONS only).

        Returns:
            None.
        """
        self.app, self.view_only = app, view_only

    def answer(self, refusal: str) -> None:
        """Answer an action: {"ok": true}, or status 400 with {"error": refusal}.

        Args:
            refusal: Why the action was refused, or "".

        Returns:
            None.
        """
        self.set_status(400 if refusal else 200)
        self.finish({"error": refusal} if refusal else {"ok": True})


class PageHandler(AppHandler):
    """Serve the panel page."""

    def get(self) -> None:
        """Send index.html, never cached.

        Returns:
            None.
        """
        self.set_header("Cache-Control", "no-cache")
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish((STATIC / "index.html").read_bytes())


class SlashHandler(AppHandler):
    """Send a panel URL written without its closing slash (/app/TOKEN) on to the page (/app/TOKEN/): programs that
    turn text into links often drop the last slash, and the page's relative addresses need it."""

    def get(self) -> None:
        """Redirect to the same path with a slash at the end.

        Returns:
            None.
        """
        self.redirect(self.request.path + "/")


class StateHandler(AppHandler):
    """Answer the panel state by long polling: GET api/state?after=VERSION answers at once if the state's version is
    not VERSION (the page's), else when it changes or after POLL_SECONDS. Every answer is a complete response, so it
    passes proxies that hold back streamed bytes (a Cloudflare quick tunnel forwards nothing of a stream before
    128 KB), which an event stream would not."""

    async def get(self) -> None:
        """Answer {"version": int, "state": the panel state}.

        Returns:
            None.
        """
        try:
            after = int(self.get_query_argument("after", "-1"))
        except ValueError:
            after = -1
        event = asyncio.Event()
        self.app.listeners.add(event)
        try:
            if self.app.snapshot()[0] == after:
                try:
                    await asyncio.wait_for(event.wait(), POLL_SECONDS)
                except TimeoutError:
                    pass
        finally:
            self.app.listeners.discard(event)
        version, text = self.app.snapshot(self.view_only)
        self.set_header("Cache-Control", "no-store")
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.finish(f'{{"version": {version}, "state": {text}}}')


class ActionHandler(AppHandler):
    """Run a panel action: oxygen/load, oxygen/options, oxygen/run, oxygen/cancel, box/options, box/run,
    box/cancel, box/view, flow/run, flow/cancel or flow/hover."""

    def post(self, section: str, action: str) -> None:
        """Dispatch the action to its section.

        Args:
            section: "oxygen", "box" or "flow".
            action: "load", "options", "run", "cancel" or "hover" (answers {"text": the vessel at a position}).

        Returns:
            None.
        """
        if self.request.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self.set_status(415)
            self.finish({"error": "actions take Content-Type application/json"})
            return
        if len(self.request.body) > MAX_BODY_BYTES:
            self.set_status(413)
            self.finish({"error": "the request body is too large"})
            return
        try:
            body = json.loads(self.request.body or b"{}")
        except ValueError:
            body = None
        if self.view_only and (section, action) not in VIEW_ACTIONS:
            self.set_status(403)
            self.finish({"error": "this link is view-only: it cannot change, run or load anything"})
        elif not isinstance(body, dict):
            self.answer("the request body is not a JSON object")
        elif section == "oxygen" and action == "load" and self.app.oxygen is not None:
            name = body.get("name")
            self.answer(self.app.oxygen.request_load(name) if isinstance(name, str) else "the request names no result")
        elif section == "oxygen" and action == "options" and self.app.oxygen is not None:
            self.answer(self.app.oxygen.choose(body))
        elif section == "oxygen" and action == "run" and self.app.oxygen is not None:
            self.answer(self.app.oxygen.request_run(body))
        elif section == "oxygen" and action == "cancel" and self.app.oxygen is not None:
            self.app.oxygen.run.cancel()
            self.answer("")
        elif section == "flow" and action == "run" and self.app.flow is not None:
            self.answer(self.app.flow.request_run(body))
        elif section == "box" and action == "view" and self.app.box is not None:
            size = (body.get("width"), body.get("height"))
            valid = all(isinstance(v, int | float) and 0 < v < 100000 for v in size)
            self.app.box.refresh(view=size if valid else None)
            self.answer("")
        elif section == "box" and action in ("options", "run") and self.app.box is not None:
            self.answer((self.app.box.choose if action == "options" else self.app.box.request_run)(body))
        elif section == "box" and action == "cancel" and self.app.box is not None:
            self.app.box.run.cancel()
            self.answer("")
        elif section == "imaging" and action == "volume" and self.app.panel["imaging"] is not None:
            on = body.get("on")
            if isinstance(on, bool) and self.app.channels:
                self.app.set_whole_volume(on)
                self.app.update("imaging", volume=on)
            self.answer("" if isinstance(on, bool) and self.app.channels else "no image channel to render")
        elif section == "flow" and action == "hover":
            segment = self.app.vessel_at(body)
            self.finish({"text": "" if segment is None else describe_segment(self.app.flow.result, segment, ",  ")})
        elif section == "flow" and action == "pick":
            segment = self.app.vessel_at(body)
            details = "" if segment is None else describe_segment(self.app.flow.result, segment, "\n")
            if segment is not None and not self.view_only:  # a view-only page shows the details to itself only
                self.app.update("flow", details=details)
            if segment is None:
                self.answer("no vessel there")
            else:
                self.finish({"ok": True, "details": details})
        elif section == "flow" and action == "cancel" and self.app.flow is not None:
            self.app.flow.run.cancel()
            self.answer("")
        else:
            self.answer(f"no action {section}/{action}")


def describe_ims(ims: ImsFile, labels: bool) -> str:
    """Describe an open Imaris file in one line.

    Args:
        ims: The file.
        labels: Whether it is shown as labels.

    Returns:
        Name, channels, levels, full-resolution size (x, y, z voxels), voxel size and, for images, each channel's
        colour range and whether it is the file's own or taken from the data (channel_range).
    """
    level = ims.level(0, 0)
    size = " x ".join(str(n) for n in level.true_shape[::-1])
    voxel = " x ".join(f"{v:.3g}" for v in level.scale[::-1])
    names = ", ".join(channel.name for channel in ims.channels)
    text = f"{ims.path.name}: {names}; {ims.levels} levels; {size} voxels of {voxel} um (x, y, z)"
    if not labels:
        ranges = (channel_range(ims, channel) for channel in range(len(ims.channels)))
        text += "; contrast " + ", ".join(f"{low:.4g}-{high:.4g} ({source})" for low, high, source in ranges)
    return text


def serve(
    network_file: Path | None,
    params_file: Path | None = None,
    solver: str = "direct",
    meshes: tuple[Path, ...] = (),
    skeletons: tuple[Path, ...] = (),
    extra: tuple[Path, ...] = (),
    images: tuple[Path, ...] = (),
    labels: tuple[Path, ...] = (),
    port: int = 0,
    token: str | None = None,
    allowed_hosts: tuple[str, ...] = (),
    view_token: str | None = None,
) -> tuple[App, str]:
    """Load and simulate everything, then start the server and the viewer.

    Args:
        network_file: Network.dat of the tree, or None for a viewer without the flow and oxygen sections.
        params_file: RheolParams.dat, or None for NetFlow's defaults.
        solver: "sor" or "direct".
        meshes: Surface meshes (STL or other trimesh formats), shown translucent grey.
        skeletons: SWC skeletons, shown as thin tubes coloured by radius.
        extra: Whole-tree result files besides those in the tree's results folder (one whose file name is taken is
            offered under its full path).
        images: Imaris image files, one additive layer per channel, read in place.
        labels: Imaris label files, one label layer each, read in place.
        port: Port on 127.0.0.1 (0 picks a free one).
        token: The control token, the key of the panel URL /app/TOKEN/ that can change, run and load anything: at
            least 32 letters, digits, "-" or "_"; None for a random one (40 hex digits).
        allowed_hosts: Host header values besides 127.0.0.1:PORT and localhost:PORT that requests may carry, such
            as a tunnel's public host name (host[:port]).
        view_token: The view-only token, of the panel URL /app/VIEW_TOKEN/ that can only look, hover and click
            vessels (VIEW_ACTIONS), as for `token`. Both pages show the same neuroglancer viewer, whose token is
            random and separate (an iframe address reveals neither panel token).

    Returns:
        The App (its `files` are the open Imaris files, for the caller to close; `view_url` is the view-only panel
        URL) and the control panel URL.

    Raises:
        OSError: If an input cannot be read.
        ValueError: If an input is malformed or the network cannot be simulated.
    """
    import trimesh  # imported here: only meshes need it

    for given in (token, view_token):
        if given is not None and not re.fullmatch(r"[A-Za-z0-9_-]{32,}", given):
            raise ValueError("a token must be at least 32 letters, digits, '-' or '_' (it is the URL's only key)")
    if token is not None and token == view_token:
        raise ValueError("the control token and the view-only token must differ")
    token, view_token = token or secrets.token_hex(20), view_token or secrets.token_hex(20)

    from scripts.swc_to_netflow import read_swc

    if network_file is not None:
        network = netflow.Network.from_file(network_file)
        params = netflow.RheolParams.from_file(params_file) if params_file else netflow.RheolParams()
        first = netflow.simulate(network, params, solver=solver)
    files: list[ImsFile] = []
    try:
        for path in (*images, *labels):
            files.append(ImsFile(path))
        for ims in files[len(images) :]:
            if ims.level(0, 0).dtype.kind not in "iu":
                raise ValueError(f"{ims.path}: a label file must hold integer voxels, not {ims.level(0, 0).dtype}")
    except (OSError, ValueError):
        for ims in files:
            ims.close()
        raise
    surfaces = [(path.stem, trimesh.load(path, force="mesh")) for path in meshes]
    swc = [(path, read_swc(path)) for path in skeletons]
    for path, (_, _, parent) in swc:
        if (parent < 0).all():
            raise ValueError(f"{path}: skeleton has no edges")
    found = sorted((network_file.resolve().parent / TREE_FOLDER).glob("*.npz")) if network_file else []
    results = {path.name: path for path in found}
    for path in map(Path.resolve, extra):
        results[path.name if results.get(path.name, path) == path else str(path)] = path

    neuroglancer.set_server_bind_address("127.0.0.1", port)
    if neuroglancer.server.global_server is None:
        secure_server()
    elif not getattr(neuroglancer.server.Server._attempt_to_start_server, "secured", False):
        raise RuntimeError("the neuroglancer server was started before the web viewer could secure it")
    policy = asyncio.get_event_loop_policy()
    viewer = neuroglancer.Viewer(allow_credentials=False)  # its own random token
    # neuroglancer switches the whole process to the selector event loop on Windows for its server thread, whose loop
    # exists now; later loops (subprocesses, for example a test's browser) need the policy they had
    asyncio.set_event_loop_policy(policy)
    server = neuroglancer.server.global_server
    app = App(viewer, "NetFlow viewer" if network_file is not None else "Imaris viewer")
    app.files = files
    shown: list[Shown] = [layer for index, ims in enumerate(files) for layer in ims_layers(ims, index >= len(images))]
    shown += [(name, surface_layer(mesh.vertices, mesh.faces), True, None) for name, mesh in surfaces]
    for path, (coordinates, radius, parent) in swc:
        layer, bar = skeleton_layer(coordinates[:, ::-1], radius, parent)  # read_swc writes napari's (z, y, x)
        shown.append((f"skeleton: {path.stem}", layer, True, bar))
    app.replace(lambda name: False, shown)
    corners = [np.array([ims.extent_min[::-1], ims.extent_max[::-1]]) for ims in files]  # x y z
    if network_file is not None:
        app.flow = FlowSection(app, network, params, solver, first)
        app.box = BoxSection(app, app.flow)
        # the whole-tree run solves the files of the folder: only if the viewer shows that Network.dat and params
        folder = network_file.resolve().parent
        runnable = params_file is not None and params_file.resolve() == folder / "RheolParams.dat"
        app.oxygen = OxygenSection(app, network, results, folder if runnable else None)
        corners.append(np.array([network.cnode.min(axis=0), network.cnode.max(axis=0)]))
    if files:
        described = [describe_ims(ims, index >= len(images)) for index, ims in enumerate(files)]
        app.panel["imaging"] = {"files": described, "cache": "", "volume": False}
        app.channels = [name for name, *_ in shown if not name.startswith("labels: ")]
        threading.Thread(target=app.watch_cache, daemon=True).start()
    if not corners:
        raise ValueError("nothing to show: give a network, an image or a label file")
    low, high = np.min([c[0] for c in corners], axis=0), np.max([c[1] for c in corners], axis=0)
    # one global unit (the 2D views' slice step): the finest voxel of the images, else one solver cell
    step = float(min(files[0].level(0, 0).scale)) if files else STEP_UM
    extent = float((high - low).max())
    with viewer.txn() as state:  # everything in view, as napari's reset_view
        state.dimensions = neuroglancer.CoordinateSpace(names=["x", "y", "z"], units="um", scales=[step] * 3)
        state.position = (low + high) / 2 / step
        state.cross_section_scale = extent / step / VIEW_PIXELS
        state.projection_scale = 1.2 * extent / step
        state.cross_section_depth = extent / step  # the 2D views draw every vessel (napari projects them too)
        names = [layer.name for layer in state.layers]
        three_d = "3d"
        if files:  # images show their xy, xz and yz slices in the 3D view too (napari's 3D shows the image volume)
            three_d = neuroglancer.DataPanelLayout(type="3d", cross_sections={
                view: neuroglancer.CrossSection(
                    width=SECTION_PIXELS, height=SECTION_PIXELS,
                    orientation=neuroglancer.LinkedOrientationState(value=ORIENTATIONS[view], link="unlinked"),
                ) for view in VIEWS
            })  # fmt: skip
        state.layout = neuroglancer.row_layout([
            neuroglancer.LayerGroupViewer(layout=three_d, layers=names, flex=2),
            neuroglancer.column_layout([neuroglancer.LayerGroupViewer(layout=view, layers=names) for view in VIEWS]),
        ])  # fmt: skip
        app.slices, app.depth = three_d, float(np.linalg.norm(high - low)) / step
        state.cross_section_background_color = "#000000"
        state.layer_list_panel = neuroglancer.LayerListPanelState(visible=True, side="left", size=LIST_PIXELS)
    prefix, view_prefix = f"/app/{token}", f"/app/{view_token}"
    TOKENS.update({token, view_token, viewer.token})
    ALLOWED_HOSTS.update({f"127.0.0.1:{server.port}", f"localhost:{server.port}"})
    ALLOWED_HOSTS.update(host.lower() for host in allowed_hosts)
    handlers = []
    for pattern, view_only in ((re.escape(prefix), False), (re.escape(view_prefix), True)):
        handlers += [
            (rf"{pattern}", SlashHandler, {"app": app, "view_only": view_only}),
            (rf"{pattern}/", PageHandler, {"app": app, "view_only": view_only}),
            (rf"{pattern}/static/(.*)", StaticHandler, {"path": str(STATIC)}),
            (rf"{pattern}/api/state", StateHandler, {"app": app, "view_only": view_only}),
            (rf"{pattern}/api/(oxygen|flow|box|imaging)/(load|options|run|cancel|hover|pick|view|volume)",
             ActionHandler, {"app": app, "view_only": view_only}),
        ]  # fmt: skip
    done = concurrent.futures.Future()

    def install() -> None:
        """Add the panel's routes to the running tornado application (event loop thread).

        Returns:
            None.
        """
        server.app.add_handlers(r".*", handlers)
        done.set_result(None)

    server.loop.call_soon_threadsafe(install)
    done.result()
    app.view_url = f"http://127.0.0.1:{server.port}{view_prefix}/"
    return app, f"http://127.0.0.1:{server.port}{prefix}/"


def start_tunnel(port: int) -> tuple[str, subprocess.Popen, int | None]:
    """Start a Cloudflare quick tunnel (no account: a random https://NAME.trycloudflare.com address, public on the
    internet, the URL tokens its only key) to this server, as a process that dies with the viewer. Quick tunnels hold
    back a streamed response until 128 KB have come (measured 2026-11-22), so neuroglancer's state stream is switched
    to one update per response.

    A named tunnel behind Cloudflare Access (a fixed host name and a sign-in, `cloudflared tunnel run NAME`, which
    would need --tunnel-hostname) can be added later as another kind of --tunnel; its host name would go to the
    allowed hosts the same way.

    Args:
        port: The server's port on 127.0.0.1.

    Returns:
        The tunnel's public host name, its process and job handle (scripts.viewer_core.spawn).

    Raises:
        RuntimeError: If cloudflared is missing or gives no address within TUNNEL_SECONDS.
    """
    program = shutil.which("cloudflared") or (str(CLOUDFLARED) if CLOUDFLARED.is_file() else None)
    if program is None:
        raise RuntimeError("--tunnel cloudflare needs cloudflared (not found on PATH or at the usual place)")
    process, job = spawn([program, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace")  # fmt: skip
    found: concurrent.futures.Future = concurrent.futures.Future()
    last = [""]  # cloudflared's last log line, for the error message

    def read() -> None:
        """Read cloudflared's log until it ends (so its pipe never fills), taking the first trycloudflare address.

        Returns:
            None.
        """
        for line in process.stderr:
            last[0] = line.strip() or last[0]
            match = re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", line)
            if match and not found.done():
                found.set_result(match.group(1))
        if not found.done():
            found.set_result(None)

    threading.Thread(target=read, daemon=True).start()
    # the tunnel holds back streamed bytes, so neuroglancer must end its state stream after every update (its mode for
    # proxies that buffer whole responses; its client reconnects at once): the panel's state is long-polled already
    neuroglancer.server._IS_GOOGLE_COLAB = True
    try:
        host = found.result(TUNNEL_SECONDS)
    except concurrent.futures.TimeoutError:
        host = None
    if host is None:
        terminate(process, job)
        raise RuntimeError(
            f"cloudflared gave no trycloudflare address; its last message: {last[0] or 'none'} "
            "(status 429: too many quick tunnels were asked for lately, try again later)"
        )
    return host, process, job


def main(argv: list[str] | None = None) -> None:
    """Parse the command line, start the viewer, load the first --result if any and serve until interrupted.

    Input errors end with a one-line message and exit code 2.

    Args:
        argv: Command-line arguments (None: sys.argv).

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", type=Path, help="NetFlow Network.dat of the tree")
    parser.add_argument("--params", type=Path, help="NetFlow RheolParams.dat (default: NetFlow's defaults)")
    parser.add_argument(
        "--solver",
        choices=("sor", "direct"),
        default="direct",
        help="NetFlow solver (default direct: sor does not converge on the largest tree)",
    )
    parser.add_argument("--mesh", type=Path, action="append", default=[], help="surface mesh (repeatable)")
    parser.add_argument("--skeleton", type=Path, action="append", default=[], help="SWC skeleton (repeatable)")
    parser.add_argument("--result", type=Path, action="append", default=[], help="whole-tree OUT.npz (repeatable)")
    parser.add_argument("--image", type=Path, action="append", default=[], help="Imaris .ims image (repeatable)")
    parser.add_argument("--labels", type=Path, action="append", default=[], help="Imaris .ims labels (repeatable)")
    parser.add_argument("--port", type=int, default=8800, help="port on 127.0.0.1 (default 8800)")
    parser.add_argument(
        "--token",
        help="fixed control token (the panel URL that can change, run and load), at "
        "least 32 letters, digits, - or _ (default: random on every start)",
    )
    parser.add_argument("--view-token", help="fixed view-only token (the panel URL to share), as --token")
    parser.add_argument(
        "--tunnel",
        choices=("cloudflare",),
        help="also serve through a Cloudflare quick tunnel (a public https://*.trycloudflare.com "
        "address; the tokens are its only key)",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Host header a tunnel sends, such as viewer.example.org (repeatable)",
    )
    args = parser.parse_args(argv)
    if args.result and args.network is None:
        parser.error("--result needs --network (a result belongs to a network)")
    try:
        app, url = serve(args.network, args.params, args.solver, tuple(args.mesh), tuple(args.skeleton),
                         tuple(args.result), tuple(args.image), tuple(args.labels), args.port, args.token,
                         tuple(args.allowed_host), args.view_token)  # fmt: skip
        tunnel = start_tunnel(urlsplit(url).port) if args.tunnel else None
    except (OSError, ValueError, RuntimeError, KeyError, OverflowError) as error:
        parser.error(" ".join(str(error).split()))
    bases = ["http://127.0.0.1:" + str(urlsplit(url).port)]
    if tunnel is not None:
        ALLOWED_HOSTS.add(tunnel[0])  # Host and Origin of the tunnel's requests, allowed before the address is shown
        bases.append(f"https://{tunnel[0]}")
    if args.result:
        first = args.result[0].resolve()
        app.oxygen.request_load(next(name for name, path in app.oxygen.results.items() if path == first))
    for base in bases:
        print(
            f"Web viewer at {base}:\n  control (keep it private: it can run, cancel and load): "
            f"{base}{urlsplit(url).path}\n  view only (to share): {base}{urlsplit(app.view_url).path}",
            flush=True,
        )
    print("Everyone who opens either link sees and moves the same view (camera, layers, slices).", flush=True)
    if tunnel is not None:
        print("The tunnel address can take half a minute to answer after it is printed.", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel is not None:
            terminate(tunnel[1], tunnel[2])
        for ims in app.files:
            ims.close()


if __name__ == "__main__":
    main()
