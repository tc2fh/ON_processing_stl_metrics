#!/usr/bin/env python3
"""Web viewer of whole-tree oxygen results: neuroglancer for the views and a small control panel, in one process.

The neuroglancer Python server (tornado, bound to 127.0.0.1 only) serves the neuroglancer client, its python:// data
sources and, through handlers added to its own application, the panel: the page /app/TOKEN/ (TOKEN is the viewer's
random token, so the URL is the only key) shows neuroglancer in an iframe beside the panel. The panel receives its whole
state as Server-Sent Events whenever it changes and asks for a result with one POST; loading runs on a worker thread
and swaps the "whole tree ..." layers in one state transaction. Rotating, zooming and slicing run in the browser
without round trips, so the viewer stays usable over a slow, high-latency link (for example a tunnel to this port).

Usage: python -m scripts.web_viewer --network TREE/Network.dat [--result OUT.npz] [--port 8800] [--token TOKEN]
The results offered are the .npz files in TREE/whole_tree_results (written by scripts.oxygen_whole_tree) and the ones
named with --result.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import sys
import threading
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import netflow
import neuroglancer
import neuroglancer.server
import tornado.iostream
import tornado.web

from scripts.viewer_core import check_tree, tree_summary
from scripts.web_layers import (
    PO2_BAR,
    SOURCE_BAR,
    TREE_PREFIX,
    colour_table,
    hex_colours,
    whole_tree_layers,
)

STATIC = Path(__file__).resolve().parent / "web_static"
TREE_FOLDER = "whole_tree_results"  # next to the tree's Network.dat (as in scripts.oxygen_napari)
KEEPALIVE_SECONDS = 15.0  # an idle event stream gets a comment line this often, so proxies keep it open


class Compress(tornado.web.GZipContentEncoding):
    """Gzip text and mesh responses for clients that accept it, but not event streams (they must not be buffered) and
    not volume chunks (neuroglancer's npz chunks are zlib-compressed already)."""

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


class App:
    """One viewer: the neuroglancer viewer, the network, the results on offer and the panel state.

    The panel state is changed under `lock` by any thread; `publish` then wakes every event stream on the server's
    event loop. At most one load runs at a time.
    """

    def __init__(self, viewer: neuroglancer.Viewer, network: netflow.Network, results: dict[str, Path]) -> None:
        """Set up an empty panel.

        Args:
            viewer: The neuroglancer viewer (its server runs).
            network: The network every result must belong to.
            results: Offered result files by the name shown in the panel.

        Returns:
            None.
        """
        self.viewer, self.network, self.results = viewer, network, results
        self.loop = neuroglancer.server.global_server.loop
        self.lock = threading.Lock()
        self.version = 0
        self.listeners: set[asyncio.Event] = set()  # one per open event stream, used on the event loop only
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.limits: dict[str, float | None] = {"inlet": None, "source": None}
        self.panel = {
            "title": "Oxygen: whole tree", "viewer_url": f"/v/{viewer.token}/", "results": list(results),
            "current": None, "busy": False, "status": "", "error": "", "converged": None, "summary": "",
            "colorbars": [],
        }  # fmt: skip
        viewer.shared_state.add_changed_callback(self.follow_visibility)

    def update(self, **fields: object) -> None:
        """Change panel fields and wake the event streams if anything changed.

        Args:
            **fields: New values of panel state fields.

        Returns:
            None.
        """
        with self.lock:
            changed = any(self.panel[key] != value for key, value in fields.items())
            self.panel.update(fields)
            self.version += changed
        if changed:
            self.loop.call_soon_threadsafe(lambda: [event.set() for event in self.listeners])

    def snapshot(self) -> tuple[int, str]:
        """Return the panel state as JSON with its version.

        Returns:
            (version, JSON text).
        """
        with self.lock:
            return self.version, json.dumps(self.panel)

    def follow_visibility(self) -> None:
        """Show the colour bars of the visible layers: one PO2 bar for all PO2 layers (tissue, vessels, tips) and the
        capillary source bar. Called on every neuroglancer state change, so it reads the raw state only.

        Returns:
            None.
        """
        shown = {
            layer.get("name", "") for layer in self.viewer.shared_state.raw_state.get("layers", [])
            if layer.get("visible", True)
        }  # fmt: skip
        bars = []
        if self.limits["inlet"] is not None and any(
            name.startswith(TREE_PREFIX + role) for name in shown for role in ("tissue", "vessel", "tips")
        ):
            stops = hex_colours(colour_table("po2"))
            bars.append({"label": PO2_BAR, "low": 0.0, "high": self.limits["inlet"], "stops": stops})
        if self.limits["source"] is not None and any(name.startswith(TREE_PREFIX + "capillary") for name in shown):
            stops = hex_colours(colour_table("diverging"))
            bars.append({"label": SOURCE_BAR, "low": -self.limits["source"], "high": self.limits["source"],
                         "stops": stops})  # fmt: skip
        self.update(colorbars=bars)

    def request_load(self, name: str) -> str:
        """Start loading an offered result on the worker thread, unless one is loading.

        Args:
            name: Name of the result in the panel.

        Returns:
            "" if the load started, else why not.
        """
        if name not in self.results:
            return f"unknown result {name!r}"
        with self.lock:
            if self.panel["busy"]:
                return "a result is loading: wait until it is shown"
            self.panel["busy"] = True
        self.update(status=f"Loading {name}...", error="")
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
            text = f"{name}\n{tree_summary(data)}"
            converged = bool(data["summary"]["converged"])
            layers, limits = whole_tree_layers(data, self.network)
            with self.viewer.txn() as state:
                for old in [layer.name for layer in state.layers if layer.name.startswith(TREE_PREFIX)]:
                    del state.layers[old]
                for layer_name, layer, visible in layers:
                    state.layers.append(name=layer_name, layer=layer, visible=visible)
                state.layout = "4panel"
                state.cross_section_background_color = "#000000"
        except Exception as error:  # noqa: BLE001 - whatever fails, the viewer keeps its previous result
            reason = f"the file lacks the entry {error}" if isinstance(error, KeyError) else str(error)
            self.update(busy=False, status="", error=f"{name} cannot be shown: {reason}")
            return
        self.limits = limits
        self.update(busy=False, status="", current=name, converged=converged, summary=text)
        self.follow_visibility()


class AppHandler(tornado.web.RequestHandler):
    """Base of the panel's handlers: holds the App."""

    def initialize(self, app: App) -> None:
        """Keep the app.

        Args:
            app: The App.

        Returns:
            None.
        """
        self.app = app


class PageHandler(AppHandler):
    """Serve the panel page."""

    def get(self) -> None:
        """Send index.html, never cached (it names the current static files).

        Returns:
            None.
        """
        self.set_header("Cache-Control", "no-cache")
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish((STATIC / "index.html").read_bytes())


class EventsHandler(AppHandler):
    """Stream the panel state as Server-Sent Events: once at once, then on every change, with keep-alive comments."""

    async def get(self) -> None:
        """Run the stream until the client goes away.

        Returns:
            None.
        """
        self.set_header("Content-Type", "text/event-stream")
        self.set_header("Cache-Control", "no-cache")
        self.set_header("X-Accel-Buffering", "no")
        event, sent = asyncio.Event(), -1
        self.app.listeners.add(event)
        try:
            while True:
                event.clear()
                version, text = self.app.snapshot()
                self.write(f"data: {text}\n\n" if version != sent else ": keep-alive\n\n")
                sent = version
                await self.flush()
                try:
                    await asyncio.wait_for(event.wait(), KEEPALIVE_SECONDS)
                except TimeoutError:
                    pass
        except tornado.iostream.StreamClosedError:
            pass
        finally:
            self.app.listeners.discard(event)


class LoadHandler(AppHandler):
    """Start loading a result."""

    def post(self) -> None:
        """Answer {"ok": true}, or status 400 with {"error": reason}.

        Returns:
            None.
        """
        try:
            name = json.loads(self.request.body)["name"]
        except (ValueError, KeyError, TypeError):
            name = None
        refusal = self.app.request_load(name) if isinstance(name, str) else "the request names no result"
        self.set_status(400 if refusal else 200)
        self.finish({"error": refusal} if refusal else {"ok": True})


def serve(network_file: Path, extra: list[Path], port: int, token: str | None) -> tuple[App, str]:
    """Start the server and the viewer for a network, offering its saved results and the extra ones.

    Args:
        network_file: Network.dat of the tree.
        extra: Further result files (one whose file name is taken is offered under its full path).
        port: Port on 127.0.0.1 (0 picks a free one).
        token: The viewer's token (the key in every URL), or None for a random one.

    Returns:
        The App and the panel URL.
    """
    network = netflow.Network.from_file(network_file)
    found = sorted((network_file.resolve().parent / TREE_FOLDER).glob("*.npz"))
    results = {path.name: path for path in found}
    for path in map(Path.resolve, extra):
        results[path.name if results.get(path.name, path) == path else str(path)] = path
    neuroglancer.set_server_bind_address("127.0.0.1", port)
    policy = asyncio.get_event_loop_policy()
    viewer = neuroglancer.Viewer(token=token, allow_credentials=False)
    # neuroglancer switches the whole process to the selector event loop on Windows for its server thread, whose loop
    # exists now; later loops (subprocesses, for example a test's browser) need the policy they had
    asyncio.set_event_loop_policy(policy)
    server = neuroglancer.server.global_server
    app = App(viewer, network, results)
    prefix = f"/app/{viewer.token}"
    handlers = [
        (rf"{prefix}/", PageHandler, {"app": app}),
        (rf"{prefix}/static/(.*)", tornado.web.StaticFileHandler, {"path": str(STATIC)}),
        (rf"{prefix}/api/events", EventsHandler, {"app": app}),
        (rf"{prefix}/api/load", LoadHandler, {"app": app}),
    ]
    done = concurrent.futures.Future()

    def install() -> None:
        """Add the panel's routes and the compression to the running tornado application (event loop thread).

        Returns:
            None.
        """
        server.app.add_handlers(r".*", handlers)
        server.app.transforms.append(Compress)
        done.set_result(None)

    server.loop.call_soon_threadsafe(install)
    done.result()
    return app, f"http://127.0.0.1:{server.port}{prefix}/"


def main(argv: list[str] | None = None) -> None:
    """Parse the command line, start the viewer, load the first --result if any and serve until interrupted.

    Args:
        argv: Command-line arguments (None: sys.argv).

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", type=Path, required=True, help="NetFlow Network.dat of the tree")
    parser.add_argument("--result", type=Path, action="append", default=[], help="whole-tree OUT.npz (repeatable)")
    parser.add_argument("--port", type=int, default=8800, help="port on 127.0.0.1 (default 8800)")
    parser.add_argument("--token", help="fixed token in the URLs (default: random on every start)")
    args = parser.parse_args(argv)
    try:
        app, url = serve(args.network, args.result, args.port, args.token)
    except (OSError, ValueError) as error:
        parser.error(" ".join(str(error).split()))
    if args.result:
        app.request_load(next(name for name, path in app.results.items() if path == args.result[0].resolve()))
    print(f"Web viewer: {url}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
