"""Playwright tests for the web viewer control panel, using a stub HTTP server."""

from __future__ import annotations

import copy
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "scripts" / "web_static"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PREFIX = "/app/token"  # the page is served under the viewer's token and uses relative URLs

DEFAULT_STATE: dict[str, Any] = {
    "title": "NetFlow viewer",
    "viewer_url": "/v/default/",
    "colorbars": [
        {
            "label": "flow, log10 [nl/min]",
            "low": -3.2,
            "high": 1.7,
            "stops": ["#30123b", "#28bceb", "#a4fc3c"],
        },
        {
            "label": "PO2 [mmHg]",
            "low": 0.0,
            "high": 75.0,
            "stops": ["#482475", "#21918c", "#fde725"],
        },
    ],
    "flow": {
        "solvers": ["sor", "direct"],
        "solver": "sor",
        "viscosity": True,
        "phase_separation": True,
        "hematocrit": 0.45,
        "running": False,
        "status": "",
        "error": "",
        "summary": "7785 / 7785 segments flowing\nconverged after 12 iterations\nsolver: sor",
        "warnings": [
            "*** Warning: solver reached the iteration limit",
            "*** Warning: 3 segments have no flow",
            "*** Warning: viscosity fell back to constant",
        ],
        "not_converged": False,
        "details": "segment 12\nnodes 3 -> 4\ndiameter 12.00 um\n...",
    },
    "box": {
        "spacing": 50.0,
        "inlet": 75.0,
        "consumption": 0.000375,
        "devices": ["gpu", "cpu"],
        "device": "gpu",
        "region": "1500 x 1500 x 1500 um (x, y, z) around (13722, 4882, 3802) um",
        "problem": "",
        "slow": False,
        "running": False,
        "status": "",
        "error": "",
        "summary": "converged after 12 iterations\nsolve time 3.9 s on the gpu",
        "not_converged": False,
        "warnings": [],
    },
    "oxygen": {
        "results": [
            "spacing_50_band_150_capillary.npz",
            "spacing_100_band_150_vessels.npz",
        ],
        "current": "spacing_50_band_150_capillary.npz",
        "busy": False,
        "status": "",
        "error": "",
        "converged": True,
        "summary": "spacing_50_band_150_capillary.npz\nconverged after 13 iterations\n...",
        "spacing": 50.0,
        "band": 150.0,
        "capillaries": True,
        "devices": ["gpu", "cpu"],
        "device": "gpu",
        "can_run": True,
        "running": False,
        "saved": False,
        "note": "",
    },
    "imaging": {
        "files": ["image: first_channel.ims", "image: second_channel.ims"],
        "cache": "cache: 2 of 2 images loaded",
        "volume": False,
    },
}

STATE: dict[str, Any] = copy.deepcopy(DEFAULT_STATE)
COND = threading.Condition()
VERSION = 0
LOADS: list[dict[str, Any]] = []
FLOW_RUNS: list[dict[str, Any]] = []
FLOW_CANCELS: list[dict[str, Any]] = []
HOVER: list[dict[str, Any]] = []
PICKS: list[dict[str, Any]] = []
OXYGEN_OPTIONS: list[dict[str, Any]] = []
OXYGEN_RUNS: list[dict[str, Any]] = []
OXYGEN_CANCELS: list[dict[str, Any]] = []
BOX_OPTIONS: list[dict[str, Any]] = []
BOX_RUNS: list[dict[str, Any]] = []
BOX_CANCELS: list[dict[str, Any]] = []
BOX_VIEWS: list[dict[str, Any]] = []
IMAGING_VOLUMES: list[dict[str, Any]] = []
LOAD_ERROR: str | None = None
FLOW_ERROR: str | None = None
FLOW_RUN_DELAY = 0.0
# what the page and the state requests answer: 200 (normal), or a gate's or a dead origin's answer (302 to another
# origin as an expired Cloudflare Access session, 403, 404 as a restarted viewer, 503); waiting requests answer it
OUTAGE = 200
POLL_SECONDS = 1.0  # a state request without news answers after this long (the real server: 20 s)
OXYGEN_RUN_ERROR: str | None = None
BOX_RUN_ERROR: str | None = None
IMAGING_VOLUME_ERROR: str | None = None


def flow_state(**changes: Any) -> dict[str, Any]:
    """Return a complete flow state with the given fields replaced.

    Args:
        **changes: Flow fields to replace.

    Returns:
        A copy of the default flow state with the changes applied.
    """
    flow = copy.deepcopy(DEFAULT_STATE["flow"])
    flow.update(changes)
    return flow


def box_state(**changes: Any) -> dict[str, Any]:
    """Return a complete box state with the given fields replaced.

    Args:
        **changes: Box fields to replace.

    Returns:
        A copy of the default box state with the changes applied.
    """
    box = copy.deepcopy(DEFAULT_STATE["box"])
    box.update(changes)
    return box


def oxygen_state(**changes: Any) -> dict[str, Any]:
    """Return a complete oxygen state with the given fields replaced.

    Args:
        **changes: Oxygen fields to replace.

    Returns:
        A copy of the default oxygen state with the changes applied.
    """
    oxygen = copy.deepcopy(DEFAULT_STATE["oxygen"])
    oxygen.update(changes)
    return oxygen


def imaging_state(**changes: Any) -> dict[str, Any]:
    """Return a complete imaging state with the given fields replaced.

    Args:
        **changes: Imaging fields to replace.

    Returns:
        A copy of the default imaging state with the changes applied.
    """
    imaging = copy.deepcopy(DEFAULT_STATE["imaging"])
    imaging.update(changes)
    return imaging


def reset_state() -> None:
    """Reset the stub state, version, recorded actions and action errors.

    Returns:
        None
    """
    global VERSION, LOAD_ERROR, FLOW_ERROR, FLOW_RUN_DELAY, OXYGEN_RUN_ERROR, BOX_RUN_ERROR
    global IMAGING_VOLUME_ERROR, OUTAGE
    with COND:
        STATE.clear()
        STATE.update(copy.deepcopy(DEFAULT_STATE))
        VERSION += 1
        LOADS.clear()
        FLOW_RUNS.clear()
        FLOW_CANCELS.clear()
        HOVER.clear()
        PICKS.clear()
        OXYGEN_OPTIONS.clear()
        OXYGEN_RUNS.clear()
        OXYGEN_CANCELS.clear()
        BOX_OPTIONS.clear()
        BOX_RUNS.clear()
        BOX_CANCELS.clear()
        BOX_VIEWS.clear()
        IMAGING_VOLUMES.clear()
        LOAD_ERROR = None
        FLOW_ERROR = None
        FLOW_RUN_DELAY = 0.0
        OUTAGE = 200
        OXYGEN_RUN_ERROR = None
        BOX_RUN_ERROR = None
        IMAGING_VOLUME_ERROR = None
        COND.notify_all()


def set_state(**changes: Any) -> None:
    """Merge changes into the stub state and answer every waiting state request.

    Args:
        **changes: State fields to replace.

    Returns:
        None
    """
    global VERSION
    with COND:
        STATE.update(changes)
        VERSION += 1
        COND.notify_all()


def set_outage(status: int) -> None:
    """Make the page and the state requests answer a status (200 restores them), waiting ones too.

    Args:
        status: 200, 302 (redirect to another origin), 403, 404 or 503.

    Returns:
        None
    """
    global OUTAGE, VERSION
    with COND:
        OUTAGE = status
        VERSION += 1
        COND.notify_all()


def set_load_error(message: str | None) -> None:
    """Set the error the oxygen load endpoint returns, or None for success.

    Args:
        message: Error text for a 400 response, or None for success.

    Returns:
        None
    """
    global LOAD_ERROR
    with COND:
        LOAD_ERROR = message


def set_flow_error(message: str | None) -> None:
    """Set the error the flow run endpoint returns, or None for success.

    Args:
        message: Error text for a 400 response, or None for success.

    Returns:
        None
    """
    global FLOW_ERROR
    with COND:
        FLOW_ERROR = message


def set_flow_run_delay(seconds: float) -> None:
    """Make the flow run endpoint wait before answering, so a slow answer can be tested.

    Args:
        seconds: The time to wait before the response.

    Returns:
        None
    """
    global FLOW_RUN_DELAY
    with COND:
        FLOW_RUN_DELAY = seconds


def set_oxygen_run_error(message: str | None) -> None:
    """Set the error the whole-tree oxygen run endpoint returns, or None for success.

    Args:
        message: Error text for a 400 response, or None for success.

    Returns:
        None
    """
    global OXYGEN_RUN_ERROR
    with COND:
        OXYGEN_RUN_ERROR = message


def set_box_run_error(message: str | None) -> None:
    """Set the error the box run endpoint returns, or None for success.

    Args:
        message: Error text for a 400 response, or None for success.

    Returns:
        None
    """
    global BOX_RUN_ERROR
    with COND:
        BOX_RUN_ERROR = message


def set_imaging_volume_error(message: str | None) -> None:
    """Set the error the imaging volume endpoint returns, or None for success.

    Args:
        message: Error text for a 400 response, or None for success.

    Returns:
        None
    """
    global IMAGING_VOLUME_ERROR
    with COND:
        IMAGING_VOLUME_ERROR = message


def viewer_body(with_viewer: bool) -> bytes:
    """Return the stub viewer page, optionally defining window.viewer for hover and view tests.

    Args:
        with_viewer: Whether the page defines window.viewer with a mouse state and panels.

    Returns:
        The HTML page as bytes.
    """
    script = ""
    if with_viewer:
        script = (
            "<script>"
            "for (const id of ['panel-3d', 'panel-xy', 'panel-xz']) {"
            " const div = document.createElement('div');"
            " div.id = id;"
            " document.body.appendChild(div);"
            "}"
            "const three = document.getElementById('panel-3d');"
            "const xy = document.getElementById('panel-xy');"
            "const xz = document.getElementById('panel-xz');"
            "window.viewer = {"
            "mouseState: {active: false, position: new Float32Array(3), "
            "changed: {add(f) {window.__hover = f;}}}, "
            "display: {panels: new Set(["
            "{element: three}, "
            "{element: xy, sliceView: {"
            "navigationState: {pose: {orientation: {orientation: [0, 0, 0, 1]}}}, "
            "projectionParameters: {value: {width: 300, height: 200}}"
            "}}, "
            "{element: xz, sliceView: {"
            "navigationState: {pose: {orientation: {orientation: "
            "[0.7071067811865476, 0, 0, 0.7071067811865476]}}}, "
            "projectionParameters: {value: {width: 300, height: 200}}"
            "}}"
            "])}"
            "};</script>"
        )
    rows = (
        '<div class="neuroglancer-layer-list-panel-item" data-visible="false">'
        '<input type="checkbox">'
        '<input class="neuroglancer-layer-list-panel-item-name" value="x"></div>'
        '<div class="neuroglancer-layer-list-panel-item" data-visible="true">'
        '<input type="checkbox">'
        '<input class="neuroglancer-layer-list-panel-item-name" value="y"></div>'
    )
    status = ('<ul class="status"><li id="status-python" style="display: block">Connecting to Python server</li>'
              '<li id="status-other" style="display: block">Loading chunks</li></ul>')
    return f"<!doctype html><html><body><h1>Stub viewer</h1>{rows}{status}{script}</body></html>".encode()


class StubHandler(BaseHTTPRequestHandler):
    """Serve the panel files, a fake viewer, the long-polled state and the action APIs."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress per-request logging in the test output.

        Args:
            format: The log format string.
            *args: The format arguments.

        Returns:
            None
        """

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        """Write one complete HTTP response with a fixed body.

        Args:
            body: The response body.
            content_type: The Content-Type header value.
            status: The HTTP status code.

        Returns:
            None
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        """Write a JSON response.

        Args:
            payload: The object to serialize.
            status: The HTTP status code.

        Returns:
            None
        """
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _send_file(self, path: Path, content_type: str) -> None:
        """Write a file from the static directory as the response body.

        Args:
            path: The file to read.
            content_type: The Content-Type header value.

        Returns:
            None
        """
        self._send_bytes(path.read_bytes(), content_type)

    def _answer_state(self) -> None:
        """Answer the state by long polling as the real server does: at once for another version than `after`, else
        when the state changes (or an outage starts), at the latest after POLL_SECONDS.

        Returns:
            None
        """
        after = int(parse_qs(urlsplit(self.path).query).get("after", ["-1"])[0])
        with COND:
            COND.wait_for(lambda: VERSION != after or OUTAGE != 200, timeout=POLL_SECONDS)
            outage = OUTAGE
            payload = json.dumps({"version": VERSION, "state": STATE})
        if outage != 200:
            self._send_outage(outage)
        else:
            self._send_bytes(payload.encode(), "application/json; charset=utf-8")

    def _send_outage(self, status: int) -> None:
        """Answer as an access gate or a dead origin would.

        Args:
            status: 302 (a redirect to the gate's sign-in page on another origin), 403, 404 or 503.

        Returns:
            None
        """
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "http://sign-in.invalid/login")
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        """Route GET requests to the panel files, fake viewer or state.

        Returns:
            None
        """
        path = self.path.split("?", 1)[0]
        if OUTAGE != 200 and path in (f"{PREFIX}/", f"{PREFIX}/api/state"):
            self._send_outage(OUTAGE)
        elif path == f"{PREFIX}/":
            self._send_file(STATIC / "index.html", "text/html; charset=utf-8")
        elif path == f"{PREFIX}/static/panel.css":
            self._send_file(STATIC / "panel.css", "text/css; charset=utf-8")
        elif path == f"{PREFIX}/static/panel.js":
            self._send_file(STATIC / "panel.js", "application/javascript; charset=utf-8")
        elif path == f"{PREFIX}/api/state":
            self._answer_state()
        elif path.startswith("/v/"):
            self._send_bytes(viewer_body(path != "/v/plain/"), "text/html; charset=utf-8")
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        """Record an action request and answer with success or the configured error.

        Returns:
            None
        """
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except ValueError:
            payload = {}
        if path == f"{PREFIX}/api/flow/hover":
            with COND:
                HOVER.append(payload)
            position = payload.get("position", [0, 0, 0])
            self._send_json({"text": "segment " + str(round(position[0]))})
            return
        if path == f"{PREFIX}/api/flow/pick":
            with COND:
                PICKS.append(payload)
            self._send_json({"ok": True})
            return
        if path == f"{PREFIX}/api/oxygen/load":
            with COND:
                LOADS.append(payload)
                error = LOAD_ERROR
        elif path == f"{PREFIX}/api/oxygen/options":
            with COND:
                OXYGEN_OPTIONS.append(payload)
            error = None
        elif path == f"{PREFIX}/api/oxygen/run":
            with COND:
                OXYGEN_RUNS.append(payload)
                error = OXYGEN_RUN_ERROR
        elif path == f"{PREFIX}/api/oxygen/cancel":
            with COND:
                OXYGEN_CANCELS.append(payload)
            error = None
        elif path == f"{PREFIX}/api/box/options":
            with COND:
                BOX_OPTIONS.append(payload)
            error = None
        elif path == f"{PREFIX}/api/box/run":
            with COND:
                BOX_RUNS.append(payload)
                error = BOX_RUN_ERROR
        elif path == f"{PREFIX}/api/box/cancel":
            with COND:
                BOX_CANCELS.append(payload)
            error = None
        elif path == f"{PREFIX}/api/box/view":
            with COND:
                BOX_VIEWS.append(payload)
            error = None
        elif path == f"{PREFIX}/api/imaging/volume":
            with COND:
                IMAGING_VOLUMES.append(payload)
                error = IMAGING_VOLUME_ERROR
        elif path == f"{PREFIX}/api/flow/run":
            with COND:
                FLOW_RUNS.append(payload)
                error = FLOW_ERROR
                delay = FLOW_RUN_DELAY
            if delay:
                time.sleep(delay)
        elif path == f"{PREFIX}/api/flow/cancel":
            with COND:
                FLOW_CANCELS.append(payload)
            error = None
        else:
            self._send_json({"error": "not found"}, 404)
            return
        if error is None:
            self._send_json({"ok": True})
        else:
            self._send_json({"error": error}, 400)


def set_and_wait(page: Page, title: str, **changes: Any) -> None:
    """Apply state changes with the given title and wait until the panel shows it.

    Args:
        page: The Playwright page.
        title: The title to set and wait for.
        **changes: Other state fields to replace.

    Returns:
        None
    """
    changes["title"] = title
    set_state(**changes)
    expect(page.locator("#title")).to_have_text(title)


@pytest.fixture(scope="module")
def server_url() -> Iterator[str]:
    """Start the stub HTTP server on a free local port for the whole module.

    Yields:
        The base URL of the running server.
    """
    reset_state()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch one headless Chromium browser for the whole test module, on the graphics backend of the owner's Chrome
    on Windows (ANGLE on Direct3D 11), as the viewer's own browser tests do.

    Yields:
        The running browser.
    """
    with sync_playwright() as playwright:
        instance = playwright.chromium.launch(headless=True, args=["--use-angle=d3d11", "--enable-gpu",
                                                                   "--ignore-gpu-blocklist"])  # fmt: skip
        try:
            yield instance
        finally:
            instance.close()


@pytest.fixture
def page(server_url: str, browser: Browser) -> Iterator[Page]:
    """Reset the stub state and open a fresh panel page.

    Args:
        server_url: The base URL of the stub server.
        browser: The headless browser.

    Yields:
        The loaded Playwright page.
    """
    reset_state()
    current_page = browser.new_page(viewport={"width": 1400, "height": 900})
    current_page.goto(f"{server_url}{PREFIX}/")
    expect(current_page.locator("#title")).to_have_text(DEFAULT_STATE["title"])
    try:
        yield current_page
    finally:
        current_page.close()


def test_iframe_src_set_once(page: Page) -> None:
    """The iframe uses the first viewer URL and ignores later ones."""
    viewer = page.locator("#viewer")
    expect(viewer).to_have_attribute("src", DEFAULT_STATE["viewer_url"])
    first = viewer.get_attribute("src")
    set_and_wait(page, "Second state", viewer_url="/v/other/")
    assert viewer.get_attribute("src") == first


def test_results_and_load(page: Page) -> None:
    """The oxygen select lists results with current selected and Load posts its name."""
    select = page.locator("#oxygen-result")
    expect(select.locator("option")).to_have_count(2)
    assert select.input_value() == DEFAULT_STATE["oxygen"]["current"]
    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/load")) as response:
        page.click("#oxygen-load")
    assert response.value.ok
    assert LOADS[-1] == {"name": DEFAULT_STATE["oxygen"]["current"]}

    second = DEFAULT_STATE["oxygen"]["results"][1]
    select.select_option(second)
    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/load")):
        page.click("#oxygen-load")
    assert LOADS[-1] == {"name": second}


def test_busy_disables_controls(page: Page) -> None:
    """Busy oxygen state disables the controls and shows Loading, then re-enables them."""
    set_and_wait(page, "Busy", oxygen=oxygen_state(busy=True, status="Loading spacing_50_band_150_capillary.npz..."))
    expect(page.locator("#oxygen-result")).to_be_disabled()
    expect(page.locator("#oxygen-load")).to_be_disabled()
    expect(page.locator("#oxygen-load")).to_have_text("Loading...")

    set_and_wait(page, "Idle", oxygen=oxygen_state(busy=False, status=""))
    expect(page.locator("#oxygen-result")).to_be_enabled()
    expect(page.locator("#oxygen-load")).to_be_enabled()
    expect(page.locator("#oxygen-load")).to_have_text("Load")


def test_error_and_failed_load(page: Page) -> None:
    """Oxygen errors and load API errors appear in red in the oxygen status line."""
    status = page.locator("#oxygen-status")
    set_and_wait(page, "Error state", oxygen=oxygen_state(error="Solver failed", status="Loading..."))
    expect(status).to_be_visible()
    expect(status).to_have_text("Solver failed")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"

    set_and_wait(page, "Clean state", oxygen=oxygen_state(error="", status=""))
    expect(status).to_be_hidden()

    set_load_error("Cannot load: file missing")
    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/load")) as response:
        page.click("#oxygen-load")
    assert response.value.status == 400
    expect(status).to_be_visible()
    expect(status).to_have_text("Cannot load: file missing")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"


def test_convergence_banner(page: Page) -> None:
    """The oxygen not-converged banner appears only when converged is false."""
    banner = page.locator("#oxygen-convergence")
    expect(banner).to_be_hidden()

    set_and_wait(page, "Not converged", oxygen=oxygen_state(converged=False))
    expect(banner).to_be_visible()
    expect(banner).to_have_text("NOT CONVERGED: do not interpret these values")
    assert banner.evaluate("element => getComputedStyle(element).color") == "rgb(230, 126, 34)"

    set_and_wait(page, "Converged", oxygen=oxygen_state(converged=True))
    expect(banner).to_be_hidden()

    set_and_wait(page, "No convergence", oxygen=oxygen_state(converged=None))
    expect(banner).to_be_hidden()


def test_colorbar(page: Page) -> None:
    """Each colour bar has a gradient and five formatted tick labels."""
    bars = page.locator("#colorbars .cb-bar")
    expect(bars).to_have_count(2)
    gradient = bars.first.evaluate("element => getComputedStyle(element).backgroundImage")
    assert "linear-gradient" in gradient

    labels = page.locator("#colorbars .cb-tick")
    expect(labels).to_have_count(10)
    assert labels.all_inner_texts()[:5] == ["-3.2", "-1.98", "-0.75", "0.475", "1.7"]
    bar = bars.first.bounding_box()
    first, last = labels.first.bounding_box(), labels.nth(4).bounding_box()
    assert bar is not None and first is not None and last is not None
    assert abs(first["x"] - bar["x"]) <= 1 and abs(last["x"] + last["width"] - bar["x"] - bar["width"]) <= 1


def test_summary_line_breaks(page: Page) -> None:
    """The oxygen summary keeps line breaks and disappears when empty."""
    summary = page.locator("#oxygen-summary")
    expect(summary).to_be_visible()
    assert "\n" in summary.inner_text()

    set_and_wait(page, "No summary", oxygen=oxygen_state(summary=""))
    expect(summary).to_be_hidden()


def test_no_horizontal_scroll_and_vertical_panel(page: Page) -> None:
    """Long names wrap and long summaries scroll inside the panel only."""
    long_name = "spacing_" + "x" * 180 + ".npz"
    set_and_wait(page, "Long name", oxygen=oxygen_state(results=[long_name], current=long_name))
    expect(page.locator("#oxygen-result option")).to_have_count(1)

    panel = page.locator("#panel")
    assert panel.evaluate("element => element.scrollWidth <= element.clientWidth")

    long_summary = "\n".join(f"line {index}: " + "detail " * 30 for index in range(40))
    set_and_wait(page, "Long summary", oxygen=oxygen_state(summary=long_summary))
    metrics = page.evaluate(
        "() => {"
        " const panel = document.querySelector('#panel');"
        " return {"
        "  panelScroll: panel.scrollHeight,"
        "  panelClient: panel.clientHeight,"
        "  doc: document.documentElement.scrollHeight,"
        "  win: window.innerHeight"
        " };"
        "}"
    )
    assert metrics["panelScroll"] > metrics["panelClient"]
    assert metrics["doc"] == metrics["win"]
    assert panel.evaluate("element => element.scrollWidth <= element.clientWidth")


def test_hide_show_toggle(page: Page) -> None:
    """Hiding leaves only the narrow show strip beside the iframe; showing restores the panel."""
    panel = page.locator("#panel")
    show = page.locator("#show")
    viewer = page.locator("#viewer")
    expect(panel).to_be_visible()
    before = viewer.evaluate("element => element.getBoundingClientRect().width")

    page.click("#toggle")
    expect(panel).to_be_hidden()
    expect(show).to_be_visible()
    window_width = page.evaluate("() => window.innerWidth")
    after = viewer.evaluate("element => element.getBoundingClientRect().width")
    strip = show.evaluate("element => element.getBoundingClientRect().width")
    assert strip <= 30 and abs(after + strip - window_width) <= 1

    page.click("#show")
    expect(panel).to_be_visible()
    expect(show).to_be_hidden()
    restored = viewer.evaluate("element => element.getBoundingClientRect().width")
    assert abs(restored - before) <= 1


def test_sections_hidden_when_null(page: Page) -> None:
    """Each section disappears when its state object is null."""
    expect(page.locator("#flow")).to_be_visible()
    expect(page.locator("#oxygen")).to_be_visible()
    expect(page.locator("#imaging")).to_be_visible()

    set_and_wait(page, "No flow", flow=None)
    expect(page.locator("#flow")).to_be_hidden()
    expect(page.locator("#oxygen")).to_be_visible()

    set_and_wait(page, "No oxygen", oxygen=None)
    expect(page.locator("#oxygen")).to_be_hidden()

    set_and_wait(page, "No imaging", imaging=None)
    expect(page.locator("#imaging")).to_be_hidden()


def test_layer_list_tweaks(page: Page) -> None:
    """The viewer's layer list hides its archive checkboxes and dims hidden layer names."""
    frame = page.frame_locator("#viewer")
    expect(frame.locator("#panel-tweaks")).to_have_count(1)
    rows = frame.locator(".neuroglancer-layer-list-panel-item")
    expect(rows).to_have_count(2)

    hidden, visible = rows.nth(0), rows.nth(1)
    assert hidden.locator('input[type="checkbox"]').evaluate(
        "element => getComputedStyle(element).display"
    ) == "none"
    assert visible.locator('input[type="checkbox"]').evaluate(
        "element => getComputedStyle(element).display"
    ) == "none"
    name = ".neuroglancer-layer-list-panel-item-name"
    assert hidden.locator(name).evaluate("element => getComputedStyle(element).opacity") == "0.45"
    assert visible.locator(name).evaluate("element => getComputedStyle(element).opacity") == "1"


def test_the_python_connection_line_of_neuroglancer_is_hidden(page: Page) -> None:
    """Neuroglancer's "Connecting to / Disconnected from Python server" status line is hidden (the panel's banner
    reports the connection), also when neuroglancer shows it again or changes its text; other status lines stay."""
    frame = page.frame_locator("#viewer")
    expect(frame.locator("#status-python")).to_be_hidden()
    expect(frame.locator("#status-other")).to_be_visible()
    frame.locator("body").evaluate("""() => {
        const line = document.createElement('li');
        line.id = 'status-later';
        line.textContent = 'Disconnected from Python server.  Retrying in 1 seconds.';
        document.querySelector('ul.status').appendChild(line);
        document.getElementById('status-python').style.display = 'block';
    }""")
    expect(frame.locator("#status-later")).to_be_hidden()
    expect(frame.locator("#status-python")).to_be_hidden()


def test_imaging_volume_switch(page: Page) -> None:
    """The volume checkbox follows state, posts its value and shows a refused post in red."""
    checkbox = page.locator("#imaging-volume")
    status = page.locator("#imaging-status")
    expect(page.locator("#imaging")).to_be_visible()
    expect(checkbox).not_to_be_checked()
    expect(status).to_be_hidden()

    with page.expect_response(lambda response: response.url.endswith("/api/imaging/volume")) as response:
        checkbox.check()
    assert response.value.ok
    with COND:
        assert IMAGING_VOLUMES[-1] == {"on": True}

    set_and_wait(page, "Volume on", imaging=imaging_state(volume=True))
    expect(checkbox).to_be_checked()

    with page.expect_response(lambda response: response.url.endswith("/api/imaging/volume")) as response:
        checkbox.uncheck()
    assert response.value.ok
    with COND:
        assert IMAGING_VOLUMES[-1] == {"on": False}

    set_and_wait(page, "Volume off", imaging=imaging_state(volume=False))
    expect(checkbox).not_to_be_checked()

    set_imaging_volume_error("no image channel to render")
    with page.expect_response(lambda response: response.url.endswith("/api/imaging/volume")) as response:
        checkbox.check()
    assert response.value.status == 400
    expect(status).to_be_visible()
    expect(status).to_have_text("no image channel to render")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"

    set_imaging_volume_error(None)
    with page.expect_response(lambda response: response.url.endswith("/api/imaging/volume")) as response:
        checkbox.uncheck()
    assert response.value.ok
    expect(status).to_be_hidden()


def test_box_section_visibility(page: Page) -> None:
    """The box section appears between blood flow and the whole-tree oxygen section."""
    flow = page.locator("#flow")
    box = page.locator("#box")
    oxygen = page.locator("#oxygen")
    expect(box).to_be_visible()
    flow_box = flow.bounding_box()
    box_box = box.bounding_box()
    oxygen_box = oxygen.bounding_box()
    assert flow_box is not None and box_box is not None and oxygen_box is not None
    assert flow_box["y"] < box_box["y"] < oxygen_box["y"]

    set_and_wait(page, "No box", box=None)
    expect(box).to_be_hidden()
    expect(flow).to_be_visible()
    expect(oxygen).to_be_visible()

    set_and_wait(page, "Box again", box=box_state())
    expect(box).to_be_visible()


def test_box_controls_options_and_run(page: Page) -> None:
    """Box has no side control, takes state values, posts one debounced option set and runs or cancels."""
    assert page.locator("#box-side").count() == 0
    spacing = page.locator("#box-spacing")
    inlet = page.locator("#box-inlet")
    consumption = page.locator("#box-consumption")
    device = page.locator("#box-device")
    run = page.locator("#box-run")

    expect(spacing).to_have_value("50")
    expect(inlet).to_have_value("75")
    expect(consumption).to_have_value("0.000375")
    expect(device.locator("option")).to_have_count(2)
    assert device.input_value() == "gpu"

    with COND:
        BOX_OPTIONS.clear()
    with page.expect_response(lambda response: response.url.endswith("/api/box/options")) as response:
        spacing.fill("")
        spacing.press_sequentially("75", delay=50)
    assert response.value.ok
    page.wait_for_timeout(3000)
    expected = {
        "spacing": 75.0,
        "inlet": 75.0,
        "consumption": 0.000375,
        "device": "gpu",
    }
    with COND:
        assert len(BOX_OPTIONS) == 1
        assert BOX_OPTIONS[-1] == expected

    with page.expect_response(lambda response: response.url.endswith("/api/box/run")) as response:
        run.click()
    assert response.value.ok
    with COND:
        assert BOX_RUNS[-1] == expected

    set_and_wait(page, "Box running", box=box_state(running=True, status="Running solver..."))
    expect(run).to_have_text("Cancel")
    expect(run).to_be_enabled()
    for selector in ("#box-spacing", "#box-inlet", "#box-consumption", "#box-device"):
        expect(page.locator(selector)).to_be_disabled()

    with page.expect_response(lambda response: response.url.endswith("/api/box/cancel")) as response:
        run.click()
    assert response.value.ok
    with COND:
        assert BOX_CANCELS[-1] == {}


def test_box_view_size_posts_once(page: Page) -> None:
    """The page posts the xy panel size after load and again only when that size changes."""
    frame = page.frame_locator("#viewer")
    with COND:
        COND.wait_for(lambda: len(BOX_VIEWS) >= 1, timeout=2.0)
        assert BOX_VIEWS[-1] == {"width": 300, "height": 200}
        count = len(BOX_VIEWS)
    page.wait_for_timeout(5500)
    with COND:
        assert len(BOX_VIEWS) == count

    frame.locator("body").evaluate(
        "() => {"
        " for (const panel of window.viewer.display.panels) {"
        "  if (panel.sliceView) {"
        "   panel.sliceView.projectionParameters.value = {width: 400, height: 250};"
        "  }"
        " }"
        "}"
    )
    with COND:
        COND.wait_for(lambda: len(BOX_VIEWS) > count, timeout=2.0)
        assert BOX_VIEWS[-1] == {"width": 400, "height": 250}
        count = len(BOX_VIEWS)
    page.wait_for_timeout(5500)
    with COND:
        assert len(BOX_VIEWS) == count


def test_box_view_without_xy_panel(page: Page) -> None:
    """A slice panel that is not an xy view makes the page report a null size."""
    frame = page.frame_locator("#viewer")
    with COND:
        COND.wait_for(lambda: len(BOX_VIEWS) >= 1, timeout=2.0)
        count = len(BOX_VIEWS)
    frame.locator("body").evaluate(
        "() => {"
        " for (const panel of window.viewer.display.panels) {"
        "  if (panel.sliceView) {"
        "   panel.sliceView.navigationState.pose.orientation.orientation = [0.7071, 0, 0, 0.7071];"
        "  }"
        " }"
        "}"
    )
    with COND:
        COND.wait_for(lambda: len(BOX_VIEWS) > count, timeout=2.0)
        assert BOX_VIEWS[-1] == {"width": None, "height": None}


def test_box_problem_and_slow(page: Page) -> None:
    """A problem (a hint such as "zoom in") shows below the region in the neutral colour and disables Run; slow turns
    the region orange."""
    region = page.locator("#box-region")
    run = page.locator("#box-run")
    problem = "Zoom in to choose a box: the solver takes at most 20,000,000 grid points (or raise the spacing)."
    neutral = region.evaluate("element => getComputedStyle(element).color")  # the default state has no problem

    set_and_wait(page, "Box problem", box=box_state(problem=problem))
    assert region.inner_text() == f"{DEFAULT_STATE['box']['region']}\n{problem}"
    assert region.evaluate("element => getComputedStyle(element).color") == neutral != "rgb(231, 76, 60)"
    expect(run).to_be_disabled()

    set_and_wait(page, "Box slow", box=box_state(slow=True))
    assert region.evaluate("element => getComputedStyle(element).color") == "rgb(230, 126, 34)"
    expect(run).to_be_enabled()


def test_box_warnings_and_refused_run(page: Page) -> None:
    """The box warnings collapse like the flow ones and a refused run shows its error in red."""
    row = page.locator("#box-warnings-row")
    count = page.locator("#box-warnings-count")
    toggle = page.locator("#box-warnings-toggle")
    listing = page.locator("#box-warnings")
    status = page.locator("#box-status")
    warnings = ["*** Warning: box is coarse", "*** Warning: box is slow"]

    set_and_wait(page, "Box warnings", box=box_state(warnings=warnings))
    expect(row).to_be_visible()
    expect(count).to_have_text("2 solver warning(s)")
    expect(listing).to_be_hidden()
    expect(toggle).to_have_text("Show")

    toggle.click()
    expect(listing).to_be_visible()
    assert listing.inner_text().split("\n") == warnings
    expect(toggle).to_have_text("Hide")

    set_and_wait(page, "Box warning again", box=box_state(warnings=["*** Warning: one"]))
    expect(count).to_have_text("1 solver warning(s)")
    expect(listing).to_be_visible()
    assert listing.inner_text() == "*** Warning: one"

    set_and_wait(page, "No box warnings", box=box_state(warnings=[]))
    expect(row).to_be_hidden()
    expect(listing).to_be_hidden()

    set_box_run_error("Box refused to start")
    with page.expect_response(lambda response: response.url.endswith("/api/box/run")) as response:
        page.click("#box-run")
    assert response.value.status == 400
    expect(status).to_be_visible()
    expect(status).to_have_text("Box refused to start")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"


def test_flow_controls_and_run(page: Page) -> None:
    """Flow controls take state values, keep edits, and Run/Cancel post their payloads."""
    solver = page.locator("#flow-solver")
    viscosity = page.locator("#flow-viscosity")
    phase = page.locator("#flow-phase")
    hematocrit = page.locator("#flow-hematocrit")
    run = page.locator("#flow-run")

    expect(solver.locator("option")).to_have_count(2)
    assert solver.input_value() == "sor"
    expect(viscosity).to_be_checked()
    expect(phase).to_be_checked()
    assert hematocrit.input_value() == "0.45"

    solver.select_option("direct")
    viscosity.uncheck()
    hematocrit.fill("0.3")
    with page.expect_response(lambda response: response.url.endswith("/api/flow/run")) as response:
        run.click()
    assert response.value.ok
    assert FLOW_RUNS[-1] == {
        "solver": "direct",
        "viscosity": False,
        "phase_separation": True,
        "hematocrit": 0.3,
    }

    set_and_wait(page, "Summary only", flow=flow_state(summary="new summary"))
    assert solver.input_value() == "direct"
    expect(viscosity).not_to_be_checked()
    assert hematocrit.input_value() == "0.3"

    set_and_wait(page, "Running", flow=flow_state(running=True, status="Running solver..."))
    expect(solver).to_be_disabled()
    expect(viscosity).to_be_disabled()
    expect(phase).to_be_disabled()
    expect(hematocrit).to_be_disabled()
    expect(run).to_be_enabled()
    expect(run).to_have_text("Cancel")

    with page.expect_response(lambda response: response.url.endswith("/api/flow/cancel")) as response:
        run.click()
    assert response.value.ok
    assert FLOW_CANCELS[-1] == {}


def test_not_converged_and_details(page: Page) -> None:
    """The flow summary warns when not converged and details show a hint when empty."""
    summary = page.locator("#flow-summary")
    details = page.locator("#flow-details")
    expect(details).to_have_text(DEFAULT_STATE["flow"]["details"])

    set_and_wait(page, "Not converged", flow=flow_state(not_converged=True))
    assert summary.evaluate("element => getComputedStyle(element).color") == "rgb(230, 126, 34)"
    assert summary.evaluate("element => getComputedStyle(element).fontWeight") == "700"

    set_and_wait(page, "No details", flow=flow_state(details=""))
    assert details.inner_text() == "Click a vessel in the viewer to show its details."
    assert details.evaluate("element => getComputedStyle(element).color") == "rgb(154, 154, 154)"

    set_and_wait(page, "Details", flow=flow_state(details="segment 7\nnodes 2 -> 5"))
    assert details.inner_text() == "segment 7\nnodes 2 -> 5"


def test_refused_flow_run(page: Page) -> None:
    """A refused flow run shows its error in red in the flow status line."""
    status = page.locator("#flow-status")
    expect(status).to_be_hidden()

    set_flow_error("Solver refused to start")
    with page.expect_response(lambda response: response.url.endswith("/api/flow/run")) as response:
        page.click("#flow-run")
    assert response.value.status == 400
    expect(status).to_be_visible()
    expect(status).to_have_text("Solver refused to start")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"


def test_oxygen_run_controls_post_options(page: Page) -> None:
    """The run controls take state values and post the options once per edit."""
    spacing = page.locator("#oxygen-spacing")
    band = page.locator("#oxygen-band")
    capillaries = page.locator("#oxygen-capillaries")
    device = page.locator("#oxygen-device")

    expect(spacing).to_have_value("50")
    expect(band).to_have_value("150")
    expect(capillaries).to_be_checked()
    expect(device.locator("option")).to_have_count(2)
    assert device.input_value() == "gpu"

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/options")) as response:
        spacing.fill("")
        spacing.press_sequentially("75", delay=50)
    assert response.value.ok
    page.wait_for_timeout(3000)
    assert len(OXYGEN_OPTIONS) == 1
    assert OXYGEN_OPTIONS[-1] == {"spacing": 75.0, "band": 150.0, "capillaries": True, "device": "gpu"}

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/options")) as response:
        spacing.press("Tab")
    assert response.value.ok
    assert OXYGEN_OPTIONS[-1] == {"spacing": 75.0, "band": 150.0, "capillaries": True, "device": "gpu"}

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/options")) as response:
        capillaries.uncheck()
    assert response.value.ok
    assert OXYGEN_OPTIONS[-1] == {"spacing": 75.0, "band": 150.0, "capillaries": False, "device": "gpu"}

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/options")) as response:
        device.select_option("cpu")
    assert response.value.ok
    assert OXYGEN_OPTIONS[-1] == {"spacing": 75.0, "band": 150.0, "capillaries": False, "device": "cpu"}


def test_oxygen_saved_run_and_recompute(page: Page) -> None:
    """The run button follows saved, with Recompute beside it, and both post recompute."""
    run = page.locator("#oxygen-run")
    recompute = page.locator("#oxygen-recompute")
    expect(run).to_have_text("Run whole tree")
    expect(recompute).to_be_hidden()

    set_and_wait(page, "Saved result", oxygen=oxygen_state(saved=True))
    expect(run).to_have_text("Show saved result")
    expect(recompute).to_be_visible()
    expect(recompute).to_have_text("Recompute")

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/run")) as response:
        run.click()
    assert response.value.ok
    assert OXYGEN_RUNS[-1] == {
        "spacing": 50.0,
        "band": 150.0,
        "capillaries": True,
        "device": "gpu",
        "recompute": False,
    }

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/run")) as response:
        recompute.click()
    assert response.value.ok
    assert OXYGEN_RUNS[-1]["recompute"] is True
    assert OXYGEN_RUNS[-1]["spacing"] == 50.0


def test_oxygen_running_cancels_and_locks(page: Page) -> None:
    """Running turns Run into Cancel, hides Recompute and disables the option and Load controls."""
    set_and_wait(page, "Running tree", oxygen=oxygen_state(running=True, saved=True, status="Running solver..."))
    run = page.locator("#oxygen-run")
    expect(run).to_have_text("Cancel")
    expect(run).to_be_enabled()
    expect(page.locator("#oxygen-recompute")).to_be_hidden()
    for selector in (
        "#oxygen-spacing",
        "#oxygen-band",
        "#oxygen-capillaries",
        "#oxygen-device",
        "#oxygen-result",
        "#oxygen-load",
    ):
        expect(page.locator(selector)).to_be_disabled()

    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/cancel")) as response:
        run.click()
    assert response.value.ok
    assert OXYGEN_CANCELS[-1] == {}


def test_oxygen_cannot_run_shows_note(page: Page) -> None:
    """can_run false disables the run controls and shows the note in secondary text."""
    note = page.locator("#oxygen-note")
    expect(note).to_be_hidden()

    set_and_wait(
        page,
        "Cannot run",
        oxygen=oxygen_state(can_run=False, saved=True, note="Run the blood flow first.\nThen run the whole tree."),
    )
    expect(note).to_be_visible()
    assert note.inner_text() == "Run the blood flow first.\nThen run the whole tree."
    assert note.evaluate("element => getComputedStyle(element).color") == "rgb(154, 154, 154)"
    assert note.evaluate("element => getComputedStyle(element).whiteSpace") == "pre-wrap"
    expect(page.locator("#oxygen-run")).to_be_disabled()
    expect(page.locator("#oxygen-recompute")).to_be_disabled()


def test_refused_oxygen_run(page: Page) -> None:
    """A refused whole-tree run shows its error in red in the oxygen status line."""
    status = page.locator("#oxygen-status")
    expect(status).to_be_hidden()

    set_oxygen_run_error("The flow of the tree is missing")
    with page.expect_response(lambda response: response.url.endswith("/api/oxygen/run")) as response:
        page.click("#oxygen-run")
    assert response.value.status == 400
    expect(status).to_be_visible()
    expect(status).to_have_text("The flow of the tree is missing")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"


def test_flow_warnings_collapse(page: Page) -> None:
    """Solver warnings start collapsed, survive updates while open and close on an empty list."""
    row = page.locator("#flow-warnings-row")
    count = page.locator("#flow-warnings-count")
    toggle = page.locator("#flow-warnings-toggle")
    listing = page.locator("#flow-warnings")
    warnings = DEFAULT_STATE["flow"]["warnings"]

    expect(row).to_be_visible()
    expect(count).to_have_text("3 solver warning(s)")
    expect(listing).to_be_hidden()
    expect(toggle).to_have_text("Show")

    toggle.click()
    expect(listing).to_be_visible()
    assert listing.inner_text().split("\n") == warnings
    expect(toggle).to_have_text("Hide")

    set_and_wait(page, "Other warnings", flow=flow_state(warnings=["*** Warning: only one"]))
    expect(count).to_have_text("1 solver warning(s)")
    expect(listing).to_be_visible()
    assert listing.inner_text() == "*** Warning: only one"

    set_and_wait(page, "No warnings", flow=flow_state(warnings=[]))
    expect(row).to_be_hidden()
    expect(listing).to_be_hidden()

    set_and_wait(page, "Warnings again", flow=flow_state(warnings=["*** Warning: again"]))
    expect(row).to_be_visible()
    expect(listing).to_be_hidden()
    expect(toggle).to_have_text("Show")


def test_hover_status_line(page: Page) -> None:
    """The viewer mouse state drives the overlay, clears when inactive and is throttled."""
    frame = page.frame_locator("#viewer")
    page.wait_for_function("() => document.querySelector('#viewer').contentWindow.__hover !== undefined")
    hover = page.locator("#hover")

    def move(x: float, active: bool) -> None:
        """Set the stub viewer position and activity, then fire its mouse callback.

        Args:
            x: The global x coordinate to set.
            active: Whether the mouse is active.

        Returns:
            None
        """
        frame.locator("body").evaluate(
            "() => {"
            " const mouseState = window.viewer.mouseState;"
            f" mouseState.position[0] = {json.dumps(x)};"
            " mouseState.position[1] = 0;"
            " mouseState.position[2] = 0;"
            f" mouseState.active = {json.dumps(active)};"
            " window.__hover();"
            "}"
        )

    with COND:
        HOVER.clear()
    with page.expect_response(lambda response: response.url.endswith("/api/flow/hover")) as response:
        move(41.6, True)
    assert response.value.ok
    expect(hover).to_be_visible()
    expect(hover).to_have_text("segment 42")
    with COND:
        assert HOVER[-1]["position"][0] == pytest.approx(41.6)
        assert HOVER[-1]["position"][1:] == [0, 0]

    move(41.6, False)
    expect(hover).to_be_hidden()
    with COND:
        count_after_clear = len(HOVER)
    page.wait_for_timeout(400)
    with COND:
        assert len(HOVER) == count_after_clear

    with COND:
        HOVER.clear()
    frame.locator("body").evaluate(
        """async () => {
            const mouseState = window.viewer.mouseState;
            for (let index = 0; index < 10; index += 1) {
                mouseState.position[0] = 100 + index;
                mouseState.position[1] = 0;
                mouseState.position[2] = 0;
                mouseState.active = true;
                window.__hover();
                await new Promise((resolve) => setTimeout(resolve, 10));
            }
        }"""
    )
    page.wait_for_timeout(400)
    with COND:
        assert len(HOVER) <= 2
        assert HOVER[-1]["position"][0] == 109


def test_hover_sends_view_normal(page: Page) -> None:
    """Hovering each panel sends its view normal: the slice axis in 2D and null in the 3D view."""
    frame = page.frame_locator("#viewer")
    page.wait_for_function("() => document.querySelector('#viewer').contentWindow.__hover !== undefined")

    def hover(panel_id: str, x: float) -> dict[str, Any]:
        """Move onto one panel div, set the stub position and fire its mouse callback.

        Args:
            panel_id: The id of the panel div under the mouse.
            x: The global x coordinate to set.

        Returns:
            The recorded hover request body.
        """
        frame.locator(f"#{panel_id}").evaluate(
            "element => element.dispatchEvent(new MouseEvent('mousemove', {bubbles: true}))"
        )
        with page.expect_response(lambda response: response.url.endswith("/api/flow/hover")) as response:
            frame.locator("body").evaluate(
                "() => {"
                " const mouseState = window.viewer.mouseState;"
                f" mouseState.position[0] = {json.dumps(x)};"
                " mouseState.position[1] = 0;"
                " mouseState.position[2] = 0;"
                " mouseState.active = true;"
                " window.__hover();"
                "}"
            )
        assert response.value.ok
        with COND:
            return HOVER[-1]

    assert hover("panel-xy", 41.6)["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    assert hover("panel-xz", 42.6)["normal"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    assert hover("panel-3d", 43.6)["normal"] is None


def test_click_picks_vessel(page: Page) -> None:
    """A short left click on the xy panel posts one pick; a drag and a shift click post nothing."""
    frame = page.frame_locator("#viewer")
    page.wait_for_function("() => document.querySelector('#viewer').contentWindow.__hover !== undefined")

    def click(down_x: float, up_x: float, shift: bool = False) -> None:
        """Move onto the xy div, then dispatch a left press and release at the given points.

        Args:
            down_x: The client x coordinate of the press.
            up_x: The client x coordinate of the release.
            shift: Whether the shift key is held.

        Returns:
            None
        """
        frame.locator("#panel-xy").evaluate(
            "element => element.dispatchEvent(new MouseEvent('mousemove', {bubbles: true}))"
        )
        frame.locator("body").evaluate(
            "(element, [down, up, shift]) => {"
            " const mouseState = window.viewer.mouseState;"
            " mouseState.position[0] = 42;"
            " mouseState.position[1] = 0;"
            " mouseState.position[2] = 0;"
            " mouseState.active = true;"
            " const xy = document.querySelector('#panel-xy');"
            " xy.dispatchEvent(new MouseEvent('mousedown',"
            "  {bubbles: true, button: 0, clientX: down, clientY: 10, shiftKey: shift}));"
            " xy.dispatchEvent(new MouseEvent('mouseup',"
            "  {bubbles: true, button: 0, clientX: up, clientY: 10, shiftKey: shift}));"
            "}",
            [down_x, up_x, shift],
        )

    with COND:
        PICKS.clear()
    with page.expect_response(lambda response: response.url.endswith("/api/flow/pick")) as response:
        click(100, 100)
    assert response.value.ok
    with COND:
        assert len(PICKS) == 1
        assert PICKS[-1]["position"] == [42.0, 0.0, 0.0]
        assert PICKS[-1]["normal"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)

    click(100, 120)
    page.wait_for_timeout(500)
    with COND:
        assert len(PICKS) == 1

    click(100, 100, shift=True)
    page.wait_for_timeout(500)
    with COND:
        assert len(PICKS) == 1


def test_flow_run_debounced(page: Page) -> None:
    """A double click on Run sends one request; the button is disabled until the slow answer arrives."""
    run = page.locator("#flow-run")
    set_flow_run_delay(0.5)
    with COND:
        FLOW_RUNS.clear()
    with page.expect_response(lambda response: response.url.endswith("/api/flow/run")) as response:
        run.dblclick()
        assert run.is_disabled()
    assert response.value.ok
    expect(run).to_be_enabled()
    page.wait_for_timeout(1200)
    with COND:
        assert len(FLOW_RUNS) == 1


def test_hover_absent_without_viewer(server_url: str, browser: Browser) -> None:
    """A viewer page without window.viewer sends no hover requests and raises no error."""
    reset_state()
    set_state(viewer_url="/v/plain/")
    current_page = browser.new_page(viewport={"width": 1400, "height": 900})
    try:
        current_page.goto(f"{server_url}{PREFIX}/")
        expect(current_page.locator("#title")).to_have_text(DEFAULT_STATE["title"])
        current_page.wait_for_timeout(800)
        with COND:
            assert HOVER == []
    finally:
        current_page.close()


def test_screenshot(page: Page) -> None:
    """Save a screenshot of both sections with colour bars, the run controls and a two-line note."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    oxygen_summary = "\n".join(f"iteration {index}: residual {index * 0.001:.3f}" for index in range(1, 5))
    note = (
        "The run uses the folder's own RheolParams.dat\n"
        "Saved result: spacing_50_band_150_capillary.npz"
    )
    box_summary = "converged after 12 iterations\nsolve time 3.9 s on the gpu"
    set_state(
        title="NetFlow viewer",
        flow=flow_state(
            summary="7785 / 7785 flowing, converged in 12 iterations",
            details="segment 12, diameter 12.00 um",
        ),
        box=box_state(summary=box_summary),
        oxygen=oxygen_state(summary=oxygen_summary, saved=True, note=note),
    )
    expect(page.locator("#flow")).to_be_visible()
    expect(page.locator("#box")).to_be_visible()
    expect(page.locator("#oxygen")).to_be_visible()
    expect(page.locator("#box-region")).to_contain_text(DEFAULT_STATE["box"]["region"])
    expect(page.locator("#box-summary")).to_contain_text("converged after 12 iterations")
    expect(page.locator("#flow-summary")).to_contain_text("7785")
    expect(page.locator("#flow-details")).to_contain_text("segment 12")
    expect(page.locator("#flow-warnings-row")).to_be_visible()
    expect(page.locator("#flow-warnings-count")).to_have_text("3 solver warning(s)")
    expect(page.locator("#flow-warnings")).to_be_hidden()
    expect(page.locator("#oxygen-summary")).to_contain_text("iteration 4")
    expect(page.locator("#oxygen-run")).to_have_text("Show saved result")
    expect(page.locator("#oxygen-recompute")).to_be_visible()
    expect(page.locator("#oxygen-note")).to_have_text(note)
    expect(page.locator("#imaging")).to_be_visible()
    expect(page.locator("#imaging-volume")).not_to_be_checked()
    expect(page.locator("#imaging-files")).to_contain_text("first_channel")
    expect(page.locator("#imaging-cache")).to_have_text(DEFAULT_STATE["imaging"]["cache"])

    page.locator("#oxygen-note").scroll_into_view_if_needed()  # the panel scrolls; the page itself never does
    panel = page.locator("#panel").bounding_box()
    run = page.locator("#oxygen-run").bounding_box()
    recompute = page.locator("#oxygen-recompute").bounding_box()
    note_box = page.locator("#oxygen-note").bounding_box()
    assert panel is not None and run is not None and recompute is not None and note_box is not None
    assert abs(run["y"] - recompute["y"]) <= 1
    assert abs(run["width"] - recompute["width"]) <= 1
    assert run["x"] + run["width"] <= recompute["x"]
    assert recompute["x"] + recompute["width"] <= panel["x"] + panel["width"]
    assert note_box["x"] >= panel["x"] and note_box["x"] + note_box["width"] <= panel["x"] + panel["width"]
    assert note_box["y"] + note_box["height"] <= panel["y"] + panel["height"] + 1
    assert run["y"] + run["height"] <= panel["y"] + panel["height"]
    assert page.locator("#oxygen-note").inner_text().count("\n") == 1

    page.locator("#box").scroll_into_view_if_needed()
    panel = page.locator("#panel").bounding_box()
    region_box = page.locator("#box-region").bounding_box()
    summary_box = page.locator("#box-summary").bounding_box()
    run_box = page.locator("#box-run").bounding_box()
    assert panel is not None and region_box is not None and summary_box is not None and run_box is not None
    for element_box in (region_box, summary_box, run_box):
        assert element_box["x"] >= panel["x"]
        assert element_box["x"] + element_box["width"] <= panel["x"] + panel["width"] + 1
        assert element_box["y"] >= panel["y"] - 1
        assert element_box["y"] + element_box["height"] <= panel["y"] + panel["height"] + 1
    assert region_box["y"] + region_box["height"] <= run_box["y"]
    assert run_box["y"] + run_box["height"] <= summary_box["y"]
    assert page.locator("#box-summary").inner_text().count("\n") == 1

    page.screenshot(path=str(ARTIFACTS / "web_panel.png"))



@pytest.mark.parametrize("status", [302, 403, 404])
def test_a_lost_sign_in_or_restart_says_how_to_go_on(page: Page, status: int) -> None:
    """When the state requests get a sign-in redirect or 403 (an expired access session) or 404 (a restarted
    viewer), the page stops polling: the banner says so, without "reconnecting", and offers a reload that brings the
    panel back."""
    banner = page.locator("#connection")
    expect(banner).to_be_hidden()
    set_outage(status)
    expected = "was probably restarted" if status == 404 else "sign-in has probably expired"
    expect(banner).to_contain_text(expected, timeout=15000)
    expect(banner).to_have_class("connection error")
    expect(banner).not_to_contain_text("reconnecting")
    expect(page.locator("#reload")).to_be_visible()
    set_outage(200)
    page.wait_for_timeout(3000)  # no retries of its own: it stays until the reload
    expect(banner).to_contain_text(expected)
    page.locator("#reload").click()
    set_and_wait(page, "After reload")
    expect(banner).to_be_hidden()


def test_a_dead_origin_is_retried_until_it_answers(page: Page) -> None:
    """A 503 (a tunnel whose origin is down) shows "reconnecting" and is retried; once the server answers again the
    banner goes and new states arrive."""
    banner = page.locator("#connection")
    set_outage(503)
    expect(banner).to_contain_text("reconnecting", timeout=15000)
    expect(banner).not_to_have_class("connection error")
    expect(page.locator("#reload")).to_be_hidden()
    page.wait_for_timeout(2500)  # at least one retry fails
    expect(banner).to_contain_text("reconnecting")
    set_outage(200)
    expect(banner).to_be_hidden(timeout=15000)
    set_and_wait(page, "Back again")


def test_the_connection_banner_shows_without_flow_or_oxygen(page: Page) -> None:
    """An Imaris-only panel (no flow, box or oxygen section) still shows a lost connection."""
    set_and_wait(page, "Imaris viewer", flow=None, box=None, oxygen=None, imaging=imaging_state())
    set_outage(403)
    expect(page.locator("#connection")).to_contain_text("sign-in has probably expired", timeout=15000)
