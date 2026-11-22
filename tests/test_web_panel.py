"""Playwright tests for the web viewer control panel, using a stub HTTP server."""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "scripts" / "web_static"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PREFIX = "/app/token"  # the page is served under the viewer's token and uses relative URLs

DEFAULT_STATE: dict[str, Any] = {
    "title": "Oxygen: whole tree",
    "viewer_url": "/v/default/",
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
    "colorbars": [
        {
            "label": "PO2 [mmHg]",
            "low": 0.0,
            "high": 75.0,
            "stops": ["#3b528b", "#21918c", "#5ec962", "#fde725"],
        }
    ],
}

STATE: dict[str, Any] = copy.deepcopy(DEFAULT_STATE)
COND = threading.Condition()
VERSION = 0
LOADS: list[dict[str, Any]] = []
LOAD_ERROR: str | None = None


def reset_state() -> None:
    """Reset the stub state, version, recorded loads and load error.

    Returns:
        None
    """
    global VERSION, LOAD_ERROR
    with COND:
        STATE.clear()
        STATE.update(copy.deepcopy(DEFAULT_STATE))
        VERSION += 1
        LOADS.clear()
        LOAD_ERROR = None
        COND.notify_all()


def set_state(**changes: Any) -> None:
    """Merge changes into the stub state and wake every SSE connection.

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


def set_load_error(message: str | None) -> None:
    """Set the error the load endpoint returns, or None for a successful load.

    Args:
        message: Error text for a 400 response, or None for success.

    Returns:
        None
    """
    global LOAD_ERROR
    with COND:
        LOAD_ERROR = message


class StubHandler(BaseHTTPRequestHandler):
    """Serve the panel files, a fake viewer, the SSE stream and the load API."""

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

    def _stream_events(self) -> None:
        """Send the current state immediately, then every later change, as SSE.

        Returns:
            None
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        with COND:
            sent = VERSION
            payload = json.dumps(STATE)
        try:
            self.wfile.write(f"data: {payload}\n\n".encode())
            self.wfile.flush()
            while True:
                with COND:
                    COND.wait_for(lambda current=sent: VERSION != current, timeout=1.0)
                    if VERSION == sent:
                        continue
                    sent = VERSION
                    payload = json.dumps(STATE)
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()
        except OSError:
            self.close_connection = True

    def do_GET(self) -> None:
        """Route GET requests to the panel files, fake viewer or SSE stream.

        Returns:
            None
        """
        path = self.path.split("?", 1)[0]
        if path == f"{PREFIX}/":
            self._send_file(STATIC / "index.html", "text/html; charset=utf-8")
        elif path == f"{PREFIX}/static/panel.css":
            self._send_file(STATIC / "panel.css", "text/css; charset=utf-8")
        elif path == f"{PREFIX}/static/panel.js":
            self._send_file(STATIC / "panel.js", "application/javascript; charset=utf-8")
        elif path == f"{PREFIX}/api/events":
            self._stream_events()
        elif path.startswith("/v/"):
            body = b"<!doctype html><html><body><h1>Stub viewer</h1></body></html>"
            self._send_bytes(body, "text/html; charset=utf-8")
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        """Record a load request and answer with success or the configured error.

        Returns:
            None
        """
        path = self.path.split("?", 1)[0]
        if path != f"{PREFIX}/api/load":
            self._send_json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except ValueError:
            payload = {}
        with COND:
            LOADS.append(payload)
            error = LOAD_ERROR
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
    """Launch one headless Chromium browser for the whole test module.

    Yields:
        The running browser.
    """
    with sync_playwright() as playwright:
        instance = playwright.chromium.launch(headless=True)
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
    """The select lists results with current selected and Load posts its name."""
    select = page.locator("#result")
    expect(select.locator("option")).to_have_count(2)
    assert select.input_value() == DEFAULT_STATE["current"]
    with page.expect_response(lambda response: response.url.endswith("/api/load")) as response:
        page.click("#load")
    assert response.value.ok
    assert LOADS[-1] == {"name": DEFAULT_STATE["current"]}

    second = DEFAULT_STATE["results"][1]
    select.select_option(second)
    with page.expect_response(lambda response: response.url.endswith("/api/load")):
        page.click("#load")
    assert LOADS[-1] == {"name": second}


def test_busy_disables_controls(page: Page) -> None:
    """Busy state disables the controls and shows Loading, then re-enables them."""
    set_and_wait(page, "Busy", busy=True, status="Loading spacing_50_band_150_capillary.npz...")
    expect(page.locator("#result")).to_be_disabled()
    expect(page.locator("#load")).to_be_disabled()
    expect(page.locator("#load")).to_have_text("Loading...")

    set_and_wait(page, "Idle", busy=False, status="")
    expect(page.locator("#result")).to_be_enabled()
    expect(page.locator("#load")).to_be_enabled()
    expect(page.locator("#load")).to_have_text("Load")


def test_error_and_failed_load(page: Page) -> None:
    """Server errors and load API errors appear in red in the status line."""
    status = page.locator("#status")
    set_and_wait(page, "Error state", error="Solver failed", status="Loading...")
    expect(status).to_be_visible()
    expect(status).to_have_text("Solver failed")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"

    set_and_wait(page, "Clean state", error="", status="")
    expect(status).to_be_hidden()

    set_load_error("Cannot load: file missing")
    with page.expect_response(lambda response: response.url.endswith("/api/load")) as response:
        page.click("#load")
    assert response.value.status == 400
    expect(status).to_be_visible()
    expect(status).to_have_text("Cannot load: file missing")
    assert status.evaluate("element => getComputedStyle(element).color") == "rgb(231, 76, 60)"


def test_convergence_banner(page: Page) -> None:
    """The not-converged banner appears only when converged is false."""
    banner = page.locator("#convergence")
    expect(banner).to_be_hidden()

    set_and_wait(page, "Not converged", converged=False)
    expect(banner).to_be_visible()
    expect(banner).to_have_text("NOT CONVERGED: do not interpret these values")
    assert banner.evaluate("element => getComputedStyle(element).color") == "rgb(230, 126, 34)"

    set_and_wait(page, "Converged", converged=True)
    expect(banner).to_be_hidden()

    set_and_wait(page, "No convergence", converged=None)
    expect(banner).to_be_hidden()


def test_colorbar(page: Page) -> None:
    """The colour bar has a gradient and five formatted tick labels."""
    bars = page.locator("#colorbars .cb-bar")
    expect(bars).to_have_count(1)
    gradient = bars.first.evaluate("element => getComputedStyle(element).backgroundImage")
    assert "linear-gradient" in gradient

    labels = page.locator("#colorbars .cb-tick")
    expect(labels).to_have_count(5)
    assert labels.all_inner_texts() == ["0", "18.8", "37.5", "56.3", "75"]
    bar = bars.first.bounding_box()
    first, last = labels.first.bounding_box(), labels.last.bounding_box()
    assert abs(first["x"] - bar["x"]) <= 1 and abs(last["x"] + last["width"] - bar["x"] - bar["width"]) <= 1


def test_summary_line_breaks(page: Page) -> None:
    """The summary keeps line breaks and disappears when empty."""
    summary = page.locator("#summary")
    expect(summary).to_be_visible()
    assert "\n" in summary.inner_text()

    set_and_wait(page, "No summary", summary="")
    expect(summary).to_be_hidden()


def test_no_horizontal_scroll_and_vertical_panel(page: Page) -> None:
    """Long names wrap and long summaries scroll inside the panel only."""
    long_name = "spacing_" + "x" * 180 + ".npz"
    set_and_wait(page, "Long name", results=[long_name], current=long_name)
    expect(page.locator("#result option")).to_have_count(1)

    panel = page.locator("#panel")
    assert panel.evaluate("element => element.scrollWidth <= element.clientWidth")

    long_summary = "\n".join(f"line {index}: " + "detail " * 30 for index in range(40))
    set_and_wait(page, "Long summary", summary=long_summary)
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


def test_screenshot(page: Page) -> None:
    """Save a screenshot of a full panel state for human review."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    summary = "\n".join(f"iteration {index}: residual {index * 0.001:.3f}" for index in range(1, 21))
    set_state(
        title="Oxygen: whole tree",
        results=[
            "spacing_50_band_150_capillary.npz",
            "spacing_100_band_150_vessels.npz",
        ],
        current="spacing_50_band_150_capillary.npz",
        busy=False,
        status="",
        error="",
        converged=False,
        summary=summary,
        colorbars=[
            {
                "label": "PO2 [mmHg]",
                "low": 0.0,
                "high": 75.0,
                "stops": ["#3b528b", "#21918c", "#5ec962", "#fde725"],
            }
        ],
    )
    expect(page.locator("#convergence")).to_be_visible()
    expect(page.locator("#summary")).to_contain_text("iteration 20")
    page.screenshot(path=str(ARTIFACTS / "web_panel.png"))
