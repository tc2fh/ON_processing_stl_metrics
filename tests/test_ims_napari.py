"""Tests for scripts/ims_napari.py: layers, level placement, 2D and 3D slicing, ROI, panel, keys, async setting."""

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytest.importorskip("napari")

import napari
import numpy as np
from napari.qt.threading import WorkerBase
from napari.settings import get_settings
from napari.utils.key_bindings import KeyBinding
from qtpy.QtWidgets import QApplication

from scripts.ims_io import ImsFile, ImsLevel
from scripts.ims_napari import ImagingPanel, add_ims_image, add_ims_labels, select_roi
from tests.test_ims_io import BLOCKS, virtual, write_ims

REPO = Path(__file__).resolve().parents[1]
VOXEL = np.array([2.0, 0.4, 0.5])  # level 0 voxel size of the synthetic file, um (z, y, x)


@pytest.fixture
def truth(tmp_path: Path) -> dict[tuple[int, int], np.ndarray]:
    """Write test.ims (3 levels) into tmp_path and return its true data per (level, channel).

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        True data per (level, channel).
    """
    return write_ims(tmp_path / "test.ims")


@pytest.fixture
def ims(tmp_path: Path, truth: dict[tuple[int, int], np.ndarray]) -> Iterator[ImsFile]:
    """Open the synthetic 3-level file.

    Args:
        tmp_path: Pytest temporary directory.
        truth: Fixture that writes the file.

    Yields:
        The open file, closed afterwards.
    """
    opened = ImsFile(tmp_path / "test.ims")
    yield opened
    opened.close()


@pytest.fixture
def deep(tmp_path: Path) -> Iterator[ImsFile]:
    """Write and open a 5-level synthetic file.

    Args:
        tmp_path: Pytest temporary directory.

    Yields:
        The open file, closed afterwards.
    """
    write_ims(tmp_path / "deep.ims", levels=5)
    opened = ImsFile(tmp_path / "deep.ims")
    yield opened
    opened.close()


@pytest.fixture
def viewer() -> Iterator[napari.Viewer]:
    """Create a viewer that is never shown.

    Yields:
        The viewer, closed afterwards.
    """
    created = napari.Viewer(show=False)
    yield created
    created.close()


def wait_until(condition: Callable[[], bool], timeout: float = 20.0) -> None:
    """Run the Qt event loop until a condition holds (failing after a timeout).

    Args:
        condition: Polled between event loop passes.
        timeout: Seconds to wait.
    """
    end = time.time() + timeout
    while not condition():
        assert time.time() < end, "timed out waiting for the Qt event loop"
        QApplication.processEvents()
        time.sleep(0.01)


def settle(layer: napari.layers.Layer) -> None:
    """Re-slice a layer and wait until the slice has arrived (immediately in synchronous mode).

    Args:
        layer: Layer to refresh.
    """
    layer.refresh()
    wait_until(lambda: layer.loaded)


def test_image_layers(viewer, ims, truth) -> None:
    """One additive multiscale layer per channel, colored, placed in um, with an in-memory overview level."""
    layers = add_ims_image(viewer, ims, overview_level=1)
    assert [layer.name for layer in layers] == ["test: channel 0", "test: channel 1"]
    for channel, layer in enumerate(layers):
        assert layer.multiscale and len(layer.data) == 2 and layer.data[0] is ims.level(channel, 0)
        assert isinstance(layer.data[1], np.ndarray) and np.array_equal(layer.data[1], virtual(truth[1, channel], 1))
        assert layer.blending == "additive" and layer.projection_mode == "none"
        assert tuple(layer.units) == ("micrometer",) * 3
        assert tuple(layer.contrast_limits) == (10.0, 3500.0) and tuple(layer.contrast_limits_range) == (0, 65535)
        assert np.allclose(layer.colormap.colors[-1][:3], ims.channels[channel].color)
        assert np.allclose(layer.scale, ims.level(channel, 0).scale)
        assert np.allclose(layer.translate, ims.level(channel, 0).translate)
        assert layer.metadata["ims"] is ims and layer.metadata["channel"] == channel
    assert len(add_ims_image(viewer, ims, overview_level=9)[0].data) == 3  # clamped to the coarsest level


def test_napari_places_levels_at_true_positions(viewer, deep) -> None:
    """With napari's own downsample factors and transforms every level puts the bright blocks at their true position.

    Napari derives factors from the (virtual) shapes and places level k voxel i at data coordinate
    i * f + (f - 1) / 2 (_vispy/layers/base.py:231-285). The error is bounded by one voxel of the level.
    """
    layer = add_ims_image(viewer, deep, overview_level=4)[0]
    for lo, hi in BLOCKS:
        center = deep.extent_min + (np.array(lo) + np.array(hi)) / 2 * VOXEL
        for level in range(5):
            data = np.asarray(layer.data[level]).astype(float)
            data[data < 5000] = 0  # noise is below 2000
            grid = np.indices(data.shape)
            block = tuple(slice(low // 2**level, -(-high // 2**level)) for low, high in zip(lo, hi, strict=True))
            weight = np.zeros_like(data)
            weight[block] = data[block]
            index = (grid * weight).sum(axis=(1, 2, 3)) / weight.sum()
            factor = layer.downsample_factors[level]  # napari's own computation
            world = layer.data_to_world(index * factor + (factor - 1) / 2)
            assert np.all(np.abs(world - center) <= deep.level(0, level).scale), (level, world, center)


def test_2d_and_3d_slicing(viewer, ims, truth) -> None:
    """2D shows the requested plane of the selected level, 3D the in-memory last level (sync and async)."""
    assert get_settings().experimental.async_ == (os.environ.get("NAPARI_ASYNC") == "1")
    layer = add_ims_image(viewer, ims, overview_level=2)[1]
    layer.locked_data_level = 0
    viewer.dims.ndisplay = 2
    viewer.dims.set_point(0, layer.translate[0] + 10 * layer.scale[0])
    settle(layer)
    assert layer.data_level == 0 and np.array_equal(layer._slice.image.raw, virtual(truth[0, 1], 0)[10])
    layer.locked_data_level = 1
    settle(layer)
    assert np.array_equal(layer._slice.image.raw, virtual(truth[1, 1], 1)[5])  # index 10 / factor 45/23 rounds to 5
    layer.locked_data_level = None
    viewer.dims.ndisplay = 3
    settle(layer)
    assert layer.data_level == 2 and np.array_equal(layer._slice.image.raw, virtual(truth[2, 1], 2))


def test_labels_layer(viewer, ims, truth) -> None:
    """A multiscale Labels layer from an integer channel slices like the image layer (sync and async)."""
    assert get_settings().experimental.async_ == (os.environ.get("NAPARI_ASYNC") == "1")
    labels = add_ims_labels(viewer, ims, channel=1, overview_level=2)
    assert labels.multiscale and len(labels.data) == 3 and labels.data[0].dtype == np.uint16
    assert isinstance(labels.data[2], np.ndarray)
    assert np.allclose(labels.scale, ims.level(1, 0).scale) and np.allclose(labels.translate, ims.level(1, 0).translate)
    labels.locked_data_level = 0
    viewer.dims.ndisplay = 2
    viewer.dims.set_point(0, labels.translate[0] + 3 * labels.scale[0])
    settle(labels)
    assert np.array_equal(labels._slice.image.raw, virtual(truth[0, 1], 0)[3])
    viewer.dims.ndisplay = 3
    labels.locked_data_level = None
    settle(labels)
    assert labels.data_level == 2 and np.array_equal(labels._slice.image.raw, virtual(truth[2, 1], 2))


def test_slicing_tests_also_pass_with_async_slicing() -> None:
    """The slicing and quality tests run in a fresh process with NAPARI_ASYNC=1, as the app runs them."""
    env = {**os.environ, "NAPARI_ASYNC": "1", "PYTHONPATH": str(REPO)}
    keywords = "test_2d_and_3d_slicing or test_labels_layer or test_quality_change_in_2d"
    run = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-p", "no:cacheprovider", "-k", keywords],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0 and "3 passed" in run.stdout, run.stdout[-2000:]


def test_overview_level_is_read_once(viewer, ims, monkeypatch) -> None:
    """Re-slicing in 3D and 2D never rereads the overview level: it is one in-memory array read at build time."""
    reads: list[ImsLevel] = []
    original = ImsLevel.__getitem__
    monkeypatch.setattr(ImsLevel, "__getitem__", lambda self, key: reads.append(self) or original(self, key))
    layers = add_ims_image(viewer, ims, overview_level=2)
    for ndisplay in (3, 2, 3, 2, 3):
        viewer.dims.ndisplay = ndisplay
        for layer in layers:
            settle(layer)
    viewer.dims.set_point(0, 50.0)
    for layer in layers:
        settle(layer)
    for channel in range(2):
        assert sum(read is ims.level(channel, 2) for read in reads) == 1


def test_select_roi(ims) -> None:
    """The finest level whose box fits the budget is chosen; boxes off voxel boundaries round outward and clip."""
    low, high = ims.extent_min.copy(), ims.extent_max.copy()
    assert select_roi(ims, low - 100, high + 100, max_voxels=10**9) == (0, (slice(0, 45), slice(0, 70), slice(0, 100)))
    level, box = select_roi(ims, low, high, max_voxels=45 * 70 * 100 - 1)
    assert level == 1 and tuple(b.stop for b in box) == (22, 35, 50)  # clipped to the true size, not the virtual one
    assert select_roi(ims, low, high, max_voxels=1)[0] == 2  # nothing fits: the coarsest level
    # fractional voxel positions: z 20.7 to 24.3, y 30.7 to 34.3, x 45.7 to 49.3 must round outward
    start, stop = np.array([20.7, 30.7, 45.7]), np.array([24.3, 34.3, 49.3])
    level, box = select_roi(ims, low + start * VOXEL, low + stop * VOXEL)
    assert level == 0 and [(b.start, b.stop) for b in box] == [(20, 25), (30, 35), (45, 50)]
    assert select_roi(ims, high + 1, high + 5) is None
    assert select_roi(ims, low - 5, low - 1) is None


def test_panel_layers_and_quality(viewer, deep) -> None:
    """The panel adds the layers and changes their 3D quality in the background (levels 2 up)."""
    panel = ImagingPanel(viewer, [deep], overview_level=3)
    assert [layer.name for layer in panel.layers] == [layer.name for layer in viewer.layers]
    assert [panel.quality.itemText(i) for i in range(panel.quality.count())] == ["level 2", "level 3", "level 4"]
    assert panel.quality.currentData() == 3 and all(len(layer.data) == 4 for layer in panel.layers)
    panel.quality.setCurrentIndex(2)
    assert not panel.quality.isEnabled() and panel.cancel_button.isEnabled()  # loading in the background
    wait_until(lambda: panel.quality.isEnabled())
    assert panel.level == 4 and panel.quality.currentData() == 4 and "level 4" in panel.status.text()
    for channel, layer in enumerate(panel.layers):
        assert len(layer.data) == 5 and isinstance(layer.data[-1], np.ndarray)
        assert np.array_equal(layer.data[-1], np.asarray(deep.level(channel, 4)))
    assert "of 16 GiB" in panel.cache.text()


def test_quality_change_in_2d_leaves_no_blank_tile(viewer, deep) -> None:
    """Changing the 3D quality while zoomed in 2D keeps showing the plane (napari's stale corner pixels are reset)."""
    assert get_settings().experimental.async_ == (os.environ.get("NAPARI_ASYNC") == "1")
    panel = ImagingPanel(viewer, [deep], overview_level=2)
    layer = panel.layers[0]
    viewer.dims.ndisplay = 2
    viewer.dims.set_point(0, 60.0)
    layer.corner_pixels = np.array([[0, 32, 48], [0, 63, 79]])  # what napari keeps when zoomed in on level 0
    settle(layer)
    assert layer.data_level == 0 and layer._slice.image.raw.shape == (32, 32)
    panel.quality.setCurrentIndex(2)
    wait_until(lambda: panel.quality.isEnabled())
    settle(layer)
    raw = layer._slice.image.raw
    assert raw.shape == layer.data[-1].shape[1:] and raw.any()


def test_alt_digits_toggle_channels_whatever_layer_is_active(viewer, ims) -> None:
    """Alt+1 and Alt+2 reach the panel through the active keymap for image, labels, surface and points layers."""
    for number in range(1, 10):
        assert KeyBinding.from_str(f"Alt-{number}") not in type(viewer).class_keymap  # no napari default is replaced
    panel = ImagingPanel(viewer, [ims], overview_level=2)
    others = [
        add_ims_labels(viewer, ims, channel=1, overview_level=2),
        viewer.add_surface((np.random.default_rng(0).random((4, 3)), np.array([[0, 1, 2]]))),
        viewer.add_points(np.zeros((1, 3))),
    ]
    handler = viewer.window._qt_viewer._key_map_handler
    for active in (*panel.layers, *others):
        viewer.layers.selection.active = active
        assert handler.press_key("Alt-2")
        assert [layer.visible for layer in panel.layers] == [True, False]
        assert handler.press_key("Alt-2")
        assert [layer.visible for layer in panel.layers] == [True, True]
    assert not handler.press_key("Alt-3")  # only existing channels are bound


def run_roi_gate(viewer: napari.Viewer, ims: ImsFile) -> tuple[ImagingPanel, threading.Event, threading.Event]:
    """Create a panel, zoom the 2D view and make the first read of the ROI load block on a gate.

    Args:
        viewer: Viewer for the panel.
        ims: Open synthetic file.

    Returns:
        The panel, an event set when the worker is inside a read, and the gate that releases it.
    """
    panel = ImagingPanel(viewer, [ims], overview_level=2)
    viewer.dims.ndisplay = 2
    viewer.canvas.size = (300, 800)  # a wide canvas: 7.5 um high and 20 um wide at zoom 40
    viewer.scene.camera.zoom = 40.0
    viewer.scene.camera.center = (0.0, 34.0, 35.0)
    viewer.dims.set_point(0, 60.0)
    gate, reading = threading.Event(), threading.Event()
    original = ims.read_box

    def slow_read(*args) -> None:
        """Block the read until the gate opens, then read.

        Args:
            *args: Arguments of ImsFile.read_box.

        Returns:
            None.
        """
        reading.set()
        gate.wait(10)
        return original(*args)

    ims.read_box = slow_read
    return panel, reading, gate


def test_roi_load_in_background(viewer, ims, truth) -> None:
    """The ROI is read off the GUI thread, then appears as in-memory layers at the right place, size and level."""
    panel, reading, gate = run_roi_gate(viewer, ims)
    readers = []
    original = ims.read_box
    ims.read_box = lambda *args: readers.append(threading.current_thread()) or original(*args)
    panel.load_button.click()
    assert not panel.load_button.isEnabled() and panel.cancel_button.isEnabled()
    assert reading.wait(10)
    gate.set()
    wait_until(lambda: panel.load_button.isEnabled())
    assert readers and all(reader is not threading.main_thread() for reader in readers)  # the GUI thread is free
    assert "ROI loaded" in panel.status.text() and len(panel.roi_layers) == 2
    size = np.array(viewer.canvas.size) / 40.0  # visible (y, x) extent in um
    expected = np.array([size.max(), *size])  # the z thickness equals the larger side
    expected_low = np.array([60.0, 34.0, 35.0]) - expected / 2  # centered on the slice and the camera
    for channel, layer in enumerate(panel.roi_layers):
        assert layer.name == f"ROI test: channel {channel}" and not layer.multiscale
        assert isinstance(layer.data, np.ndarray) and layer.data.dtype == np.uint16
        assert layer.blending == "additive" and layer.projection_mode == "none"
        assert tuple(layer.contrast_limits) == tuple(panel.layers[channel].contrast_limits)
        low_um = layer.translate - layer.scale / 2
        index = tuple(
            slice(round(s), round(s) + n)
            for s, n in zip((low_um - ims.extent_min) / layer.scale, layer.data.shape, strict=True)
        )
        assert np.array_equal(layer.data, truth[0, channel][index])
        assert (np.abs(np.array(layer.data.shape) * layer.scale - expected) <= 1.5 * layer.scale).all()
        assert (np.abs(low_um - expected_low) <= layer.scale).all()
    assert not set(viewer.layers.selection) & set(panel.roi_layers)  # the user's selected layer stays selected
    panel.clear_roi()
    assert not panel.roi_layers and len(viewer.layers) == 2
    assert panel.status.text() == "ROI cleared." and viewer.layers.selection.active is not None


def test_roi_needs_2d_and_overlap(viewer, ims) -> None:
    """Loading from the 3D view or from a view that misses the volume only reports, without starting a thread."""
    panel = ImagingPanel(viewer, [ims], overview_level=2)
    viewer.dims.ndisplay = 3
    panel.load_button.click()
    assert "2D" in panel.status.text() and panel.worker is None
    viewer.dims.ndisplay = 2
    viewer.scene.camera.center = (0.0, 9999.0, 9999.0)
    panel.load_button.click()
    assert "does not overlap" in panel.status.text() and panel.worker is None and panel.load_button.isEnabled()


def test_roi_cancel_and_failure(viewer, ims) -> None:
    """Cancel stops a blocked load without adding layers; a read error is shown and the controls recover."""
    panel, reading, gate = run_roi_gate(viewer, ims)
    panel.load_button.click()
    assert reading.wait(10)
    panel.cancel_button.click()
    gate.set()
    wait_until(lambda: panel.load_button.isEnabled())
    assert panel.status.text() == "Load cancelled." and not panel.roi_layers and len(viewer.layers) == 2

    def broken_read(*args) -> None:
        """Fail like a disk error.

        Args:
            *args: Arguments of ImsFile.read_box.

        Raises:
            OSError: Always.
        """
        raise OSError("disk gone")

    ims.read_box = broken_read
    panel.load_button.click()
    wait_until(lambda: panel.load_button.isEnabled())
    assert "Load failed: disk gone" in panel.status.text() and not panel.roi_layers


def test_closing_viewer_during_load(ims) -> None:
    """Closing the viewer during a blocked load neither crashes nor hangs, and the worker is told to stop."""
    viewer = napari.Viewer(show=False)
    panel, reading, gate = run_roi_gate(viewer, ims)
    viewer.window.add_dock_widget(panel, name="Imaging")
    panel.load_button.click()
    worker = panel.worker
    assert reading.wait(10)
    viewer.close()
    for _ in range(20):  # let Qt delete the window
        QApplication.processEvents()
        QApplication.sendPostedEvents(None, 52)  # QEvent.DeferredDelete
        time.sleep(0.01)
    assert worker.abort_requested
    gate.set()
    WorkerBase.await_workers(10000)
    for _ in range(20):
        QApplication.processEvents()
        time.sleep(0.01)


def test_destroying_the_panel_during_a_load_stops_the_worker_and_adds_nothing(viewer, ims) -> None:
    """A panel deleted while its load is blocked tells the worker to stop and no ROI appears afterwards."""
    panel, reading, gate = run_roi_gate(viewer, ims)
    panel.load_button.click()
    worker = panel.worker
    assert reading.wait(10)
    panel.deleteLater()
    for _ in range(20):
        QApplication.processEvents()
        QApplication.sendPostedEvents(None, 52)  # QEvent.DeferredDelete
        time.sleep(0.01)
    assert worker.abort_requested
    gate.set()
    WorkerBase.await_workers(10000)
    QApplication.processEvents()
    assert len(viewer.layers) == 2


def test_async_slicing_is_not_persisted(tmp_path: Path) -> None:
    """enable_async_slicing turns napari's async mode on for the process but never writes it to the settings file."""
    settings = tmp_path / "settings.yaml"
    code = (
        "from scripts.ims_napari import enable_async_slicing\n"
        "enable_async_slicing()\n"
        "from napari.settings import get_settings\n"
        "settings = get_settings()\n"
        "assert settings.experimental.async_\n"
        "settings.application.save_window_geometry = not settings.application.save_window_geometry  # forces a save\n"
    )
    env = {**os.environ, "NAPARI_CONFIG": str(settings), "PYTHONPATH": str(REPO)}
    env.pop("NAPARI_ASYNC", None)
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True, timeout=300)
    text = settings.read_text()
    assert "save_window_geometry" in text and "async" not in text
