#!/usr/bin/env python3
"""Napari layers and a dock panel for lazy Imaris (.ims) volumes read with scripts/ims_io.py.

add_ims_image adds one additive multiscale Image layer per channel (colored and contrast-limited
from the file) and add_ims_labels one multiscale Labels layer; both place the volume in um from
the file's own extent and show the plane at the z slider (projection_mode "none", so a viewer's
z margins can never make a 2D slice read and average the whole volume). The overview level, the
only level napari renders in 3D, is read once into memory as the last pyramid entry, so
re-slicing never rereads the disk. ImagingPanel owns the image layers of a viewer and adds a
3D-quality selector, channel toggling with Alt+1 to Alt+9 (plain digits belong to the active
layer's mode keys), and "Load view as 3D ROI", which reads the part of the volume in the current
2D view (view_box) at the finest affordable resolution and shows it as in-memory layers. Both the quality
change and the ROI read run on a background thread. enable_async_slicing makes napari slice on a
background thread.

Napari facts this relies on (napari 0.10): a multiscale layer needs level arrays with shape,
dtype, ndim, size and __getitem__ (chunks aligns 2D tiles to chunk boundaries, __array__ serves
np.asarray), renders 2D from the level that suits the zoom and renders 3D only from the last
level of the list. It derives the downsample factors as shape[0] / shape[k] and then places
every level exactly (_vispy/layers/base.py:231-285, including the half-voxel centering), so the
only error source is that factor. ImsLevel therefore presents the virtual shape
level 0 size / binning factor rounded to the nearest whole number, which keeps napari's factor close to
the true binning factor: the far-edge position error is at most half a voxel of the level (about one
level 0 voxel at level 3 of the 339 GB file).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Generator, Sequence

import napari
import numpy as np
from napari.qt.threading import thread_worker
from napari.settings import get_settings
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

from scripts.ims_io import ImsFile, ImsLevel

OVERVIEW_LEVEL = 3
ROI_MAX_VOXELS = 10**9
GIB = 2**30
Job = tuple[ImsFile, int, int, tuple[slice, slice, slice]]  # file, channel, level, voxel box at that level


def enable_async_slicing() -> None:
    """Make napari slice layers on a background thread in this process, without touching the settings file.

    Sets the NAPARI_ASYNC environment variable, which napari reads when it first creates its
    settings; values that come from the environment are never written to the user's settings.yaml.
    Must run before the first napari.Viewer is created.

    Returns:
        None.

    Raises:
        RuntimeError: If napari's settings already exist and have async slicing off.
    """
    os.environ["NAPARI_ASYNC"] = "1"
    if not get_settings().experimental.async_:
        raise RuntimeError("napari settings were created before enable_async_slicing was called")


def ims_pyramid(
    ims: ImsFile, channel: int, overview_level: int, overview: np.ndarray | None = None
) -> list[ImsLevel | np.ndarray]:
    """List the levels of a channel from full resolution to the overview level (the one napari uses in 3D).

    The overview level is an in-memory array, read once here unless given, because napari reads
    the level it renders in 3D (twice, with its thumbnail) on every re-slice.

    Args:
        ims: Open Imaris file.
        channel: Channel index.
        overview_level: Last level of the list, clamped to the coarsest level of the file.
        overview: Already read overview level (virtual shape), or None to read it from the file.

    Returns:
        Lazy arrays for levels 0 to overview_level - 1 followed by the overview level as an array.
    """
    last = min(overview_level, ims.levels - 1)
    if overview is None:
        overview = np.asarray(ims.level(channel, last))
    return [*(ims.level(channel, level) for level in range(last)), overview]


def add_ims_image(
    viewer: napari.Viewer, ims: ImsFile, overview_level: int = OVERVIEW_LEVEL
) -> list[napari.layers.Image]:
    """Add one multiscale Image layer per channel of an Imaris file, placed in um.

    Args:
        viewer: Viewer that receives the layers.
        ims: Open Imaris file.
        overview_level: Coarsest level handed to napari, read into memory once; napari renders 3D
            from it (level 3 is 0.4 GiB per channel for the 339 GB file, level 2 is 3.4 GiB).

    Returns:
        The layers in channel order. Each has color and contrast limits from the file, additive
        blending and the metadata keys "ims" (the ImsFile) and "channel".
    """
    layers = []
    for channel, info in enumerate(ims.channels):
        full = ims.level(channel, 0)
        layer = viewer.add_image(
            ims_pyramid(ims, channel, overview_level),
            multiscale=True,
            name=f"{ims.path.stem}: {info.name}",
            colormap=Colormap([[0.0, 0.0, 0.0], list(info.color)], name=info.name),
            contrast_limits=info.color_range,
            blending="additive",
            projection_mode="none",
            scale=full.scale,
            translate=full.translate,
            units=("um",) * 3,
            metadata={"ims": ims, "channel": channel},
        )
        layer.contrast_limits_range = (0, np.iinfo(full.dtype).max)
        layers.append(layer)
    return layers


def add_ims_labels(
    viewer: napari.Viewer, ims: ImsFile, channel: int = 0, overview_level: int = OVERVIEW_LEVEL
) -> napari.layers.Labels:
    """Add one multiscale Labels layer from a channel of an Imaris file, placed in um.

    Args:
        viewer: Viewer that receives the layer.
        ims: Open Imaris file holding an integer label volume.
        channel: Channel that holds the labels.
        overview_level: Coarsest level handed to napari, read into memory once; napari renders 3D from it.

    Returns:
        The Labels layer.
    """
    full = ims.level(channel, 0)
    return viewer.add_labels(
        ims_pyramid(ims, channel, overview_level),
        multiscale=True,
        name=f"{ims.path.stem}: labels",
        scale=full.scale,
        translate=full.translate,
        units=("um",) * 3,
        metadata={"ims": ims, "channel": channel},
    )


def select_roi(
    ims: ImsFile, low: np.ndarray, high: np.ndarray, max_voxels: int = ROI_MAX_VOXELS
) -> tuple[int, tuple[slice, slice, slice]] | None:
    """Choose the finest level whose voxel box for a world box fits a voxel budget.

    Args:
        ims: Open Imaris file.
        low: Box minimum corner in um (z, y, x).
        high: Box maximum corner in um (z, y, x).
        max_voxels: Voxel budget per channel. If even the coarsest level exceeds it, that level is used.

    Returns:
        (level, slices) where slices are the voxel ranges at that level that cover the box, clipped
        to the stored volume, or None if the box does not overlap the volume.
    """
    for level in range(ims.levels):
        array = ims.level(0, level)
        start = np.maximum(np.floor((low - ims.extent_min) / array.scale), 0).astype(int)
        stop = np.minimum(np.ceil((high - ims.extent_min) / array.scale), array.true_shape).astype(int)
        if (stop <= start).any():
            return None
        if np.prod(stop - start, dtype=np.int64) <= max_voxels or level == ims.levels - 1:
            return level, tuple(slice(int(a), int(b)) for a, b in zip(start, stop, strict=True))
    raise AssertionError("unreachable: the loop returns at the last level")


def view_box(viewer: napari.Viewer) -> tuple[np.ndarray, np.ndarray]:
    """Return the box of the 2D view's field of view: the visible area by a z thickness equal to its larger side.

    The visible area is the canvas size over the zoom around the camera center, and the box is centered on the
    current slice.

    Args:
        viewer: Viewer in the 2D (z, y, x order) view.

    Returns:
        Box minimum and maximum corners in um, (z, y, x) order.

    Raises:
        ValueError: With a message for the user, if the viewer is not in the 2D view in (z, y, x) order.
    """
    if viewer.dims.ndisplay != 2 or tuple(viewer.dims.displayed) != (1, 2):
        raise ValueError("Switch to the 2D view (z, y, x order) and zoom to the region first.")
    half = np.array(viewer.canvas.size, dtype=float) / viewer.scene.camera.zoom / 2
    half = np.array([half.max(), *half])
    center = np.array([viewer.dims.point[0], *viewer.scene.camera.center[-2:]])
    return center - half, center + half


@thread_worker(ignore_errors=True, start_thread=False)
def read_boxes(jobs: list[Job]) -> Generator[str, None, list[np.ndarray]]:
    """Read every job slab by slab on a worker thread, yielding progress text between slabs.

    The worker checks for a cancel request between slabs, so a cancel takes effect after at most
    one chunk-deep slab (and nothing is returned then).

    Args:
        jobs: (file, channel, level, voxel box) per volume to read.

    Returns:
        One array per job with the shape of its box.
    """
    arrays = []
    for number, (ims, channel, level, box) in enumerate(jobs, start=1):
        array = ims.level(channel, level)
        data = np.empty([b.stop - b.start for b in box], array.dtype)
        step = array.chunks[0]
        for z in range(0, len(data), step):
            yield f"Reading {number}/{len(jobs)}: level {level}, plane {z}/{len(data)}"
            end = min(box[0].start + z + step, box[0].stop)
            data[z : z + step] = array[box[0].start + z : end, box[1], box[2]]
        arrays.append(data)
    return arrays


class ImagingPanel(QWidget):
    """Dock panel that owns the Imaris image layers of a viewer.

    It adds the layers of every file, binds Alt+1 to Alt+9 to toggle the first nine of them,
    switches the 3D quality (the overview level napari renders in 3D), and loads the field of
    view of the 2D view as full-resolution "ROI" layers. Both loads run on a background thread
    (never blocking the GUI), can be cancelled and are abandoned when the panel is destroyed.
    """

    def __init__(self, viewer: napari.Viewer, files: Sequence[ImsFile], overview_level: int = OVERVIEW_LEVEL) -> None:
        """Add the image layers and build the controls.

        Args:
            viewer: Viewer that receives the layers and the key bindings.
            files: Open Imaris image files; the caller keeps them open for the life of the viewer.
            overview_level: Initial 3D quality level (the nearest offered level, 2 to 5, is used).
        """
        super().__init__()
        self.viewer, self.files = viewer, list(files)
        coarsest = min(ims.levels for ims in self.files) - 1
        self.quality = QComboBox()
        for level in range(min(2, coarsest), min(5, coarsest) + 1):
            self.quality.addItem(f"level {level}", level)
        self.quality.setCurrentIndex(max(self.quality.findData(overview_level), 0))
        self.level = self.quality.currentData()
        self.layers = [layer for ims in self.files for layer in add_ims_image(viewer, ims, self.level)]
        self.roi_layers: list[napari.layers.Image] = []
        self.jobs: list[Job] = []
        self.worker = None
        for number, layer in enumerate(self.layers[:9], start=1):
            viewer.bind_key(f"Alt-{number}", lambda _viewer, layer=layer: setattr(layer, "visible", not layer.visible))

        self.quality.currentIndexChanged.connect(self.set_quality)
        self.load_button, self.cancel_button, self.clear_button = (
            QPushButton("Load view as 3D ROI"),
            QPushButton("Cancel"),
            QPushButton("Clear ROI"),
        )
        self.cancel_button.setEnabled(False)
        self.load_button.clicked.connect(self.load_roi)
        self.cancel_button.clicked.connect(self.cancel)
        self.clear_button.clicked.connect(self.clear_roi)
        self.status, self.cache = QLabel("Zoom the 2D view to a region, then load it."), QLabel()
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        for widget in (
            QLabel("3D quality (overview level)"),
            self.quality,
            self.load_button,
            self.cancel_button,
            self.clear_button,
            self.status,
            self.cache,
        ):
            layout.addWidget(widget)
        layout.addStretch()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_cache)
        self.timer.start(1000)
        self.update_cache()

    def update_cache(self) -> None:
        """Show how much of its budget each file's chunk cache uses.

        Returns:
            None.
        """
        self.cache.setText(
            "Cache: "
            + ", ".join(f"{ims.cache_bytes / GIB:.1f} of {ims.cache_limit / GIB:.0f} GiB" for ims in self.files)
        )

    def set_quality(self, index: int) -> None:
        """Read the chosen overview level of every image layer in the background, then switch to it.

        Args:
            index: Index of the selected quality item.

        Returns:
            None.
        """
        level = self.quality.itemData(index)
        if level == self.level:
            return
        jobs = []
        for layer in self.layers:
            ims, channel = layer.metadata["ims"], layer.metadata["channel"]
            jobs.append((ims, channel, level, tuple(slice(0, s) for s in ims.level(channel, level).shape)))
        self.start_load(jobs, self.apply_quality)

    def apply_quality(self, arrays: list[np.ndarray]) -> None:
        """Give every image layer the pyramid ending in the finished overview arrays (called on the GUI thread).

        In 2D napari would keep the corner pixels of the previous coarsest level, which lie outside
        the new one and show nothing, so they are reset to the whole new level first.

        Args:
            arrays: One overview array per image layer.

        Returns:
            None.
        """
        self.level = self.jobs[0][2]
        displayed = list(self.viewer.dims.displayed)
        for layer, data in zip(self.layers, arrays, strict=True):
            corners = np.zeros((2, 3), dtype=int)
            corners[1, displayed] = np.array(data.shape)[displayed] - 1
            layer.corner_pixels = corners
            layer.data = ims_pyramid(layer.metadata["ims"], layer.metadata["channel"], self.level, data)
        self.status.setText(f"3D quality: level {self.level}.")

    def load_roi(self) -> None:
        """Start reading the 2D view's field of view in the background, replacing the ROI when done.

        The box is the visible area (canvas size over zoom around the camera center) by a z
        thickness equal to its larger side, centered on the current slice. Each file gets the
        finest level whose box fits ROI_MAX_VOXELS per channel. Nothing is shown until the whole
        load has finished; cancelling or closing the viewer discards it.

        Returns:
            None.
        """
        try:
            low, high = view_box(self.viewer)
        except ValueError as error:
            self.status.setText(str(error))
            return
        jobs: list[Job] = []
        for ims in self.files:
            selected = select_roi(ims, low, high)
            if selected is not None:
                jobs += [(ims, channel, *selected) for channel in range(len(ims.channels))]
        if not jobs:
            self.status.setText("The view does not overlap any image.")
            return
        self.start_load(jobs, self.show_roi)

    def start_load(self, jobs: list[Job], done: Callable[[list[np.ndarray]], None]) -> None:
        """Read jobs on a background thread, with progress, cancel and failure reporting.

        Args:
            jobs: Volumes to read.
            done: GUI-thread callback that receives the arrays when all jobs have finished.

        Returns:
            None.
        """
        self.jobs = jobs
        for widget in (self.load_button, self.quality):
            widget.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.worker = read_boxes(jobs)
        self.worker.yielded.connect(self.show_progress)
        self.worker.returned.connect(done)
        self.worker.errored.connect(self.fail_load)
        self.worker.finished.connect(self.finish_load)
        self.destroyed.connect(self.worker.quit)
        self.status.setText("Starting...")
        self.worker.start()

    def show_progress(self, text: str) -> None:
        """Show a progress message of the running load (called on the GUI thread).

        Args:
            text: Message yielded by the worker.

        Returns:
            None.
        """
        self.status.setText(text)

    def show_roi(self, arrays: list[np.ndarray]) -> None:
        """Replace the ROI layers by a finished load (called on the GUI thread).

        Args:
            arrays: One array per job of the load, in job order.

        Returns:
            None.
        """
        self.clear_roi()
        selected = set(self.viewer.layers.selection)  # napari selects every layer it adds; the user's choice is kept
        for (ims, channel, level, box), data in zip(self.jobs, arrays, strict=True):
            source = next(x for x in self.layers if x.metadata["ims"] is ims and x.metadata["channel"] == channel)
            array = ims.level(channel, level)
            layer = self.viewer.add_image(
                data,
                name=f"ROI {source.name}",
                colormap=source.colormap,
                contrast_limits=source.contrast_limits,
                blending="additive",
                projection_mode="none",
                scale=array.scale,
                translate=array.translate + np.array([b.start for b in box]) * array.scale,
                units=("um",) * 3,
            )
            layer.contrast_limits_range = source.contrast_limits_range
            self.roi_layers.append(layer)
        if selected:
            self.viewer.layers.selection = selected
        self.status.setText(f"ROI loaded: {len(arrays)} layers.")

    def fail_load(self, error: Exception) -> None:
        """Report a failed load (called on the GUI thread).

        Args:
            error: The exception raised on the worker thread.

        Returns:
            None.
        """
        self.status.setText(f"Load failed: {error}")

    def finish_load(self) -> None:
        """Re-enable the controls after a load ended in any way and show the real quality level (GUI thread).

        Returns:
            None.
        """
        if self.worker.abort_requested:
            self.status.setText("Load cancelled.")
        self.quality.blockSignals(True)
        self.quality.setCurrentIndex(self.quality.findData(self.level))
        self.quality.blockSignals(False)
        self.load_button.setEnabled(True)
        self.quality.setEnabled(True)
        self.cancel_button.setEnabled(False)

    def cancel(self) -> None:
        """Ask the running load, if any, to stop after its current slab.

        Returns:
            None.
        """
        if self.worker is not None:
            self.worker.quit()

    def clear_roi(self) -> None:
        """Remove all ROI layers from the viewer.

        Returns:
            None.
        """
        for layer in self.roi_layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        if self.roi_layers:
            self.status.setText("ROI cleared.")
        self.roi_layers = []
