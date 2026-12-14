"""Rendered views of a project's image for an agent that looks at them: PNG plus a JSON sidecar, and probes.

`render` projects a slab (or one plane) of any orientation to a PNG with labelled marks, traces, region outlines,
the block box, a coordinate frame, a scale bar and a caption (one line, wrapped at " | " in narrow views); its sidecar maps every pixel back to um, so
`click` can turn a pixel of a view into a point (depth: the brightest voxel along the ray). `profile` gives the counts
along a straight line. Drawing uses Pillow; projections use level 0 voxels for views finer than twice the smallest
voxel, else isotropic samples at the pixel size from a pyramid level (volume.Project.read).

View frame: the image plane is perpendicular to the normal n; pixel columns run along u and rows downwards along v.
Without `up`, v is the in-plane direction of +y when n is nearest to z, else of +z (so the axis views are z: x right
and y down, y: x right and z down, x: y right and z down); with `up`, v is minus up made perpendicular to n. Then u
is v x n, negated when its largest component is negative.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from vessel_trace.volume import Project

CHANNEL_COLORS = {"sma": (0.0, 1.0, 0.0), "endomucin": (1.0, 0.0, 1.0), "lyve1": (0.0, 1.0, 1.0)}
SPARE_COLORS = [(0.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 0.0), (1.0, 0.3, 0.0)]
STATUS_COLORS = {"accepted": (255, 220, 0), "proposed": (255, 140, 0)}  # colours no channel uses
OTHER_STATUS_COLOR = (170, 170, 170)
NO_DATA = (30, 30, 48)  # pixels outside the image extent
OUTLINE_COLOR, BOX_COLOR, MARK_COLOR, FRAME_COLOR = (255, 60, 60), (90, 170, 255), (255, 255, 255), (220, 220, 220)
BACKGROUND = (12, 12, 16)
CAPTION_H, CAPTION_LINE_H, HEADER_H, TICKS_H, SCALE_H, GAP = 22, 14, 16, 22, 22, 8
MARK_GROUP_PX = 6.0  # marks this close (pixels) in one tile get one combined label
EPS = 1e-6


def nice_step(span: float, count: float) -> float:
    """Round span / count to 1, 2 or 5 times a power of ten (at most span / count).

    Args:
        span: Length to divide, > 0.
        count: Wanted number of steps, > 0.

    Returns:
        The step.
    """
    raw = span / count
    power = 10 ** math.floor(math.log10(raw))
    return max(m * power for m in (1, 2, 5) if m * power <= raw * (1 + 1e-9))


def tick_values(
    low: float, span: float, pixel: float, font: ImageFont.FreeTypeFont, horizontal: bool
) -> tuple[float, np.ndarray]:
    """Tick step and values of an axis: the step starts at about span / 5 and grows through 1, 2, 5 times a power of
    ten until neighbouring labels are at least half a label apart (label width along x, height along y).

    Args:
        low: Axis value at the low end in um.
        span: Axis length in um.
        pixel: Um per pixel.
        font: Label font.
        horizontal: True for labels along a horizontal axis (compared by width), False for a vertical one (height).

    Returns:
        (step in um, tick values in um within [low, low + span]).
    """
    step = nice_step(span, 5)
    while True:
        values = np.arange(math.ceil((low - EPS) / step), math.floor((low + span + EPS) / step) + 1) * step
        boxes = [font.getbbox(f"{value:.0f}" if step >= 1 else f"{value:.1f}") for value in values]
        size = max((b[2] - b[0] if horizontal else b[3] - b[1] for b in boxes), default=0)
        if step / pixel >= 1.5 * size:
            return step, values
        mantissa = round(step / 10 ** math.floor(math.log10(step)))
        step *= 2.5 if mantissa == 2 else 2.0  # 1 -> 2 -> 5 -> 10


def view_frame(normal: str | Sequence[float], up: Sequence[float] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit normal and in-plane pixel directions of a view (rules in the module docstring).

    Args:
        normal: "x", "y", "z" or a vector (x, y, z).
        up: Optional up vector (x, y, z) of the screen.

    Returns:
        (n, u, v): unit vectors (x, y, z); u to the right, v downwards.

    Raises:
        ValueError: If a vector is zero, not finite, or up is parallel to the normal.
    """
    n = np.eye(3)["xyz".index(normal)] if isinstance(normal, str) and normal in ("x", "y", "z") else None
    if n is None:
        n = np.asarray(normal, float)
        if n.shape != (3,) or not np.all(np.isfinite(n)) or not np.linalg.norm(n) > 0:
            raise ValueError(f'normal must be "x", "y", "z" or a non-zero vector (x, y, z), got {normal!r}')
        n = n / np.linalg.norm(n)
    if up is None:
        down = np.eye(3)[1] if abs(n[2]) >= max(abs(n[0]), abs(n[1])) else np.eye(3)[2]
    else:
        down = -np.asarray(up, float)
        if down.shape != (3,) or not np.all(np.isfinite(down)):
            raise ValueError(f"up must be a vector (x, y, z), got {up!r}")
    v = down - (down @ n) * n
    if not np.linalg.norm(v) > 1e-6 * max(np.linalg.norm(down), 1e-300):
        raise ValueError(f"up {up!r} is parallel to the normal {n.tolist()}")
    v = v / np.linalg.norm(v)
    u = np.cross(v, n)
    u = -u if u[np.argmax(np.abs(u))] < 0 else u
    return n, u, v


def project_channel(project: Project, channel: str, view: dict) -> list[np.ndarray]:
    """Project one channel over every slab of a view onto its pixel grid.

    The sampled volume is first smoothed by a Gaussian of sigma view["smooth"] um on every axis (none for 0). Then
    axis-aligned views take the max or mean over the voxel planes whose centres lie in the slab (one plane linearly
    interpolated for thickness 0; the nearest plane for a slab thinner than the plane spacing), oblique views over
    linear samples spaced like the voxels across the slab; both are then resampled bicubically to the pixels.

    Args:
        project: The project.
        channel: Channel name.
        view: Geometry from render: centre, n, u, v, pixel, nx, ny, slabs, axis, projection, smooth.

    Returns:
        One float array (ny, nx) per slab; nan where the pixel's mid-plane point lies outside the image.
    """
    c, n, u, v, p, nx, ny = (view[k] for k in ("centre", "n", "u", "v", "pixel", "nx", "ny"))
    voxel = project.voxel_um
    spacing_read = None if p < 2 * voxel.min() else p
    step = voxel.min() if spacing_read is None else spacing_read
    pad_n = voxel.max() if spacing_read is None else spacing_read
    half_u, half_v = (nx - 1) / 2 * p + 4 * max(p, step), (ny - 1) / 2 * p + 4 * max(p, step)
    d_low, d_high = min(s[0] for s in view["slabs"]) - pad_n, max(s[1] for s in view["slabs"]) + pad_n
    corners = np.array(
        [c + a * u + b * v + d * n for a in (-half_u, half_u) for b in (-half_v, half_v) for d in (d_low, d_high)]
    )
    margin = 3 * view["smooth"]  # read enough around the view that the smoothing sees real neighbours
    data, origin, spacing = project.read(
        channel, corners.min(axis=0) - margin, corners.max(axis=0) + margin, spacing_read
    )
    if view["smooth"] > 0:
        data = ndimage.gaussian_filter(data, view["smooth"] / spacing[::-1], mode="nearest")
    a_pix, b_pix = (np.arange(nx) - (nx - 1) / 2) * p, (np.arange(ny) - (ny - 1) / 2) * p
    plane = c + b_pix[:, None, None] * v + a_pix[None, :, None] * u  # (ny, nx, 3) on the plane through the centre
    extent = project.extent
    reduce = np.max if view["projection"] == "max" else np.mean
    images = []
    for low, high in view["slabs"]:
        if view["axis"]:
            normal_axis = int(np.argmax(np.abs(n)))
            array_axis, sign = 2 - normal_axis, np.sign(n[normal_axis])
            depth = (
                origin[normal_axis] + np.arange(data.shape[array_axis]) * spacing[normal_axis] - c[normal_axis]
            ) * sign
            if high - low < EPS:
                f = np.clip(
                    (c[normal_axis] + low * sign - origin[normal_axis]) / spacing[normal_axis],
                    0,
                    data.shape[array_axis] - 1,
                )
                i0 = min(int(np.floor(f)), max(data.shape[array_axis] - 2, 0))
                i1, w = min(i0 + 1, data.shape[array_axis] - 1), f - i0
                image2d = np.take(data, i0, array_axis) * (1 - w) + np.take(data, i1, array_axis) * w
            else:
                chosen = np.flatnonzero((depth >= low - EPS) & (depth <= high + EPS))
                if not len(chosen):
                    chosen = [int(np.argmin(np.abs(depth - (low + high) / 2)))]
                image2d = reduce(np.take(data, chosen, array_axis), axis=array_axis)
            in_plane = [2 - a for a in range(3) if a != array_axis]  # xyz axes of the 2D image's two axes
            coords = [(plane[..., x] - origin[x]) / spacing[x] for x in in_plane]
        else:
            grid_a = np.arange(-half_u, half_u + step / 2, step)
            grid_b = np.arange(-half_v, half_v + step / 2, step)
            count = max(1, math.ceil((high - low) / step - EPS))
            depths = [low] if high - low < EPS else low + (np.arange(count) + 0.5) * (high - low) / count
            points = (
                c
                + grid_b[:, None, None, None] * v
                + grid_a[None, :, None, None] * u
                + np.asarray(depths)[None, None, :, None] * n
            )
            index = [(points[..., x] - origin[x]) / spacing[x] for x in (2, 1, 0)]
            samples = ndimage.map_coordinates(data, index, order=1, mode="nearest")
            image2d = reduce(samples, axis=2)
            rows, cols = np.meshgrid(b_pix, a_pix, indexing="ij")
            coords = [(rows - grid_b[0]) / step, (cols - grid_a[0]) / step]
        image = ndimage.map_coordinates(image2d.astype(np.float64), coords, order=3, mode="nearest")
        mid = plane + (low + high) / 2 * n
        image[~np.all((mid >= extent[0] - EPS) & (mid <= extent[1] + EPS), axis=-1)] = np.nan
        images.append(image)
    return images


def segment_in_rect(p0: np.ndarray, p1: np.ndarray, width: int, height: int) -> bool:
    """Whether a segment enters the image area [-0.5, width - 0.5] x [-0.5, height - 0.5] (Liang-Barsky clipping).

    Args:
        p0: Start (column, row) in image pixels.
        p1: End (column, row) in image pixels.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        True when some point of the segment (an end included) lies in the area.
    """
    t0, t1 = 0.0, 1.0
    for a, size in ((0, width), (1, height)):
        d = p1[a] - p0[a]
        if abs(d) < EPS:
            if not -0.5 <= p0[a] <= size - 0.5:
                return False
            continue
        s0, s1 = sorted(((-0.5 - p0[a]) / d, (size - 0.5 - p0[a]) / d))
        t0, t1 = max(t0, s0), min(t1, s1)
    return t0 <= t1


def place_label(
    box: tuple[float, float, float, float],
    x: float,
    y: float,
    size: tuple[int, int],
    occupied: list[tuple[float, float, float, float]],
    offset: float = 9.0,
    fallback: bool = True,
) -> tuple[tuple[float, float, float, float], bool] | None:
    """Place a label beside a point: the first of eight directions (right, left, above, below, then the diagonals)
    at 1, 2 and 3 times the distance that fits inside the image, keeps clear of the image centre and overlaps no
    occupied rectangle (other marks' circles and labels); labels placed further than the first ring need a leader.

    Args:
        box: Text bounding box from font.getbbox (left, top, right, bottom).
        x: Point column in image pixels.
        y: Point row in image pixels.
        size: Image (width, height) in pixels.
        occupied: Rectangles (left, top, right, bottom) to keep clear of.
        offset: Distance from the point in pixels of the first ring.
        fallback: When no place is free: True puts the label right of the point anyway, False gives None.

    Returns:
        (rectangle (left, top, right, bottom) of the text in image pixels, whether a leader line is needed), or
        None when no place is free and fallback is False.
    """
    w, h = box[2] - box[0], box[3] - box[1]
    cx, cy = (size[0] - 1) / 2, (size[1] - 1) / 2
    options = []
    for ring, distance in enumerate((offset, 2 * offset + 8, 3 * offset + 16)):
        for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1), (1, -1), (-1, -1), (1, 1), (-1, 1)):
            left = x + dx * distance - (w if dx < 0 else 0 if dx > 0 else w / 2)
            top = y + dy * distance - (h if dy < 0 else 0 if dy > 0 else h / 2)
            options.append(((left, top, left + w, top + h), ring > 0))
    for rect, leader in options:
        fits = rect[0] >= 1 and rect[1] >= 1 and rect[2] <= size[0] - 1 and rect[3] <= size[1] - 1
        clear = not any(rect[0] < o[2] + 1 and o[0] < rect[2] + 1 and rect[1] < o[3] + 1 and o[1] < rect[3] + 1
                        for o in occupied)  # fmt: skip
        if fits and clear and not (rect[0] - 4 <= cx <= rect[2] + 4 and rect[1] - 4 <= cy <= rect[3] + 4):
            return rect, leader
    if not fallback:
        return None
    left = min(max(x + offset, 1), size[0] - w - 1)
    top = min(max(y - h / 2, 1), size[1] - h - 1)
    return (left, top, left + w, top + h), False


def plane_box(
    low: np.ndarray, high: np.ndarray, point: np.ndarray, n: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Polygon where a box cuts a plane, in plane coordinates.

    Args:
        low: Box low corner (x, y, z) in um.
        high: Box high corner in um.
        point: A point of the plane.
        n: Unit plane normal.
        u: Unit in-plane direction of the first coordinate.
        v: Unit in-plane direction of the second coordinate.

    Returns:
        Array (k, 2) of (a, b) in um relative to point, ordered around the polygon; empty when the plane misses
        the box.
    """
    corners = np.array(
        [[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    )
    distance = (corners - point) @ n
    cuts = []
    for e0 in range(8):
        for e1 in range(e0 + 1, 8):
            if (e0 ^ e1).bit_count() == 1 and distance[e0] * distance[e1] <= 0:
                span = distance[e0] - distance[e1]
                t = 0.5 if abs(span) < EPS else distance[e0] / span
                cuts.append(corners[e0] + t * (corners[e1] - corners[e0]))
    if len(cuts) < 3:
        return np.empty((0, 2))
    flat = np.unique(np.round(np.array([[(q - point) @ u, (q - point) @ v] for q in cuts]), 6), axis=0)
    centre = flat.mean(axis=0)
    return flat[np.argsort(np.arctan2(flat[:, 1] - centre[1], flat[:, 0] - centre[0]))]


def region_labels(project: Project, points: np.ndarray) -> np.ndarray | None:
    """Smooth nerve region labels at points: the label whose trilinearly interpolated indicator is largest.

    Args:
        project: The project.
        points: Array (..., 3) of (x, y, z) in um.

    Returns:
        uint8 array of the points' shape without the last axis, or None without regions.
    """
    regions = project.regions
    if regions is None:
        return None
    grid = regions["labels"]
    f = (points - regions["origin"]) / regions["voxel_size"] - 0.5  # in units of voxel centres
    first = np.clip(np.floor(f.reshape(-1, 3).min(axis=0)).astype(int) - 1, 0, np.array(grid.shape) - 1)
    last = np.clip(np.ceil(f.reshape(-1, 3).max(axis=0)).astype(int) + 2, first + 1, np.array(grid.shape))
    block = grid[first[0] : last[0], first[1] : last[1], first[2] : last[2]]
    local = [f[..., a] - first[a] for a in range(3)]
    best, labels = np.full(points.shape[:-1], -1.0), np.zeros(points.shape[:-1], np.uint8)
    for label in np.unique(block):
        weight = ndimage.map_coordinates((block == label).astype(np.float32), local, order=1, mode="nearest")
        labels[weight > best], best = label, np.maximum(best, weight)
    return labels


def render(project: Project, spec: dict, out: Path, traces: list[dict] | None = None) -> dict:
    """Render a view to a PNG and write its JSON sidecar next to it (spec keys: docs/vessel_trace_spec.md).

    "smooth_um" (default 2.5, 0 = off) is the sigma in um of a Gaussian applied to the sampled volume before the
    projection. Windows ("window") are "auto" (per channel the median to the 99.9th percentile of the rendered
    pixels), a dict channel name -> (low, high) (missing names auto), one (low, high) for a
    one-channel view, or a list of pairs in channel order. With "tiles" n, size_px is the longer side of the whole
    montage's image area. Marks are drawn in the slab that holds them (for thickness 0: within half a sample step of
    the plane).

    Args:
        project: The project.
        spec: View specification.
        out: PNG path; the sidecar is out.with_suffix(".json").
        traces: Segments {"id", "points" (n, 3), "status"} drawn when spec["traces"] is true.

    Returns:
        The sidecar content.

    Raises:
        ValueError: If the spec is malformed or the view does not overlap the image.
    """
    out = Path(out)
    try:
        centre = np.asarray(spec["centre"], float)
        width, height = float(spec["width_um"]), float(spec["height_um"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"a view needs centre (x, y, z), width_um and height_um ({error!r})") from error
    thickness = float(spec.get("thickness_um", 0.0))
    projection, gamma = spec.get("projection", "max"), float(spec.get("gamma", 0.6))
    smooth = float(spec.get("smooth_um", 2.5))
    size_px, tiles = int(spec.get("size_px", 768)), int(spec.get("tiles") or 1)
    names = [spec["channels"]] if isinstance(spec.get("channels"), str) else list(spec.get("channels") or [])
    if centre.shape != (3,) or not np.all(np.isfinite(centre)) or not (width > 0 and height > 0):
        raise ValueError("centre must be 3 finite numbers and width_um, height_um positive")
    if not 0 <= smooth < 1000:
        raise ValueError(f"smooth_um must be >= 0 (0 switches smoothing off), got {smooth}")
    if not thickness >= 0 or projection not in ("max", "mean") or not gamma > 0 or not 16 <= size_px <= 8192:
        raise ValueError('need thickness_um >= 0, projection "max" or "mean", gamma > 0 and 16 <= size_px <= 8192')
    if tiles < 1 or (tiles > 1 and thickness <= 0):
        raise ValueError("tiles must be an integer > 1 with thickness_um > 0")
    if not names:
        raise ValueError("channels must name at least one channel")
    for name in names:
        project.channel(name)
    n, u, v = view_frame(spec.get("normal", "z"), spec.get("up"))
    axis = bool(np.all(np.isclose(np.abs(np.array([n, u, v])).max(axis=1), 1.0)))
    cols = min(tiles, math.ceil(math.sqrt(tiles)))
    rows = math.ceil(tiles / cols)
    pixel = max(cols * width, rows * height) / size_px
    nx, ny = max(1, round(width / pixel)), max(1, round(height / pixel))
    slabs = [
        ((k - (tiles - 1) / 2) * thickness - thickness / 2, (k - (tiles - 1) / 2) * thickness + thickness / 2)
        for k in range(tiles)
    ]
    view = {
        "centre": centre,
        "n": n,
        "u": u,
        "v": v,
        "pixel": pixel,
        "nx": nx,
        "ny": ny,
        "slabs": slabs,
        "axis": axis,
        "projection": projection,
        "smooth": smooth,
    }
    images = {name: project_channel(project, name, view) for name in names}

    window = spec.get("window", "auto")
    if isinstance(window, (list, tuple)) and len(window) == 2 and all(isinstance(w, (int, float)) for w in window):
        window = [window]
    if isinstance(window, (list, tuple)):
        if len(window) != len(names):
            raise ValueError(f"window needs one (low, high) per channel {names}, got {window!r}")
        window = dict(zip(names, window, strict=True))
    if window != "auto" and not isinstance(window, dict):
        raise ValueError(f'window must be "auto", (low, high), a list of pairs or a dict, got {window!r}')
    windows = {}
    for name in names:
        given = None if window == "auto" else window.get(name)
        if given is None:
            values = np.concatenate([image[np.isfinite(image)] for image in images[name]])
            if not len(values):
                raise ValueError(
                    f"the view centred at {centre.tolist()} lies outside the image {project.extent.tolist()}"
                )
            given = np.percentile(values, [50.0, 99.9])  # the median sends the background to black
        low, high = float(given[0]), float(given[1])
        windows[name] = [low, high if high > low else low + 1.0]

    voxel_min = float(project.voxel_um.min())
    tolerance = max(pixel, voxel_min) / 2 if thickness == 0 else 0.0
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=11)
    left_margin = 58 if axis else 10
    header = HEADER_H if tiles > 1 or axis else 4
    bottom = (TICKS_H if axis else 0) + SCALE_H
    canvas_w = left_margin + cols * nx + (cols - 1) * GAP + 26
    a_axis, b_axis = int(np.argmax(np.abs(u))), int(np.argmax(np.abs(v)))
    normal_text = (
        "xyz"[int(np.argmax(np.abs(n)))]
        if axis and isinstance(spec.get("normal", "z"), str)
        else ("(" + ", ".join(f"{x:.2f}" for x in n) + ")")
    )
    slab_text = (
        f"{tiles} x {thickness:g} um {projection}"
        if tiles > 1
        else (f"slab {thickness:g} um {projection}" if thickness else "plane")
    )
    window_text = ", ".join(f"{name} {lo:.0f}-{hi:.0f}" for name, (lo, hi) in windows.items())
    parts = [f"centre ({centre[0]:.0f}, {centre[1]:.0f}, {centre[2]:.0f}) um", f"normal {normal_text}", slab_text,
             f"smooth {smooth:g} um", window_text, f"gamma {gamma:g}"]  # fmt: skip
    if tiles > 1:
        parts.append(f"all tiles show the same {'xyz'[a_axis]} and {'xyz'[b_axis]} range" if axis else
                     "all tiles show the same in-plane range")  # fmt: skip
    caption = " | ".join(parts)
    caption_font, caption_lines = None, [caption]
    for size in (13, 12, 11):  # one line in the largest font that fits, else wrapped at " | " in the smallest
        caption_font = ImageFont.load_default(size=size)
        if caption_font.getlength(caption) <= canvas_w - 8:
            break
    else:
        caption_lines = [parts[0]]
        for part in parts[1:]:
            joined = f"{caption_lines[-1]} | {part}"
            if caption_font.getlength(joined) <= canvas_w - 8:
                caption_lines[-1] = joined
            else:
                caption_lines.append(part)
    caption_h = CAPTION_H + (len(caption_lines) - 1) * CAPTION_LINE_H
    canvas_h = caption_h + rows * (header + ny) + (rows - 1) * GAP + bottom
    canvas = Image.new("RGB", (canvas_w, canvas_h), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    marks = [dict(m) for m in spec.get("marks") or []]
    for mark in marks:
        if "label" not in mark or np.shape(mark.get("point")) != (3,):
            raise ValueError(f'every mark needs a "label" and a "point" (x, y, z), got {mark!r}')
        point = np.asarray(mark["point"], float)
        depth = float((point - centre) @ n)
        tile = next(
            (
                k
                for k, (lo, hi) in enumerate(slabs)
                if lo - tolerance - EPS <= depth  # slab k is [lo, hi), the last one [lo, hi]
                and (depth < hi + tolerance or (k == tiles - 1 and depth <= hi + tolerance + EPS))
            ),
            None,
        )
        mark.update(point=point.tolist(), depth_um=depth, tile=tile, drawn=False, pixel=None)
    shown = (traces or []) if spec.get("traces") else []
    drawn_traces = {str(t["id"]): [] for t in shown}
    label_records = []  # every label drawn on a tile: text, tile, PNG box, leader
    tick_records = []  # every tick label drawn: axis, tile, value, text, PNG box
    tiles_info = []
    a_sign, b_sign = float(np.sign(u[a_axis])), float(np.sign(v[b_axis]))
    normal_axis = int(np.argmax(np.abs(n)))

    def to_pixel(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tile pixel (column, row) and depth from the plane through the centre of points.

        Args:
            points: Array (m, 3) in um.

        Returns:
            (pixels (m, 2), depth (m,) in um).
        """
        rel = points - centre
        return np.stack([rel @ u / pixel + (nx - 1) / 2, rel @ v / pixel + (ny - 1) / 2], axis=1), rel @ n

    for k, (low, high) in enumerate(slabs):
        row, col = divmod(k, cols)
        left = left_margin + col * (nx + GAP)
        top = caption_h + row * (header + ny + GAP) + header
        mid = (low + high) / 2
        rgb = np.zeros((ny, nx, 3))
        for index, name in enumerate(names):
            lo, hi = windows[name]
            level = np.clip((np.nan_to_num(images[name][k], nan=lo) - lo) / (hi - lo), 0, 1) ** gamma
            color = (1.0, 1.0, 1.0) if len(names) == 1 else CHANNEL_COLORS.get(name, SPARE_COLORS[index % 5])
            rgb += level[..., None] * np.array(color)
        rgb = np.clip(rgb * 255, 0, 255)
        rgb[~np.isfinite(images[names[0]][k])] = NO_DATA
        origin_um = centre + mid * n - u * pixel * (nx - 1) / 2 - v * pixel * (ny - 1) / 2
        if spec.get("outline"):
            jj, ii = np.mgrid[0:ny, 0:nx]
            labels = region_labels(project, origin_um + ii[..., None] * pixel * u + jj[..., None] * pixel * v)
            if labels is not None:
                edge = np.zeros((ny, nx), bool)
                edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
                edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
                rgb[edge] = 0.3 * rgb[edge] + 0.7 * np.array(OUTLINE_COLOR)
        tile = Image.fromarray(rgb.astype(np.uint8))
        pen = ImageDraw.Draw(tile)
        if spec.get("box") is not None:
            corners = np.asarray(spec["box"], float)
            polygon = plane_box(corners.min(axis=0), corners.max(axis=0), centre + mid * n, n, u, v)
            if len(polygon):
                xy = [(a / pixel + (nx - 1) / 2, b / pixel + (ny - 1) / 2) for a, b in polygon]
                pen.line(xy + xy[:1], fill=BOX_COLOR, width=1)
        half = (high - low) / 2 + tolerance
        drawings = []  # (trace, color, pieces): the parts of each trace inside this slab, in tile pixels
        for trace in shown:
            points = np.asarray(trace["points"], float).reshape(-1, 3)
            xy, depth = to_pixel(points)
            depth = depth - mid
            pieces = []
            for i in range(len(points) - 1):  # keep the part of each step inside the slab
                d0, d1 = depth[i], depth[i + 1]
                if abs(d1 - d0) < EPS:
                    s0, s1 = (0.0, 1.0) if abs(d0) <= half else (1.0, 0.0)
                else:
                    s0, s1 = sorted(((-half - d0) / (d1 - d0), (half - d0) / (d1 - d0)))
                    s0, s1 = max(s0, 0.0), min(s1, 1.0)
                if s1 > s0:
                    pieces.append((xy[i] + s0 * (xy[i + 1] - xy[i]), xy[i] + s1 * (xy[i + 1] - xy[i])))
            if len(points) == 1 and abs(depth[0]) <= half:
                pieces.append((xy[0], xy[0]))
            if pieces:
                drawings.append((trace, STATUS_COLORS.get(trace.get("status"), OTHER_STATUS_COLOR), pieces))
        for rim in (True, False):  # dark rims under every line first, so that no rim covers another trace
            for _, color, pieces in drawings:
                for p0, p1 in pieces:
                    pen.line([tuple(p0), tuple(p1)], fill=(0, 0, 0) if rim else color, width=4 if rim else 2)
        shown_marks = []  # (mark, column, row, color) of the marks drawn in this tile
        for mark in marks:
            x, y = to_pixel(np.array([mark["point"]]))[0][0]
            if mark["tile"] == k and -0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5:
                color = mark.get("color") or MARK_COLOR
                shown_marks.append((mark, x, y, tuple(color) if isinstance(color, list) else color))
        occupied = [(x - 9, y - 9, x + 9, y + 9) for _, x, y, _ in shown_marks]  # circles (with margin), labels
        groups = []  # marks within MARK_GROUP_PX of a group's first mark share one label "c34, c58"
        for item in shown_marks:
            group = next((g for g in groups if math.hypot(item[1] - g[0][1], item[2] - g[0][2]) <= MARK_GROUP_PX), None)
            if group is None:
                groups.append([item])
            else:
                group.append(item)
        labels = []  # (parts [(text, color)], font, rectangle, leader, point, radius of the point's symbol)
        for group in groups:
            parts = []
            for index, (mark, _, _, color) in enumerate(group):
                parts += ([(", ", FRAME_COLOR)] if index else []) + [(str(mark["label"]), color)]
            x, y = np.mean([item[1] for item in group]), np.mean([item[2] for item in group])
            spread = max(math.hypot(item[1] - x, item[2] - y) for item in group)
            rect, leader = place_label(font.getbbox("".join(p[0] for p in parts)), x, y, (nx, ny), occupied,
                                       9.0 + spread)  # fmt: skip
            occupied.append(rect)
            labels.append((parts, font, rect, leader, (x, y), 7.0 + spread))
        for trace, color, pieces in drawings:
            lengths = np.array([np.linalg.norm(p1 - p0) for p0, p1 in pieces])
            total = np.cumsum(lengths)
            text = str(trace["id"])
            for fraction in (0.5, 0.25, 0.75):  # the id goes beside the drawn part's middle, else a quarter point
                target = fraction * lengths.sum()
                i = min(int(np.searchsorted(total, target)), len(pieces) - 1)
                share = 0.0 if lengths[i] < EPS else (target - (total[i] - lengths[i])) / lengths[i]
                x, y = pieces[i][0] + share * (pieces[i][1] - pieces[i][0])
                place = (place_label(small.getbbox(text), x, y, (nx, ny), occupied, 5, fallback=False)
                         if 0 <= x <= nx - 1 and 0 <= y <= ny - 1 else None)  # fmt: skip
                if place is not None:  # no free place at all: the id is left out, never drawn over a mark
                    occupied.append(place[0])
                    labels.append(([(text, color)], small, place[0], place[1], (x, y), 2.0))
                    break
            if any(segment_in_rect(p0, p1, nx, ny) for p0, p1 in pieces):
                drawn_traces[str(trace["id"])].append(k)
        for mark, x, y, color in shown_marks:
            pen.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(0, 0, 0), width=4)
            pen.ellipse([x - 6, y - 6, x + 6, y + 6], outline=color, width=2)
            mark.update(drawn=True, pixel=[float(left + x), float(top + y)])
        for parts, text_font, rect, leader, (x, y), radius in labels:
            if leader:  # from the symbol's edge to the nearest point of the label
                end = np.array([min(max(x, rect[0]), rect[2]), min(max(y, rect[1]), rect[3])])
                direction = (end - (x, y)) / max(np.linalg.norm(end - (x, y)), EPS)
                start = np.array([x, y]) + radius * direction
                for line_width, line_color in ((3, (0, 0, 0)), (1, parts[0][1])):
                    pen.line([tuple(start), tuple(end)], fill=line_color, width=line_width)
            text = "".join(part for part, _ in parts)
            box = text_font.getbbox(text)
            cursor = rect[0] - box[0]
            for part, color in parts:  # each id in its mark's colour
                pen.text((cursor, rect[1] - box[1]), part, fill=color, font=text_font, stroke_width=2,
                         stroke_fill=(0, 0, 0))  # fmt: skip
                cursor += text_font.getlength(part)
            label_records.append({"text": text, "tile": k, "leader": leader,
                                  "box": [left + rect[0], top + rect[1], left + rect[2], top + rect[3]]})  # fmt: skip
        canvas.paste(tile, (left, top))
        draw.rectangle([left - 1, top - 1, left + nx, top + ny], outline=(90, 90, 100))

        if tiles > 1:
            # the small font's space is only 2 px wide: double spaces keep the range unmistakable
            if axis:
                ends = sorted(centre[normal_axis] + n[normal_axis] * np.array([low, high]))
                label = f"{'xyz'[normal_axis]}  {ends[0]:.0f}  -  {ends[1]:.0f}  um"
            else:
                label = f"depth  {low:+.0f}  to  {high:+.0f}  um"
            draw.text((left + 2, top - header + 1), label, fill=FRAME_COLOR, font=small)
        if axis:
            for along, count, start_px, axis_index, sign, horizontal in (
                (width, nx, left, a_axis, a_sign, True),
                (height, ny, top, b_axis, b_sign, False),
            ):
                if horizontal and k + cols < tiles or not horizontal and col:
                    continue
                centre_value = centre[axis_index]
                step, values = tick_values(centre_value - along / 2, along, pixel, small, horizontal)
                for value in values:
                    position = start_px + (value - centre_value) / (sign * pixel) + (count - 1) / 2
                    if not start_px - 0.5 <= position <= start_px + count - 0.5:
                        continue
                    text = f"{value:.0f}" if step >= 1 else f"{value:.1f}"
                    box = small.getbbox(text)
                    if horizontal:
                        draw.line([position, top + ny + 1, position, top + ny + 5], fill=FRAME_COLOR)
                        text_left = position - (box[2] + box[0]) / 2
                        # in a montage every tile shows the same labels: only those that stay within the tile
                        if tiles > 1 and (text_left < left - GAP / 2 or text_left + box[2] > left + nx + GAP / 2):
                            continue
                        origin_xy = (text_left, top + ny + 6)
                    else:
                        draw.line([left - 6, position, left - 2, position], fill=FRAME_COLOR)
                        origin_xy = (left - 8 - box[2], position - (box[3] + box[1]) / 2)
                    draw.text(origin_xy, text, fill=FRAME_COLOR, font=small)
                    tick_records.append({"axis": "xyz"[axis_index], "tile": k, "value": float(value), "text": text,
                                         "box": [origin_xy[0] + box[0], origin_xy[1] + box[1],
                                                 origin_xy[0] + box[2], origin_xy[1] + box[3]]})  # fmt: skip
        tiles_info.append(
            {
                "index": k,
                "left": left,
                "top": top,
                "width": nx,
                "height": ny,
                "depth_um": [low, high],
                "origin_um": origin_um.tolist(),
            }
        )

    if axis:
        draw.text((4, caption_h + 2), f"{'xyz'[b_axis]} um", fill=FRAME_COLOR, font=small)
        draw.text(
            (4, caption_h + rows * (header + ny) + (rows - 1) * GAP + 6),
            f"{'xyz'[a_axis]} um",
            fill=FRAME_COLOR,
            font=small,
        )
    bar = nice_step(width, 4)
    bar_y = canvas_h - SCALE_H / 2
    draw.line([left_margin, bar_y, left_margin + bar / pixel, bar_y], fill=FRAME_COLOR, width=3)
    draw.text((left_margin + bar / pixel + 8, bar_y - 7), f"{bar:g} um", fill=FRAME_COLOR, font=small)
    for index, line in enumerate(caption_lines):
        draw.text((4, 4 + index * CAPTION_LINE_H), line, fill=FRAME_COLOR, font=caption_font)

    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    sidecar = {
        "png": str(out),
        "png_size": [canvas_w, canvas_h],
        "caption": caption,
        "caption_lines": caption_lines,
        "centre": centre.tolist(),
        "normal": n.tolist(),
        "u_um": (u * pixel).tolist(),
        "v_um": (v * pixel).tolist(),
        "origin_um": (centre - u * pixel * (nx - 1) / 2 - v * pixel * (ny - 1) / 2).tolist(),
        "pixel_um": pixel,
        "thickness_um": thickness,
        "projection": projection,
        "smooth_um": smooth,
        "channels": names,
        "windows": windows,
        "gamma": gamma,
        "image_rect": {
            "left": left_margin,
            "top": tiles_info[0]["top"],
            "width": cols * nx + (cols - 1) * GAP,
            "height": tiles_info[-1]["top"] + ny - tiles_info[0]["top"],
        },
        "tiles": tiles_info,
        "marks": marks,
        "labels": label_records,
        "tick_labels": tick_records,
        "traces": [{"id": key, "tiles": value} for key, value in drawn_traces.items()],
        "spec": json.loads(json.dumps(spec, default=lambda x: np.asarray(x).tolist())),
    }
    out.with_suffix(".json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
    return sidecar


def click(project: Project, sidecar: dict, pixel: tuple[float, float], channel: str | None = None) -> dict:
    """Turn a pixel of a rendered view into a point in um.

    For a slab the depth is that of the brightest sample along the ray across the slab (step half the smallest
    voxel); for a plane it is the plane.

    Args:
        project: The project.
        sidecar: The view's sidecar (render's return value or its JSON file).
        pixel: (column, row) of the PNG; integer values are pixel centres.
        channel: Channel to search; the view's first channel when None.

    Returns:
        {"point": (x, y, z) in um, "value": counts there (nan outside the image)}.

    Raises:
        ValueError: If the pixel lies outside every image area of the view.
    """
    x, y = float(pixel[0]), float(pixel[1])
    for tile in sidecar["tiles"]:
        i, j = x - tile["left"], y - tile["top"]
        if -0.5 <= i <= tile["width"] - 0.5 and -0.5 <= j <= tile["height"] - 0.5:
            break
    else:
        raise ValueError(f"pixel ({x:g}, {y:g}) lies outside the image area of {sidecar.get('png', 'the view')}")
    channel = channel or sidecar["channels"][0]
    point = np.asarray(tile["origin_um"]) + i * np.asarray(sidecar["u_um"]) + j * np.asarray(sidecar["v_um"])
    thickness = float(sidecar["thickness_um"])
    if thickness > 0:
        n = np.asarray(sidecar["normal"])
        count = max(2, math.ceil(thickness / (project.voxel_um.min() / 2)) + 1)
        ray = point + np.linspace(-thickness / 2, thickness / 2, count)[:, None] * n
        values = project.sample(channel, ray)
        if np.all(np.isnan(values)):
            return {"point": point.tolist(), "value": float("nan")}
        best = int(np.nanargmax(values))
        return {"point": ray[best].tolist(), "value": float(values[best])}
    return {"point": point.tolist(), "value": float(project.sample(channel, point))}


def profile(project: Project, channel: str, a: Sequence[float], b: Sequence[float], samples: int = 64) -> dict:
    """Counts along the straight line from a to b (trilinear, level 0).

    Args:
        project: The project.
        channel: Channel name.
        a: Start (x, y, z) in um.
        b: End (x, y, z) in um.
        samples: Number of evenly spaced samples, ends included (>= 2).

    Returns:
        {"distance_um": [...], "value": [...] (None outside the image), "min", "max", "mean"} (statistics over the
        samples inside the image).

    Raises:
        ValueError: If samples < 2 or the whole line lies outside the image.
    """
    if samples < 2:
        raise ValueError(f"samples must be at least 2, got {samples}")
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0.0, 1.0, int(samples))
    values = project.sample(channel, a + t[:, None] * (b - a))
    if np.all(np.isnan(values)):
        raise ValueError(f"the line {a.tolist()} to {b.tolist()} lies outside the image {project.extent.tolist()}")
    return {
        "distance_um": (t * np.linalg.norm(b - a)).tolist(),
        "value": [None if np.isnan(value) else float(value) for value in values],
        "min": float(np.nanmin(values)),
        "max": float(np.nanmax(values)),
        "mean": float(np.nanmean(values)),
    }
