"""Tests for vessel_trace/volume.py and vessel_trace/views.py on a small synthetic Imaris file with known content.

Channel 0 ("sma") holds a straight Gaussian tube along x, channel 1 ("endomucin") a linear ramp (exactly reproduced
by linear and cubic spline interpolation, so read, sample, profile and rendered pixels can be checked against the
formula) and channel 2 ("lyve1") a blob stretched along z.
"""

import itertools
import time
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image, ImageFont

from tests.test_ims_io import REAL_FILE, bin_level, bytes_array
from vessel_trace import views
from vessel_trace.volume import Project, create_project

SHAPE = (40, 96, 128)  # (z, y, x) voxels at level 0
VOXEL = np.array([1.0, 1.0, 2.0])  # um (x, y, z)
LOW = np.array([100.0, 200.0, 300.0])  # um (x, y, z): low corner of the image
HIGH = LOW + VOXEL * SHAPE[::-1]
TUBE = (250.5, 341.0, 2.0)  # tube along x: y, z of the axis (on voxel centres) and Gaussian sigma in um
BLOB = (np.array([130.0, 230.0, 340.0]), np.array([1.5, 1.5, 6.0]))  # centre and sigma (x, y, z) of the z blob
CHANNELS = [
    {"index": 0, "name": "sma", "stain": "SMA-488"},
    {"index": 1, "name": "endomucin", "stain": "endomucin-568"},
    {"index": 2, "name": "lyve1", "stain": "LYVE1-647"},
]


def ramp(points: np.ndarray) -> np.ndarray:
    """Value of the linear ramp of channel 1.

    Args:
        points: Array (..., 3) of (x, y, z) in um.

    Returns:
        2 (x - 100) + 2 (y - 200) + (z - 300).
    """
    return 2 * (points[..., 0] - 100) + 2 * (points[..., 1] - 200) + (points[..., 2] - 300)


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Project]:
    """Write the synthetic image (3 levels, 3 channels) and a regions file, and create a project on them.

    The regions file has 10 um voxels from LOW: core (3) for x < 160 um, sheath (1) beyond.

    Args:
        tmp_path: Pytest temporary directory.

    Yields:
        The open project (closed after the test).
    """
    centres = [LOW[a] + (np.arange(SHAPE[2 - a]) + 0.5) * VOXEL[a] for a in (2, 1, 0)]  # voxel centres z, y, x
    z, y, x = np.meshgrid(*centres, indexing="ij")
    points = np.stack([x, y, z], axis=-1)
    tube = 1000 * np.exp(-((y - TUBE[0]) ** 2 + (z - TUBE[1]) ** 2) / (2 * TUBE[2] ** 2))
    blob = 3000 * np.exp(-0.5 * np.sum(((points - BLOB[0]) / BLOB[1]) ** 2, axis=-1))
    data = [np.rint(tube), ramp(points), np.rint(blob)]
    path = tmp_path / "synthetic.ims"
    with h5py.File(path, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for i in range(3):
            info.attrs[f"ExtMin{i}"] = bytes_array(f"{LOW[i]:.3f}")
            info.attrs[f"ExtMax{i}"] = bytes_array(f"{HIGH[i]:.3f}")
        for channel, volume in enumerate(data):
            group = file.create_group(f"DataSetInfo/Channel {channel}")
            group.attrs["Color"] = bytes_array("1.000 1.000 1.000")
            group.attrs["ColorRange"] = bytes_array("0 4000")
            volume = volume.astype(np.uint16)
            for level in range(3):
                if level:
                    volume = bin_level(volume, (True, True, True))
                group = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}")
                for axis, size in zip("ZYX", volume.shape, strict=True):
                    group.attrs[f"ImageSize{axis}"] = bytes_array(str(size))
                group.create_dataset("Data", data=volume, chunks=(8, 16, 16), compression="gzip")
    labels = np.ones((13, 10, 8), np.uint8)
    labels[:6] = 3
    regions = tmp_path / "regions.npz"
    np.savez(regions, labels=labels, voxel_size=np.array([10.0, 10.0, 10.0]), origin=LOW)
    result = create_project(tmp_path / "project", path, CHANNELS, regions=regions)
    yield result
    result.close()


def png(sidecar: dict) -> np.ndarray:
    """Read the PNG of a rendered view.

    Args:
        sidecar: The view's sidecar.

    Returns:
        uint8 array (height, width, 3).
    """
    return np.asarray(Image.open(sidecar["png"]).convert("RGB")).astype(int)


def pixel_point(sidecar: dict, column: float, row: float, tile: int = 0) -> np.ndarray:
    """Um position (on the tile's mid-plane) of a PNG pixel, from the sidecar alone.

    Args:
        sidecar: The view's sidecar.
        column: PNG column.
        row: PNG row.
        tile: Tile index.

    Returns:
        (x, y, z) in um.
    """
    info = sidecar["tiles"][tile]
    return (
        np.asarray(info["origin_um"])
        + (column - info["left"]) * np.asarray(sidecar["u_um"])
        + (row - info["top"]) * np.asarray(sidecar["v_um"])
    )


def test_project_file_channels_and_extent(project: Project, tmp_path: Path) -> None:
    """project.json round trip, channel lookup, extent and voxel size; create_project refuses to overwrite."""
    again = Project(project.folder)
    assert again.channels == CHANNELS and again.config["block_size_um"] == 500.0
    assert project.channel("endomucin") == 1 and project.channel(2) == 2
    with pytest.raises(ValueError, match="unknown channel"):
        project.channel("dapi")
    np.testing.assert_allclose(project.extent, [LOW, HIGH])
    np.testing.assert_allclose(project.voxel_um, VOXEL)
    with pytest.raises(ValueError, match="already exists"):
        create_project(project.folder, project.config["image"], CHANNELS)
    with pytest.raises(ValueError, match="index"):
        create_project(tmp_path / "other", project.config["image"], [{"index": 5, "name": "a", "stain": "b"}])


def test_read_level0_and_isotropic(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    """Level 0 reads return the stored voxels whose centres lie in the box; isotropic reads sit on whole multiples
    of the spacing, come from the coarsest level with voxels all <= spacing and interpolate exactly on the ramp."""
    data, origin, spacing = project.read("endomucin", [120.2, 210.5, 320.0], [130.0, 215.5, 330.0])
    np.testing.assert_allclose(origin, [120.5, 210.5, 321.0])
    np.testing.assert_allclose(spacing, VOXEL)
    assert data.shape == (5, 6, 10) and data.dtype == np.float32
    grid = np.stack(
        np.meshgrid(*[origin[a] + np.arange(data.shape[2 - a]) * spacing[a] for a in (2, 1, 0)], indexing="ij")[::-1],
        axis=-1,
    )
    np.testing.assert_allclose(data, ramp(grid))

    levels = []
    original = type(project.image).level
    monkeypatch.setattr(type(project.image), "level", lambda self, c, k: levels.append(k) or original(self, c, k))
    for step, level in ((1.5, 0), (4.0, 1), (9.0, 2)):
        levels.clear()
        data, origin, spacing = project.read(1, [130.0, 230.0, 330.0], [160.0, 250.0, 350.0], spacing=step)
        assert levels[-1] == level
        np.testing.assert_allclose(origin % step, 0, atol=1e-9)
        np.testing.assert_allclose(spacing, step)
        assert np.all(origin >= [130, 230, 330]) and np.all(
            origin + step * (np.array(data.shape[::-1]) - 1) <= [160, 250, 350]
        )
        grid = np.stack(
            np.meshgrid(*[origin[a] + np.arange(data.shape[2 - a]) * step for a in (2, 1, 0)], indexing="ij")[::-1],
            axis=-1,
        )
        np.testing.assert_allclose(data, ramp(grid), atol=1e-3)
    monkeypatch.undo()

    data, origin, _ = project.read(0, [50.0, 100.0, 200.0], [101.0, 201.0, 301.5])  # clipped to the extent
    np.testing.assert_allclose(origin, [100.5, 200.5, 301.0])
    assert data.shape == (1, 1, 1)
    with pytest.raises(ValueError, match="does not overlap"):
        project.read(0, [0.0, 0.0, 0.0], [50.0, 50.0, 50.0])
    with pytest.raises(ValueError, match="GiB"):
        project.read(0, LOW, HIGH, spacing=0.01)


def test_sample_and_region(project: Project) -> None:
    """Trilinear samples equal the ramp (edge value between the outermost voxel centres and the edge; nan outside);
    region labels follow the regions voxels."""
    rng = np.random.default_rng(1)
    inside = LOW + 0.5 * VOXEL + rng.random((300, 3)) * (HIGH - LOW - VOXEL)
    np.testing.assert_allclose(project.sample("endomucin", inside), ramp(inside), atol=1e-6)
    edge = project.sample(1, np.array([[100.2, 250.0, 340.0], [99.0, 250.0, 340.0], [np.nan, 250.0, 340.0]]))
    np.testing.assert_allclose(edge[0], ramp(np.array([100.5, 250.0, 340.0])))
    assert np.isnan(edge[1]) and np.isnan(edge[2])
    tube = project.sample(0, np.array([[150.0, TUBE[0], TUBE[1]], [150.0, TUBE[0], TUBE[1] + 1.0]]))
    np.testing.assert_allclose(tube, [1000.0, (1000.0 + np.rint(1000 * np.exp(-0.5))) / 2])
    labels = project.region(np.array([[105.0, 250.0, 340.0], [159.9, 250, 340], [160.0, 250, 340], [500, 250, 340]]))
    assert labels.tolist() == [3, 3, 1, 0]


def test_view_frame_axes() -> None:
    """Axis views follow the documented directions; oblique frames are orthonormal; up turns the image."""
    for normal, u, v in (("z", [1, 0, 0], [0, 1, 0]), ("y", [1, 0, 0], [0, 0, 1]), ("x", [0, 1, 0], [0, 0, 1])):
        n, uu, vv = views.view_frame(normal, None)
        np.testing.assert_allclose([uu, vv], [u, v], atol=1e-12)
    n, u, v = views.view_frame([1.0, 1.0, 0.0], None)
    np.testing.assert_allclose(np.array([n, u, v]) @ np.array([n, u, v]).T, np.eye(3), atol=1e-12)
    n, u, v = views.view_frame([1.0, 0.0, 1.0], None)  # a tie between x and z counts as nearest to z: v is +y
    np.testing.assert_allclose(v, [0, 1, 0], atol=1e-12)
    n, u, v = views.view_frame("z", [1.0, 0.0, 0.0])
    np.testing.assert_allclose(v, [-1, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match="parallel"):
        views.view_frame("z", [0.0, 0.0, 1.0])


def test_plane_and_slab_pixels_map_to_um(project: Project, tmp_path: Path) -> None:
    """Pixel values of a plane and of a mean slab of the ramp (fixed window, gamma 1) equal the formula at the
    sidecar's um position of each pixel, for an axis view and an oblique view."""
    window = [0.0, 600.0]
    for spec in (
        {"normal": "z", "thickness_um": 0.0, "centre": [150.0, 240.0, 342.0]},
        {"normal": "z", "thickness_um": 10.0, "projection": "mean", "centre": [150.0, 240.0, 341.0]},
        {"normal": [0.0, 1.0, 1.0], "thickness_um": 0.0, "centre": [160.0, 250.0, 340.0]},
        {"normal": "x", "thickness_um": 0.0, "up": [0.0, 1.0, 0.0], "centre": [150.0, 240.0, 340.0]},
    ):
        side = views.render(
            project,
            {
                **spec,
                "width_um": 60.0,
                "height_um": 40.0,
                "channels": "endomucin",
                "window": window,
                "gamma": 1.0,
                "size_px": 240,
            },
            tmp_path / "plane.png",
        )
        image = png(side)
        info = side["tiles"][0]
        assert (info["width"], info["height"]) == (240, 160) and side["pixel_um"] == pytest.approx(0.25)
        for column, row in ((20, 15), (120, 80), (200, 140), (230, 10)):
            point = pixel_point(side, info["left"] + column, info["top"] + row)
            expected = 255 * np.clip(ramp(point) / 600.0, 0, 1)
            assert abs(image[info["top"] + row, info["left"] + column, 0] - expected) <= 2.0, (spec, column, row)


def test_tube_position_and_click_depth(project: Project, tmp_path: Path) -> None:
    """The tube appears where it is, in a top view, a side view and an oblique view; click finds its depth."""
    for normal in ("z", "y", [0.0, 0.6, 0.8]):
        side = views.render(
            project,
            {
                "centre": [160.0, 250.0, 340.0],
                "normal": normal,
                "width_um": 80.0,
                "height_um": 50.0,
                "thickness_um": 30.0,
                "channels": "sma",
                "size_px": 400,
            },
            tmp_path / "tube.png",
        )
        info = side["tiles"][0]
        image = png(side)[info["top"] : info["top"] + info["height"], info["left"] : info["left"] + info["width"], 0]
        assert image.shape == (250, 400)
        column = 200
        row = int(np.argmax(image[:, column]))
        point = pixel_point(side, info["left"] + column, info["top"] + row)
        n = np.asarray(side["normal"])
        # distance from the tube axis within the image plane (the projection removes the depth along n)
        offset = np.array([0.0, point[1] - TUBE[0], point[2] - TUBE[1]])
        offset -= (offset @ n) * n
        assert np.linalg.norm(offset) < 0.6, (normal, point)
        hit = views.click(project, side, (info["left"] + column, info["top"] + row))
        assert abs(hit["point"][1] - TUBE[0]) < 1.0 and abs(hit["point"][2] - TUBE[1]) < 1.0, (normal, hit)
        assert hit["value"] > 900
    with pytest.raises(ValueError, match="outside the image area"):
        views.click(project, side, (1, 1))


def test_smoothing_widens_the_tube(project: Project, tmp_path: Path) -> None:
    """On the plane through the tube axis, smooth_um s turns the Gaussian of sigma 2 um into one of sigma
    sqrt(4 + s^2) with peak 1000 * 4 / (4 + s^2) (the smoothing acts across the tube in y and z)."""
    for smooth in (0.0, 2.5):
        spec = {"centre": [160.0, TUBE[0], TUBE[1]], "normal": "z", "width_um": 40.0, "height_um": 30.0,
                "thickness_um": 0.0, "channels": "sma", "window": [0.0, 1000.0], "gamma": 1.0, "size_px": 400,
                "smooth_um": smooth}  # fmt: skip
        side = views.render(project, spec, tmp_path / "smooth.png")
        assert side["smooth_um"] == smooth
        info = side["tiles"][0]
        column = png(side)[info["top"] : info["top"] + info["height"], info["left"] + 200, 0] / 255 * 1000
        sigma = np.sqrt(TUBE[2] ** 2 + smooth**2)
        assert column.max() == pytest.approx(1000 * TUBE[2] ** 2 / sigma**2, rel=0.04)
        half_width = np.count_nonzero(column >= column.max() / 2) * side["pixel_um"]
        assert half_width == pytest.approx(2 * np.sqrt(2 * np.log(2)) * sigma, abs=0.3)


def test_tiles_marks_traces_outline_box(project: Project, tmp_path: Path) -> None:
    """A 3-tile max montage of the ramp: tiles hold their own slab and share one window; marks are drawn in the
    tile of their slab at the right pixel (or reported as not drawn); traces only where they cross the slab;
    the region outline and the box edges fall on their um positions."""
    marks = [
        {"label": "in", "point": [140.0, 230.0, 345.0], "color": [255, 0, 0]},
        {"label": "deep", "point": [140.0, 230.0, 380.0]},
        {"label": "aside", "point": [215.0, 230.0, 335.0]},
    ]
    traces = [
        {"id": "s1", "status": "accepted", "points": [[120.0, 225.0, 325.0], [200.0, 225.0, 325.0]]},
        {"id": "s2", "status": "proposed", "points": [[120.0, 255.0, 345.0], [200.0, 255.0, 345.0]]},
        {"id": "s3", "status": "accepted", "points": [[120.0, 240.0, 390.0], [200.0, 240.0, 390.0]]},
    ]
    spec = {
        "centre": [150.0, 240.0, 335.0],
        "normal": "z",
        "width_um": 100.0,
        "height_um": 60.0,
        "thickness_um": 10.0,
        "tiles": 3,
        "channels": "endomucin",
        "window": [0.0, 600.0],
        "gamma": 1.0,
        "size_px": 600,
        "marks": marks,
        "traces": True,
        "outline": True,
        "box": [[130.0, 220.0, 0.0], [170.0, 260.0, 1000.0]],
    }
    side = views.render(project, spec, tmp_path / "tiles.png", traces)
    image = png(side)
    assert [t["depth_um"] for t in side["tiles"]] == [[-15.0, -5.0], [-5.0, 5.0], [5.0, 15.0]]
    assert side["windows"] == {"endomucin": [0.0, 600.0]}
    rects = [(t["left"], t["top"], t["left"] + t["width"], t["top"] + t["height"]) for t in side["tiles"]]
    assert all(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1] for a in rects for b in rects if a != b)
    for k, info in enumerate(side["tiles"]):  # max over the planes in slab k: the highest voxel plane z = 301 + 2 i
        z_top = 301 + 2 * np.floor((335 + 5 + 10 * (k - 1) - 301) / 2)
        column, row = info["left"] + 40, info["top"] + 30
        point = pixel_point(side, column, row, k)
        expected = 255 * ramp(np.array([point[0], point[1], z_top])) / 600
        assert abs(image[row, column, 1] - expected) <= 2.0
    by_label = {m["label"]: m for m in side["marks"]}
    assert by_label["in"]["drawn"] and by_label["in"]["tile"] == 2
    column, row = by_label["in"]["pixel"]
    np.testing.assert_allclose(pixel_point(side, column, row, 2)[:2], [140.0, 230.0], atol=1e-6)
    ring = image[round(row) - 8 : round(row) + 9, round(column) - 8 : round(column) + 9]
    assert np.any((ring[..., 0] > 200) & (ring[..., 1] < 60) & (ring[..., 2] < 60))
    assert not by_label["deep"]["drawn"] and by_label["deep"]["tile"] is None
    assert not by_label["aside"]["drawn"] and by_label["aside"]["tile"] == 1
    assert {t["id"]: t["tiles"] for t in side["traces"]} == {"s1": [0], "s2": [2], "s3": []}

    def colour_rows(tile: int, column_um: float, colour: tuple[int, int, int]) -> np.ndarray:
        """Y in um of the pixels of one image column whose colour is near the given one."""
        info = side["tiles"][tile]
        column = info["left"] + round((column_um - info["origin_um"][0]) / side["u_um"][0])
        strip = image[info["top"] : info["top"] + info["height"], column]
        rows = np.flatnonzero(np.all(np.abs(strip - colour) < 40, axis=1))
        return info["origin_um"][1] + rows * side["v_um"][1]

    assert views.STATUS_COLORS == {"accepted": (255, 220, 0), "proposed": (255, 140, 0)}
    assert views.OTHER_STATUS_COLOR == (170, 170, 170) and views.MARK_COLOR == (255, 255, 255)
    assert np.all(np.abs(colour_rows(0, 180.0, views.STATUS_COLORS["accepted"]) - 225.0) < 0.5)
    assert colour_rows(0, 180.0, views.STATUS_COLORS["accepted"]).size >= 1
    assert np.all(np.abs(colour_rows(2, 180.0, views.STATUS_COLORS["proposed"]) - 255.0) < 0.5)
    assert colour_rows(1, 180.0, views.STATUS_COLORS["accepted"]).size == 0
    box_rows = colour_rows(1, 150.0, views.BOX_COLOR)
    assert box_rows.size and np.all(np.minimum(abs(box_rows - 220.0), abs(box_rows - 260.0)) < 0.5)

    info = side["tiles"][1]  # outline: the regions boundary at x = 160 um, as a column of outline colour
    row = info["top"] + 50
    strip = image[row, info["left"] : info["left"] + info["width"]]
    columns = np.flatnonzero(np.all(np.abs(strip - views.OUTLINE_COLOR) < 60, axis=1))
    xs = info["origin_um"][0] + columns * side["u_um"][0]
    assert xs.size and np.all(np.abs(xs - 160.0) < 0.5)


def test_composite_auto_window_and_errors(project: Project, tmp_path: Path) -> None:
    """Composite colours by channel name, auto windows from the rendered pixels, spec errors."""
    spec = {
        "centre": [140.0, 240.0, 340.0],
        "normal": "z",
        "width_um": 60.0,
        "height_um": 40.0,
        "thickness_um": 20.0,
        "channels": ["sma", "lyve1"],
        "size_px": 300,
    }
    side = views.render(project, spec, tmp_path / "comp.png")
    image = png(side)
    assert set(side["windows"]) == {"sma", "lyve1"} and side["windows"]["sma"][1] == pytest.approx(
        1000 * 4 / 10.25, rel=0.04
    )  # smoothed tube peak
    loaded = (tmp_path / "comp.json").read_text(encoding="utf-8")
    assert '"windows"' in loaded and Path(side["png"]).exists()
    info = side["tiles"][0]

    def at(point: tuple[float, float]) -> np.ndarray:
        """RGB of the pixel at (x, y) um."""
        column = info["left"] + round((point[0] - info["origin_um"][0]) / side["u_um"][0])
        row = info["top"] + round((point[1] - info["origin_um"][1]) / side["v_um"][1])
        return image[row, column]

    tube, blob, empty = at((160.0, TUBE[0])), at(tuple(BLOB[0][:2])), at((160.0, 225.0))
    assert tube[1] > 200 and tube[0] < 40 and tube[2] < 40  # sma green
    assert blob[1] > 200 and blob[2] > 200 and blob[0] < 40  # lyve1 cyan
    assert empty.max() < 40

    ramp_side = views.render(project, {**spec, "channels": "endomucin", "window": "auto"}, tmp_path / "ramp.png")
    tile = ramp_side["tiles"][0]
    columns, rows = np.meshgrid(np.arange(tile["width"]), np.arange(tile["height"]))
    points = (
        np.asarray(tile["origin_um"]) + columns[..., None] * ramp_side["u_um"] + rows[..., None] * ramp_side["v_um"]
    )
    points[..., 2] = 349.0  # the max over the slab's planes z = 331 ... 349 of the ramp is at the top plane
    values = ramp(points)
    np.testing.assert_allclose(ramp_side["windows"]["endomucin"], np.percentile(values, [50, 99.9]), atol=1.5)

    for bad, message in (
        ({"tiles": 3, "thickness_um": 0.0}, "tiles"),
        ({"channels": []}, "channels"),
        ({"channels": "dapi"}, "unknown channel"),
        ({"centre": [5000.0, 5000.0, 5000.0]}, "does not overlap the image"),
        ({"window": [[0, 1]]}, "one \\(low, high\\) per channel"),
        ({"normal": [0.0, 0.0, 0.0]}, "normal"),
    ):
        with pytest.raises(ValueError, match=message):
            views.render(project, {**spec, **bad}, tmp_path / "bad.png")


def test_marks_land_in_exactly_their_slab(project: Project, tmp_path: Path) -> None:
    """Marks well below, just below, inside, on the edges of, just above and well above a single slab and a 3-tile
    montage (slabs [325, 335), [335, 345), [345, 355]) land in exactly the right tile or in none."""
    cases = (
        (1, {300.5: None, 334.9: None, 335.0: 0, 340.0: 0, 345.0: 0, 345.1: None, 379.0: None}),
        (3, {301.0: None, 324.9: None, 325.0: 0, 330.0: 0, 335.0: 1, 344.9: 1, 350.0: 2, 355.0: 2, 355.1: None,
             379.0: None}),
    )  # fmt: skip
    for tiles, expected in cases:
        marks = [{"label": f"z{z:g}", "point": [140.0, 240.0, z]} for z in expected]
        spec = {"centre": [140.0, 240.0, 340.0], "normal": "z", "width_um": 40.0, "height_um": 40.0,
                "thickness_um": 10.0, "tiles": tiles, "channels": "sma", "size_px": 200, "marks": marks}  # fmt: skip
        side = views.render(project, spec, tmp_path / "marks.png")
        for mark, (z, tile) in zip(side["marks"], expected.items(), strict=True):
            assert (mark["tile"], mark["drawn"]) == (tile, tile is not None), (tiles, z, mark)
            assert mark["depth_um"] == pytest.approx(z - 340.0)


def plain_view(normal: str | list[float], centre: list[float], thickness: float, tiles: int = 1) -> dict:
    """Geometry dict for views.project_channel: a 40 x 40 um view of 200 px, max projection, no smoothing.

    Args:
        normal: View normal.
        centre: View centre (x, y, z) in um.
        thickness: Slab thickness in um.
        tiles: Number of consecutive slabs.

    Returns:
        The view dict.
    """
    n, u, v = views.view_frame(normal, None)
    slabs = [((k - (tiles - 1) / 2) * thickness - thickness / 2, (k - (tiles - 1) / 2) * thickness + thickness / 2)
             for k in range(tiles)]  # fmt: skip
    axis = bool(np.all(np.isclose(np.abs(np.array([n, u, v])).max(axis=1), 1.0)))
    return {"centre": np.asarray(centre, float), "n": n, "u": u, "v": v, "pixel": 0.2, "nx": 200, "ny": 200,
            "slabs": slabs, "axis": axis, "projection": "max", "smooth": 0.0}  # fmt: skip


def test_projection_geometry(project: Project) -> None:
    """Exact projections of the ramp: a plane between two voxel planes is interpolated, a negative normal looks at
    the slabs on the low-z side in the right order, and a thick oblique slab holds a tube 10 um off its mid-plane."""
    view = plain_view("z", [150.0, 240.0, 342.0], 0.0)  # voxel planes at z = 341 and 343
    image = views.project_channel(project, "endomucin", view)[0]
    rows, cols = np.meshgrid(np.arange(200), np.arange(200), indexing="ij")
    points = (
        view["centre"] + ((cols - 99.5) * 0.2)[..., None] * view["u"] + ((rows - 99.5) * 0.2)[..., None] * view["v"]
    )
    np.testing.assert_allclose(image, ramp(points), atol=0.01)  # spline edge effects are below 0.01

    view = plain_view([0.0, 0.0, -1.0], [150.0, 240.0, 340.0], 10.0, tiles=3)
    images = views.project_channel(project, "endomucin", view)
    for image, z_top in zip(images, (355.0, 345.0, 335.0), strict=True):  # depth along -z: tile 0 is the high z
        points[..., 2] = z_top
        np.testing.assert_allclose(image, ramp(points), atol=0.01)  # spline edge effects are below 0.01

    normal = np.array([0.0, 0.6, 0.8])
    centre = np.array([160.0, TUBE[0], TUBE[1]]) - 10.0 * normal  # the tube lies at depth +10 of a 30 um slab
    image = views.project_channel(project, "sma", plain_view(normal.tolist(), centre.tolist(), 30.0))[0]
    assert image[:, 100].max() > 850


def test_origins_and_click_in_montage_and_thick_slab(project: Project, tmp_path: Path) -> None:
    """Tile origins lie on each tile's mid-plane and the sidecar origin on the plane through the centre; click
    searches the whole slab of the tile clicked (tube at z 341 in tile 2 of a montage, and 12 um off the mid-plane
    of a single 30 um slab)."""
    base = {"normal": "z", "width_um": 40.0, "height_um": 40.0, "channels": "sma", "size_px": 200, "smooth_um": 0.0}
    side = views.render(project, {**base, "centre": [150.0, 245.0, 331.0], "thickness_um": 10.0, "tiles": 3},
                        tmp_path / "montage.png")  # fmt: skip
    half = side["pixel_um"] * (side["tiles"][0]["width"] - 1) / 2  # 3 tiles: 2 x 2 layout, 0.4 um pixels
    np.testing.assert_allclose(side["origin_um"], [150.0 - half, 245.0 - half, 331.0], atol=1e-9)
    for info, mid in zip(side["tiles"], (321.0, 331.0, 341.0), strict=True):
        np.testing.assert_allclose(info["origin_um"], [150.0 - half, 245.0 - half, mid], atol=1e-9)
    row = (TUBE[0] - side["tiles"][2]["origin_um"][1]) / side["v_um"][1]
    for k, tube_inside in ((2, True), (0, False)):
        info = side["tiles"][k]
        hit = views.click(project, side, (info["left"] + info["width"] // 2, info["top"] + row))
        assert info["origin_um"][2] - 5 <= hit["point"][2] <= info["origin_um"][2] + 5
        assert (abs(hit["point"][2] - TUBE[1]) < 1.0 and hit["value"] > 900) == tube_inside, hit
    side = views.render(project, {**base, "centre": [150.0, 245.0, 329.0], "thickness_um": 30.0}, tmp_path / "s.png")
    info = side["tiles"][0]
    row = (TUBE[0] - info["origin_um"][1]) / side["v_um"][1]
    hit = views.click(project, side, (info["left"] + 100, info["top"] + row))
    assert abs(hit["point"][2] - TUBE[1]) < 1.0 and hit["value"] > 900


def test_no_data_mark_tolerance_ticks_and_trace_listing(project: Project, tmp_path: Path) -> None:
    """Pixels outside the image extent get the no-data colour; at thickness 0 a mark counts within half a sample
    step of the plane; tick marks sit at their um values also when up flips the y axis; the sidecar lists a trace
    only for a tile where a piece of it lies inside the image area; a montage caption says the tiles share x and y."""
    base = {"normal": "z", "width_um": 40.0, "height_um": 40.0, "channels": "sma", "size_px": 200, "smooth_um": 0.0}
    side = views.render(project, {**base, "centre": [105.0, 245.0, 341.0], "thickness_um": 0.0}, tmp_path / "e.png")
    info, image = side["tiles"][0], png(side)
    xs = info["origin_um"][0] + np.arange(info["width"]) * side["u_um"][0]
    strip = image[info["top"] + 100, info["left"] : info["left"] + info["width"]]
    assert np.all(strip[xs < 99.9] == views.NO_DATA) and not np.any(np.all(strip[xs > 100.1] == views.NO_DATA, axis=1))

    marks = [{"label": "near", "point": [150.0, 245.0, 341.4]}, {"label": "off", "point": [150.0, 245.0, 341.7]}]
    side = views.render(project, {**base, "centre": [150.0, 245.0, 341.0], "thickness_um": 0.0, "marks": marks},
                        tmp_path / "m.png")  # fmt: skip
    assert [m["drawn"] for m in side["marks"]] == [True, False]  # tolerance max(0.2 px, 1 um voxel) / 2 = 0.5 um

    side = views.render(project, {**base, "centre": [150.0, 243.0, 341.0], "up": [0.0, 1.0, 0.0]}, tmp_path / "t.png")
    info, image = side["tiles"][0], png(side)
    assert side["v_um"][1] < 0
    found = np.flatnonzero(np.all(image[:, info["left"] - 4] == views.FRAME_COLOR, axis=1))
    expected = info["top"] + (np.arange(225.0, 261.0, 5.0) - info["origin_um"][1]) / side["v_um"][1]
    assert len(found) == len(expected) and np.all(np.abs(np.sort(found) - np.sort(expected)) <= 1.0)

    traces = [{"id": "s9", "status": "accepted", "points": [[100.0, 230.0, 340.0], [140.0, 190.0, 340.0]]},
              {"id": "s8", "status": "accepted", "points": [[100.0, 260.0, 340.0], [140.0, 220.0, 340.0]]}]  # fmt: skip
    spec = {**base, "centre": [150.0, 240.0, 340.0], "thickness_um": 10.0, "traces": True}
    side = views.render(project, spec, tmp_path / "tb.png", traces)
    assert side["traces"] == [{"id": "s9", "tiles": []}, {"id": "s8", "tiles": [0]}]
    side = views.render(project, {**spec, "tiles": 3}, tmp_path / "tc.png", traces)
    assert "all tiles show the same x and y range" in side["caption"]


def test_labels_keep_clear_of_marks_and_labels(project: Project, tmp_path: Path) -> None:
    """Labels never cover another label or any mark's circle. Marks within 6 px of each other (two 5 px apart, two at
    the same point at different depths) share one label listing their ids; marks 8 px apart and a crowd of marks
    8 px apart get their own labels, pushed out to leader lines; a trace id sits beside them."""
    marks = [{"label": "c7", "point": [150.0, 245.0, 341.0]}, {"label": "c55", "point": [151.0, 245.0, 341.0]}]
    marks += [
        {"label": "c34", "point": [160.0, 255.0, 340.0]},
        {"label": "c58", "point": [160.0, 255.0, 342.0], "color": [255, 60, 60]},
        {"label": "d1", "point": [140.0, 255.0, 341.0]},
        {"label": "d2", "point": [141.6, 255.0, 341.0]},
    ]
    marks += [{"label": f"k{i}", "point": [140.0 + 1.6 * (i % 4), 228.0 + 1.6 * (i // 4), 341.0]} for i in range(12)]
    traces = [{"id": "s1", "status": "accepted", "points": [[140.0, 245.0, 341.0], [160.0, 245.0, 341.0]]}]
    spec = {"centre": [150.0, 245.0, 341.0], "normal": "z", "width_um": 40.0, "height_um": 40.0, "thickness_um": 4.0,
            "channels": "sma", "size_px": 200, "marks": marks, "traces": True}  # fmt: skip
    side = views.render(project, spec, tmp_path / "labels.png", traces)
    assert all(m["drawn"] for m in side["marks"])
    assert abs(side["marks"][1]["pixel"][0] - side["marks"][0]["pixel"][0] - 5.0) < 1e-6
    boxes = [label["box"] for label in side["labels"]]
    texts = [label["text"] for label in side["labels"]]
    assert "c7, c55" in texts and "c34, c58" in texts and "d1" in texts and "d2" in texts
    assert sorted(i for text in texts for i in text.split(", ")) == sorted([m["label"] for m in marks] + ["s1"])
    assert len(side["marks"]) == len(marks)  # one sidecar entry per mark, also for those sharing a label
    circles = [(m["pixel"][0] - 7, m["pixel"][1] - 7, m["pixel"][0] + 7, m["pixel"][1] + 7) for m in side["marks"]]

    def overlap(a: list[float], b: list[float] | tuple[float, ...]) -> bool:
        """Whether two rectangles (left, top, right, bottom) overlap."""
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    for i, box in enumerate(boxes):
        assert not any(overlap(box, other) for other in boxes[i + 1 :]), box
        assert not any(overlap(box, circle) for circle in circles), box
    assert any(label["leader"] for label in side["labels"])


def test_trace_label_never_covers_a_mark(project: Project, tmp_path: Path) -> None:
    """A trace id whose middle is crowded by marks moves to a quarter point of the trace; with no free place at all
    the id is left out (the trace is still drawn and listed). It never covers a mark's circle or label."""

    def crowd(centre_x: float, half: int) -> list[dict]:
        """Marks on a (2 half + 1)^2 grid 2.4 um (12 px) apart around (centre_x, 245)."""
        return [{"label": f"c{i}_{j}", "point": [centre_x + 2.4 * i, 245.0 + 2.4 * j, 341.0]}
                for i in range(-half, half + 1) for j in range(-half, half + 1)]  # fmt: skip

    base = {"centre": [150.0, 245.0, 341.0], "normal": "z", "width_um": 80.0, "height_um": 40.0,
            "thickness_um": 4.0, "channels": "sma", "size_px": 400, "traces": True}  # fmt: skip
    trace = {"id": "s50", "status": "accepted", "points": [[120.0, 245.0, 341.0], [180.0, 245.0, 341.0]]}
    side = views.render(project, {**base, "marks": crowd(150.0, 2)}, tmp_path / "quarter.png", [trace])
    label = next(lab for lab in side["labels"] if lab["text"] == "s50")
    circles = [(m["pixel"][0] - 9, m["pixel"][1] - 9, m["pixel"][0] + 9, m["pixel"][1] + 9) for m in side["marks"]]
    others = [lab["box"] for lab in side["labels"] if lab["text"] != "s50"]
    box = label["box"]
    assert not any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in circles + others)
    middle = side["tiles"][0]["left"] + (150.0 - side["tiles"][0]["origin_um"][0]) / side["u_um"][0]
    assert abs((box[0] + box[2]) / 2 - middle) > 40  # moved off the crowded middle towards a quarter point

    trace = {"id": "s51", "status": "accepted", "points": [[148.0, 245.0, 341.0], [152.0, 245.0, 341.0]]}
    side = views.render(project, {**base, "marks": crowd(150.0, 4)}, tmp_path / "dropped.png", [trace])
    assert "s51" not in [lab["text"] for lab in side["labels"]]
    assert side["traces"] == [{"id": "s51", "tiles": [0]}]


def test_tick_labels_keep_half_a_label_apart(project: Project, tmp_path: Path) -> None:
    """Neighbouring tick labels are at least half a label apart: for 5-digit x labels in a 320 px panel of 200 um
    (laid out as render lays them), and for the labels a narrow view and a montage actually draw (sidecar boxes),
    which in a montage are the same on every tile."""
    font = ImageFont.load_default(size=11)
    pixel = 200.0 / 320
    step, values = views.tick_values(10000.0, 200.0, pixel, font, True)
    assert step == 50.0 and values.tolist() == [10000.0, 10050.0, 10100.0, 10150.0, 10200.0]
    width = max(font.getbbox(f"{value:.0f}")[2] - font.getbbox(f"{value:.0f}")[0] for value in values)
    assert step / pixel - width >= width / 2

    def check_gaps(side: dict) -> None:
        """Assert the gap rule between neighbouring drawn tick labels of each axis and tile."""
        for axis_name, along in (("x", 0), ("y", 1)):
            for tile in {t["tile"] for t in side["tick_labels"]}:
                boxes = sorted((t["box"] for t in side["tick_labels"] if t["axis"] == axis_name and t["tile"] == tile),
                               key=lambda b: b[along])  # fmt: skip
                for a, b in itertools.pairwise(boxes):
                    assert b[along] - a[along + 2] >= (a[along + 2] - a[along]) / 2, (axis_name, a, b)

    base = {"centre": [164.0, 248.0, 341.0], "normal": "z", "channels": "sma", "thickness_um": 4.0}
    side = views.render(project, {**base, "width_um": 120.0, "height_um": 90.0, "size_px": 120}, tmp_path / "n.png")
    assert len([t for t in side["tick_labels"] if t["axis"] == "x"]) >= 2
    check_gaps(side)
    lines = side["caption_lines"]  # the caption wraps at " | " instead of running off a narrow view
    assert len(lines) > 1 and " | ".join(lines) == side["caption"]
    assert all(font.getlength(line) <= side["png_size"][0] - 8 for line in lines)
    side = views.render(project, {**base, "width_um": 60.0, "height_um": 60.0, "size_px": 300, "tiles": 4},
                        tmp_path / "m.png")  # fmt: skip
    check_gaps(side)
    by_tile = {}
    for t in side["tick_labels"]:
        by_tile.setdefault((t["axis"], t["tile"]), []).append(t["text"])
    assert by_tile[("x", 2)] == by_tile[("x", 3)] and by_tile[("y", 0)] == by_tile[("y", 2)]


def test_profile(project: Project) -> None:
    """Profile values follow the ramp; samples outside the image are None; a line wholly outside is refused."""
    result = views.profile(project, "endomucin", [110.0, 220.0, 320.0], [210.0, 220.0, 320.0], samples=11)
    np.testing.assert_allclose(result["distance_um"], np.linspace(0, 100, 11))
    np.testing.assert_allclose(
        result["value"], ramp(np.c_[np.linspace(110, 210, 11), np.full(11, 220.0), np.full(11, 320.0)])
    )
    assert result["min"] == pytest.approx(80.0) and result["max"] == pytest.approx(280.0)
    partial = views.profile(project, "endomucin", [200.0, 220.0, 320.0], [300.0, 220.0, 320.0], samples=5)
    assert partial["value"][-1] is None and partial["value"][0] == pytest.approx(260.0)
    with pytest.raises(ValueError, match="outside the image"):
        views.profile(project, "sma", [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])


@pytest.mark.slow
@pytest.mark.skipif(not REAL_FILE.exists(), reason="the real image is not on this machine")
def test_real_image_view_speed(tmp_path: Path) -> None:
    """A 600 um slab of the real image renders in well under 2 s with marks and box."""
    project = create_project(tmp_path / "real", REAL_FILE, CHANNELS)
    spec = {
        "centre": [10500.0, 3890.0, 3240.0],
        "normal": "z",
        "width_um": 600.0,
        "height_um": 600.0,
        "thickness_um": 100.0,
        "channels": ["sma", "endomucin"],
        "marks": [{"label": "c1", "point": [10450.0, 3850.0, 3240.0]}],
        "box": [[10250.0, 3640.0, 2990.0], [10750.0, 4140.0, 3490.0]],
    }
    views.render(project, spec, tmp_path / "warm.png")
    start = time.perf_counter()
    side = views.render(project, spec, tmp_path / "real.png")
    assert time.perf_counter() - start < 2.0
    assert side["marks"][0]["drawn"]
    project.close()
