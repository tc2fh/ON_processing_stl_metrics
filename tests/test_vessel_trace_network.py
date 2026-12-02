"""Tests for vessel_trace/network.py on a synthetic network with known centre lines.

The volume (3 um isotropic voxels, origin away from 0, blurred three times more along z than across, noisy) holds:
a gently curving tube along x with a dim stretch, a thinner branch that ends on it, a tube along y that crosses it
50 um higher, a tube climbing 30 degrees in z, a wide tube, blobs stretched along z, a diffuse bright region with
more noise, and a straight faint grid line along y.
"""

import threading
from collections.abc import Iterator

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from vessel_trace import network

SPACING = 3.0
ORIGIN = np.array([1000.0, 2000.0, 3000.0])
SHAPE = (60, 110, 110)  # (z, y, x): 180 x 330 x 330 um
BACKGROUND, NOISE, BRIGHT, DIM = 50.0, 6.0, 120.0, 45.0
DIM_X = (190.0, 215.0)  # x range of the dim stretch of the main tube (um from the origin)
BLOBS = np.array([[285.0, 45.0, 45.0], [270.0, 70.0, 140.0], [70.0, 110.0, 160.0], [200.0, 25.0, 150.0]])
GRID_X, GRID_Z = 300.0, 20.0  # the grid line runs along y at this x and z


def truth() -> dict[str, tuple[np.ndarray, float]]:
    """True centre lines and radii of the tubes.

    Returns:
        {name: ((n, 3) points (x, y, z) in um, densely sampled, radius in um)}.
    """
    t = np.linspace(0.0, 1.0, 1500)[:, None]
    x = 30.0 + 270.0 * t[:, 0]
    main = np.stack([x, 160.0 + 15.0 * np.sin(x / 50.0), np.full_like(x, 90.0)], axis=1)
    fork = main[np.argmin(np.abs(main[:, 0] - 120.0))]
    return {
        "main": (main, 5.0),
        "branch": (fork + t * (np.array([150.0, 300.0, 105.0]) - fork), 3.5),
        "crossing": (np.array([230.0, 25.0, 140.0]) + t * np.array([25.0, 280.0, 0.0]), 4.0),
        "oblique": (np.array([40.0, 40.0, 40.0]) + t * np.array([140.0, 40.0, 84.0]), 4.0),
        "wide": (np.array([40.0, 245.0, 150.0]) + t * np.array([90.0, 25.0, 10.0]), 9.0),
    }


def make_image() -> np.ndarray:
    """The synthetic image (see the module docstring).

    Returns:
        float32 (z, y, x) image.
    """
    z, y, x = np.indices(SHAPE)
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3) * SPACING  # um from the origin
    value = np.zeros(len(points))
    for name, (line, radius) in truth().items():
        distance, nearest = cKDTree(line).query(points)
        level = np.full(len(points), BRIGHT)
        if name == "main":
            level[(line[nearest, 0] >= DIM_X[0]) & (line[nearest, 0] <= DIM_X[1])] = DIM
        value = np.where(distance <= radius, np.maximum(value, level), value)
    for centre in BLOBS:  # dots stretched along z by the blur below
        value = np.where((((points - centre) / [4.0, 4.0, 6.0]) ** 2).sum(1) <= 1, 3 * BRIGHT, value)
    grid = (np.abs(points[:, 0] - GRID_X) <= 3.0) & (np.abs(points[:, 2] - GRID_Z) <= 3.0)
    value = np.where(grid, np.maximum(value, BRIGHT), value)
    diffuse = 120.0 * np.exp(-(((points - [285.0, 290.0, 30.0]) / 35.0) ** 2).sum(1) / 2)
    blurred = ndimage.gaussian_filter(value.reshape(SHAPE), (2.0, 0.7, 0.7))  # z blur 3 times the blur across
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 1.0, SHAPE) * NOISE * np.sqrt(1 + diffuse.reshape(SHAPE) / BACKGROUND)
    return (BACKGROUND + blurred + diffuse.reshape(SHAPE) + noise).astype(np.float32)


@pytest.fixture(scope="module")
def found() -> Iterator[list[dict]]:
    """The network of the synthetic image."""
    yield network.network(make_image(), ORIGIN, SPACING)


def near(points: np.ndarray, lines: list[np.ndarray], reach: float) -> np.ndarray:
    """Whether each point lies within reach of any of the lines.

    Args:
        points: (n, 3) points in um.
        lines: Polylines (m, 3) in um, densely sampled.
        reach: Distance in um.

    Returns:
        (n,) bool.
    """
    return cKDTree(np.concatenate(lines)).query(points)[0] <= reach


def piece_on(found: list[dict], name: str) -> int:
    """Index of the returned piece with the most points within 6 um of a true tube.

    Args:
        found: Pieces from network.
        name: Tube name in truth().

    Returns:
        The index in found.
    """
    line = ORIGIN + truth()[name][0]
    return int(np.argmax([near(np.array(c["line"]), [line], 6.0).sum() for c in found]))


def test_recall_precision_and_depth(found: list[dict]) -> None:
    """Every tube (its dim stretch too) has a line, nearly every line lies on a tube, level lines at the right depth.

    Measured: recall 1.00 on every tube, precision 0.94, depth error median 0.3 um, 90th percentile 0.6 um.
    """
    tubes = {name: ORIGIN + line for name, (line, _) in truth().items()}
    lines = [np.array(c["line"]) for c in found]
    for name, line in tubes.items():
        assert near(line, lines, 6.0).mean() >= 0.95, name
    dim = tubes["main"][(tubes["main"][:, 0] >= ORIGIN[0] + DIM_X[0]) & (tubes["main"][:, 0] <= ORIGIN[0] + DIM_X[1])]
    assert near(dim, lines, 6.0).all()
    every = np.concatenate(lines)
    assert near(every, list(tubes.values()), 6.0).mean() >= 0.9  # the rest: 46 um left of the grid line
    flat = np.concatenate([tubes["main"], tubes["crossing"]])  # the level tubes
    distance, nearest = cKDTree(flat).query(every)
    error = np.abs(every[distance <= 6.0, 2] - flat[nearest[distance <= 6.0], 2])
    assert np.median(error) <= 1.0 and np.percentile(error, 90) <= 2.0
    steps = [np.linalg.norm(np.diff(p, axis=0), axis=1) for p in lines]
    for p in lines:  # no step of more than 10 um in z within 10 um of arc on a line that is not steep
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        ahead = np.interp(np.minimum(arc + 10.0, arc[-1]), arc, p[:, 2])
        assert np.abs(ahead - p[:, 2]).max() <= 10.0
    assert max(s.max() for s in steps) <= 6.0


def test_meets_name_the_branch_point(found: list[dict]) -> None:
    """The branch's end on the main tube names the main tube's piece; the crossing 50 um higher meets nothing."""
    main, branch, crossing = (piece_on(found, name) for name in ("main", "branch", "crossing"))
    fork = ORIGIN + truth()["branch"][0][0]
    end = int(np.argmin([np.linalg.norm(np.array(e) - fork) for e in found[branch]["ends"]]))
    assert found[branch]["meets"][end] == [main]
    assert found[branch]["meets"][1 - end] == []
    assert found[crossing]["meets"] == [[], []]
    assert all(branch in m or not m for m in found[main]["meets"])  # the main tube passes through: its ends are free
    for i, c in enumerate(found):  # every named partner exists and really lies at that end
        for end, partners in enumerate(c["meets"]):
            for j in partners:
                assert j != i and near(np.array([c["ends"][end]]), [np.array(found[j]["line"])], network.MEET_UM)[0]


def test_blobs_grid_and_diffuse_region_give_no_line(found: list[dict]) -> None:
    """Blobs stretched along z, the diffuse bright region and the grid line along y produce no piece.

    Without the grid rule the grid line gives 330 um of lines; with it 46 um remain, where the line bends at its end.
    """
    lines = [np.array(c["line"]) for c in found]
    every = np.concatenate(lines)
    assert not near(ORIGIN + BLOBS, lines, 15.0).any()
    assert not near(ORIGIN + np.array([[285.0, 290.0, 30.0]]), lines, 40.0).any()
    y = np.linspace(0.0, SHAPE[1] * SPACING, 300)
    grid = ORIGIN + np.stack([np.full_like(y, GRID_X), y, np.full_like(y, GRID_Z)], axis=1)
    assert near(every, [grid], 6.0).sum() * network.LINE_STEP_UM <= 0.2 * SHAPE[1] * SPACING


def test_dict_contract(found: list[dict]) -> None:
    """The keys of geometry.candidates plus line, meets, radius_um, network, prominence and low_contrast."""
    keys = {"point", "ends", "length_um", "score", "contrast", "axis", "z_angle_deg", "beaded", "along_z", "faint"}
    assert [c["length_um"] for c in found] == sorted((c["length_um"] for c in found), reverse=True)
    for c in found:
        assert set(c) == keys | {"line", "meets", "radius_um", "network", "prominence", "low_contrast", "width_um"}
        assert c["width_um"] is None or isinstance(c["width_um"], float)
        assert isinstance(c["low_contrast"], bool) and isinstance(c["prominence"], float)
        assert c["network"] is True and c["faint"] is False and c["along_z"] is (c["z_angle_deg"] < 45)
        assert isinstance(c["line"], list) and all(isinstance(v, float) for q in c["line"] for v in q)
        assert list(c["ends"][0]) == c["line"][0] and list(c["ends"][-1]) == c["line"][-1]
        assert len(c["radius_um"]) == len(c["line"]) and all(r is None or isinstance(r, float) for r in c["radius_um"])
        assert all(isinstance(j, int) for m in c["meets"] for j in m) and len(c["meets"]) == 2
        assert abs(c["length_um"] - np.linalg.norm(np.diff(c["line"], axis=0), axis=1).sum()) < 1e-6
        assert isinstance(c["point"], tuple) and len(c["axis"]) == 3 and 0 <= c["z_angle_deg"] <= 90
    radius = np.array([r for c in found for r in c["radius_um"] if r is not None])
    assert 2.0 <= np.median(radius) <= 12.0  # tubes of radius 3.5 to 9 um


def test_long_vertical_tube_is_kept_and_short_streak_dropped() -> None:
    """A tube along z longer than STEEP_KEEP * min_length_um is a line flagged along_z; a z streak is none."""
    shape = (44, 40, 40)
    z, y, x = np.indices(shape) * SPACING
    image = np.where(np.hypot(x - 45.0, y - 45.0) <= 4.0, BRIGHT, 0.0)
    image = np.where((z > 20) & (z < 110), image, 0.0)  # a 90 um tube along z
    image = np.where((((x - 90.0) / 4) ** 2 + ((y - 80.0) / 4) ** 2 + ((z - 60.0) / 10) ** 2) <= 1, 3 * BRIGHT, image)
    image = ndimage.gaussian_filter(image, (2.0, 0.7, 0.7)) + BACKGROUND
    image += np.random.default_rng(2).normal(0.0, NOISE, shape)
    found = network.network(image.astype(np.float32), ORIGIN, SPACING, min_length_um=20.0)
    assert len(found) == 1
    assert found[0]["z_angle_deg"] < 10 and found[0]["along_z"] and found[0]["length_um"] >= 70  # kept, flagged
    assert np.allclose(np.array(found[0]["line"])[:, :2].mean(0), ORIGIN[:2] + 45.0, atol=2.0)


def test_errors_name_the_problem() -> None:
    """Anisotropic voxels and a 2D image are refused."""
    with pytest.raises(ValueError, match="isotropic"):
        network.network(np.zeros((20, 20, 20), np.float32), ORIGIN, (3.0, 3.0, 6.0))
    with pytest.raises(ValueError, match="3D"):
        network.network(np.zeros((20, 20), np.float32), ORIGIN, SPACING)


def test_noise_alone_gives_no_line() -> None:
    """Pure noise (and a constant image) give an empty list."""
    noise = np.random.default_rng(3).normal(BACKGROUND, NOISE, (30, 40, 40)).astype(np.float32)
    assert network.network(noise, ORIGIN, SPACING) == []
    assert network.network(np.full((30, 40, 40), BACKGROUND, np.float32), ORIGIN, SPACING) == []


def test_lines_without_a_band_of_their_own_are_low_contrast(found: list[dict]) -> None:
    """Lines in a wide textured bright slab and along its edges are flagged low_contrast (and kept); a thin tube on dark
    ground and the same tube inside the slab, which has a band of its own, are not; no tube of the main volume is.

    Measured: 13 pieces in or along the slab, all flagged; the two tubes and all main-volume pieces not.
    """
    assert not any(c["low_contrast"] for c in found)
    shape = (40, 120, 110)
    z, y, x = np.indices(shape) * SPACING
    points = np.stack([x, y, z], -1).reshape(-1, 3)
    along = 20.0 + 280.0 * np.linspace(0.0, 1.0, 800)

    def curve(y0: float) -> np.ndarray:
        """A gently curving line at 30 degrees to x, 60 um deep (um from the origin)."""
        return np.stack([along, y0 + 0.35 * (along - 20) + 8 * np.sin(along / 40), np.full_like(along, 60.0)], 1)

    axis, tube = curve(20.0), curve(150.0)
    rng = np.random.default_rng(5)
    slab = (cKDTree(axis[:, :2]).query(points[:, :2])[0].reshape(shape) <= 35.0) & (np.abs(z - 60.0) <= 25.0)
    texture = ndimage.gaussian_filter(rng.normal(0.0, 1.0, shape), 2.0)
    value = np.where(slab, 80.0 + 25.0 * texture / texture.std(), 0.0)  # a 70 um wide slab with a texture
    for line in (axis, tube):  # a thin bright tube inside the slab and one on dark ground
        value += np.where(cKDTree(line).query(points)[0].reshape(shape) <= 4.0, 250.0, 0.0)
    image = ndimage.gaussian_filter(value, (2.0, 0.7, 0.7)) + BACKGROUND + rng.normal(0.0, NOISE, shape)
    pieces = network.network(image.astype(np.float32), ORIGIN, SPACING)
    on_tube, on_axis, rest = [], [], []
    for c in pieces:
        line = np.array(c["line"]) - ORIGIN
        if np.median(cKDTree(tube).query(line)[0]) <= 3.0:
            on_tube.append(c["low_contrast"])
        elif np.median(cKDTree(axis).query(line)[0]) <= 3.0:
            on_axis.append(c["low_contrast"])
        else:
            rest.append(c["low_contrast"])
    assert on_tube and not any(on_tube) and on_axis and not any(on_axis)
    assert len(rest) >= 5 and all(rest)


def network_within(image: np.ndarray, seconds: float, **options: float) -> list[dict]:
    """Run network in a daemon thread and fail the test, instead of hanging the suite, if it does not return in time.

    Args:
        image: (z, y, x) image (3 um voxels, origin 0).
        seconds: Time limit.
        **options: Further keyword arguments of network.

    Returns:
        The pieces.
    """
    result: list = []
    worker = threading.Thread(
        target=lambda: result.append(network.network(image, np.zeros(3), SPACING, **options)), daemon=True
    )
    worker.start()
    worker.join(seconds)
    assert result, f"network did not return within {seconds} s"
    return result[0]


def ring_image(radius: float, branch: bool = False) -> np.ndarray:
    """A closed horizontal ring of tube (4 um thick, centre 75, 75, 30 um), blurred and noisy; with branch, a straight
    side tube from the ring outwards to the edge of the volume.

    Args:
        radius: Ring radius in um.
        branch: Add the side branch (along +x from the ring).

    Returns:
        float (20, 50, 50) image, 3 um voxels, origin 0.
    """
    z, y, x = np.indices((20, 50, 50)) * SPACING
    tube = np.sqrt((np.hypot(x - 75.0, y - 75.0) - radius) ** 2 + (z - 30.0) ** 2) <= 4.0
    if branch:
        tube |= (np.hypot(y - 75.0 - 0.3 * (x - 75.0), z - 30.0) <= 4.0) & (x >= 75.0 + radius - 2.0)
    image = ndimage.gaussian_filter(20.0 + 180.0 * tube, (2.0, 2 / 3, 2 / 3))
    return image + np.random.default_rng(0).normal(0.0, 3.0, image.shape)


def test_closed_ring_of_tube_ends() -> None:
    """A closed ring ends (review R5, finding 1: the track ran round for ever) and comes out as two arcs that together
    go once round and meet each other at both ends; no piece meets itself. Measured: 124 and 122 um for radius 40
    (0.98 of the circumference); a ring of radius 10 um keeps its two short arcs (32 and 18 um) as one group."""
    for radius, low in ((40.0, 0.85), (10.0, 0.75)):  # the small ring: the line runs inside its 4 um thick wall
        found = network_within(ring_image(radius), 60.0, min_length_um=40.0)
        assert len(found) == 2, radius
        assert found[0]["meets"] == [[1], [1]] and found[1]["meets"] == [[0], [0]]
        total = found[0]["length_um"] + found[1]["length_um"]
        assert low * 2 * np.pi * radius <= total <= 1.1 * 2 * np.pi * radius
        assert all(np.linalg.norm(np.diff(c["line"], axis=0), axis=1).max() <= 6.0 for c in found)


def test_ring_with_a_side_branch() -> None:
    """A ring with one side branch gives two arcs that meet each other at both ends and the branch, whose end on the
    ring meets one of the arcs; no piece meets itself."""
    found = network_within(ring_image(40.0, branch=True), 60.0)
    outside = [min(np.array(c["line"])[:, 0]) >= 75.0 + 40.0 - 8.0 for c in found]
    arcs = [i for i, out in enumerate(outside) if not out]
    branch = [i for i, out in enumerate(outside) if out]
    assert len(arcs) == 2 and len(branch) == 1
    a, b = arcs
    assert all(b in m for m in found[a]["meets"]) and all(a in m for m in found[b]["meets"])
    assert any(set(m) & {a, b} for m in found[branch[0]]["meets"])
    assert all(i not in m for i, c in enumerate(found) for m in c["meets"])


def test_short_pieces_count_by_their_connected_group() -> None:
    """A short T (a bright 34 um bar and a dimmer 33 um stem ending on its middle) with min_length_um 40 is kept whole
    (67 um together, the stem meeting the bar), and every returned piece is at least min_length_um long or belongs to
    a connected group of at least that length (review R5, finding 2: the stem came out alone with empty meets)."""
    z, y, x = np.indices((20, 50, 50))
    points = np.stack([x, y, z], -1).reshape(-1, 3) * SPACING
    u = np.array([np.cos(0.5), np.sin(0.5), 0.0])
    v, middle = np.array([-u[1], u[0], 0.0]), np.array([75.0, 75.0, 30.0])

    def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Distance of every voxel centre from the segment a-b."""
        t = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        return np.linalg.norm(points - (a + t[:, None] * (b - a)), axis=1)

    bar, stem = distance(middle - 17 * u, middle + 17 * u) <= 3.5, distance(middle, middle + 33 * v) <= 3.5
    image = (20.0 + 180.0 * bar + 90.0 * (stem & ~bar)).reshape(z.shape)
    image = ndimage.gaussian_filter(image, (2.0, 2 / 3, 2 / 3)) + np.random.default_rng(0).normal(0.0, 3.0, z.shape)
    found = network_within(image, 60.0, min_length_um=40.0)
    assert len(found) == 2 and sum(c["length_um"] for c in found) >= 55.0
    stem_piece = int(np.argmax([np.median(np.array(c["line"])[:, :2] @ v[:2]) for c in found]))
    assert 1 - stem_piece in found[stem_piece]["meets"][0] + found[stem_piece]["meets"][1]
    linked = {i: {i} | {j for m in c["meets"] for j in m} for i, c in enumerate(found)}
    for i, c in enumerate(found):  # groups of two at most here: a piece with the pieces it meets or that meet it
        members = linked[i] | {j for j, g in linked.items() if i in g}
        assert c["length_um"] >= 40.0 or sum(found[j]["length_um"] for j in members) >= 40.0


def width_scene(shape: tuple[int, int, int], diameter: float, column: float = 0.0, rim: bool = False) -> list[dict]:
    """The network of one straight tube at 20 degrees to x through the middle of a volume, 3 um voxels.

    Args:
        shape: (z, y, x) voxels.
        diameter: Tube diameter in um (the tube is 3 times brighter than a column).
        column: Width in um of a bright vertical column along the tube (0: none), centred on it, or with rim beside it.
        rim: The column lies beside the tube, its edge on the tube's axis (a tube along the rim of a wide band).

    Returns:
        The pieces of network on the image (noise 3 counts).
    """
    z, y, x = np.indices(shape) * SPACING
    middle = np.array(shape[::-1]) * SPACING / 2
    u = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
    across = -(x - middle[0]) * u[1] + (y - middle[1]) * u[0]  # signed distance from the tube's axis in x, y
    value = 150.0 * (np.hypot(across, z - middle[2]) <= diameter / 2)
    if column:
        offset = column / 2 if rim else 0.0
        value += 50.0 * (np.abs(across - offset) <= column / 2)
    image = ndimage.gaussian_filter(20.0 + value, (2.0, 2 / 3, 2 / 3))
    return network_within(image + np.random.default_rng(6).normal(0.0, 3.0, shape), 60.0)


def on_axis(found: list[dict], shape: tuple[int, int, int]) -> dict:
    """The longest piece within 4 um of the scene's tube axis (in x, y), asserted to exist."""
    middle = np.array(shape[::-1]) * SPACING / 2
    u = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
    near = [
        c
        for c in found
        if np.median(
            np.abs(-(np.array(c["line"])[:, 0] - middle[0]) * u[1] + (np.array(c["line"])[:, 1] - middle[1]) * u[0])
        )
        <= 4.0
    ]
    assert near, "no piece on the tube"
    return max(near, key=lambda c: c["length_um"])


@pytest.mark.parametrize("diameter", [8.0, 20.0])
def test_width_of_a_tube_of_its_own(diameter: float) -> None:
    """A tube on dark ground reads its own width: the half-height width across it, within 4 um of the diameter
    (blur 2 um across, 1.5 um sampling). Measured: 10.5 um for 8 um, 18.0 um for 20 um."""
    shape = (30, 70, 70)
    piece = on_axis(width_scene(shape, diameter), shape)
    assert piece["width_um"] is not None and abs(piece["width_um"] - diameter) <= 4.0


def test_width_inside_a_column_and_along_a_rim_reads_wide() -> None:
    """The same 8 um tube inside a 60 um wide bright column reads over 30 um (the column), and so does a tube along
    the rim of a 60 um band: the known wrong case, why width_um describes and never filters. Measured: 48.0 and
    61.5 um."""
    shape = (30, 70, 70)
    inside = on_axis(width_scene(shape, 8.0, column=60.0), shape)
    rim = on_axis(width_scene(shape, 8.0, column=60.0, rim=True), shape)
    assert inside["width_um"] > 30.0 and rim["width_um"] > 30.0


def test_width_is_none_without_far_background() -> None:
    """In a block narrower (42 um) than twice the far-background distance across the tube the width is not measured."""
    shape = (30, 14, 70)
    found = width_scene(shape, 8.0)
    assert found and all(c["width_um"] is None for c in found)
