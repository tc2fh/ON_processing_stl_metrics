"""Tests for vessel_trace/geometry.py on synthetic volumes with known tubes and blobs.

The main volume (2 um isotropic voxels, origin away from 0) holds a straight tube of radius 6 um, a curved tube (a
quarter circle) of radius 9 um, a short bright tube along x, a short dim tube along y and an ellipsoid blob stretched
along z, on a noisy background. Other tests build small volumes of their own (hollow, Y-shaped, tilted, off-grid).
"""

import itertools
from collections.abc import Iterator

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

from vessel_trace import geometry

SPACING = 2.0
ORIGIN = np.array([100.0, 200.0, 300.0])
SHAPE = (60, 120, 120)  # (z, y, x): 120 x 240 x 240 um
# the fixtures made with solid_tubes and make_image are blurred by about 1 um, half the data's PSF_XY_UM: the radius
# rule subtracts the shift of its edge level on the data's blur (0.674 x 2.25 um), so on them it reads this much low
SHARP_BIAS = 0.65
BACKGROUND, BRIGHT = 20.0, 200.0
STRAIGHT_RADIUS, CURVED_RADIUS = 6.0, 9.0
STRAIGHT_DIRECTION = np.array([240.0, 50.0, 20.0]) / np.linalg.norm([240.0, 50.0, 20.0])
ARC_CENTRE, ARC_RADIUS = ORIGIN + np.array([240.0, 240.0, 70.0]), 130.0
BLOB_CENTRE, BLOB_AXES = ORIGIN + np.array([60.0, 180.0, 60.0]), np.array([4.0, 4.0, 35.0])
SHORT_START, SHORT_LENGTH = ORIGIN + np.array([150.0, 200.0, 100.0]), 24.0
DIM_START, DIM_LENGTH = ORIGIN + np.array([200.0, 182.0, 30.0]), 36.0  # a short dim tube along y


def centre_lines() -> dict[str, np.ndarray]:
    """Densely sampled true centre lines of the four tubes.

    Returns:
        {"straight", "curved", "short", "dim"}: (n, 3) points (x, y, z) in um.
    """
    t = np.linspace(0.0, 1.0, 2000)[:, None]
    angle = np.linspace(np.pi, 1.5 * np.pi, 3000)
    circle = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)
    return {
        "straight": ORIGIN + np.array([0.0, 20.0, 30.0]) + t * np.array([240.0, 50.0, 20.0]),
        "curved": ARC_CENTRE + ARC_RADIUS * circle,
        "short": SHORT_START + t * np.array([SHORT_LENGTH, 0.0, 0.0]),
        "dim": DIM_START + t * np.array([0.0, DIM_LENGTH, 0.0]),
    }


def make_image(gap: bool = False) -> np.ndarray:
    """Synthetic image: solid tubes and blob (slightly blurred) over a noisy background.

    Args:
        gap: When true, the straight tube is missing (background only) over 30 um around its middle.

    Returns:
        float32 (z, y, x) image.
    """
    z, y, x = np.indices(SHAPE)
    points = ORIGIN + np.stack([x, y, z], axis=-1).reshape(-1, 3) * SPACING
    lines = centre_lines()
    value = np.zeros(len(points))
    for name, radius, level in (
        ("straight", STRAIGHT_RADIUS, BRIGHT),
        ("curved", CURVED_RADIUS, BRIGHT),
        ("short", 5.0, 2 * BRIGHT),
        ("dim", 5.0, 90.0),
    ):
        distance, nearest = cKDTree(lines[name]).query(points)
        inside = distance <= radius
        if gap and name == "straight":
            middle = np.abs(nearest - len(lines[name]) // 2) * (np.linalg.norm([240, 50, 20]) / 1999) <= 15.0
            inside &= ~middle
        value = np.where(inside, np.maximum(value, level - BACKGROUND), value)
    blob = (((points - BLOB_CENTRE) / BLOB_AXES) ** 2).sum(axis=1) <= 1
    value = np.where(blob, BRIGHT - BACKGROUND, value)
    image = BACKGROUND + ndimage.gaussian_filter(value.reshape(SHAPE), 0.5)
    return (image + np.random.default_rng(0).normal(0.0, 3.0, SHAPE)).astype(np.float32)


@pytest.fixture(scope="module")
def volume() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """The synthetic image with its tube filter and vessel body.

    Yields:
        (image, tube response, tube direction, body depth).
    """
    image = make_image()
    tube, direction = geometry.tubeness(image, SPACING)
    yield image, tube, direction, geometry.body(tube, SPACING, threshold_of(tube))


def threshold_of(tube: np.ndarray) -> float:
    """Threshold used with the main volume: a quarter of the median response on the straight tube's axis.

    Args:
        tube: Response of the main volume.

    Returns:
        The threshold in counts.
    """
    return 0.25 * float(np.median(tube[to_voxel(centre_lines()["straight"][100:1900:50])]))


def distance_to(line: str, points: np.ndarray) -> np.ndarray:
    """Distance of points to a true centre line.

    Args:
        line: Name of a line of centre_lines.
        points: (n, 3) points in um.

    Returns:
        (n,) distances in um.
    """
    return cKDTree(centre_lines()[line]).query(np.atleast_2d(points))[0]


def to_voxel(points: np.ndarray) -> tuple[np.ndarray, ...]:
    """Nearest voxel index (z, y, x) of um points, for fancy indexing.

    Args:
        points: (n, 3) points in um.

    Returns:
        Tuple of three index arrays.
    """
    return tuple(np.rint((np.atleast_2d(points) - ORIGIN) / SPACING).astype(int)[:, ::-1].T)


def test_tubeness_direction_and_response(volume: tuple) -> None:
    """The axis follows the straight tube, tubes respond far above background, the stretched blob looks like z."""
    image, tube, direction, _ = volume
    on_line = to_voxel(centre_lines()["straight"][100:1900:50])
    assert np.all(np.abs(direction[on_line] @ STRAIGHT_DIRECTION) > 0.99)
    assert np.allclose(np.linalg.norm(direction[on_line], axis=1), 1.0, atol=1e-5)
    assert np.median(tube[on_line]) > 0.2 * (BRIGHT - BACKGROUND)
    background = to_voxel(ORIGIN + np.array([[200.0, 200.0, 20.0], [30.0, 120.0, 100.0]]))
    assert np.all(tube[background] < 0.05 * np.median(tube[on_line]))
    blob = to_voxel(BLOB_CENTRE)
    assert abs(direction[blob][0, 2]) > 0.99  # the stretched blob looks like a short tube along z
    with pytest.raises(ValueError, match="isotropic"):
        geometry.tubeness(image, (2.0, 2.0, 3.0))


def test_candidates_find_tubes_and_flag_the_blob(volume: tuple) -> None:
    """One candidate per tube on its true centre line, the blob as along_z, the short-piece rule on both sides."""
    image, tube, direction, _ = volume
    threshold = threshold_of(tube)
    found = geometry.candidates(tube, direction, image, ORIGIN, SPACING, threshold)
    assert found == geometry.candidates(tube, direction, image, ORIGIN, SPACING, threshold)
    assert [c["length_um"] for c in found] == sorted((c["length_um"] for c in found), reverse=True)
    assert len(found) == 4
    straight, curved, blob, short = found
    for candidate, line in (
        (straight, "straight"),
        (curved, "curved"),
        (short, "short"),
    ):
        assert distance_to(line, np.array([candidate["point"], *candidate["ends"]])).max() < 2.0
        assert not candidate["along_z"]
        assert candidate["contrast"] > 5.0
    assert abs(np.dot(straight["axis"], STRAIGHT_DIRECTION)) > 0.999
    ends = np.array(straight["ends"])
    assert straight["length_um"] == pytest.approx(np.linalg.norm(ends[1] - ends[0]), rel=0.02)
    assert straight["length_um"] > 200.0  # the tube crosses the whole box (246 um), minus its radius at each end
    # the arc between the two ends: angle between them seen from the circle centre
    a, b = (np.array(e) - ARC_CENTRE for e in curved["ends"])
    arc = ARC_RADIUS * np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    assert curved["length_um"] == pytest.approx(arc, rel=0.03)
    assert blob["along_z"]
    assert np.linalg.norm(np.array(blob["point"]) - BLOB_CENTRE) < 2.0
    assert 40.0 <= blob["length_um"] < 80.0
    assert short["length_um"] < 40.0  # kept below min_length_um: not along z and in the top tenth by score
    assert short["score"] == max(c["score"] for c in found)
    assert abs(short["axis"][0]) > 0.99
    assert blob["z_angle_deg"] < 5.0 and straight["z_angle_deg"] == pytest.approx(85.3, abs=0.5)
    assert np.degrees(np.arccos(abs(straight["axis"][2]))) == pytest.approx(straight["z_angle_deg"])
    # the dim short tube (20 to 40 um, score below the long pieces') is dropped, but kept when it counts as long
    assert distance_to("dim", np.array([c["point"] for c in found])).min() > 20.0
    shorter = geometry.candidates(tube, direction, image, ORIGIN, SPACING, threshold, min_length_um=20.0)
    dim = [c for c in shorter if distance_to("dim", np.array(c["point"]))[0] < 2.0]
    assert len(dim) == 1 and 20.0 <= dim[0]["length_um"] < 40.0 and dim[0]["score"] < 0.5 * straight["score"]
    # min_length 100: the short tube is below 50 um (always dropped), the blob is along_z (no exception)
    longer = geometry.candidates(tube, direction, image, ORIGIN, SPACING, threshold, min_length_um=100.0)
    assert [c["length_um"] for c in longer] == [straight["length_um"], curved["length_um"]]
    # without any long piece no short piece is kept, however bright
    box = (slice(40, 60), slice(90, 110), slice(65, 95))  # (z, y, x) voxels around the short bright tube only
    crop = (tube[box], direction[box], image[box], ORIGIN + SPACING * np.array([65, 90, 40]), SPACING, threshold)
    assert geometry.candidates(*crop) == []
    assert len(geometry.candidates(*crop, min_length_um=20.0)) == 1


def test_candidates_hollow_tube_gives_one_centre_line() -> None:
    """A tube stained only in its wall (as smooth muscle is) gives one candidate on its axis, not a mesh of pieces."""
    z, y, _ = np.indices((50, 50, 100))
    distance = np.hypot((y - 25) * SPACING, (z - 25) * SPACING)  # tube along x through the box centre
    wall = (distance >= 11.0) & (distance <= 16.0)  # 32 um wide, lumen 22 um: without the closing, 75 pieces
    noise = np.random.default_rng(1).normal(0.0, 3.0, wall.shape)
    image = (BACKGROUND + ndimage.gaussian_filter(wall * (BRIGHT - BACKGROUND), 0.5) + noise).astype(np.float32)
    tube, direction = geometry.tubeness(image, SPACING)
    found = geometry.candidates(tube, direction, image, ORIGIN, SPACING, 0.15 * tube.max())
    assert len(found) == 1
    ends = np.array(found[0]["ends"])
    assert np.all(np.abs(ends[:, 1:] - (ORIGIN[1:] + np.array([50.0, 50.0]))) < 2.0)
    assert found[0]["length_um"] > 160.0  # the box is 200 um long


def test_long_z_tube_is_not_along_z_but_a_z_streak_is() -> None:
    """A 200 um tube along z is a vessel (along_z False); a 120 um blur streak along z is along_z; a path along the
    tube reports it is vertical."""
    z, y, x = np.indices((100, 40, 100))  # 200 um tall
    tube_line = np.hypot((x - 25) * SPACING, (y - 20) * SPACING) <= 6.0  # through the whole height at x = 50 um
    streak = ((x - 75) * SPACING / 4.0) ** 2 + ((y - 20) * SPACING / 4.0) ** 2 + ((z - 50) * SPACING / 60.0) ** 2 <= 1
    value = (BRIGHT - BACKGROUND) * (tube_line | streak)
    noise = np.random.default_rng(2).normal(0.0, 3.0, value.shape)
    image = (BACKGROUND + ndimage.gaussian_filter(value, 0.5) + noise).astype(np.float32)
    tube, direction = geometry.tubeness(image, SPACING)
    found = geometry.candidates(tube, direction, image, ORIGIN, SPACING, 0.25 * tube.max())
    assert len(found) == 2
    vessel, blur = found
    assert vessel["length_um"] > 160.0 and not vessel["along_z"] and vessel["z_angle_deg"] < 5.0
    assert abs(vessel["point"][0] - ORIGIN[0] - 50.0) < 2.0
    assert 80.0 < blur["length_um"] < 160.0 and blur["along_z"] and blur["z_angle_deg"] < 5.0
    assert abs(blur["point"][0] - ORIGIN[0] - 150.0) < 2.0
    top, bottom = ORIGIN + np.array([50.0, 40.0, 30.0]), ORIGIN + np.array([50.0, 40.0, 170.0])
    depth = geometry.body(tube, SPACING, 0.25 * tube.max())
    vertical = geometry.path(image, depth, ORIGIN, SPACING, [top, bottom])
    assert vertical["along_z_share"] > 0.95 and vertical["z_angle_deg"] < 2.0
    assert vertical["radius_measured"] == 1.0 and vertical["in_body_share"] == pytest.approx(1.0)


def test_snap_moves_to_the_centre_line(volume: tuple) -> None:
    """Points up to 9 um off the straight tube snap onto its axis and measure its radius."""
    image, _, _, depth = volume
    on_line = centre_lines()["straight"][1000]
    sideways = np.cross(STRAIGHT_DIRECTION, [0.0, 0.0, 1.0])
    sideways /= np.linalg.norm(sideways)
    for offset in (0.0, 4.0, 9.0):
        start = on_line + offset * sideways
        result = geometry.snap(image, depth, ORIGIN, SPACING, start)
        assert distance_to("straight", np.array(result["point"]))[0] < 0.5
        assert abs(np.dot(result["axis"], STRAIGHT_DIRECTION)) > 0.99
        assert result["radius_um"] == pytest.approx(STRAIGHT_RADIUS - SHARP_BIAS, abs=0.4)
        assert result["depth_um"] > 0.5 * STRAIGHT_RADIUS and result["contrast"] > 5.0
        assert result["moved_um"] == pytest.approx(np.linalg.norm(np.array(result["point"]) - start))
    with pytest.raises(ValueError, match="no ridge"):
        geometry.snap(image, depth, ORIGIN, SPACING, ORIGIN - 100.0)
    with pytest.raises(ValueError, match="no ridge"):
        geometry.snap(image, np.zeros_like(depth), ORIGIN, SPACING, on_line)
    with pytest.raises(ValueError, match="no ridge"):  # 12 um off: the ridge is beyond the default 10 um
        geometry.snap(image, depth, ORIGIN, SPACING, on_line + 12.0 * sideways)
    with pytest.raises(ValueError, match="finite"):
        geometry.snap(image, depth, ORIGIN, SPACING, [np.nan, 0.0, 0.0])


def test_radius_on_both_tubes_and_nan_off_vessel(volume: tuple) -> None:
    """The half width at half maximum matches the radius of the straight and the curved tube."""
    image = volume[0]
    straight = centre_lines()["straight"][1000]
    assert geometry.radius(image, ORIGIN, SPACING, straight, STRAIGHT_DIRECTION) == pytest.approx(
        STRAIGHT_RADIUS - SHARP_BIAS, abs=0.4
    )
    angle = 1.25 * np.pi
    curved = ARC_CENTRE + ARC_RADIUS * np.array([np.cos(angle), np.sin(angle), 0.0])
    tangent = np.array([-np.sin(angle), np.cos(angle), 0.0])
    assert geometry.radius(image, ORIGIN, SPACING, curved, tangent) == pytest.approx(
        CURVED_RADIUS - SHARP_BIAS, abs=0.4
    )
    for spot in ([200.0, 200.0, 20.0], [30.0, 120.0, 100.0], [100.0, 150.0, 40.0]):  # background
        assert np.isnan(geometry.radius(image, ORIGIN, SPACING, ORIGIN + np.array(spot), [1.0, 0.0, 0.0]))
    assert np.isnan(geometry.radius(image, ORIGIN, SPACING, ORIGIN - 500.0, [1.0, 0.0, 0.0]))


def test_path_follows_the_curved_tube(volume: tuple) -> None:
    """The path through three waypoints on the arc stays inside the tube and has the arc's length."""
    image, _, _, depth = volume
    arc = centre_lines()["curved"]
    waypoints = [arc[20], arc[1500], arc[-21]]
    result = geometry.path(image, depth, ORIGIN, SPACING, waypoints)
    points = result["points"]
    assert np.allclose(points[0], arc[20]) and np.allclose(points[-1], arc[-21])
    deviation = distance_to("curved", points)
    assert deviation.max() < 0.5 * CURVED_RADIUS and deviation.mean() < 2.0
    true_length = ARC_RADIUS * (np.pi / 2) * (len(arc) - 41) / (len(arc) - 1)
    assert result["length_um"] == pytest.approx(true_length, rel=0.02)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert np.allclose(steps, 8.0, rtol=0.1)
    assert result["tortuosity"] == pytest.approx(result["length_um"] / np.linalg.norm(arc[-21] - arc[20]))
    assert result["tortuosity"] == pytest.approx((np.pi / 2) / np.sqrt(2), rel=0.03)  # quarter circle: arc over chord
    measured = geometry.measure_line(image, depth, ORIGIN, SPACING, points)  # one implementation: same numbers
    assert measured.keys() == result.keys() - {"points", "waypoints_used", "body_depth"}
    np.testing.assert_equal(measured, {key: result[key] for key in measured})  # nan equals nan here
    assert np.nanmedian(result["radius_um"]) == pytest.approx(CURVED_RADIUS - SHARP_BIAS, abs=0.4)
    assert len(result["radius_um"]) == len(result["contrast"]) == len(points)
    assert result["along_z_share"] == 0.0 and result["z_angle_deg"] == pytest.approx(90.0)
    assert result["in_body_share"] == pytest.approx(1.0) and np.all(result["in_body"][1:-1])
    with pytest.raises(ValueError, match="waypoint 1"):
        geometry.path(image, depth, ORIGIN, SPACING, [arc[20], ORIGIN - 50.0])
    with pytest.raises(ValueError, match="waypoint 1 .* not finite"):
        geometry.path(image, depth, ORIGIN, SPACING, [arc[20], [np.nan, 1.0, 1.0], arc[-21]])


def test_path_reports_the_gap_as_weakest() -> None:
    """Across a 30 um missing stretch of the straight tube: the path bridges it outside the body, the weakest point
    is in the gap, and the radii there are interpolated from valid neighbours."""
    image = make_image(gap=True)
    tube, _ = geometry.tubeness(image, SPACING)
    depth = geometry.body(tube, SPACING, threshold_of(tube))
    line = centre_lines()["straight"]
    result = geometry.path(image, depth, ORIGIN, SPACING, [line[100], line[1900]])
    points, valid, in_body = result["points"], result["radius_valid"], result["in_body"]
    weakest = points[result["weakest"]["index"]]
    assert np.linalg.norm(weakest - line[1000]) <= 17.0
    assert result["weakest"]["contrast"] < 0.5 * np.nanmedian(result["contrast"])
    assert distance_to("straight", points).max() < STRAIGHT_RADIUS
    gap = np.linalg.norm(points - line[1000], axis=1) <= 12.0  # well inside the 30 um gap
    far = np.linalg.norm(points - line[1000], axis=1) > 25.0
    assert gap.sum() >= 2 and not in_body[gap].any() and not valid[gap].any()
    assert in_body[far].all() and valid[far].all()
    assert result["radius_measured"] == pytest.approx(valid.mean())
    assert 0.75 < result["in_body_share"] < 0.95  # about (length - gap) / length
    assert result["longest_gap_um"] == pytest.approx(30.0, abs=8.0)  # the missing 30 um, softened by the blur
    assert np.linalg.norm(np.array(result["gap_at"]) - line[1000]) < 5.0
    assert result["in_body_share"] == pytest.approx(1 - result["longest_gap_um"] / result["length_um"], abs=0.01)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    own = result["radius_point_um"]
    assert np.array_equal(np.isfinite(own), valid)  # valid means: has its own measurement
    near = np.abs(arc[:, None] - arc[None, valid]) <= geometry.RADIUS_WINDOW_UM / 2  # running median of own values
    steady = np.array([np.median(own[valid][row]) if row.any() else np.nan for row in near])
    known = np.isfinite(steady)
    assert np.allclose(result["radius_um"], np.interp(arc, arc[known], steady[known]))
    assert np.all(np.abs(result["radius_um"][gap] - STRAIGHT_RADIUS) < 1.5)
    background = ORIGIN + np.array([[20.0, 230.0, 100.0], [50.0, 230.0, 110.0]])
    with pytest.raises(ValueError, match="no measurable tube along this path"):
        geometry.path(image, depth, ORIGIN, SPACING, background)


def test_straighten_and_cross_sections_show_the_tube(volume: tuple) -> None:
    """Along the true arc, the straightened planes and the cross-sections hold the tube at their centre, R wide."""
    image = volume[0]
    arc = centre_lines()["curved"][100:-100:25]
    step = 1.5
    planes = geometry.straighten(image, ORIGIN, SPACING, arc, half_width_um=30.0, step_um=step)
    for plane in planes:
        length = np.linalg.norm(np.diff(arc, axis=0), axis=1).sum()
        assert plane.shape == (41, round(length / step) + 1)
        across = np.nanmean(plane, axis=1)
        bright = np.nonzero(across > (across.max() + BACKGROUND) / 2)[0]
        assert abs(bright.mean() - 20) <= 0.5  # centred on the path (the tube's cross-section is a flat top)
        assert len(bright) * step == pytest.approx(2 * CURVED_RADIUS, abs=3.0)
    sections = geometry.cross_sections(image, ORIGIN, SPACING, arc, count=5, half_width_um=30.0, step_um=step)
    assert sections.shape == (5, 41, 41)
    for section in sections:
        inside = np.argwhere(section > (BRIGHT + BACKGROUND) / 2)
        assert np.all(np.abs(inside.mean(axis=0) - 20) <= 0.5)
        area = len(inside) * step**2
        assert area == pytest.approx(np.pi * CURVED_RADIUS**2, rel=0.15)  # a disc: the planes are perpendicular


def test_frame_turns_as_little_as_possible() -> None:
    """On a planar tilted arc the rotation-minimising normals keep a constant angle with the plane's normal."""
    angle = np.linspace(0.0, 2.0, 200)
    plane_normal = np.array([0.0, 0.6, 0.8])
    u, v = np.array([1.0, 0.0, 0.0]), np.cross(plane_normal, [1.0, 0.0, 0.0])
    points = 50.0 * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
    _, tangents, normals, binormals = geometry._frame(points, 1.0)
    for e in (normals, binormals):
        assert np.allclose(np.sum(e * tangents, axis=1), 0.0, atol=1e-9)
        assert np.ptp(e @ plane_normal) < 1e-3
    assert np.allclose(np.sum(normals * binormals, axis=1), 0.0, atol=1e-9)


def test_anisotropic_spacing_in_radius_path_and_sections() -> None:
    """With voxels twice as long in z, um coordinates and the measures still match a known tube along x."""
    spacing = np.array([2.0, 2.0, 4.0])
    z, y, _ = np.indices((30, 50, 50))
    distance = np.hypot((y - 25) * spacing[1], (z - 15) * spacing[2])
    image = (BACKGROUND + (BRIGHT - BACKGROUND) * (distance <= 8.0)).astype(np.float32)
    centre = ORIGIN + np.array([50.0, 25 * spacing[1], 15 * spacing[2]])
    assert geometry.radius(image, ORIGIN, spacing, centre, [1.0, 0.0, 0.0]) == pytest.approx(8.0, abs=1.5)
    along = np.array([40.0, 0.0, 0.0])
    depth = geometry.body(image - BACKGROUND, spacing, 90.0)
    result = geometry.path(image, depth, ORIGIN, spacing, [centre - along, centre + along])
    assert np.abs(result["points"][:, 1:] - centre[1:]).max() < 1.0
    assert result["length_um"] == pytest.approx(80.0, rel=0.01)
    section = geometry.cross_sections(image, ORIGIN, spacing, result["points"], count=1, step_um=1.0)[0]
    assert (section > (BRIGHT + BACKGROUND) / 2).sum() == pytest.approx(np.pi * 8.0**2, rel=0.15)
    snapped = geometry.snap(image, depth, ORIGIN, spacing, centre + np.array([3.0, 5.0, 4.0]))
    assert np.linalg.norm(np.array(snapped["point"])[1:] - centre[1:]) < 0.5
    found = geometry.candidates(image - BACKGROUND, np.zeros((*image.shape, 3)), image, ORIGIN, spacing, 90.0)
    assert len(found) == 1 and found[0]["length_um"] > 80.0  # the box is 98 um long
    assert np.abs(np.array([found[0]["point"], *found[0]["ends"]])[:, 1:] - centre[1:]).max() < 1.0


def test_errors_name_the_problem(volume: tuple) -> None:
    """Bad shapes and degenerate paths raise ValueError."""
    image, tube, direction, _ = volume
    with pytest.raises(ValueError, match="shapes do not match"):
        geometry.candidates(tube, direction[..., :2], image, ORIGIN, SPACING, 1.0)
    with pytest.raises(ValueError, match="zero length"):
        geometry.straighten(image, ORIGIN, SPACING, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="count"):
        geometry.cross_sections(image, ORIGIN, SPACING, centre_lines()["curved"], count=0)
    with pytest.raises(ValueError, match="positive"):
        geometry.radius(image, ORIGIN, 0.0, ORIGIN, [1.0, 0.0, 0.0])


def solid_tubes(shape: tuple[int, int, int], segments: list[tuple], noise: float = 3.0, seed: int = 0) -> np.ndarray:
    """Image of solid capsules (tubes with round ends) on a noisy background, origin 0, 2 um voxels.

    Args:
        shape: (z, y, x) size.
        segments: (start (x, y, z), end (x, y, z), radius, brightness above background) per tube.
        noise: Standard deviation of the background noise.
        seed: Noise seed.

    Returns:
        float32 (z, y, x) image.
    """
    z, y, x = np.indices(shape)
    points = np.stack([x, y, z], axis=-1) * SPACING
    value = np.zeros(shape)
    for start, end, radius, level in segments:
        a, b = np.array(start, float), np.array(end, float)
        t = np.clip(((points - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0.0, 1.0)
        inside = np.linalg.norm(points - (a + t[..., None] * (b - a)), axis=-1) <= radius
        value = np.maximum(value, inside * level)
    image = BACKGROUND + ndimage.gaussian_filter(value, 0.5)
    return (image + np.random.default_rng(seed).normal(0.0, noise, shape)).astype(np.float32)


def test_round_blob_scores_near_zero() -> None:
    """A ball as bright as a tube scores near 0 in the tube filter (the factor 1 - |l1| / |l2|)."""
    image = solid_tubes(
        (40, 40, 80), [((10, 40, 40), (70, 40, 40), 6.0, 180.0), ((120, 40, 40), (120, 40, 40), 8.0, 180.0)]
    )
    tube, _ = geometry.tubeness(image, SPACING)
    assert tube[20, 20, 60] < 0.1 * tube[20, 20, 20]


def test_snap_ignores_a_brighter_tube_beyond_the_radius() -> None:
    """Between a dim tube 4 um away and a ten times brighter one 26 um away, snap goes to the near one."""
    image = solid_tubes(
        (30, 50, 50), [((0, 40, 30), (98, 40, 30), 5.0, 100.0), ((0, 70, 30), (98, 70, 30), 5.0, 1000.0)]
    )
    tube, _ = geometry.tubeness(image, SPACING)
    depth = geometry.body(tube, SPACING, 0.1 * tube[15, 20, 25])
    result = geometry.snap(image, depth, np.zeros(3), SPACING, [50.0, 44.0, 30.0])
    assert abs(result["point"][1] - 40.0) < 2.5 and abs(result["point"][2] - 30.0) < 2.5  # its body is lopsided


def test_snap_is_sub_voxel_on_an_off_grid_tube() -> None:
    """A tube whose axis lies between voxel centres (smooth profile) is found within 0.3 um."""
    z, y, _ = np.indices((30, 40, 60))
    for dy, dz in ((1.0, 0.6), (0.5, 1.2), (1.6, 0.3)):  # axis offsets in um from the voxel grid
        centre_y, centre_z = 40.0 - dy, 30.0 - dz
        square = (y * SPACING - centre_y) ** 2 + (z * SPACING - centre_z) ** 2
        noise = np.random.default_rng(0).normal(0.0, 3.0, square.shape)
        image = (BACKGROUND + 180.0 * np.exp(-square / (2 * 4.0**2)) + noise).astype(np.float32)
        tube, _ = geometry.tubeness(image, SPACING)
        depth = geometry.body(tube, SPACING, 0.25 * tube.max())
        result = geometry.snap(image, depth, np.zeros(3), SPACING, [60.0, centre_y + 4.0, centre_z - 2.0])
        assert abs(result["point"][1] - centre_y) < 0.3 and abs(result["point"][2] - centre_z) < 0.3


def test_hollow_vessel_snap_and_path_run_along_its_middle() -> None:
    """In a 32 um vessel stained only in its wall, snap from the wall and a path between two wall points both run
    along the axis, not along the bright wall; the radius comes from the body depth (the profile has no peak)."""
    z, y, _ = np.indices((50, 50, 100))
    distance = np.hypot((y - 25) * SPACING, (z - 25) * SPACING)  # axis along x at y = z = 50 um
    wall = (distance >= 11.0) & (distance <= 16.0)
    noise = np.random.default_rng(1).normal(0.0, 3.0, wall.shape)
    image = (BACKGROUND + ndimage.gaussian_filter(wall * (BRIGHT - BACKGROUND), 0.5) + noise).astype(np.float32)
    tube, _ = geometry.tubeness(image, SPACING)
    depth = geometry.body(tube, SPACING, 0.15 * tube.max())
    axis = np.array([50.0, 50.0])
    assert np.isnan(geometry.radius(image, np.zeros(3), SPACING, [100.0, 50.0, 50.0], [1.0, 0.0, 0.0]))
    snapped = geometry.snap(image, depth, np.zeros(3), SPACING, [100.0, 63.0, 50.0], radius_um=15.0)
    assert np.linalg.norm(np.array(snapped["point"])[1:] - axis) < 0.5
    result = geometry.path(image, depth, np.zeros(3), SPACING, [[20.0, 63.0, 50.0], [180.0, 50.0, 37.0]])
    middle = result["points"][4:-4]  # 32 um from each wall waypoint
    assert np.linalg.norm(middle[:, 1:] - axis, axis=1).max() < 2.0
    assert result["in_body_share"] == pytest.approx(1.0) and result["radius_valid"].all()
    assert np.all(np.abs(result["radius_um"][4:-4] - 16.0) < 1.5)  # outer radius, wall included


def test_y_vessel_with_a_short_spur() -> None:
    """A Y of three tubes gives three candidates; a 10 um spur on the trunk is pruned and does not cut it."""
    junction = (100.0, 100.0, 50.0)
    image = solid_tubes(
        (50, 100, 100),
        [
            ((20, 100, 50), junction, 5.0, 180.0),
            (junction, (170, 30, 50), 5.0, 180.0),
            (junction, (170, 170, 50), 5.0, 180.0),
            ((60, 100, 50), (60, 100, 65), 4.0, 180.0),  # spur: 15 um up from the trunk's axis
        ],
    )
    tube, direction = geometry.tubeness(image, SPACING)
    found = geometry.candidates(tube, direction, image, np.zeros(3), SPACING, 0.25 * tube[25, 50, 30])
    assert len(found) == 3
    trunk = [c for c in found if abs(c["axis"][0]) > 0.99]
    assert len(trunk) == 1 and 60.0 < trunk[0]["length_um"] < 90.0
    assert all(abs(c["point"][2] - 50.0) < 2.5 for c in found)  # nothing on the spur (one voxel is allowed)
    for branch in (c for c in found if c is not trunk[0]):
        assert abs(abs(branch["axis"][0]) - np.sqrt(0.5)) < 0.05 and branch["length_um"] > 80.0


def test_short_bright_z_blob_is_dropped() -> None:
    """A z-stretched blob 20 to 40 um long and brighter than any long piece is dropped because it is along z."""
    image = solid_tubes(
        (60, 50, 100), [((10, 40, 60), (190, 40, 60), 6.0, 180.0), ((150, 80, 40), (150, 80, 72), 4.0, 900.0)]
    )
    tube, direction = geometry.tubeness(image, SPACING)
    threshold = 0.25 * tube[30, 20, 20]
    found = geometry.candidates(tube, direction, image, np.zeros(3), SPACING, threshold)
    assert len(found) == 1 and not found[0]["along_z"]
    kept = geometry.candidates(tube, direction, image, np.zeros(3), SPACING, threshold, min_length_um=20.0)
    blob = [c for c in kept if c["along_z"]]
    assert len(blob) == 1 and 20.0 <= blob[0]["length_um"] < 40.0 and blob[0]["score"] > found[0]["score"]


def test_radius_ignores_a_bright_neighbour() -> None:
    """A fifteen times brighter tube 22 um away does not change the radius (median background of the ring)."""
    image = solid_tubes(
        (40, 50, 50), [((0, 40, 40), (98, 40, 40), 6.0, 180.0), ((0, 62, 40), (98, 62, 40), 6.0, 3000.0)]
    )
    assert geometry.radius(image, np.zeros(3), SPACING, [50.0, 40.0, 40.0], [1.0, 0.0, 0.0]) == pytest.approx(
        6.0 - SHARP_BIAS, abs=0.4
    )


def test_along_z_share_uses_25_degrees() -> None:
    """A path along a tube 15 degrees from z counts as along z; one 35 degrees from z does not."""
    steep, flat = np.tan(np.radians(15.0)), np.tan(np.radians(35.0))
    image = solid_tubes(
        (100, 50, 100),
        [
            ((40, 30, 10), (40 + 180 * steep, 30, 190), 5.0, 180.0),
            ((40, 70, 10), (40 + 180 * flat, 70, 190), 5.0, 180.0),
        ],
    )
    tube, _ = geometry.tubeness(image, SPACING)
    depth = geometry.body(tube, SPACING, 0.25 * tube[50, 15, 20 + int(45 * steep)])
    for y, tilt, low, high in ((30.0, steep, 0.9, 1.0), (70.0, flat, 0.0, 0.1)):
        waypoints = [[40 + 30 * tilt, y, 30.0], [40 + 170 * tilt, y, 170.0]]
        assert low <= geometry.path(image, depth, np.zeros(3), SPACING, waypoints)["along_z_share"] <= high


def test_frame_on_a_helix_matches_parallel_transport() -> None:
    """On a helix the frame's normal stays within 1 degree of a finely stepped parallel transport."""
    angle = np.linspace(0.0, 4 * np.pi, 4000)
    helix = np.stack([30 * np.cos(angle), 30 * np.sin(angle), 15 * angle], axis=1)
    positions, _, normals, _ = geometry._frame(helix, 1.5)
    fine = geometry._resample(helix, 0.01)
    tangents = np.gradient(fine, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    reference, worst, j = normals[0].copy(), 0.0, 1
    coarse_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))])
    fine_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    for i in range(1, len(fine)):
        reference -= (reference @ tangents[i]) * tangents[i]
        reference /= np.linalg.norm(reference)
        while j < len(positions) and fine_arc[i] >= coarse_arc[j] - 1e-9:
            worst = max(worst, float(np.degrees(np.arccos(np.clip(reference @ normals[j], -1.0, 1.0)))))
            j += 1
    assert worst < 1.0


def test_section_positions_and_plane_directions() -> None:
    """Cross-sections sit at the middles of count equal parts; the first plane and the first section axis lie along
    the frame's normal (y for a path along x), the second along the binormal (z)."""
    z, _, x = np.indices((40, 40, 60)).astype(float)
    ramp_x, ramp_z = (x * SPACING).astype(np.float32), (z * SPACING).astype(np.float32)
    path = np.array([[10.0, 40.0, 40.0], [90.0, 40.0, 40.0]])
    sections = geometry.cross_sections(ramp_x, np.zeros(3), SPACING, path, count=4, half_width_um=6.0, step_um=1.5)
    assert np.allclose(sections[:, 4, 4], [20.0, 40.0, 60.0, 80.0], atol=1.5)
    first, second = geometry.straighten(ramp_z, np.zeros(3), SPACING, path, half_width_um=6.0, step_um=1.5)
    assert np.allclose(first, 40.0) and np.allclose(second[:, 0], 40.0 + 1.5 * np.arange(-4, 5))
    planes = geometry.cross_sections(ramp_z, np.zeros(3), SPACING, path, count=1, half_width_um=6.0, step_um=1.5)[0]
    assert np.allclose(planes[:, 0], planes[0, 0]) and np.allclose(planes[0], 40.0 + 1.5 * np.arange(-4, 5))


def test_blob_touching_a_tube_does_not_cut_it() -> None:
    """A z-stretched blob 14, 10 or 6 um beside a tube along x: the tube stays one candidate, the blob is its own
    along_z candidate."""
    for gap in (14.0, 10.0, 6.0):
        blob_y = 60.0 + 6.0 + gap + 4.0
        image = solid_tubes(
            (90, 60, 100),
            [((0, 60, 90), (198, 60, 90), 6.0, 180.0), ((100, blob_y, 64), (100, blob_y, 176), 4.0, 180.0)],
        )
        tube, direction = geometry.tubeness(image, SPACING)
        found = geometry.candidates(tube, direction, image, np.zeros(3), SPACING, 0.25 * tube[45, 30, 20])
        assert len(found) == 2
        vessel, blob = found
        assert vessel["length_um"] > 180.0 and abs(vessel["axis"][0]) > 0.99 and not vessel["along_z"]
        assert blob["along_z"] and abs(blob["point"][1] - blob_y) < 3.0


def test_integer_image_reads_nan_outside() -> None:
    """With a uint16 image, samples outside the array are nan (not wrapped integers) and radius() stays nan."""
    image = np.rint(solid_tubes((20, 20, 40), [((0, 20, 20), (78, 20, 20), 5.0, 180.0)])).astype(np.uint16)
    assert np.isnan(geometry._sample(image, np.zeros(3), np.full(3, SPACING), np.array([[-50.0, 0.0, 0.0]]))[0])
    assert np.isnan(geometry.radius(image, np.zeros(3), SPACING, [-500.0, 20.0, 20.0], [1.0, 0.0, 0.0]))
    assert geometry.radius(image, np.zeros(3), SPACING, [40.0, 20.0, 20.0], [1.0, 0.0, 0.0]) == pytest.approx(
        5.0 - SHARP_BIAS, abs=0.4
    )


def test_even_width_rod_keeps_its_centre_line() -> None:
    """A rod exactly 4 voxels wide (which skimage's thinning deletes whole) still gives its centre line."""
    image = np.full((20, 20, 60), BACKGROUND, np.float32)
    image[8:12, 8:12, 5:55] = BRIGHT  # 4 x 4 voxels across, 50 voxels long
    found = geometry.candidates(image - BACKGROUND, np.zeros((*image.shape, 3)), image, np.zeros(3), SPACING, 90.0)
    assert len(found) == 1 and found[0]["length_um"] > 80.0
    assert np.abs(np.array(found[0]["point"])[1:] - 19.0).max() <= 1.0  # axis at y = z = 19 um, within half a voxel


def test_body_closing_is_round_in_um_with_anisotropic_voxels() -> None:
    """With 4 um voxels along z, the optional 9 um closing bridges a 16 um gap between wide rods along z as along y,
    but not a 44 um gap."""
    spacing = np.array([2.0, 2.0, 4.0])
    response = np.zeros((40, 60, 30), np.float32)
    response[5:10, 20:30, :] = 1.0  # rod A, 20 x 20 um across
    response[14:19, 20:30, :] = 1.0  # rod B, 16 um above A (z voxels 10 to 13 free)
    response[5:10, 38:48, :] = 1.0  # rod C, 16 um beside A (y voxels 30 to 37 free)
    response[30:35, 20:30, :] = 1.0  # rod D, 44 um above B
    depth = geometry.body(response, spacing, 0.5, closing_um=9.0)
    assert depth[11, 25, 15] > 0 and depth[7, 33, 15] > 0  # both 16 um gaps bridged
    assert depth[24, 25, 15] == 0  # the wide gap stays open
    assert geometry.body(response, spacing, 0.5, closing_um=0.0)[11, 25, 15] == 0
    beside = np.zeros((20, 50, 30), np.float32)
    beside[5:10, 20:30, 0:10] = beside[5:10, 20:30, 18:28] = 1.0  # two blocks 16 um apart along x
    assert geometry.body(beside, spacing, 0.5, closing_um=9.0)[7, 25, 14] > 0


def test_snap_stays_on_the_vessel_it_was_given() -> None:
    """Snap moves straight across to the axis (not along it), and a point at the tip of a short spur goes to the
    trunk, because spurs are pruned from the ridge."""
    junction = (100.0, 100.0, 50.0)
    image = solid_tubes(
        (50, 100, 100),
        [((20, 100, 50), junction, 5.0, 180.0), ((60, 100, 50), (60, 100, 65), 4.0, 180.0)],
    )
    tube, _ = geometry.tubeness(image, SPACING)
    depth = geometry.body(tube, SPACING, 0.25 * tube[25, 50, 20])
    across = geometry.snap(image, depth, np.zeros(3), SPACING, [40.0, 104.0, 50.0])
    assert across["moved_um"] < 4.5 and abs(across["point"][0] - 40.0) < 0.5
    tip = geometry.snap(image, depth, np.zeros(3), SPACING, [60.0, 100.0, 62.0], radius_um=15.0)
    assert abs(tip["point"][2] - 50.0) < 5.0  # on the trunk (its line bends 2 voxels towards the spur), not at z 60


def test_measure_line_of_a_given_line(volume: tuple) -> None:
    """A fixed straight line along the straight tube is measured as given (not re-routed): its own points, radius,
    length, tortuosity 1; a line from the tube out into the background leaves the body; bad lines raise."""
    image, _, _, depth = volume
    line = centre_lines()["straight"]
    points = line[200:1801:100]
    result = geometry.measure_line(image, depth, ORIGIN, SPACING, points)
    assert result["length_um"] == pytest.approx(np.linalg.norm(points[-1] - points[0]))
    assert result["tortuosity"] == pytest.approx(1.0)
    assert result["radius_valid"].all() and np.all(np.abs(result["radius_um"] - STRAIGHT_RADIUS + SHARP_BIAS) < 0.4)
    assert result["in_body_share"] == pytest.approx(1.0) and result["along_z_share"] == 0.0
    outward = np.linspace(line[1000], line[1000] + np.array([0.0, 0.0, 60.0]), 13)  # 60 um straight up along z
    result = geometry.measure_line(image, depth, ORIGIN, SPACING, outward)
    assert result["in_body"][0] and not result["in_body"][-1] and result["along_z_share"] == 1.0
    assert result["z_angle_deg"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="finite"):
        geometry.measure_line(image, depth, ORIGIN, SPACING, [[0.0, 0.0, 0.0], [np.nan, 1.0, 1.0]])
    with pytest.raises(ValueError, match="zero length"):
        geometry.measure_line(image, depth, ORIGIN, SPACING, [line[5], line[5]])


def imaged_vessel(kind: str, radius: float, direction: tuple[float, float, float]) -> np.ndarray:
    """A vessel as the microscope and prepare see it: a solid tube or a wall 3 um thick around a lumen at 30 %, on
    the image's voxel grid (2.571 x 2.571 x 6 um, 3 x 3 x 3 sub-samples per voxel), blurred by 2 um in x and y and
    6 um in z, with noise, resampled linearly to 3 um voxels; through the centre of a 180 um box, origin 0.

    Args:
        kind: "solid" or "hollow".
        radius: Outer radius in um, wall included.
        direction: Axis direction (x, y, z).

    Returns:
        float32 (z, y, x) image at 3 um.
    """
    native, side = np.array([2.571, 2.571, 6.0]), 180.0
    axis = np.array(direction, float) / np.linalg.norm(direction)
    z, y, x = np.indices((np.floor(side / native).astype(int) + 1)[::-1], dtype=np.float64)
    value = np.zeros(x.shape)
    for oz, oy, ox in itertools.product((np.arange(3) - 1) / 3, repeat=3):
        p = np.stack([(x + ox) * native[0], (y + oy) * native[1], (z + oz) * native[2]], -1) - side / 2
        d = np.linalg.norm(p - (p @ axis)[..., None] * axis, axis=-1)
        value += (d <= radius) * (1.0 if kind == "solid" else np.where(d >= radius - 3.0, 1.0, 0.3)) / 27
    image = 30.0 + 250.0 * ndimage.gaussian_filter(value, (6.0 / native[2], 2.0 / native[1], 2.0 / native[0]))
    image += np.random.default_rng(0).normal(0.0, 8.0, image.shape)
    grid = np.meshgrid(*(np.arange(61) * 3.0 / native[k] for k in (2, 1, 0)), indexing="ij")
    return ndimage.map_coordinates(image, grid, order=1, mode="nearest").astype(np.float32)


def traced_radius(image: np.ndarray, direction: tuple[float, float, float]) -> dict:
    """Trace a vessel through the box centre the way the tool does (tube filter, body, path between two axis points).

    Args:
        image: Image from imaged_vessel.
        direction: Its axis direction.

    Returns:
        measure_line keys for the points of the path within 30 um of the centre.
    """
    axis = np.array(direction, float) / np.linalg.norm(direction)
    tube, _ = geometry.tubeness(image, 3.0)
    depth = geometry.body(tube, 3.0, 0.25 * float(tube.max()))
    centre = np.full(3, 90.0)
    ends = [centre + sign * 50.0 * axis for sign in (-1, 1)]  # on the axis: snap is tested elsewhere
    points = geometry.path(image, depth, np.zeros(3), 3.0, ends)["points"]
    return geometry.measure_line(image, depth, np.zeros(3), 3.0, points[np.linalg.norm(points - centre, axis=1) <= 30])


@pytest.mark.parametrize(
    ("kind", "radius", "direction"),
    [
        ("solid", 6.0, (1, 0, 0)),
        ("hollow", 6.0, (0, 0, 1)),
        ("solid", 6.0, (1, 0, 1)),
        ("hollow", 12.0, (1, 0, 0)),
        ("hollow", 12.0, (1, 1, 0)),
        ("hollow", 25.0, (1, 0, 1)),
    ],
)
def test_radius_is_the_outer_radius_of_an_imaged_vessel(kind: str, radius: float, direction: tuple) -> None:
    """Solid and wall-stained vessels from 6 to 25 um, along x, z, a diagonal and 45 degrees to z: the traced radius
    is the outer radius within 15 % or 1.5 um, and flagged as resolved."""
    result = traced_radius(imaged_vessel(kind, radius, direction), direction)
    assert abs(np.median(result["radius_um"]) - radius) <= max(0.15 * radius, 1.5)
    assert result["radius_valid"].all() and result["radius_resolved"].all()


def test_radius_of_a_thin_vessel_is_an_upper_bound() -> None:
    """A vessel of radius 2 um cannot be resolved through the blur: its radius reads below 4.5 um and is flagged
    as an upper bound."""
    result = traced_radius(imaged_vessel("solid", 2.0, (1, 0, 0)), (1, 0, 0))
    values = result["radius_um"]
    assert np.median(values) < 4.5 and not result["radius_resolved"][values < geometry.RESOLVED_UM].any()
    assert result["radius_resolved"].mean() < 0.5


def test_a_local_failure_does_not_make_the_radius_jump() -> None:
    """A bright speck inside a wall-stained vessel spoils the own measurement of the points beside it (the edge is
    found at the speck), but the reported radius stays within 15 % of the truth all along (running median)."""
    z, y, x = np.indices((50, 50, 100))
    distance = np.hypot((y - 25) * SPACING, (z - 25) * SPACING)  # axis along x at y = z = 50 um, outer radius 16
    value = np.where(distance <= 16.0, np.where(distance >= 13.0, 1.0, 0.3), 0.0)
    speck = np.hypot(np.hypot((x - 50) * SPACING, (y - 25) * SPACING - 3.0), (z - 25) * SPACING) <= 3.0
    value = np.where(speck, 10.0, value)  # ten times the wall, 3 um off the axis towards +y, at x = 100 um
    noise = np.random.default_rng(3).normal(0.0, 3.0, value.shape)
    image = (BACKGROUND + ndimage.gaussian_filter(value * 180.0, 1.0) + noise).astype(np.float32)
    tube, _ = geometry.tubeness(image, SPACING)
    depth = geometry.body(tube, SPACING, 0.15 * tube.max())
    points = np.stack([np.arange(36.0, 165.0, 8.0), np.full(17, 50.0), np.full(17, 50.0)], axis=1)
    result = geometry.measure_line(image, depth, np.zeros(3), SPACING, points)
    beside = np.abs(points[:, 0] - 100.0) <= 4.0
    assert np.nanmin(result["radius_point_um"][beside]) < 0.8 * 16.0  # the speck does spoil those points
    assert np.all(np.abs(result["radius_um"] - 16.0) <= 0.15 * 16.0)
    own, arc = result["radius_point_um"], points[:, 0] - points[0, 0]  # the spread is the IQR of the own values
    for i in range(len(points)):
        window = own[(np.abs(arc - arc[i]) <= geometry.RADIUS_WINDOW_UM / 2) & np.isfinite(own)]
        assert result["radius_spread_um"][i] == pytest.approx(np.subtract(*np.percentile(window, [75, 25])))


def imaged_scene(
    side: tuple[float, float, float],
    tubes: list[tuple],
    blobs: tuple = (),
    blur_xy: float = 2.0,
    noise: float = 8.0,
) -> np.ndarray:
    """Vessels (capsules) and blobs imaged like the data (see imaged_vessel), origin 0, 3 um voxels.

    Args:
        side: Box size (x, y, z) in um.
        tubes: (start (x, y, z), end, outer radius, lumen level[, brightness]) per vessel: lumen None for a solid
            tube, else the level of the lumen inside a wall 3 um thick (0: dark, as SMA shows it); brightness scales
            the whole vessel (default 1).
        blobs: (centre, semi-axes (x, y, z), level) per ellipsoid.
        blur_xy: Blur sigma in x and y in um (z: 6 um).
        noise: Noise sigma in counts (background 30, wall 250).

    Returns:
        float32 (z, y, x) image at 3 um.
    """
    native = np.array([2.571, 2.571, 6.0])
    z, y, x = np.indices((np.floor(np.array(side) / native).astype(int) + 1)[::-1], dtype=np.float64)
    value = np.zeros(x.shape)
    for oz, oy, ox in itertools.product((np.arange(3) - 1) / 3, repeat=3):
        p = np.stack([(x + ox) * native[0], (y + oy) * native[1], (z + oz) * native[2]], -1)
        here = np.zeros(x.shape)
        for start, end, radius, lumen, *brightness in tubes:
            a, b = np.array(start, float), np.array(end, float)
            t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0.0, 1.0)
            d = np.linalg.norm(p - (a + t[..., None] * (b - a)), axis=-1)
            level = np.ones(d.shape) if lumen is None else np.where(d >= radius - 3.0, 1.0, lumen)
            here = np.maximum(here, (d <= radius) * level * (brightness[0] if brightness else 1.0))
        for centre, axes, level in blobs:
            here = np.maximum(here, ((((p - np.array(centre)) / np.array(axes)) ** 2).sum(-1) <= 1) * level)
        value += here / 27
    image = 30.0 + 250.0 * ndimage.gaussian_filter(value, (6.0 / native[2], blur_xy / native[1], blur_xy / native[0]))
    image += np.random.default_rng(0).normal(0.0, noise, image.shape)
    n = np.floor(np.array(side) / 3.0).astype(int) + 1
    grid = np.meshgrid(*(np.arange(n[k]) * 3.0 / native[k] for k in (2, 1, 0)), indexing="ij")
    return ndimage.map_coordinates(image, grid, order=1, mode="nearest").astype(np.float32)


def prepared(image: np.ndarray, fraction: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Tube filter and body of a synthetic image (threshold: a fraction of the largest response; one scene per box).

    Args:
        image: Image at 3 um, origin 0.
        fraction: Threshold as a share of the largest response.

    Returns:
        (tube, direction, depth, threshold).
    """
    tube, direction = geometry.tubeness(image, 3.0)
    threshold = fraction * float(tube.max())
    return tube, direction, geometry.body(tube, 3.0, threshold, image=image), threshold


def off_axis(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Distance of points from the infinite line through start and end.

    Args:
        points: (n, 3) or (3,) points.
        start: A point of the line.
        end: Another point of the line.

    Returns:
        (n,) distances in um.
    """
    unit = (np.array(end, float) - start) / np.linalg.norm(np.array(end, float) - start)
    offset = np.atleast_2d(points) - start
    return np.linalg.norm(offset - (offset @ unit)[:, None] * unit, axis=1)


@pytest.mark.parametrize(
    ("radius", "direction"),
    [(20.0, (1, 0, 0)), (30.0, (1, 0, 0)), (20.0, (1, 1, 0)), (30.0, (1, 1, 0)), (30.0, (2, 0, 1))],
)
def test_dark_lumen_vessel_has_one_body_on_its_axis(radius: float, direction: tuple) -> None:
    """A wide vessel stained only in its wall, lumen as dark as the background, along x, along x = y and tilted: the
    z blur leaves the filter two crescents, but the body fills the lumen, so the path runs on the axis, snap from
    inside the lumen goes to the axis, there is one candidate on the axis and the radius is the outer radius."""
    axis = np.array(direction, float) / np.linalg.norm(direction)
    centre = np.full(3, 100.0)
    start, end = centre - 400 * axis, centre + 400 * axis
    image = imaged_scene((200.0, 200.0, 200.0), [(start, end, radius, 0.0)])
    tube, direction_field, depth, threshold = prepared(image)
    result = geometry.path(image, depth, np.zeros(3), 3.0, [centre - 50 * axis, centre + 50 * axis])
    assert off_axis(result["points"], start, end).max() < 3.0 and result["in_body_share"] == 1.0
    assert abs(np.median(result["radius_um"]) - radius) <= 0.15 * radius
    across = np.cross(axis, [0.0, 0.0, 1.0])
    snapped = geometry.snap(
        image, depth, np.zeros(3), 3.0, centre + 0.6 * radius * across / np.linalg.norm(across), 25.0
    )
    assert off_axis(snapped["point"], start, end)[0] < 2.0
    found = geometry.candidates(tube, direction_field, image, np.zeros(3), 3.0, threshold, depth=depth)
    near = [c for c in found if off_axis(c["point"], start, end)[0] < radius]
    assert len(near) == 1 and off_axis(near[0]["point"], start, end)[0] < 3.0


@pytest.mark.parametrize("gap", [4.0, 8.0, 12.0])
def test_neighbouring_tubes_keep_two_bodies(gap: float) -> None:
    """Two parallel tubes of radius 8 with 4, 8 or 12 um between their walls: two candidates, snap stays on each,
    and the gap between them is outside the body."""
    ya, yb = 90.0 - (8.0 + gap / 2), 90.0 + (8.0 + gap / 2)
    image = imaged_scene(
        (200.0, 180.0, 120.0), [((0, ya, 60), (200, ya, 60), 8.0, None), ((0, yb, 60), (200, yb, 60), 8.0, None)]
    )
    tube, direction, depth, threshold = prepared(image)
    found = geometry.candidates(tube, direction, image, np.zeros(3), 3.0, threshold, depth=depth)
    assert sorted(round(c["point"][1] / 10) for c in found) == [round(ya / 10), round(yb / 10)]
    for y in (ya, yb):
        assert abs(geometry.snap(image, depth, np.zeros(3), 3.0, [100.0, y + 3.0, 60.0])["point"][1] - y) < 1.0
    assert np.all(depth[20, 30, 10:57] == 0)  # the voxels on the middle line of the gap, at x 30 to 168 um
    try:  # a line along the gap is outside the body all along (it may also have no radius at all)
        along = geometry.measure_line(image, depth, np.zeros(3), 3.0, [[40.0, 90.0, 60.0], [160.0, 90.0, 60.0]])
        assert along["in_body_share"] == 0.0 and along["longest_gap_um"] == pytest.approx(120.0)
    except ValueError as error:
        assert "no measurable tube" in str(error)


@pytest.mark.parametrize(("radius", "gap"), [(5.0, 10.0), (5.0, 20.0), (10.0, 14.0), (10.0, 20.0)])
def test_gap_between_collinear_pieces_is_reported(radius: float, gap: float) -> None:
    """Two pieces on one line with a gap of 10 to 20 um between their ends: the path across reports the gap's length
    and place from the body sampled every 2 um (the 8 um point step alone could miss it)."""
    first = ((0, 60, 60), (100 - gap / 2 - radius, 60, 60), radius, None)  # capsules: the end cap reaches the radius
    second = ((100 + gap / 2 + radius, 60, 60), (200, 60, 60), radius, None)
    image = imaged_scene((200.0, 120.0, 120.0), [first, second])
    _, _, depth, _ = prepared(image)
    result = geometry.path(image, depth, np.zeros(3), 3.0, [[30.0, 60.0, 60.0], [170.0, 60.0, 60.0]])
    assert result["longest_gap_um"] == pytest.approx(gap, abs=5.0)
    assert abs(result["gap_at"][0] - 100.0) < 4.0
    assert result["in_body_share"] == pytest.approx(1 - result["longest_gap_um"] / result["length_um"], abs=0.02)


def test_chain_of_z_blobs_is_not_a_vessel() -> None:
    """Four blur blobs (semi-axes 3, 3, 25 um) stacked along z 5 um apart with 6 um side steps no longer give one
    long vessel candidate (it was one 194 um candidate, not along_z); a chain joined by dim necks is flagged as
    beaded and along_z, while a vessel along z of the same length is neither."""
    blobs = [((60 + 6 * k, 60, 40 + 55 * k), (3, 3, 25), 1.0) for k in range(4)]
    image = imaged_scene((160.0, 120.0, 300.0), [], blobs)
    tube, direction, depth, threshold = prepared(image)
    found = geometry.candidates(tube, direction, image, np.zeros(3), 3.0, threshold, depth=depth)
    assert all(c["along_z"] or c["length_um"] < 80.0 for c in found)
    beads = [((60, 60, 40 + 55 * k), (3, 3, 25), 1.0) for k in range(5)]
    beads += [((60, 60, 67.5 + 55 * k), (2, 2, 8), 0.25) for k in range(4)]  # dim necks between the beads
    chain = imaged_scene((120.0, 120.0, 340.0), [], beads)
    rod = imaged_scene((120.0, 120.0, 340.0), [((60, 60, 20), (60, 60, 320), 4.0, None)])
    for image, beaded in ((chain, True), (rod, False)):
        tube = np.clip(image - 30.0, 0, None)  # the image itself as response: one connected body along z
        found = geometry.candidates(tube, np.zeros((*image.shape, 3)), image, np.zeros(3), 3.0, 30.0)
        longest = found[0]
        assert longest["length_um"] > 200.0 and longest["beaded"] is beaded and longest["along_z"] is beaded


def test_radius_definitions_spread_and_noise_floor() -> None:
    """On a soft edge (blur 5 um) the stored radius reads further out than half maximum, by an amount that pins
    EDGE_FRACTION; own values below 2 um are
    not measurements; the spread is small along a clean vessel."""
    image = imaged_scene((200.0, 120.0, 120.0), [((0, 60, 60), (200, 60, 60), 12.0, None)], blur_xy=5.0)
    _, _, depth, _ = prepared(image)
    result = geometry.measure_line(image, depth, np.zeros(3), 3.0, [[40.0, 60.0, 60.0], [160.0, 60.0, 60.0]])
    assert np.all(result["radius_um"] > result["radius_half_um"] + 1.5)
    # pins the fraction: an edge 5 um soft read at a quarter, less the shift for the data's 2 um blur, lands 1.1 um
    # out (0.2 would read 1.7, 0.1 3.0)
    assert 0.8 <= np.median(result["radius_um"]) - 12.0 <= 1.4
    assert abs(np.median(result["radius_half_um"]) - 12.0) < 1.5
    assert np.nanmax(result["radius_spread_um"]) < 1.0
    sharp = np.full((20, 20, 40), 30.0, np.float32)
    sharp[10, 10, :] = 2000.0  # a line one voxel wide, no blur: its edge minus the blur shift is under 2 um
    assert np.isnan(geometry.radius(sharp, np.zeros(3), 3.0, [60.0, 30.0, 30.0], [1.0, 0.0, 0.0]))
    thin = imaged_scene((160.0, 120.0, 120.0), [((0, 60, 60), (160, 60, 60), 2.0, None)])
    snapped = geometry.snap(thin, prepared(thin)[2], np.zeros(3), 3.0, [80.0, 61.0, 60.0])
    assert not snapped["radius_resolved"]


def test_running_median_follows_taper_and_step() -> None:
    """The 40 um running median follows a vessel that tapers from 6 to 18 um and one that steps from 6 to 18 um."""
    line = [(np.array([0.0, 60, 60]) + k * np.array([10.0, 0, 0])) for k in range(25)]
    tapered = [(line[k], line[k + 1], 6.0 + 12.0 * k / 23, None) for k in range(24)]
    stepped = [((0, 60, 60), (120, 60, 60), 6.0, None), ((120, 60, 60), (240, 60, 60), 18.0, None)]
    for tubes, truth in ((tapered, lambda x: 6.0 + 12.0 * x / 230), (stepped, lambda x: np.where(x < 120, 6.0, 18.0))):
        image = imaged_scene((240.0, 120.0, 120.0), tubes)
        _, _, depth, _ = prepared(image)
        points = np.stack([np.arange(30.0, 211.0, 8.0), np.full(23, 60.0), np.full(23, 60.0)], axis=1)
        result = geometry.measure_line(image, depth, np.zeros(3), 3.0, points)
        away = np.abs(points[:, 0] - 120.0) >= 30.0  # for the step: 30 um or more from it
        error = result["radius_um"][away] - truth(points[away, 0])
        assert np.all(np.abs(error) <= np.maximum(0.15 * truth(points[away, 0]), 1.5))


def test_radius_free_of_z_blur_at_any_tilt() -> None:
    """A vessel 30 degrees from z (z blur 6 um) is measured across in the direction free of z: within 1.5 um."""
    axis = np.array([np.sin(np.radians(30.0)), 0.0, np.cos(np.radians(30.0))])
    centre = np.full(3, 100.0)
    image = imaged_scene((200.0, 200.0, 200.0), [(centre - 300 * axis, centre + 300 * axis, 6.0, None)])
    _, _, depth, _ = prepared(image)
    result = geometry.measure_line(image, depth, np.zeros(3), 3.0, [centre - 40 * axis, centre + 40 * axis])
    assert abs(np.median(result["radius_um"]) - 6.0) <= 1.5


def test_lumen_area_limit() -> None:
    """A dark ring 120 um across (larger than any lumen, LUMEN_AREA_UM2) is not filled; a 60 um lumen is (above)."""
    image = imaged_scene((200.0, 180.0, 180.0), [((0, 90, 90), (200, 90, 90), 60.0, 0.0)])
    _, _, depth, _ = prepared(image)
    assert depth[30, 30, 33] == 0  # the middle of the ring at x = 100 um


def test_path_keeps_to_the_body_round_a_bend() -> None:
    """Between the free ends of a U-shaped vessel the path follows the U (about 100 um) rather than cutting 40 um
    across the background between its arms."""
    tubes = [
        ((20, 40, 60), (60, 40, 60), 6.0, None),
        ((60, 40, 60), (60, 80, 60), 6.0, None),
        ((60, 80, 60), (20, 80, 60), 6.0, None),
    ]
    image = imaged_scene((180.0, 120.0, 120.0), tubes)
    _, _, depth, _ = prepared(image)
    result = geometry.path(image, depth, np.zeros(3), 3.0, [[30.0, 40.0, 60.0], [30.0, 80.0, 60.0]])
    assert result["in_body_share"] > 0.95 and result["length_um"] > 80.0


def test_radius_uses_the_level_sectors_only() -> None:
    """Across a vessel along x, and one 50 degrees from z, the radius comes from the +-30 degree sectors around the
    direction free of z blur: within 0.4 um for radius 6 (wider sectors take in the 6 um z blur and read larger)."""
    centre = np.full(3, 100.0)
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([np.sin(np.radians(50.0)), 0.0, np.cos(np.radians(50.0))])):
        image = imaged_scene((200.0, 200.0, 200.0), [(centre - 300 * axis, centre + 300 * axis, 6.0, None)])
        _, _, depth, _ = prepared(image)
        result = geometry.measure_line(image, depth, np.zeros(3), 3.0, [centre - 40 * axis, centre + 40 * axis])
        assert abs(np.median(result["radius_um"]) - 6.0) <= 0.4


def test_faint_path_follows_a_dim_tube_past_a_bright_one() -> None:
    """A thin tube (radius 4, peak about a fifth of its neighbour's above background) 60 um beside a vessel of
    radius 6, with a dip, lies below the body threshold set by
    the bright vessel. In faint mode the waypoints move onto its ridge and the path follows it within 3 um, never
    towards the bright vessel; its own faint body gives in_body and gaps."""
    bend = [(0.0, 60.0, 60.0), (90.0, 60.0, 60.0), (120.0, 60.0, 78.0), (150.0, 60.0, 60.0), (240.0, 60.0, 60.0)]
    dim = [(a, b, 4.0, None, 0.4) for a, b in itertools.pairwise(bend)]
    image = imaged_scene((240.0, 150.0, 120.0), [*dim, ((0, 120, 60), (240, 120, 60), 6.0, None)])
    tube, _ = geometry.tubeness(image, 3.0)
    depth = geometry.body(tube, 3.0, float(np.percentile(tube, 99.5)), image=image)
    line = np.concatenate([np.linspace(a, b, 200) for a, b in itertools.pairwise(np.array(bend))])
    assert depth[20, 20, 40] == 0  # the dim tube is not in the body
    result = geometry.path(image, depth, np.zeros(3), 3.0, [[20.0, 66.0, 64.0], [220.0, 55.0, 57.0]], tube=tube)
    distance = cKDTree(line).query(result["points"])[0]
    assert distance.max() < 3.0
    assert np.all(np.abs(result["waypoints_used"][:, 1] - 60.0) < 3.0)
    assert result["in_body_share"] > 0.9 and result["tortuosity"] > 1.02  # it went down the dip


def test_faint_waypoint_floor_refuses_only_clicks_on_nothing() -> None:
    """The ridge floor catches a click on nothing (no response near it) and says so with its numbers; a click near a
    dim blob is not refused (a point test cannot tell a blob from a tube): the waypoint moves onto the blob."""
    blob = ((120.0, 60.0, 60.0), (4.0, 4.0, 12.0), 0.2)
    image = imaged_scene((240.0, 120.0, 120.0), [((20, 60, 60), (60, 60, 60), 4.0, None, 0.25)], [blob], noise=0.0)
    tube, _ = geometry.tubeness(image, 3.0)
    depth = np.zeros_like(tube)
    with pytest.raises(ValueError, match=r"waypoint 1 .* no ridge within 20.0 um stands out: .* \(needs 4.0\)"):
        geometry.path(image, depth, np.zeros(3), 3.0, [[30.0, 60.0, 60.0], [200.0, 60.0, 60.0]], tube=tube)
    result = geometry.path(image, depth, np.zeros(3), 3.0, [[30.0, 60.0, 60.0], [126.0, 66.0, 60.0]], tube=tube)
    assert np.linalg.norm(result["waypoints_used"][1] - np.array(blob[0])) < 6.0


def test_faint_candidates_find_a_dim_tube_beside_a_bright_one() -> None:
    """The dim tube of the faint-path test is no candidate at the block threshold; the faint pass adds it (flagged
    faint, on the tube) and adds nothing else, while the bright vessel stays an ordinary candidate."""
    bend = [(0.0, 60.0, 60.0), (90.0, 60.0, 60.0), (120.0, 60.0, 78.0), (150.0, 60.0, 60.0), (240.0, 60.0, 60.0)]
    dim = [(a, b, 4.0, None, 0.4) for a, b in itertools.pairwise(bend)]
    image = imaged_scene((240.0, 150.0, 120.0), [*dim, ((0, 120, 60), (240, 120, 60), 6.0, None)])
    tube, direction = geometry.tubeness(image, 3.0)
    threshold = float(np.percentile(tube, 99.5))
    line = np.concatenate([np.linspace(a, b, 200) for a, b in itertools.pairwise(np.array(bend))])
    ordinary = geometry.candidates(tube, direction, image, np.zeros(3), 3.0, threshold)
    assert [abs(c["point"][1] - 120.0) < 3.0 and not c["faint"] for c in ordinary] == [True]
    found = geometry.candidates(tube, direction, image, np.zeros(3), 3.0, threshold, faint=True)
    added = [c for c in found if c["faint"]]
    assert len(found) == len(ordinary) + len(added) and len(added) >= 1
    for c in added:
        assert cKDTree(line).query(np.array([c["point"], *c["ends"]]))[0].max() < 4.0 and c["length_um"] > 60.0
    # adopted as a segment: its own line measured on the faint tube's body along it lies inside that body, and an
    # ordinary candidate's line measured on the block body likewise
    for c in added:
        own = geometry.faint_body_along(tube, np.zeros(3), 3.0, c["line"])
        measured = geometry.measure_line(image, own, np.zeros(3), 3.0, c["line"])
        assert measured["in_body_share"] > 0.9 and np.all(np.isfinite(measured["radius_um"]))
    depth = geometry.body(tube, 3.0, threshold, image=image)
    measured = geometry.measure_line(image, depth, np.zeros(3), 3.0, ordinary[0]["line"])
    assert measured["in_body_share"] == 1.0


def test_cut_faint_path_measured_again_with_its_body() -> None:
    """A faint path cut in the middle and measured again with the body_depth it returned keeps, for the kept points,
    the same in_body flags and own radii (but at the new end), and the same running-median radius away from the
    cut."""
    bend = [(0.0, 60.0, 60.0), (90.0, 60.0, 60.0), (120.0, 60.0, 78.0), (150.0, 60.0, 60.0), (240.0, 60.0, 60.0)]
    dim = [(a, b, 4.0, None, 0.4) for a, b in itertools.pairwise(bend)]
    image = imaged_scene((240.0, 150.0, 120.0), [*dim, ((0, 120, 60), (240, 120, 60), 6.0, None)])
    tube, _ = geometry.tubeness(image, 3.0)
    depth = geometry.body(tube, 3.0, float(np.percentile(tube, 99.5)), image=image)
    whole = geometry.path(image, depth, np.zeros(3), 3.0, [[20.0, 66.0, 64.0], [220.0, 55.0, 57.0]], tube=tube)
    assert not np.array_equal(whole["body_depth"], depth)  # the faint tube's own body
    assert np.array_equal(
        whole["body_depth"], geometry.faint_body_along(tube, np.zeros(3), 3.0, whole["waypoints_used"])
    )
    keep = len(whole["points"]) // 2
    cut = geometry.measure_line(image, whole["body_depth"], np.zeros(3), 3.0, whole["points"][:keep])
    assert np.array_equal(cut["in_body"], whole["in_body"][:keep])
    # the new end point takes its direction from one side only, so its own radius may differ
    np.testing.assert_allclose(cut["radius_point_um"][:-1], whole["radius_point_um"][: keep - 1])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(whole["points"][:keep], axis=0), axis=1))])
    away = arc <= arc[-1] - geometry.RADIUS_WINDOW_UM / 2  # windows that do not reach the cut
    np.testing.assert_allclose(cut["radius_um"][away], whole["radius_um"][:keep][away])


def test_in_body_share_stays_between_0_and_1() -> None:
    """A line wholly outside the body, with steps whose sum rounds above the length, reports exactly 0 (not -0 %)."""
    image = imaged_scene((200.0, 120.0, 120.0), [((0, 60, 60), (200, 60, 60), 6.0, None)])
    _, _, depth, _ = prepared(image)
    points = np.stack([np.linspace(13.1, 187.3, 23), np.full(23, 60.0), np.full(23, 60.0)], axis=1)
    inside = geometry.measure_line(image, depth, np.zeros(3), 3.0, points)
    assert inside["in_body_share"] == pytest.approx(1.0) and 0.0 <= inside["in_body_share"] <= 1.0
    outside = geometry.measure_line(image, np.zeros_like(depth), np.zeros(3), 3.0, points + [0.0, 0.1, 0.0])
    assert outside["in_body_share"] == 0.0 and outside["longest_gap_um"] == pytest.approx(outside["length_um"])


def check_lines(found: list[dict]) -> None:
    """Every candidate's line has steps of at most LINE_STEP_UM, its ends are the line's first and last point, and
    every candidate named in "meets" passes within MEET_REACH_UM of that end.

    Args:
        found: Candidates as returned.
    """
    for c in found:
        line = np.array(c["line"])
        assert np.linalg.norm(np.diff(line, axis=0), axis=1).max() <= geometry.LINE_STEP_UM + 1e-9
        assert np.allclose(line[0], c["ends"][0]) and np.allclose(line[-1], c["ends"][1])
        for end, others in zip(c["ends"], c["meets"], strict=True):
            for j in others:
                assert cKDTree(np.array(found[j]["line"])).query(end)[0] < geometry.MEET_REACH_UM


def junction_end(c: dict, junction: tuple) -> int:
    """Which end (0 or 1) of a candidate lies nearer the junction.

    Args:
        c: A candidate.
        junction: (x, y, z) in um.
    """
    return int(np.argmin([np.linalg.norm(np.array(e) - junction) for e in c["ends"]]))


def test_candidates_carry_lines_and_what_they_meet() -> None:
    """A T whose stem is longer than its bar: the stem (first in the list) meets the bar (second) at its junction end,
    the bar's ends meet nothing. A Y of three equal tubes: each junction end names the two others. A Y whose third
    branch is thinner: the two thick arms are one candidate through the junction, which the thin branch's end names
    although the fin removal stops its skeleton short of the junction. With that branch dim and dropped by the
    short-piece rule, the one candidate left names nothing."""
    junction = (100.0, 100.0, 50.0)
    tee = solid_tubes(
        (50, 100, 100), [((65, 100, 50), (135, 100, 50), 5.0, 180.0), (junction, (100, 190, 50), 5.0, 180.0)]
    )
    tube, direction = geometry.tubeness(tee, 2.0)
    found = geometry.candidates(tube, direction, tee, np.zeros(3), 2.0, 0.25 * tube[25, 50, 30])
    check_lines(found)
    assert [abs(c["axis"][1]) > 0.99 for c in found] == [True, False]  # the stem first, then the bar
    stem_end = junction_end(found[0], junction)
    assert found[0]["meets"][stem_end] == [1] and found[0]["meets"][1 - stem_end] == []
    assert found[1]["meets"] == [[], []]
    arms = [((20, 100, 50), junction, 5.0, 180.0), (junction, (160, 30, 50), 5.0, 180.0)]
    image = solid_tubes((50, 100, 100), [*arms, (junction, (160, 160, 50), 5.0, 180.0)])
    tube, direction = geometry.tubeness(image, 2.0)
    found = geometry.candidates(tube, direction, image, np.zeros(3), 2.0, 0.15 * tube[25, 50, 30])
    check_lines(found)
    assert len(found) == 3
    for i, c in enumerate(found):
        assert c["meets"][junction_end(c, junction)] == [j for j in range(3) if j != i]
        assert c["meets"][1 - junction_end(c, junction)] == []
    for third, min_length, count in (
        ((junction, (160, 160, 50), 4.0, 180.0), 40.0, 2),
        ((junction, (150, 150, 50), 4.0, 90.0), 80.0, 1),
    ):
        image = solid_tubes((50, 100, 100), [*arms, third])
        tube, direction = geometry.tubeness(image, 2.0)
        found = geometry.candidates(
            tube, direction, image, np.zeros(3), 2.0, 0.15 * tube[25, 50, 30], min_length_um=min_length
        )
        check_lines(found)
        assert len(found) == count and found[0]["meets"] == [[], []]  # the two thick arms, through the junction
        if count == 2:
            assert found[1]["meets"][junction_end(found[1], junction)] == [0]
            assert found[1]["meets"][1 - junction_end(found[1], junction)] == []


@pytest.mark.parametrize("radius", [3.0, 5.0, 10.0, 20.0, 40.0])
def test_radius_rule_pinned_on_imaged_tubes(radius: float) -> None:
    """The outer radius (EDGE_FRACTION, centred smaller side) of tubes imaged like the data, horizontal and 45
    degrees to z (median of three points along the tube): solid ones from 1 um under to 0.6 um over, wall-stained
    ones (dark lumen) from 0.7 um under to 2 um over (the blurred wall reads wide); from radius 5 up, a solid one
    measured 2 or 4 um off its axis within 1 um (the plain smaller side would lose the offset); a solid one up to
    radius 10 beside a parallel tube 4 um away wall to wall within 1.5 um (the mean of the sides reads 5 to 6.5 um
    wide there)."""

    def read(image: np.ndarray, centre: np.ndarray, axis: np.ndarray, shift: np.ndarray) -> float:
        """Median radius at three points along the axis, each moved by shift."""
        points = [centre + k * axis + shift for k in (-20.0, 0.0, 20.0)]
        return float(
            np.median([geometry._profile(image, np.zeros(3), np.full(3, 3.0), p, axis, True)[0] for p in points])
        )

    centre = np.full(3, 120.0)
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]) / np.sqrt(2)):
        level = np.cross(axis, [0.0, 0.0, 1.0]) / np.linalg.norm(np.cross(axis, [0.0, 0.0, 1.0]))
        ends = (centre - 400 * axis, centre + 400 * axis)
        for lumen, low, high in ((None, -1.0, 0.6), (0.0, -0.7, 2.0)):
            image = imaged_scene((240.0, 240.0, 240.0), [(*ends, radius, lumen)])
            assert low <= read(image, centre, axis, np.zeros(3)) - radius <= high, (lumen, axis)
            if lumen is None and radius >= 5.0:
                for off in (2.0, 4.0):
                    assert abs(read(image, centre, axis, off * level) - radius) <= 1.0, (off, axis)
        if radius <= 10.0:
            beside = centre + (2 * radius + 4.0) * level
            image = imaged_scene(
                (240.0, 240.0, 240.0), [(*ends, radius, None), (beside - 400 * axis, beside + 400 * axis, radius, None)]
            )
            assert abs(read(image, centre, axis, np.zeros(3)) - radius) <= 1.5, axis


def test_straightened_planes_turn_smoothly_through_a_kink() -> None:
    """At a 90 degree hook the frame of the straightened planes turns over a third of the half width, not within one
    step: the sample positions of neighbouring columns stay within 3.5 steps of each other in every row (an abrupt
    frame gives jumps of about the whole half width there, seen as vertical streaks), and the planes still hold the
    tube on their middle row away from the hook."""
    corner = np.array([120.0, 100.0, 60.0])
    pts = np.array([[20.0, 100.0, 60.0], corner, [120.0, 180.0, 60.0]])
    image = imaged_scene(
        (200.0, 200.0, 120.0),
        [(pts[0], pts[1], 5.0, None), (pts[1], pts[2], 5.0, None)],
    )
    line = np.concatenate([np.linspace(pts[0], pts[1], 34)[:-1], np.linspace(pts[1], pts[2], 27)])
    x, _, normal, binormal = geometry._frame(line, 1.5, 30.0 / 3)
    offsets = np.arange(-20, 21) * 1.5
    for e in (normal, binormal):
        positions = x[None] + offsets[:, None, None] * e[None]
        assert np.linalg.norm(np.diff(positions, axis=1), axis=2).max() <= 3.5 * 1.5
    planes = geometry.straighten(image, np.zeros(3), 3.0, line)
    expected = [
        geometry._sample(
            image,
            np.zeros(3),
            np.full(3, 3.0),
            x[None] + offsets[:, None, None] * e[None],
        )
        for e in (normal, binormal)
    ]
    for plane, sampled in zip(planes, expected, strict=True):  # straighten samples along exactly this smooth frame
        np.testing.assert_allclose(plane, sampled, rtol=1e-5)
        away = np.linalg.norm(x - corner, axis=1) > 30.0
        assert np.mean(np.abs(np.argmax(plane[:, away], axis=0) - 20) <= 2) > 0.95  # the tube on the middle row
