"""Tests for scripts.viewer_core.pick_segment: exact tube entry, the closest-axis fallback and napari agreement."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.viewer_core import pick_segment


def test_off_plane_tube_is_picked_from_another_depth() -> None:
    """A line along z through a tube at z = 100 is picked from an origin at z = 0 (the 2D view draws all depths)."""
    start = np.array([[0.0, 0.0, 100.0]])
    end = np.array([[10.0, 0.0, 100.0]])
    radius = np.array([1.0])
    origin = np.array([5.0, 0.0, 0.0])
    direction = np.array([0.0, 0.0, 1.0])
    assert pick_segment(start, end, radius, origin, direction, 0.5) == 0


def test_line_enters_the_nearest_tube_first() -> None:
    """The tube entered first along the line wins, also when the origin lies between the two tubes."""
    start = np.array([[0.0, 0.0, 100.0], [0.0, 0.0, 200.0]])
    end = np.array([[10.0, 0.0, 100.0], [10.0, 0.0, 200.0]])
    radius = np.ones(2)
    direction = np.array([0.0, 0.0, 1.0])
    assert pick_segment(start, end, radius, np.array([5.0, 0.0, 0.0]), direction, 0.5) == 0
    # The line is infinite: the tube entered first along the direction wins, here the one behind the origin
    # (negative t); a 3D view's ray (ahead=True) only looks forward from its origin, so it finds the other one.
    assert pick_segment(start, end, radius, np.array([5.0, 0.0, 150.0]), direction, 0.5) == 0
    assert pick_segment(start, end, radius, np.array([5.0, 0.0, 150.0]), direction, 0.5, ahead=True) == 1
    assert pick_segment(start, end, radius, np.array([5.0, 0.0, 250.0]), direction, 0.5, ahead=True) is None
    beside = np.array([5.0, 1.3, 150.0])  # misses both walls: the closest-axis fallback, also only ahead
    assert pick_segment(start, end, radius, beside, direction, 0.5, ahead=True) == 1
    assert pick_segment(start, end, radius, beside, -direction, 0.5, ahead=True) == 0
    # With the depths swapped, the other tube is entered first along the same line.
    swapped = np.array([[0.0, 0.0, 200.0], [0.0, 0.0, 100.0]])
    swapped_end = swapped + np.array([10.0, 0.0, 0.0])
    assert pick_segment(swapped, swapped_end, radius, np.array([5.0, 0.0, 0.0]), direction, 0.5) == 1


def test_fallback_picks_a_near_miss_only_within_reach() -> None:
    """A line just outside a thin tube is picked through the fallback, and nothing is picked beyond reach."""
    start = np.array([[0.0, 0.0, 100.0]])
    end = np.array([[10.0, 0.0, 100.0]])
    radius = np.array([0.1])
    origin = np.array([5.0, 0.5, 0.0])
    direction = np.array([0.0, 0.0, 1.0])
    assert pick_segment(start, end, radius, origin, direction, 0.6) == 0
    assert pick_segment(start, end, radius, origin, direction, 0.3) is None


def test_zero_length_tube_and_empty_input_do_not_raise() -> None:
    """A zero-length tube is handled and an empty input picks nothing."""
    start = np.array([[1.0, 2.0, 3.0]])
    end = np.array([[1.0, 2.0, 3.0]])
    radius = np.array([1.0])
    origin = np.array([1.0, 2.0, 0.0])
    direction = np.array([0.0, 0.0, 1.0])
    assert pick_segment(start, end, radius, origin, direction, 0.5) == 0
    empty = np.empty((0, 3))
    assert pick_segment(empty, empty, np.empty(0), origin, direction, 0.5) is None


def test_matches_napari_picking_on_random_tubes_and_lines() -> None:
    """Random lines pick the same tube through NetFlowPanel.pick and pick_segment in 2D and in 3D (skipped where the
    napari viewer is not installed, as in the web group alone)."""
    pytest.importorskip("napari")
    from scripts.view_netflow_napari import NetFlowPanel

    rng = np.random.default_rng(20240607)
    start = rng.uniform(-50.0, 50.0, (30, 3))
    axis = rng.normal(size=(30, 3))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    end = start + axis * rng.uniform(1.0, 20.0, (30, 1))
    radius = rng.uniform(0.2, 2.0, 30)
    zoom = 2.0
    reach = 2.0 / zoom
    panel = SimpleNamespace(
        layers={"flow": SimpleNamespace(visible=True)},
        segments=np.arange(len(start)),
        start=start,
        end=end,
        radius=radius,
        viewer=SimpleNamespace(scene=SimpleNamespace(camera=SimpleNamespace(zoom=zoom))),
    )
    cases = (((1, 2), np.eye(3)[0]), ((0, 1, 2), None))
    for dims_displayed, line_direction in cases:
        for _ in range(12):
            origin = rng.uniform(-50.0, 50.0, 3)
            if line_direction is None:
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
            else:
                direction = line_direction
            event = SimpleNamespace(dims_displayed=dims_displayed, view_direction=direction, position=origin)
            expected = NetFlowPanel.pick(panel, event)
            picked = pick_segment(start, end, radius, origin, direction, reach)
            assert picked == expected
