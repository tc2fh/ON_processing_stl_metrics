"""Tests for scripts/netflow_to_greens.py: box clipping, vessels that lead back into the box, degenerate input,
and the real largest tree (conservation, no repeated inlets, file round trip).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import netflow
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from scripts.netflow_to_greens import (
    MAX_GRID_POINTS,
    MIN_FLOW,
    MIN_LENGTH,
    OUTFLOW_PO2,
    cut_box,
)

REAL_TREE = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
BOX = (np.full(3, -500.0), np.full(3, 500.0))  # box of the synthetic tests
SIZE = np.full(3, 1000.0)
TOLERANCE = 1e-5  # flow reproduction after the file round trip, relative to the largest flow (float32 solver)
SLOPE = np.array([0.01, 0.02, 0.03])  # pressure (mmHg) per um of the synthetic nodal pressure field


def solved(points: list[tuple], segments: list[tuple]) -> tuple[netflow.Network, netflow.FlowResult]:
    """Build a network (node i + 1 at points[i], segment k named 10 * (k + 1)) and a matching FlowResult.

    The input network has q = 0, hd = 0.4 and segtyp 5; the result's network carries the "solution": the given
    flows, hd = 0.3 + 0.01 * k and segtyp 4. Diameters are 10 + k um. Nodal pressures are linear in position.

    Args:
        points: Node coordinates (x, y, z) in um.
        segments: (start node index, end node index, flow in nl/min) per segment; all are flowing.

    Returns:
        The input network and its FlowResult.
    """
    ends = np.array([[a, b] for a, b, _ in segments])
    count = len(segments)
    degree = np.bincount(ends.ravel(), minlength=len(points))
    boundary = np.flatnonzero(degree == 1)
    network = netflow.Network(
        title="synthetic",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=0.0,
        maxl=100.0,
        nodsegm=int(degree.max()),
        segname=np.arange(1, count + 1) * 10,
        segtyp=np.full(count, 5),
        segnodname=ends + 1,
        diam=10.0 + np.arange(count),
        q=np.zeros(count),
        hd=np.full(count, 0.4),
        nodname=np.arange(1, len(points) + 1),
        cnode=np.array(points, dtype=float),
        bcnodname=boundary + 1,
        bctyp=np.full(len(boundary), 2),
        bcprfl=np.zeros(len(boundary)),
        bchd=np.full(len(boundary), 0.4),
    )
    nan = np.full(count, np.nan)
    result = netflow.FlowResult(
        network=dataclasses.replace(
            network,
            q=np.array([q for _, _, q in segments], dtype=float),
            hd=0.3 + 0.01 * np.arange(count),
            segtyp=np.full(count, 4),
        ),
        flowing=np.ones(count, dtype=bool),
        ista=ends[:, 0],
        iend=ends[:, 1],
        nodpress=np.array(points, dtype=float) @ SLOPE,
        segpress=nan,
        lseg=nan,
        cond=nan,
        tau=nan,
        velocity=nan,
        viscosity=nan,
        converged=True,
        iterations=1,
        warnings=[],
        log="",
    )
    return network, result


def net_flow(network: netflow.Network) -> dict[int, float]:
    """Return the net flow leaving each node through its segments, by node name (nl/min).

    Args:
        network: Any network with q set.

    Returns:
        Node name to the flow the node passes into its segments (positive at inflow nodes).
    """
    net = dict.fromkeys(network.nodname.tolist(), 0.0)
    for (a, b), q in zip(network.segnodname, network.q):
        net[int(a)] += q
        net[int(b)] -= q
    return net


def lengths(network: netflow.Network) -> np.ndarray:
    """Return the straight length of every segment of a network.

    Args:
        network: Any network.

    Returns:
        (nseg,) lengths in um.
    """
    at = {int(n): i for i, n in enumerate(network.nodname)}
    start = network.cnode[[at[int(n)] for n in network.segnodname[:, 0]]]
    end = network.cnode[[at[int(n)] for n in network.segnodname[:, 1]]]
    return np.linalg.norm(end - start, axis=1)


def check_cut(
    cut: netflow.Network, po2: np.ndarray, low: np.ndarray | None = None, inside: bool = True
) -> dict[int, float]:
    """Assert the invariants every cut network must have.

    Args:
        cut: The cut network.
        po2: Its boundary PO2.
        low: Box corner of a synthetic test, to check pressures against the synthetic linear field.
        inside: Whether all coordinates must lie in the box (no vessel kept whole outside it).

    Returns:
        The net flow per node name (see net_flow).
    """
    assert len(set(cut.nodname.tolist())) == len(cut.nodname)
    assert len(set(cut.segname.tolist())) == len(cut.segname)
    assert np.isfinite(cut.cnode).all() and (lengths(cut) > 0).all()
    if inside:
        assert (cut.cnode >= 0).all() and (cut.cnode <= cut.box).all()
    order = np.argsort(cut.nodname)
    degree = np.bincount(np.searchsorted(cut.nodname[order], cut.segnodname.ravel()), minlength=len(cut.nodname))
    assert cut.nodsegm == degree.max()
    assert set(cut.bcnodname.tolist()) == set(cut.nodname[order][degree == 1].tolist())
    net = net_flow(cut)
    tolerance = 1e-6 * np.abs(cut.q).max()
    assert all(v == pytest.approx(0, abs=tolerance) for n, v in net.items() if n not in cut.bcnodname)
    entering = np.array([net[int(n)] > 0 for n in cut.bcnodname])
    assert entering.any() and np.array_equal(po2 > OUTFLOW_PO2, entering)
    assert sum(net[int(n)] for n in cut.bcnodname) == pytest.approx(0, abs=tolerance)
    assert (cut.bctyp[entering] == 2).all()
    flow_type = cut.bctyp == 2
    assert cut.bcprfl[flow_type] == pytest.approx([net[int(n)] for n in cut.bcnodname[flow_type]])
    # exactly one pressure node in every connected part that has an outflow node
    at = np.searchsorted(cut.nodname[order], cut.segnodname)
    graph = csr_matrix((np.ones(len(at)), (at[:, 0], at[:, 1])), shape=(len(order),) * 2)
    part = connected_components(graph, directed=False)[1][np.searchsorted(cut.nodname[order], cut.bcnodname)]
    for p in np.unique(part[~entering]):
        assert (cut.bctyp[(part == p) & ~entering] == 0).sum() == 1
    assert (cut.bchd > 0).all() and (cut.bchd < 1).all()
    if low is not None:
        where = np.flatnonzero(np.isin(cut.nodname, cut.bcnodname[~flow_type]))
        assert sorted(cut.bcprfl[~flow_type]) == pytest.approx(sorted((cut.cnode[where] + low) @ SLOPE))
    return net


def test_y_junction_crossing_box() -> None:
    """A Y whose three arms leave the box: the junction stays, each arm gets a cut node on a face."""
    network, result = solved(
        [(0, 0, 0), (-2000, 0, 0), (2000, 1000, 0), (1500, -3000, 0)], [(1, 0, 10.0), (0, 2, 4.0), (0, 3, 6.0)]
    )
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0, max_length=33.0, lb=7.5)
    check_cut(cut, po2, BOX[0])
    assert cut.segname.tolist() == [10, 20, 30] and len(cut.nodname) == 4
    assert cut.nodname[0] == 1 and sorted(cut.nodname[1:]) == [5, 6, 7]  # junction keeps its name, cuts follow 4 + 1
    assert np.allclose(cut.cnode[0], [500, 500, 500])
    # boundary nodes in order: segment 10 start (inflow), segment 20 end (flow -4), segment 30 end (largest outflow)
    by_node = {int(n): (t, v, p, h) for n, t, v, p, h in zip(cut.bcnodname, cut.bctyp, cut.bcprfl, po2, cut.bchd)}
    assert by_node[5] == (2, pytest.approx(10.0), 40.0, pytest.approx(0.3))
    assert by_node[6] == (2, pytest.approx(-4.0), OUTFLOW_PO2, pytest.approx(0.31))
    assert by_node[7][0] == 0 and by_node[7][2:] == (OUTFLOW_PO2, pytest.approx(0.32))
    assert cut.grid == (10, 10, 10) and cut.maxl == 33.0 and cut.lb == 7.5 and cut.nodsegm == 3
    assert cut.box == (1000.0, 1000.0, 1000.0)
    # solution, not input: hd and segtyp from the result, diameters from the input network by segment row
    assert cut.hd.tolist() == pytest.approx([0.3, 0.31, 0.32]) and cut.segtyp.tolist() == [4, 4, 4]
    assert cut.diam.tolist() == [10.0, 11.0, 12.0] and cut.q.tolist() == [10.0, 4.0, 6.0]
    pos = {int(n): c for n, c in zip(cut.nodname, cut.cnode)}
    assert np.allclose(pos[6], [1000, 750, 500]) and np.allclose(pos[5], [0, 500, 500])
    assert pos[7][1] == pytest.approx(0.0)  # the arm toward -y leaves through the face y = -500
    assert lengths(cut)[1] == pytest.approx(np.linalg.norm([500, 250, 0]))


def test_segment_passing_straight_through_and_grid() -> None:
    """A segment with both ends outside becomes one piece with two new boundary nodes; grid rounds half up."""
    network, result = solved([(-1000, 0, 0), (1000, 0, 0)], [(0, 1, 3.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=250.0, inlet_po2=55.0)
    check_cut(cut, po2, BOX[0])
    assert cut.nodname.tolist() == [3, 4] and cut.segnodname.tolist() == [[3, 4]]
    assert np.allclose(cut.cnode, [[0, 500, 500], [1000, 500, 500]])
    assert cut.bctyp.tolist() == [2, 0] and cut.bcprfl[0] == pytest.approx(3.0) and po2.tolist() == [55.0, OUTFLOW_PO2]
    assert cut.grid == (4, 4, 4)
    cut, _ = cut_box(network, result, np.zeros(3), np.array([1240.0, 1260.0, 1250.0]), 100.0, 1.0)
    assert cut.grid == (12, 13, 13)  # 12.4, 12.6, 12.5 points


def test_reversed_flow_keeps_sign_convention() -> None:
    """A negative flow means blood moves from the end node to the start node, so the start side is the outflow."""
    network, result = solved([(-1000, 0, 0), (1000, 0, 0)], [(0, 1, -3.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=55.0)
    check_cut(cut, po2, BOX[0])
    assert cut.q.tolist() == [-3.0] and cut.bctyp.tolist() == [0, 2] and cut.bcprfl[1] == pytest.approx(3.0)
    assert po2.tolist() == [OUTFLOW_PO2, 55.0]


def test_zero_flow_segments_are_left_out() -> None:
    """Segments that are not flowing, or flowing with q == 0, are left out."""
    points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (200, 0, 0), (5000, 0, 0), (5100, 0, 0)]
    network, result = solved(points, [(4, 5, 2.0), (0, 1, 5.0), (1, 2, 5.0), (1, 3, 0.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert cut.segname.tolist() == [20, 30] and cut.nodname.tolist() == [1, 2, 3]  # 40 has q == 0
    result.flowing[0] = False  # a non-flowing segment before the kept ones must not shift their diameters
    cut, _ = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    assert cut.segname.tolist() == [20, 30] and cut.diam.tolist() == [11.0, 12.0]
    result.flowing[:] = False
    with pytest.raises(ValueError, match="the result has no flowing segment"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)


def test_segment_touching_only_a_corner_is_dropped() -> None:
    """A segment that meets the box in a single corner point is left out; alone it leaves nothing."""
    touching = [(400, 600, 500), (600, 400, 500)]
    network, result = solved([*touching, (0, 0, 0), (100, 0, 0)], [(0, 1, 1.0), (2, 3, 2.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert cut.segname.tolist() == [20]
    network, result = solved(touching, [(0, 1, 1.0)])
    with pytest.raises(ValueError, match="no flowing segment lies inside the box"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    with pytest.raises(ValueError, match="no flowing segment lies inside the box"):  # a box beside the network
        cut_box(network, result, np.full(3, 1000.0), np.full(3, 2000.0), 100.0, 40.0)


@pytest.mark.parametrize(
    ("junction_x", "clipped"),
    [(500.0, False), (499.9995, False), (499.998, True), (400.0, True)],
    ids=["on the face", "within MIN_LENGTH", "just beyond MIN_LENGTH", "well inside"],
)
def test_junction_near_a_face(junction_x: float, clipped: bool) -> None:
    """Outward branch of a junction at the face: a piece of at most MIN_LENGTH becomes a stub kept whole."""
    network, result = solved(
        [(0, 0, 0), (junction_x, 0, 0), (1500, 0, 0), (junction_x, 400, 0)], [(0, 1, 8.0), (1, 2, 5.0), (1, 3, 3.0)]
    )
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    net = check_cut(cut, po2, BOX[0], inside=clipped)
    assert cut.segname.tolist() == [10, 20, 30] and cut.nodname[:2].tolist() == [1, 2]
    assert sorted(net[int(n)] for n in cut.bcnodname) == pytest.approx([-5.0, -3.0, 8.0])
    assert po2.tolist().count(OUTFLOW_PO2) == 2  # the only inlet is the start of the network
    far = cut.cnode[cut.nodname == cut.segnodname[1, 1]][0]
    assert far[0] == pytest.approx(1000.0 if clipped else 2000.0)
    assert (5 in cut.nodname.tolist()) == clipped  # a clipped end gets a new node


def test_node_on_a_corner_and_segments_in_faces_and_edges() -> None:
    """Corner nodes, segments in a face and along an edge, and a body diagonal through two corners."""
    network, result = solved([(500, 500, 500), (0, 0, 0)], [(0, 1, 1.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert np.allclose(cut.cnode, [[1000, 1000, 1000], [500, 500, 500]])
    network, result = solved([(-100, 0, 500), (100, 0, 500)], [(0, 1, 1.0)])  # in the face z = 500
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert np.allclose(cut.cnode[:, 2], 1000.0) and cut.nodname.tolist() == [1, 2]
    network, result = solved([(-900, 500, 500), (900, 500, 500)], [(0, 1, 1.0)])  # along the edge y = z = 500
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert np.allclose(cut.cnode, [[0, 1000, 1000], [1000, 1000, 1000]])
    network, result = solved([(-900, -900, -900), (900, 900, 900)], [(0, 1, 1.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert np.allclose(cut.cnode, [[0, 0, 0], [1000, 1000, 1000]])
    assert lengths(cut)[0] == pytest.approx(1000 * np.sqrt(3))
    points = [(-900, 800, 0), (900, 800, 0), (-900, 0, 0), (900, 0, 0), (0, -900, -900), (0, 900, -900)]
    network, result = solved(points, [(0, 1, 1.0), (2, 3, 1.0), (4, 5, 1.0)])  # the first and last miss the box
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    assert cut.segname.tolist() == [20]
    network, result = solved([(0, 1000, 500), (1000, 0, 500)], [(0, 1, 1.0)])  # touches the edge x + y = 1000 only
    with pytest.raises(ValueError, match="no flowing segment lies inside the box"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)


def test_oblique_segment_through_two_faces_and_thin_box() -> None:
    """An oblique segment is cut on two faces; a thin box keeps pieces above MIN_LENGTH and drops shorter ones."""
    network, result = solved([(-900, -300, 0), (300, 900, 0)], [(0, 1, 2.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert np.allclose(cut.cnode, [[0, 600, 500], [400, 1000, 500]])
    network, result = solved([(0, 0, -5), (0, 0, 5)], [(0, 1, 2.0)])
    low, high = np.array([-5.0, -5.0, -0.005]), np.array([5.0, 5.0, 0.005])
    cut, po2 = cut_box(network, result, low, high, spacing=0.004, inlet_po2=40.0)
    assert lengths(cut)[0] == pytest.approx(0.01) and cut.grid == (2500, 2500, 3)
    with pytest.raises(ValueError, match="no flowing segment lies inside the box"):
        cut_box(network, result, low / 100, high / 100, spacing=5e-5, inlet_po2=40.0)  # 1e-4 um thick


def test_vessels_leading_back_into_the_box_are_kept_whole() -> None:
    """Blood that leaves the box and returns is not given inlet_po2 again; the loop outside is kept whole."""
    points = [(-1000, 0, 0), (0, 0, 0), (900, 0, 0), (900, 900, 0), (0, 200, 0), (-1500, 200, 0), (900, -500, 0)]
    segments = [(0, 1, 10.0), (1, 2, 10.0), (2, 3, 8.0), (3, 4, 8.0), (4, 5, 8.0), (2, 6, 2.0)]
    network, result = solved(points, segments)
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    net = check_cut(cut, po2, BOX[0], inside=False)
    assert cut.segname.tolist() == [10, 20, 30, 40, 50, 60]
    assert (po2 == 40.0).sum() == 1 and net[int(cut.bcnodname[po2 == 40.0][0])] == pytest.approx(10.0)
    pos = {int(n): c for n, c in zip(cut.nodname, cut.cnode)}
    assert np.allclose(pos[4], [1400, 1400, 500]) and np.allclose(pos[7], [1400, 0, 500])  # outside, whole, stub
    assert sorted(net[int(n)] for n in cut.bcnodname) == pytest.approx([-8.0, -2.0, 10.0])
    assert cut.nodsegm == 3 and sorted(cut.bcprfl[cut.bctyp == 2]) == pytest.approx([-2.0, 10.0])


def test_stub_into_a_face_junction_does_not_get_a_second_inlet() -> None:
    """Blood that left the box and returns to a junction on a face through a stub is not given inlet_po2."""
    points = [(0, 0, 0), (500, 0, 0), (1500, 0, 0), (0, 300, 0), (800, 300, 0)]
    for flip in (False, True):  # also with every segment reversed
        segments = [(0, 1, 5.0), (3, 4, 3.0), (4, 1, 3.0), (1, 2, 8.0)]
        network, result = solved(points, [(b, a, -q) if flip else (a, b, q) for a, b, q in segments])
        cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
        net = check_cut(cut, po2, BOX[0], inside=False)
        assert cut.segname.tolist() == [10, 20, 30, 40]
        assert sorted(net[int(n)] for n in cut.bcnodname) == pytest.approx([-8.0, 3.0, 5.0])
        assert inlets_were_in_box(network, result, cut, *BOX) == 0


def test_non_conserving_and_one_sided_parts_are_refused() -> None:
    """Input flows that are not conserved, and parts without inflow or outflow, raise a ValueError."""
    network, result = solved([(-100, 0, 0), (0, 0, 0), (100, 0, 0)], [(0, 1, 5.0), (2, 1, 3.0)])
    with pytest.raises(ValueError, match="flow is not conserved at node 2"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    network, result = solved([(-100, 0, 0), (0, 0, 0), (100, 0, 0)], [(0, 1, 5.0), (1, 2, 5.0 * (1 + 2e-4))])
    with pytest.raises(ValueError, match="flow is not conserved at node 2"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    network, result = solved([(-100, 0, 0), (0, 0, 0), (100, 0, 0)], [(0, 1, 5.0), (1, 2, 5.0 * (1 + 5e-5))])
    cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)  # float32 sized noise is fine
    points = [(0, 0, 0), (100, 0, 0), (0, 100, 0), (0, 300, 0), (100, 300, 0)]
    network, result = solved(points, [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (3, 4, 1.0)])  # loop plus a normal part
    with pytest.raises(ValueError, match="part with segment 10 has no inflow boundary node"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    points = [(-100, 0, 0), (100, 0, 0), (5000, 0, 0), (5100, 0, 0), (5200, 0, 0)]
    network, result = solved(points, [(0, 1, 5.0), (2, 3, 5.0), (3, 4, 3.0)])  # unbalanced node 4, far from the box
    assert cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)[0].segname.tolist() == [10]
    # one segment flowing in at a boundary node of the input that is not at the cut: all flow ends in a sink node
    network, result = solved([(-100, 0, 0), (100, 0, 0)], [(0, 1, 5.0)])
    network.bcnodname = network.bcnodname[:1]  # node 2 is no boundary node of the input but also not balanced
    with pytest.raises(ValueError, match="flow is not conserved at node 2"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)


def test_disconnected_parts_each_get_a_pressure_node_and_closed_loops_raise() -> None:
    """Every connected part gets one pressure node; a network without any inflow boundary node is refused."""
    points = [(-900, 0, 0), (900, 0, 0), (-900, 100, 0), (0, 100, 0), (900, 600, 0), (900, 100, 0)]
    network, result = solved(points, [(0, 1, 3.0), (2, 3, 5.0), (3, 4, 2.0), (3, 5, 3.0)])
    cut, po2 = cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    check_cut(cut, po2, BOX[0])
    assert (cut.bctyp == 0).sum() == 2 and (cut.bctyp == 2).sum() == 3
    triangle = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
    network, result = solved(triangle, [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)])
    with pytest.raises(ValueError, match="no inflow boundary node"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)


def test_clipped_points_stay_inside_the_box_despite_rounding() -> None:
    """Cut points computed as p0 + t * span are clamped to the box, whatever the rounding."""
    rng = np.random.default_rng(5)
    low = rng.uniform(-300, 0, 3)
    high = low + rng.uniform(300, 700, 3)
    checked = 0
    for _ in range(3000):
        centre = (low + high) / 2
        a = centre + rng.normal(0, 700, 3)
        b = centre + rng.normal(0, 700, 3)
        network, result = solved([tuple(a), tuple(b)], [(0, 1, 1.0)])
        try:
            cut, _ = cut_box(network, result, low, high, spacing=50.0, inlet_po2=40.0)
        except ValueError:
            continue
        checked += 1
        assert (cut.cnode >= 0).all() and (cut.cnode <= high - low).all()
    assert checked > 200


def test_minimum_length_and_flow_bounds() -> None:
    """A segment of at most MIN_LENGTH, or a kept flow below MIN_FLOW, is refused; far away tiny flows are fine."""
    network, result = solved([(-100, 0, 0), (0, 0, 0), (0, 0, 0), (100, 0, 0)], [(0, 1, 5.0), (1, 2, 5.0), (2, 3, 5.0)])
    with pytest.raises(ValueError, match="segment 20 is not longer than"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    network, result = solved([(0, 0, 0), (MIN_LENGTH * 0.99, 0, 0)], [(0, 1, 5.0)])  # alone: not kept at all
    with pytest.raises(ValueError, match="no flowing segment lies inside the box"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    points = [(-100, 0, 0), (100, 0, 0), (1e6, 0, 0), (1e6 + MIN_LENGTH / 2, 0, 0)]
    network, result = solved(points, [(0, 1, 1.0), (2, 3, 1.0)])  # a short segment far from the box is harmless
    assert cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)[0].segname.tolist() == [10]
    assert MIN_FLOW == 5e-7 and MIN_LENGTH == 1e-3
    network, result = solved([(-100, 0, 0), (100, 0, 0)], [(0, 1, 4.9e-7)])
    with pytest.raises(ValueError, match="segment 10 has a flow below"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)
    network, result = solved([(-100, 0, 0), (100, 0, 0)], [(0, 1, 5.1e-7)])
    assert len(cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)[0].segname) == 1
    network, result = solved([(-100, 0, 0), (100, 0, 0), (5000, 0, 0), (6000, 0, 0)], [(0, 1, 5.0), (2, 3, 1e-9)])
    assert cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)[0].segname.tolist() == [10]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda n, r: r.network.q.__setitem__(1, np.nan), "segment 20 has a non-finite flow"),
        (lambda n, r: r.network.hd.__setitem__(1, np.inf), "segment 20 has a non-finite hematocrit"),
        (lambda n, r: n.cnode.__setitem__((1, 1), np.nan), "segment 10 has a non-finite node coordinate"),
        (lambda n, r: n.cnode.__setitem__((2, 0), np.inf), "segment 20 has a non-finite node coordinate"),
        (lambda n, r: r.nodpress.__setitem__(2, np.nan), "segment 20 has a non-finite node pressure"),
    ],
    ids=["nan q", "inf hd", "nan coordinate", "inf coordinate", "nan pressure"],
)
def test_non_finite_values_are_refused(mutate, message: str) -> None:
    """A used node or segment with a non-finite value raises a ValueError naming the segment."""
    network, result = solved([(-100, 0, 0), (0, 0, 0), (100, 0, 0)], [(0, 1, 5.0), (1, 2, 5.0)])
    mutate(network, result)
    with pytest.raises(ValueError, match=message):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"low": np.array([0, 0, np.nan])}, "finite 3-vectors"),
        ({"high": np.array([500.0, 500.0, np.inf])}, "finite 3-vectors"),
        ({"low": np.zeros(2)}, "finite 3-vectors"),
        ({"high": np.array([500.0, -500.0, 500.0])}, "below high"),
        ({"high": np.array([500.0, 500.0, -500.0])}, "below high"),
        ({"spacing": 0.0}, "spacing must"),
        ({"spacing": np.inf}, "spacing must"),
        ({"spacing": np.nan}, "spacing must"),
        ({"inlet_po2": -1.0}, "inlet_po2"),
        ({"inlet_po2": np.nan}, "inlet_po2"),
        ({"inlet_po2": np.inf}, "inlet_po2"),
        ({"max_length": 0.0}, "max_length"),
        ({"max_length": np.inf}, "max_length"),
        ({"max_length": np.nan}, "max_length"),
        ({"lb": -1.0}, "lb must"),
        ({"lb": np.inf}, "lb must"),
        ({"lb": np.nan}, "lb must"),
        ({"high": np.array([500.0, 500.0, -499.0]), "spacing": 100.0}, "too short along z.*150"),
        ({"high": np.array([-499.0, 500.0, 500.0]), "spacing": 100.0}, "too short along x"),
        ({"high": np.array([500.0, 500.0, -360.0]), "spacing": 100.0}, "too short along z"),  # 1.4 points
        ({"spacing": 1.0}, "grid points, more than 2e\\+07"),
        ({"spacing": 3.0}, "3.69e\\+07 grid points"),
    ],
)
def test_invalid_arguments(changes: dict, message: str) -> None:
    """Invalid arguments raise a ValueError naming the problem; a zero lb and a 2-point axis are accepted."""
    network, result = solved([(0, 0, -400), (100, 0, -400)], [(0, 1, 5.0)])
    arguments = {"low": BOX[0], "high": BOX[1], "spacing": 100.0, "inlet_po2": 40.0, **changes}
    with pytest.raises(ValueError, match=message):
        cut_box(network, result, **arguments)
    cut, _ = cut_box(network, result, BOX[0], BOX[1], 100.0, 0.0, lb=0.0)
    assert cut.lb == 0.0
    cut, _ = cut_box(network, result, BOX[0], np.array([500.0, 500.0, -349.0]), 100.0, 0.0)
    assert cut.grid == (10, 10, 2)  # 1.51 points rounds to 2, the smallest allowed
    cut, _ = cut_box(network, result, BOX[0], BOX[1], 4.0, 0.0)  # 15.6 million points are accepted
    assert cut.grid == (250, 250, 250) and MAX_GRID_POINTS == 2e7


@pytest.mark.parametrize("what", ["segname", "segnodname", "nodname", "flowing", "ista", "iend"])
def test_result_must_belong_to_network(what: str) -> None:
    """A FlowResult that differs from the network in any identifying array is refused."""
    network, result = solved([(0, 0, 0), (100, 0, 0), (200, 0, 0)], [(0, 1, 5.0), (1, 2, 5.0)])
    if what == "flowing":
        result.flowing = result.flowing[:1]
    elif what in ("ista", "iend"):
        setattr(result, what, getattr(result, what)[::-1].copy())
    else:
        array = getattr(result.network, what).copy()
        array.flat[0] += 7
        setattr(result.network, what, array)
    with pytest.raises(ValueError, match="does not belong|do not match"):
        cut_box(network, result, *BOX, spacing=100.0, inlet_po2=40.0)


@pytest.fixture(scope="module")
def real() -> tuple[netflow.Network, netflow.RheolParams, netflow.FlowResult]:
    """Return the real largest tree, its parameters and its direct solution."""
    if not (REAL_TREE / "Network.dat").exists():
        pytest.skip("the real largest tree is not available")
    network = netflow.Network.from_file(REAL_TREE / "Network.dat")
    params = netflow.RheolParams.from_file(REAL_TREE / "RheolParams.dat")
    return network, params, netflow.simulate(network, params, solver="direct")


def inlets_were_in_box(
    network: netflow.Network, result: netflow.FlowResult, cut: netflow.Network, low: np.ndarray, high: np.ndarray
) -> int:
    """Count inflow boundary nodes of a cut whose blood passed through the box upstream (by sampling the geometry).

    Args:
        network: The simulated network.
        result: Its FlowResult.
        cut: The cut network.
        low: Lower corner of the box.
        high: Upper corner of the box.

    Returns:
        The number of inflow boundary nodes with a segment upstream of them that enters the box.
    """
    flowing = result.flowing & (result.network.q != 0)
    q = result.network.q
    tail, head = np.where(q > 0, result.ista, result.iend), np.where(q > 0, result.iend, result.ista)
    nodes = len(network.nodname)
    reverse = csr_matrix((np.ones(flowing.sum()), (head[flowing], tail[flowing])), shape=(nodes, nodes))
    t = np.linspace(0, 1, 801)[None, :, None]
    p0, p1 = network.cnode[result.ista][:, None], network.cnode[result.iend][:, None]
    points = p0 + t * (p1 - p0)
    touches = flowing & ((points >= low) & (points <= high)).all(axis=2).any(axis=1)
    row = {int(n): i for i, n in enumerate(network.segname)}
    net = net_flow(cut)
    bad = 0
    segment_of = [cut.segname[np.flatnonzero((cut.segnodname == n).any(axis=1))[0]] for n in cut.bcnodname]
    for node, segment in zip(cut.bcnodname, segment_of):
        if net[int(node)] <= 0:
            continue
        i = row[int(segment)]
        upstream = breadth_first_order(reverse, tail[i], directed=True, return_predecessors=False)
        feeders = np.isin(head, upstream) & flowing
        feeders[i] = False
        bad += bool((feeders & touches).any())
    return bad


def check_real_box(real_data: tuple, low: np.ndarray, size: float, spacing: float, tmp_path: Path) -> netflow.Network:
    """Cut a box of the real tree and assert the structural invariants and the flow reproduction.

    Args:
        real_data: The real fixture.
        low: Lower corner of the box (um).
        size: Edge length of the cube (um).
        spacing: Tissue grid spacing (um).
        tmp_path: Directory for the file round trip.

    Returns:
        The cut network.
    """
    network, params, result = real_data
    high = low + size
    cut, po2 = cut_box(network, result, low, high, spacing, 80.0)
    check_cut(cut, po2, inside=False)
    assert inlets_were_in_box(network, result, cut, low, high) == 0
    flows = net_flow(cut)
    assert (po2 == np.where([flows[int(n)] > 0 for n in cut.bcnodname], 80.0, OUTFLOW_PO2)).all()
    cut.to_file(tmp_path / "Network.dat")
    again = netflow.Network.from_file(tmp_path / "Network.dat")
    for name in ("segname", "segtyp", "segnodname", "nodname", "bcnodname", "bctyp"):
        assert np.array_equal(getattr(again, name), getattr(cut, name))
    for name in ("diam", "q", "hd", "cnode", "bcprfl", "bchd"):
        assert np.allclose(getattr(again, name), getattr(cut, name), atol=1e-5)
    assert again.box == pytest.approx(cut.box) and again.grid == cut.grid and again.nodsegm == cut.nodsegm
    # NetFlow reproduces the cut flows from the boundary conditions, also after the six-decimal file round trip
    for candidate in (cut, again):
        replay = netflow.simulate(candidate, params, solver="direct")
        assert replay.converged and replay.flowing.all()
        assert np.abs(replay.network.q - cut.q).max() < TOLERANCE * np.abs(cut.q).max()
    return cut


def test_real_tree_one_millimeter_box(real: tuple, tmp_path: Path) -> None:
    """Cut a 1 mm box around a central node: conservation, geometry, names, no repeated inlets, file round trip."""
    network, _, result = real
    center = network.cnode[np.argmin(np.linalg.norm(network.cnode - np.median(network.cnode, axis=0), axis=1))]
    low = center - 500
    cut = check_real_box(real, low, 1000.0, 10.0, tmp_path)
    assert cut.grid == (100, 100, 100) and len(cut.segname) > 10
    row = np.argsort(network.segname)[np.searchsorted(np.sort(network.segname), cut.segname)]
    start, end = network.cnode[result.ista[row]], network.cnode[result.iend[row]]
    at = {int(n): i for i, n in enumerate(cut.nodname)}
    first = cut.cnode[[at[int(n)] for n in cut.segnodname[:, 0]]] + low
    last = cut.cnode[[at[int(n)] for n in cut.segnodname[:, 1]]] + low
    direction = (end - start) / np.linalg.norm(end - start, axis=1, keepdims=True)
    assert (lengths(cut) <= np.linalg.norm(end - start, axis=1) + 1e-3).all()
    assert np.allclose(np.cross(first - start, direction), 0, atol=1e-2)  # pieces lie on their original segment
    assert np.allclose(np.einsum("ij,ij->i", last - first, direction), lengths(cut), atol=1e-2)  # same direction
    assert np.array_equal(cut.q, result.network.q[row]) and np.array_equal(cut.diam, network.diam[row])


def test_real_tree_four_millimeter_box_round_trip(real: tuple, tmp_path: Path) -> None:
    """A 4 mm box (a case that once lost flow accuracy in the file) reproduces its flows after the round trip."""
    cut = check_real_box(real, np.array([6404.5234, 4935.2769, 1065.4692]), 4000.0, 50.0, tmp_path)
    assert len(cut.segname) > 100


def test_real_tree_random_boxes(real: tuple, tmp_path: Path) -> None:
    """Seeded random boxes keep all invariants (conservation, one pressure node per part, no repeated inlets)."""
    network = real[0]
    rng = np.random.default_rng(11)
    done = outside = 0
    while done < 25:
        size = rng.uniform(400, 2500)
        low = network.cnode[rng.integers(len(network.cnode))] + rng.normal(0, 300, 3) - size / 2
        try:
            cut = check_real_box(real, low, size, 25.0, tmp_path)
        except ValueError as error:
            assert "inside the box" in str(error) or "no inflow" in str(error)
            continue
        done += 1
        outside += bool((cut.cnode < 0).any() or (cut.cnode > cut.box).any())  # vessels kept whole outside the box
    assert outside > 0
