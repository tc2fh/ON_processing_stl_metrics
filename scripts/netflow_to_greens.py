"""Cut a solved NetFlow vessel network down to a box that Secomb's Green's function solver (GreensV4_GPU) can handle.

cut_box clips the flowing segments to an axis-aligned box and returns a netflow.Network (flows and hematocrits of
the NetFlow solution, coordinates shifted so the box corner `low` is the origin) plus the boundary PO2 of each
boundary node, in `network.bcnodname` order.

Modeling assumptions:
- Blood that enters the box network for the first time carries `inlet_po2`, because oxygen lost upstream of the
  box is not modeled.
- Blood that leaves the box and comes back is not given `inlet_po2` again. Every vessel on a path between two
  in-box pieces (downstream of one, upstream of the other, following the solved flow direction on the whole
  directed graph) is kept whole, even outside the box. This is a modeling choice: Greens is an infinite-domain
  method, so such connecting vessels still exchange oxygen with the tissue. Only blood that has never been in the
  box enters at an inflow boundary node. "In the box" covers every in-box piece and every node in the closed box
  (a junction on a face counts), however kept. A segment that crosses a face but lies on such a path is kept whole too.
- A node at which some flowing segment is not kept keeps all of its segments: the missing ones are added whole as
  stubs, ending at a boundary node, so flow stays exactly conserved without inventing an inlet. This also covers
  a junction on a face, or within MIN_LENGTH of it, whose outward branch has a clipped piece of at most MIN_LENGTH.
Vessels outside the box are fine for upstream: nothing in GreensV4_GPU compares vessel positions to the box (alx,
aly, alz appear only in input.cpp, analyzenet.cpp, outboun.cpp and greens.cpp, where the box only defines the tissue
grid; the tissue region of outboun method 1 is the hull of all vessels, cut by the box). Coordinates of kept
vessels outside the box are therefore negative or beyond the box size.

Facts of the upstream code this relies on (GreensV4_GPU):
- A segment's flow q is positive from its start node to its end node (putrank.cpp 28-35, analyzenet.cpp 75-76).
- Only boundary nodes with an outgoing segment, the inflow nodes, use their PO2 (convect.cpp 41-50); the PO2 and
  hematocrit of the other boundary nodes, and the boundary type and value columns, are never read by Greens.
- Every boundary node must have exactly one flowing segment (analyzenet.cpp 64) and flow must be conserved at
  every other node (convect.cpp 95-96); nodsegm must be at least the largest node degree (setuparrays1.cpp 34).
- The box is [0, alx] x [0, aly] x [0, alz] with a corner at the origin (input.cpp 192). It holds mxx x myy x mzz
  tissue points at the cell centers (i - 0.5) * alx / mxx (analyzenet.cpp 120-125), so none lies on a face. One
  point along an axis switches Greens to its 2D model (main.cpp 118), so at least 2 are required.
- A segment of length L is divided into int(L / maxl + 1) pieces (analyzenet.cpp 113); zero length is an error.

Naming: kept segments keep their segment name (a segment crosses a convex box in one piece). Original nodes keep
their name when all their flowing segments are kept and unclipped at them. Every other end of a kept segment (a
cut point on a face, or the far end of a stub) gets a new node named max(original node names) + 1, + 2, ... in
segment order, start end first.

Boundary conditions written to the returned network: type 2 (flow) with the flow entering the network (negative
for outflow) at every boundary node except one outflow node per connected part, which is type 0 (pressure) with
the solved pressure there (linear along a segment, interpolated at cut points), the outflow node with the largest
flow. Every boundary node also carries the hematocrit of its segment. Greens itself reads none of these. NetFlow
reproduces the segment flows of the cut network from them, also after a file round trip, to the float32 resolution
of the solver (relative about 6e-7 on the real tree), not exactly.

Size: the kept outside vessels can be much longer than the in-box network (measured on 1 mm boxes of the real tree:
median 1.2x, 90th percentile 3.8x, maximum 11x the vessel points).
"""

from __future__ import annotations

import netflow
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

# Clipped pieces not longer than this (um) are dropped; they would collapse to zero length in the file.
MIN_LENGTH = 1e-3
# PO2 (mmHg) given to outflow boundary nodes; upstream Greens ignores it there.
OUTFLOW_PO2 = 0.0
# Flows below this (nl/min) are written as 0.000000, which upstream cannot rank.
MIN_FLOW = 5e-7
# Largest number of tissue grid points accepted.
MAX_GRID_POINTS = 2e7


def cut_box(
    network: netflow.Network,
    result: netflow.FlowResult,
    low: np.ndarray,
    high: np.ndarray,
    spacing: float,
    inlet_po2: float,
    max_length: float = 50.0,
    lb: float = 50.0,
) -> tuple[netflow.Network, np.ndarray]:
    """Clip a solved network to a box, keep vessels that lead back into it and describe the result for Greens.

    Args:
        network: The network that was simulated (geometry, diameters, names); not modified.
        result: Its FlowResult, from netflow.simulate (flowing mask, ista, iend, solved q, hd and pressures).
        low: (3,) lower box corner (x, y, z) in um, in the network's coordinates.
        high: (3,) upper box corner in um; every component above `low`.
        spacing: Wanted tissue grid spacing in um; the grid has floor(size / spacing + 0.5) points per axis, so the
            real spacing is size / count. Every axis needs at least 2 points and the total at most 2e7.
        inlet_po2: PO2 in mmHg of blood entering the box network for the first time (finite, not negative).
        max_length: Maximum vessel point spacing maxl in um written to the network (positive).
        lb: Outer bound distance lb in um written to the network (not negative).

    Returns:
        The cut network (coordinates relative to `low`; clipped ends lie on the box faces, kept whole vessels may
        lie outside it; box and grid set; boundary nodes = nodes with one segment) and the (nbc,) boundary PO2 in
        mmHg per boundary node: inlet_po2 at inflow nodes, OUTFLOW_PO2 elsewhere.

    Raises:
        ValueError: If an argument is invalid, the result does not belong to the network, a flowing segment has a
            non-finite flow, hematocrit, pressure or coordinate, no flowing segment reaches into the box, the flow
            is not conserved (relative 1e-4 of the largest flow) at a non-boundary node that keeps a segment, a
            kept segment is not longer than MIN_LENGTH or has a flow below MIN_FLOW (both checked on kept segments
            only, so a bad segment far from the box is harmless), or a connected part of the cut network has no
            inflow boundary node (a closed loop).
    """
    lo, hi = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("low and high must be finite 3-vectors")
    if not (lo < hi).all():
        raise ValueError("every component of low must be below high")
    if not 0 < spacing < np.inf:
        raise ValueError("spacing must be positive and finite")
    if not 0 <= inlet_po2 < np.inf:
        raise ValueError("inlet_po2 must be finite and not negative")
    if not 0 < max_length < np.inf:
        raise ValueError("max_length must be positive and finite")
    if not 0 <= lb < np.inf:
        raise ValueError("lb must be finite and not negative")
    size = hi - lo
    grid = np.floor(size / spacing + 0.5)
    if (grid < 2).any():
        axis = "xyz"[int(np.argmax(grid < 2))]
        raise ValueError(
            f"the box is too short along {axis} for spacing {spacing:g}: at least 2 grid points "
            f"(a size of {1.5 * spacing:g} um) are needed, upstream switches to a 2D model with 1"
        )
    if grid.prod() > MAX_GRID_POINTS:
        raise ValueError(f"spacing {spacing:g} gives {grid.prod():.3g} grid points, more than {MAX_GRID_POINTS:.0e}")
    solved = result.network
    if not (
        np.array_equal(solved.segname, network.segname)
        and np.array_equal(solved.segnodname, network.segnodname)
        and np.array_equal(solved.nodname, network.nodname)
        and len(result.flowing) == len(network.segname)
    ):
        raise ValueError("result does not belong to network (segment or node names differ)")

    flowing = np.flatnonzero(result.flowing & (solved.q != 0))
    if len(flowing) == 0:
        raise ValueError("the result has no flowing segment")
    names = network.segname[flowing]
    ista, iend = result.ista[flowing], result.iend[flowing]
    if not (
        np.array_equal(network.nodname[ista], network.segnodname[flowing, 0])
        and np.array_equal(network.nodname[iend], network.segnodname[flowing, 1])
    ):
        raise ValueError("result.ista and result.iend do not match the segment nodes of the network")
    q, hd = solved.q[flowing], solved.hd[flowing]
    ends = np.column_stack([ista, iend])
    for what, finite in (
        ("flow", np.isfinite(q)),
        ("hematocrit", np.isfinite(hd)),
        ("node coordinate", np.isfinite(network.cnode[ends]).all(axis=(1, 2))),
        ("node pressure", np.isfinite(result.nodpress[ends]).all(axis=1)),
    ):
        if not finite.all():
            raise ValueError(f"segment {names[np.argmin(finite)]} has a non-finite {what}")

    # Slab clipping of p0 + t * span, t in [0, 1], against the box (a parallel axis is all or nothing).
    p0, p1 = network.cnode[ista], network.cnode[iend]
    span = p1 - p0
    length = np.linalg.norm(span, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_low, t_high = (lo - p0) / span, (hi - p0) / span
    parallel = span == 0
    in_slab = (p0 >= lo) & (p0 <= hi)
    near = np.where(parallel, np.where(in_slab, -np.inf, np.inf), np.minimum(t_low, t_high))
    far = np.where(parallel, np.where(in_slab, np.inf, -np.inf), np.maximum(t_low, t_high))
    t0, t1 = np.maximum(near.max(axis=1), 0.0), np.minimum(far.min(axis=1), 1.0)
    inbox = (t1 - t0) * length > MIN_LENGTH
    if not inbox.any():
        raise ValueError("no flowing segment lies inside the box")

    # Which nodes can blood reach after it was in the box (after_box) and which lead into the box (before_box)?
    nodes = len(network.nodname)
    tail = np.where(q > 0, ista, iend)  # flow-upstream node of each segment
    head = np.where(q > 0, iend, ista)
    in_node = ((network.cnode >= lo) & (network.cnode <= hi)).all(axis=1)  # nodes in the closed box count as in it
    masks = []
    for source, target in ((tail, head), (head, tail)):  # forward, then backward; node `nodes` seeds the search
        seeds = np.concatenate([target[inbox], np.flatnonzero(in_node)])
        graph = csr_matrix(
            (
                np.ones(len(flowing) + len(seeds)),
                (np.concatenate([source, np.full(len(seeds), nodes)]), np.concatenate([target, seeds])),
            ),
            shape=(nodes + 1, nodes + 1),
        )
        masks.append(np.zeros(nodes + 1, dtype=bool))
        masks[-1][breadth_first_order(graph, nodes, directed=True, return_predecessors=False)] = True
    after_box, before_box = masks
    # An end outside the box is kept whole when it is on a path from the box back to the box.
    keep_start = np.where(q > 0, after_box[ista], before_box[ista])
    keep_end = np.where(q > 0, before_box[iend], after_box[iend])
    kept = inbox | (keep_start & keep_end)
    t0, t1 = np.where(inbox & ~keep_start, t0, 0.0), np.where(inbox & ~keep_end, t1, 1.0)

    # Nodes that keep only some of their segments get the others whole as stubs, so flow stays conserved there.
    whole = np.column_stack([t0 == 0, t1 == 1])  # end of the segment is not clipped
    total = np.bincount(ends.ravel(), minlength=nodes)
    good = np.bincount(ends[kept[:, None] & whole], minlength=nodes)
    partial = (good > 0) & (good < total)
    use = kept | partial[ista] | partial[iend]
    good = np.bincount(ends[use[:, None] & whole], minlength=nodes)
    intact = (good == total) & (good > 0)  # original node kept with all its segments

    # The solved flow must be conserved at every non-boundary node that keeps a segment (float32 solver noise ok).
    leaving = np.bincount(ends[:, 0], weights=q, minlength=nodes) - np.bincount(ends[:, 1], weights=q, minlength=nodes)
    largest = np.zeros(nodes)
    np.maximum.at(largest, ends.ravel(), np.repeat(np.abs(q), 2))
    touched = np.bincount(ends[use].ravel(), minlength=nodes) > 0
    unbalanced = touched & ~np.isin(network.nodname, network.bcnodname) & (np.abs(leaving) > 1e-4 * largest)
    if unbalanced.any():
        raise ValueError(f"the flow is not conserved at node {network.nodname[np.argmax(unbalanced)]}")

    pick = np.flatnonzero(use)
    names, ends, whole, t0, t1 = names[pick], ends[pick], whole[pick], t0[pick], t1[pick]
    q, hd, p0, span, length = q[pick], hd[pick], p0[pick], span[pick], length[pick]
    if (length <= MIN_LENGTH).any():
        raise ValueError(f"segment {names[np.argmax(length <= MIN_LENGTH)]} is not longer than {MIN_LENGTH:g} um")
    if (np.abs(q) < MIN_FLOW).any():
        raise ValueError(f"segment {names[np.argmax(np.abs(q) < MIN_FLOW)]} has a flow below {MIN_FLOW:g} nl/min")
    pieces = np.stack(
        [
            np.where(whole[:, :1], p0, np.clip(p0 + t0[:, None] * span, lo, hi)),
            np.where(whole[:, 1:], p0 + span, np.clip(p0 + t1[:, None] * span, lo, hi)),
        ],
        axis=1,
    )  # (kept, 2, 3) start and end point

    cut = ~intact[ends]  # (kept, 2): this end gets a new node
    old = np.flatnonzero(intact)
    index = np.where(cut, 0, (np.cumsum(intact) - 1)[ends])
    index[cut] = len(old) + np.arange(cut.sum())
    nodname = np.concatenate([network.nodname[old], network.nodname.max() + 1 + np.arange(cut.sum())])
    cnode = np.concatenate([network.cnode[old], pieces[cut]]) - lo

    # Boundary nodes have one segment; the flow entering the network there is +q at a start end, -q at an end.
    p_start, p_end = result.nodpress[ends[:, 0]], result.nodpress[ends[:, 1]]
    pressure = np.column_stack([p_start + t0 * (p_end - p_start), p_start + t1 * (p_end - p_start)])
    flat = index.ravel()
    degree = np.bincount(flat, minlength=len(nodname))
    inflow = np.bincount(flat, weights=np.column_stack([q, -q]).ravel(), minlength=len(nodname))
    node_hd = np.bincount(flat, weights=np.repeat(hd, 2), minlength=len(nodname))
    node_pressure = np.bincount(flat, weights=pressure.ravel(), minlength=len(nodname))
    boundary = np.flatnonzero(degree == 1)
    entering = inflow[boundary] > 0
    part = connected_components(
        csr_matrix((np.ones(len(index)), (index[:, 0], index[:, 1])), shape=(len(nodname),) * 2), directed=False
    )[1]
    # Conserved flow gives every part with an inflow node an outflow node, so only closed loops can lack inflow.
    missing = ~np.isin(part[index[:, 0]], part[boundary[entering]])
    if missing.any():
        raise ValueError(f"the cut network part with segment {names[np.argmax(missing)]} has no inflow boundary node")
    # Each connected part gets one pressure node, its outflow node with the largest flow; the others are flows.
    outflow = boundary[~entering]
    order = np.lexsort((inflow[outflow], part[outflow]))
    first = np.concatenate([[True], part[outflow][order][1:] != part[outflow][order][:-1]])
    pressure_node = np.isin(boundary, outflow[order[first]])

    cut_network = netflow.Network(
        title="Box cut of a NetFlow solution",
        box=tuple(float(s) for s in size),
        grid=tuple(int(g) for g in grid),
        lb=float(lb),
        maxl=float(max_length),
        nodsegm=int(degree.max()),
        segname=names,
        segtyp=solved.segtyp[flowing[pick]],
        segnodname=nodname[index],
        diam=network.diam[flowing[pick]],
        q=q,
        hd=hd,
        nodname=nodname,
        cnode=cnode,
        bcnodname=nodname[boundary],
        bctyp=np.where(pressure_node, 0, 2),
        bcprfl=np.where(pressure_node, node_pressure[boundary], inflow[boundary]),
        bchd=node_hd[boundary],
    )
    return cut_network, np.where(entering, float(inlet_po2), OUTFLOW_PO2)
