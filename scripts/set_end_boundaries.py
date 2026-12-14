#!/usr/bin/env python3
"""Give a finished tree folder pressure inlets and end conductances to the venous pressure, in a new folder.

The owner's rule of 2026-12-13 for the network of two bodies, replacing rules 5 to 11 of docs/netflow_modeling_rules.md:

1. Skeleton ends that are not vessel openings are removed. A labels file names them ("closed"); the terminal branch of
   each such leaf (the leaf up to, not including, the branch point at its other end) is removed. All closed branches
   are found in the input tree first and removed together, so that closing both spurs of a fork leaves the fork node
   as a new leaf (removing one after the other would let the second spur's branch run on along the trunk). A node
   that becomes a leaf through the removal can therefore not be closed in the same run.
2. The labelled inlets (leaves of the tree after the removal) are held at the inlet pressure. After every other leaf
   (an open outlet) sits a fixed conductance g = c * d_end^3 (nl/min/mmHg, d in um) to the venous pressure. d_end is
   the median of the Network.dat diameters of the last three segments of the leaf's terminal branch, counted from the
   leaf (all of them if the branch has fewer): vessels narrow towards their ends, and the conductance stands for what
   hangs on the end (lead's decision of 2026-12-13). For g it is capped at the largest inlet end diameter of its tree
   (Murray: no daughter is wider than its parent; rule 10). Every tree needs an inlet and an open outlet.
3. The one constant c is given (--end-constant) or found so that the inflow at the calibration inlet (the first inlet
   row of the labels file) is the inlet velocity times the lumen area pi d_end^2 / 4 of that inlet. The inflow rises
   with c towards the inflow with every outlet held at the venous pressure; a target above that limit is an error.

A label point selects the nearest leaf within the snap distance; of two leaves equally near, the lower node index.

The segment conductances are netflow's own (`netflow.simulate(..., solver="direct").cond`, from one run with
provisional pressure boundaries). With phase separation off the hematocrit is the constant of RheolParams.dat, so the
conductances do not depend on the flows and the network with end conductances is linear: it is solved here directly
with scipy.sparse, twice, so that every flow is a sum of positive terms and small flows keep their precision: for the
pressure drop u below the inlet pressure (the inflows, and the root find for c) and for the pressure v above the venous
pressure (the outflows g v, and the end pressures p_venous + v of end_boundaries.csv). Phase separation on is refused.
The written Network.dat holds the equivalent netflow boundaries: inlets as pressures (bctyp 0), outlets as the fixed
flows -g v (bctyp 2, outflow negative), both as the file holds them (6 decimals). Before anything is returned, three
checks run (RuntimeError otherwise): in every tree the written outflows sum to the inflow within the file's rounding;
that rounding moves no end pressure by more than 1e-6 of the pressure difference between inlet and venous (else the
file cannot hold the network); and netflow, solving the network as written, gives every end pressure of the
conductance solve to that same tolerance. The exact conductances, pressures and flows are in end_boundaries.csv; the
largest change of an end pressure from rounding the written flows is reported.

Output folder (new; never the input folder): Network.dat, RheolParams.dat (the input's, qtol = 1e-6 of the smallest
inlet inflow), ContourParams.dat (copied), tree.swc (ids = new node names, each tree rooted at its first inlet, the
input's header lines with the builder's inlet points replaced by the inlets of this run, plus one naming this run),
tree.nodes.csv and tree.segments.csv (scripts/skeleton_to_csv.py), end_boundaries.csv (one row per leaf of the input
tree and per node that became a leaf; floats in full precision) and end_boundaries.json (the settings and totals of
the run; it names the input folder and the labels file by their paths from the output folder, with forward slashes, so
that it reads the same on every machine). Tree numbers everywhere are the tree_id of tree.nodes.csv (connected parts
numbered by their first node).
"""

from __future__ import annotations

import argparse
import csv
import json
import numbers
import os
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import netflow
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.sparse.linalg import spsolve

from scripts.skeleton_to_csv import skeleton_tables
from scripts.swc_to_netflow import read_swc

LABEL_COLUMNS = ["x_um", "y_um", "z_um", "label", "note"]
END_COLUMNS = [
    "node",
    "tree",
    "x_um",
    "y_um",
    "z_um",
    "kind",
    "end_diameter_um",
    "capped_diameter_um",
    "conductance_nl_min_mmhg",
    "pressure_mmhg",
    "flow_nl_min",
    "note",
]
END_SEGMENTS = 3  # segments next to the leaf whose median diameter is the end diameter
LOG_C_BOUND = 700.0  # the root find for c searches exp(-700) to exp(700) nl/min/mmHg/um^3


def terminal_branch(
    leaf: int, neighbours: list[list[tuple[int, int]]], degree: np.ndarray
) -> tuple[list[int], int, list[int]]:
    """Walk from a leaf along nodes of degree 2 to the first node that is not of degree 2.

    Args:
        leaf: Index of a node of degree 1.
        neighbours: (neighbour index, segment index) pairs of every node.
        degree: (N,) number of segments at every node.

    Returns:
        The branch's nodes from the leaf up to, not including, the node where it ends; that end node; and the
        branch's segments in order from the leaf.
    """
    branch, segments, previous, current = [leaf], [], -1, leaf
    while True:
        following, segment = next((n, s) for n, s in neighbours[current] if n != previous)
        segments.append(segment)
        if degree[following] != 2:
            return branch, following, segments
        previous, current = current, following
        branch.append(current)


def nearest_leaves(
    labels: list[dict], kind: str, xyz: np.ndarray, leaves: np.ndarray, names: np.ndarray, snap_distance_um: float
) -> list[tuple[int, int, float]]:
    """The leaf each label row of one kind selects: the nearest (lowest index on a tie) within the snap distance.

    Args:
        labels: Label rows (see set_end_boundaries).
        kind: "inlet" or "closed": only rows of this label are taken.
        xyz: (N, 3) node positions in um.
        leaves: Indices of the leaves to choose from, ascending.
        names: (N,) node names, for the messages.
        snap_distance_um: Largest distance from a label point to its leaf.

    Returns:
        (row index, leaf index, distance in um) per row of the kind, in row order.

    Raises:
        ValueError: If a point is farther than the snap distance from every leaf or two rows select one leaf.
    """
    chosen = []
    for k, row in enumerate(labels):
        if row["label"] != kind:
            continue
        point = np.array([row[c] for c in LABEL_COLUMNS[:3]])
        distance = np.linalg.norm(xyz[leaves] - point, axis=1)
        leaf = int(leaves[np.argmin(distance)])
        if distance.min() > snap_distance_um:
            raise ValueError(
                f"{kind} row {k + 1} at {point.tolist()} is {distance.min():.1f} um from the nearest "
                f"leaf (node {names[leaf]}), more than the snap distance {snap_distance_um:g} um"
            )
        other = [j for j, chosen_leaf, _ in chosen if chosen_leaf == leaf]
        if other:
            raise ValueError(f"label rows {other[0] + 1} and {k + 1} select the same leaf, node {names[leaf]}")
        chosen.append((k, leaf, float(distance.min())))
    return chosen


def potentials(
    laplacian: csr_matrix,
    fixed: np.ndarray,
    fixed_value: np.ndarray,
    end_conductance: np.ndarray,
    behind: float,
    withdrawn: np.ndarray | None = None,
) -> np.ndarray:
    """Solve the network for a pressure x measured from a reference, given at the fixed nodes.

    At every other node the flows out through the segments, through the end conductance to the pressure behind it and
    the withdrawn flow balance: (L + G) x = G behind - w. Used for the drop u below the inlet pressure (u = 0 at the
    inlets, behind = inlet minus venous) and for v above the venous pressure (v = inlet minus venous at the inlets,
    behind = 0): without withdrawn flows both right sides are sums of non-negative terms.

    Args:
        laplacian: (N, N) weighted Laplacian of the segment conductances (nl/min/mmHg).
        fixed: (N,) True where x is given.
        fixed_value: (N,) x at the fixed nodes in mmHg (other entries ignored).
        end_conductance: (N,) conductance from each node to the pressure behind (0 for none), nl/min/mmHg.
        behind: x behind the end conductances in mmHg.
        withdrawn: (N,) flow leaving the network at each node in nl/min (None: none).

    Returns:
        (N,) x in mmHg.
    """
    x = np.where(fixed, fixed_value, 0.0)
    matrix = (laplacian + diags(end_conductance)).tocsr()
    rhs = end_conductance * behind - (0.0 if withdrawn is None else withdrawn)
    free, given = np.flatnonzero(~fixed), np.flatnonzero(fixed)
    x[free] = spsolve(matrix[free][:, free].tocsc(), rhs[free] - matrix[free][:, given] @ x[given])
    return x


def set_end_boundaries(
    network: netflow.Network,
    rheology: netflow.RheolParams,
    labels: list[dict],
    *,
    inlet_pressure_mmhg: float = 62.0,
    venous_pressure_mmhg: float = 6.0,
    inlet_velocity_cm_s: float | None = 3.4,
    end_constant: float | None = None,
    snap_distance_um: float = 50.0,
) -> tuple[netflow.Network, np.ndarray, dict]:
    """Remove the closed ends, set the inlets and the end conductances, and solve the network (see the module doc).

    Args:
        network: The input network (segment diameters final; every connected part a tree).
        rheology: Its rheology; phase separation must be off.
        labels: Label rows, dicts with "x_um", "y_um", "z_um" (floats), "label" ("inlet" or "closed") and "note".
        inlet_pressure_mmhg: Pressure at every inlet.
        venous_pressure_mmhg: Pressure behind every end conductance; below the inlet pressure.
        inlet_velocity_cm_s: Mean velocity at the calibration inlet that sets c (ignored when end_constant is given).
        end_constant: c in nl/min/mmHg/um^3, or None to find it from the velocity.
        snap_distance_um: Largest distance from a label point to the leaf it selects.

    Returns:
        The output network (nodes and segments renamed 1..N in the old order, boundaries tree by tree in the order of
        their first inlet row: inlets in row order, then outlets in node order, flows as written to the file), the
        (N_in,) new 0-based index of every input node (-1 where removed), and a report: "c", "c_found",
        "target_inflow_nl_min" and "limit_inflow_nl_min" (None with a given c), "rounding_pressure_change_mmhg"
        (largest change of an end pressure from the written 6 decimals of the flows), "trees" (per tree, in the order
        of their first inlet row: its tree id, inlets with node name, inflow and velocity in their first segment in
        mm/s, total outflow, outlet and capped outlet counts), "labels" (each row with the node it selected, the input
        node name for closed rows and the new one for inlets, and the distance) and "ends" (rows of
        end_boundaries.csv, in input node order).

    Raises:
        ValueError: If a pressure is not finite or the inlet pressure is not above the venous one, neither or both of
            velocity and constant are given or the one given is not positive and finite, the snap distance is not
            positive and finite, a label row is malformed or has an unknown label, there is no inlet row, phase
            separation is on, a part of the network is not a tree, a label point is farther than the snap distance
            from every leaf, two rows select one leaf, a closed leaf's branch ends in another leaf, a removal leaves
            a node without segments, a tree has no inlet or no open outlet, the target inflow is not below the limit,
            no c in the searched range gives the target, or an end conductance c d^3 is not finite.
        RuntimeError: If netflow fails to solve the network, a tree's written outflows do not sum to its inflow, the
            file's 6 decimals cannot hold the end pressures, or netflow's end pressures differ from the direct solve.
    """
    for name, value in (("inlet pressure", inlet_pressure_mmhg), ("venous pressure", venous_pressure_mmhg)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite, not {value}")
    if not inlet_pressure_mmhg > venous_pressure_mmhg:
        raise ValueError(f"inlet pressure {inlet_pressure_mmhg} must be above venous pressure {venous_pressure_mmhg}")
    if (inlet_velocity_cm_s is None) == (end_constant is None):
        raise ValueError("give exactly one of inlet velocity and end constant")
    given = end_constant if end_constant is not None else inlet_velocity_cm_s
    if not 0 < given < np.inf:
        raise ValueError(
            f"{'end constant' if end_constant is not None else 'inlet velocity'} must be positive and "
            f"finite, not {given}"
        )
    if not 0 < snap_distance_um < np.inf:
        raise ValueError(f"snap distance must be positive and finite, not {snap_distance_um}")
    for k, row in enumerate(labels, start=1):
        point = [row.get(c) for c in LABEL_COLUMNS[:3]]
        if not all(isinstance(v, numbers.Real) and not isinstance(v, bool) and np.isfinite(v) for v in point):
            raise ValueError(f"label row {k}: x_um, y_um and z_um must be finite numbers, not {point}")
        if row.get("label") not in ("inlet", "closed"):
            raise ValueError(f"label row {k}: unknown label {row.get('label')!r} (use inlet or closed)")
    if not any(row["label"] == "inlet" for row in labels):
        raise ValueError("the labels have no inlet row")
    if rheology.phaseseparation:
        raise ValueError("phase separation is on: the conductances would depend on the flows (not supported)")

    count = len(network.nodname)
    names = np.asarray(network.nodname, dtype=np.int64)
    order = np.argsort(names)
    edges = order[np.searchsorted(names[order], np.asarray(network.segnodname, dtype=np.int64))]
    parts, part = connected_components(coo_matrix((np.ones(len(edges)), tuple(edges.T)), shape=(count, count)))
    if len(edges) != count - parts:
        raise ValueError(f"the network is not a set of trees: {count} nodes in {parts} parts but {len(edges)} segments")
    degree = np.bincount(edges.ravel(), minlength=count)
    neighbours = [[] for _ in range(count)]
    for s, (a, b) in enumerate(edges):
        neighbours[a].append((b, s))
        neighbours[b].append((a, s))
    diam_in = np.asarray(network.diam, dtype=float)

    # closed ends: all branches found in the input tree, then removed together
    closed = nearest_leaves(labels, "closed", network.cnode, np.flatnonzero(degree == 1), names, snap_distance_um)
    gone = np.zeros(count, bool)
    for k, leaf, _ in closed:
        branch, end, _ = terminal_branch(leaf, neighbours, degree)
        if degree[end] == 1:
            raise ValueError(
                f"closed row {k + 1}: the branch of node {names[leaf]} ends in another leaf, node "
                f"{names[end]} (the whole tree would go)"
            )
        gone[branch] = True
    keep_segment = ~gone[edges].any(axis=1)
    degree_out = np.bincount(edges[keep_segment].ravel(), minlength=count)
    isolated = np.flatnonzero(~gone & (degree_out == 0))
    if len(isolated):
        raise ValueError(f"removing the closed ends leaves node {names[isolated[0]]} without segments")
    new_index = np.where(gone, -1, np.cumsum(~gone) - 1)
    nodes = np.flatnonzero(~gone)
    e = new_index[edges[keep_segment]]
    n = len(nodes)
    degree_new = degree_out[nodes]
    neighbours_new = [[] for _ in range(n)]
    for s, (a, b) in enumerate(e):
        neighbours_new[a].append((b, s))
        neighbours_new[b].append((a, s))
    tree = part[nodes]
    first_nodes = np.sort(np.unique(tree, return_index=True)[1])
    tree_id = {int(tree[i]): k + 1 for k, i in enumerate(first_nodes)}  # as tree.nodes.csv numbers them
    diam = diam_in[keep_segment]

    # inlets on the tree after the removal; trees in the order of their first inlet row
    leaves = np.flatnonzero(degree_new == 1)
    inlet_rows = nearest_leaves(labels, "inlet", network.cnode, nodes[leaves], names, snap_distance_um)
    inlets = new_index[[leaf for _, leaf, _ in inlet_rows]]
    tree_order = list(dict.fromkeys(tree[inlets].tolist()))
    is_inlet = np.isin(np.arange(n), inlets)
    outlets = leaves[~is_inlet[leaves]]
    for t in sorted(set(tree.tolist())):
        if t not in tree_order or t not in tree[outlets]:
            first = nodes[np.flatnonzero(tree == t)[0]]
            what = "no inlet" if t not in tree_order else "no open outlet (every end is an inlet)"
            raise ValueError(f"the tree holding node {names[first]} (tree {tree_id[t]}) has {what}")
    end_diameter = np.full(n, np.nan)
    for leaf in leaves:
        end_diameter[leaf] = np.median(diam[terminal_branch(leaf, neighbours_new, degree_new)[2][:END_SEGMENTS]])
    largest_inlet = {t: end_diameter[inlets[tree[inlets] == t]].max() for t in tree_order}
    capped = np.minimum(end_diameter, [largest_inlet[t] for t in tree])

    # boundary rows tree by tree: inlets (row order), then outlets (node order)
    boundary = np.concatenate(
        [np.concatenate([inlets[tree[inlets] == t], outlets[tree[outlets] == t]]) for t in tree_order]
    )
    flow_type = ~is_inlet[boundary]
    out = netflow.Network(
        title=network.title,
        box=network.box,
        grid=network.grid,
        lb=network.lb,
        maxl=float(np.linalg.norm(network.cnode[nodes][e[:, 0]] - network.cnode[nodes][e[:, 1]], axis=1).max()),
        nodsegm=int(degree_new.max()),
        segname=np.arange(1, len(e) + 1),
        segtyp=np.asarray(network.segtyp)[keep_segment],
        segnodname=e + 1,
        diam=diam,
        q=np.zeros(len(e)),
        hd=np.asarray(network.hd, dtype=float)[keep_segment],
        nodname=np.arange(1, n + 1),
        cnode=network.cnode[nodes].copy(),
        bcnodname=boundary + 1,
        bctyp=np.zeros(len(boundary), dtype=np.int64),  # provisional: outlets held at the venous pressure
        bcprfl=np.where(flow_type, venous_pressure_mmhg, inlet_pressure_mmhg),
        bchd=np.full(len(boundary), rheology.consthd),
    )
    # segment conductances: one netflow run with the provisional boundaries
    provisional = netflow.simulate(out, rheology, solver="direct")
    cond = provisional.cond
    if not (provisional.converged and np.isfinite(cond).all()):
        raise RuntimeError("netflow did not give a finite conductance for every segment")
    laplacian = coo_matrix(
        (
            np.concatenate([cond, cond, -cond, -cond]),
            (
                np.concatenate([e[:, 0], e[:, 1], e[:, 0], e[:, 1]]),
                np.concatenate([e[:, 0], e[:, 1], e[:, 1], e[:, 0]]),
            ),
        ),
        shape=(n, n),
    ).tocsr()
    drop = inlet_pressure_mmhg - venous_pressure_mmhg
    shape = capped[outlets] ** 3
    tolerance = 1e-6 * drop  # mmHg, for every end pressure

    def inflows(g: np.ndarray | None) -> np.ndarray:
        """Inflow at every inlet in nl/min, from the drop u below the inlet pressure (a sum of positive terms).

        Args:
            g: (N,) end conductances, or None for every outlet held at the venous pressure.

        Returns:
            (len(inlets),) inflows in nl/min.
        """
        held = is_inlet.copy() if g is not None else is_inlet | np.isin(np.arange(n), outlets)
        u = potentials(laplacian, held, np.where(is_inlet, 0.0, drop), np.zeros(n) if g is None else g, drop)
        return -(laplacian @ u)[inlets]

    def conductances(c: float) -> np.ndarray:
        """(N,) end conductances c d^3 at the outlets, 0 elsewhere (nl/min/mmHg).

        Args:
            c: The end constant in nl/min/mmHg/um^3.

        Returns:
            The conductances.
        """
        g = np.zeros(n)
        g[outlets] = c * shape
        return g

    limit = target = None
    if end_constant is None:
        target = inlet_velocity_cm_s * 1e4 * np.pi * end_diameter[inlets[0]] ** 2 / 4 * 60 / 1e6
        limit = float(inflows(None)[0])
        if not target < limit:
            raise ValueError(
                f"the target inflow {target:.6g} nl/min at the calibration inlet is not below the "
                f"inflow with every outlet at the venous pressure, {limit:.6g} nl/min"
            )

        def mismatch(log_c: float) -> float:
            """Relative excess of the calibration inflow over the target with c = exp(log_c).

            Args:
                log_c: Natural logarithm of c.

            Returns:
                inflow / target - 1 (rises with log_c).
            """
            return float(inflows(conductances(np.exp(log_c)))[0]) / target - 1

        top = LOG_C_BOUND - np.log(shape.max())  # c d^3 stays below exp(700) (finite)
        low = high = 0.0
        while mismatch(low) > 0 and low > -LOG_C_BOUND:
            low -= 5.0
        while mismatch(high) < 0 and high < top:
            high = min(high + 5.0, top)
        if mismatch(low) > 0 or mismatch(high) < 0:
            raise ValueError(
                f"no end constant between exp({low:g}) and exp({high:g}) gives the target inflow "
                f"{target:.6g} nl/min (limit {limit:.6g} nl/min)"
            )
        end_constant = float(np.exp(brentq(mismatch, low, high, xtol=1e-14, rtol=1e-15, maxiter=500)))
    if not np.isfinite(end_constant * float(shape.max())):  # a float product overflows to inf without a warning
        raise ValueError(f"the end conductances c d^3 are not finite with c = {end_constant:g}")
    g = conductances(end_constant)
    inlet_flow = inflows(g)
    v = potentials(laplacian, is_inlet, np.full(n, drop), g, 0.0)
    p = np.where(is_inlet, inlet_pressure_mmhg, venous_pressure_mmhg + v)
    outflow = g * v
    out.bctyp = np.where(flow_type, 2, 0)
    out.bcprfl = np.array([float(f"{x:f}") for x in np.where(flow_type, -outflow[boundary], inlet_pressure_mmhg)])

    # self-checks on the network as it is written
    near = (
        f"; the target inflow is {target / limit:.6g} of the limit, near which c and the end conductances grow "
        "without bound"
        if target is not None and target > 0.99 * limit
        else ""
    )
    written_flow = np.zeros(n)
    written_flow[boundary] = out.bcprfl * flow_type  # outflows negative
    for t in tree_order:
        mine = tree[inlets] == t
        inflow, written_outflow = inlet_flow[mine].sum(), -written_flow[tree == t].sum()
        bound = 5e-7 * np.sum(tree[outlets] == t) + 1e-9 * inflow  # half a unit of %f per written flow, plus solves
        if not abs(written_outflow - inflow) <= bound:
            raise RuntimeError(
                f"tree {tree_id[t]}: the written outflows sum to {written_outflow:.9g} nl/min but the inflow is "
                f"{inflow:.9g} nl/min (allowed {bound:.3g}){near}"
            )
    ends = np.concatenate([inlets, outlets])
    written_inlet = out.bcprfl[~flow_type][0]
    written = venous_pressure_mmhg + potentials(
        laplacian, is_inlet, np.full(n, written_inlet - venous_pressure_mmhg), np.zeros(n), 0.0, -written_flow
    )
    rounding = np.abs(written[ends] - p[ends])
    if not rounding.max() <= tolerance:
        raise RuntimeError(
            f"the 6 decimals of the written flows move the pressure of end node {ends[np.argmax(rounding)] + 1} by "
            f"{rounding.max():.3g} mmHg, more than 1e-6 of the pressure difference: Network.dat cannot hold this "
            f"network{near}"
        )
    check = netflow.simulate(out, rheology, solver="direct")
    error = np.abs(check.nodpress[ends] - p[ends])
    if not (check.converged and error.max() <= tolerance):
        raise RuntimeError(
            f"netflow's pressure at end node {ends[np.argmax(error)] + 1} differs from the direct solve by "
            f"{error.max():.3g} mmHg (converged {check.converged}){near}"
        )

    # report
    trees = []
    for t in tree_order:
        own = outlets[tree[outlets] == t]
        trees.append(
            {
                "tree": tree_id[t],
                "inlets": [
                    {
                        "node": int(i) + 1,
                        "inflow_nl_min": float(inlet_flow[k]),
                        "first_segment_velocity_mm_s": float(
                            4000.0 / 60.0 * inlet_flow[k] / (np.pi * diam[neighbours_new[i][0][1]] ** 2)
                        ),
                    }
                    for k, i in enumerate(inlets)
                    if tree[i] == t
                ],
                "total_outflow_nl_min": float(outflow[own].sum()),
                "outlets": len(own),
                "capped_outlets": int(np.sum(end_diameter[own] > capped[own])),
            }
        )
    label_report = [
        {
            **labels[k],
            "node": int(names[leaf]) if labels[k]["label"] == "closed" else int(new_index[leaf]) + 1,
            "node_numbering": "input" if labels[k]["label"] == "closed" else "output",
            "distance_um": d,
        }
        for k, leaf, d in sorted(closed + inlet_rows)
    ]
    note = {leaf: labels[k]["note"] for k, leaf, _ in closed + inlet_rows}
    rows = []
    for i in np.flatnonzero((degree == 1) | ((degree_out == 1) & ~gone)):
        j = new_index[i]
        if gone[i]:
            segments = terminal_branch(i, neighbours, degree)[2][:END_SEGMENTS]
            values = ["", "closed", float(np.median(diam_in[segments])), "", "", "", ""]
        elif is_inlet[j]:
            values = [j + 1, "inlet", end_diameter[j], "", "", p[j], inlet_flow[list(inlets).index(j)]]
        else:
            values = [j + 1, "outlet", end_diameter[j], capped[j], g[j], p[j], -outflow[j]]
        node, kind, *fields = values
        rows.append([node, tree_id[int(part[i])], *network.cnode[i], kind, *fields, note.get(int(i), "")])
    report = {
        "c": end_constant,
        "c_found": target is not None,
        "target_inflow_nl_min": target,
        "limit_inflow_nl_min": limit,
        "rounding_pressure_change_mmhg": float(rounding.max()),
        "trees": trees,
        "labels": label_report,
        "ends": rows,
    }
    return out, new_index, report


def main(argv: list[str] | None = None) -> dict:
    """Parse the command line, read and check the tree folder and labels, and write the new folder.

    Args:
        argv: Command line arguments (None: sys.argv).

    Returns:
        The report of set_end_boundaries, as written to end_boundaries.json (without the end rows).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tree", type=Path, help="finished tree folder (Network.dat, RheolParams.dat, tree.swc, ...)")
    parser.add_argument("--output-dir", type=Path, required=True, help="new folder for the output")
    parser.add_argument("--end-labels", type=Path, required=True, help="CSV with x_um,y_um,z_um,label,note")
    parser.add_argument("--inlet-pressure-mmhg", type=float, default=62.0, help="pressure at every inlet (62)")
    parser.add_argument(
        "--venous-pressure-mmhg", type=float, default=6.0, help="pressure behind every end conductance (6)"
    )
    given = parser.add_mutually_exclusive_group()
    given.add_argument("--inlet-velocity-cm-s", type=float, help="velocity at the calibration inlet (default 3.4)")
    given.add_argument("--end-constant", type=float, help="c of g = c * d^3 in nl/min/mmHg/um^3 (not found)")
    parser.add_argument(
        "--snap-distance-um", type=float, default=50.0, help="largest distance from a label point to its leaf (50)"
    )
    args = parser.parse_args(argv)
    velocity = args.inlet_velocity_cm_s
    if velocity is None and args.end_constant is None:
        velocity = 3.4
    tree, output = args.tree.resolve(), args.output_dir.resolve()
    if output == tree:
        parser.error("the output folder must not be the input folder")
    if output.exists() and not (output.is_dir() and not any(output.iterdir())):
        parser.error(f"{output} exists and is not an empty folder")
    try:
        with open(args.end_labels, encoding="utf-8", newline="") as handle:
            table = list(csv.reader(handle))
        if not table or table[0] != LABEL_COLUMNS:
            raise ValueError(f"{args.end_labels}: the header must be {','.join(LABEL_COLUMNS)}")
        labels = []
        for k, row in enumerate(table[1:], start=1):
            if len(row) != len(LABEL_COLUMNS):
                raise ValueError(f"{args.end_labels}: row {k} has {len(row)} fields, not {len(LABEL_COLUMNS)}")
            try:
                point = [float(v) for v in row[:3]]
            except ValueError as err:
                raise ValueError(f"{args.end_labels}: row {k}: {err}") from err
            labels.append(dict(zip(LABEL_COLUMNS, [*point, row[3].strip(), row[4]])))
        network = netflow.Network.from_file(tree / "Network.dat")
        rheology = netflow.RheolParams.from_file(tree / "RheolParams.dat")
        contour = (tree / "ContourParams.dat").read_bytes()
        swc_lines = (tree / "tree.swc").read_text(encoding="utf-8").splitlines()
        ids = np.loadtxt(tree / "tree.swc", comments="#", ndmin=2)[:, 0].astype(np.int64)
        radius = read_swc(tree / "tree.swc")[1]
        position = np.argsort(ids)
        rows_of_nodes = position[
            np.searchsorted(ids[position], np.asarray(network.nodname, dtype=np.int64)).clip(0, len(ids) - 1)
        ]
        if len(ids) != len(network.nodname) or not np.array_equal(ids[rows_of_nodes], network.nodname):
            raise ValueError(f"{tree / 'tree.swc'}: its ids are not the Network.dat node names")
        out, new_index, report = set_end_boundaries(
            network,
            rheology,
            labels,
            inlet_pressure_mmhg=args.inlet_pressure_mmhg,
            venous_pressure_mmhg=args.venous_pressure_mmhg,
            inlet_velocity_cm_s=velocity,
            end_constant=args.end_constant,
            snap_distance_um=args.snap_distance_um,
        )
    except (OSError, ValueError) as err:
        parser.error(" ".join(str(err).split()))
    new_radius = radius[rows_of_nodes][new_index >= 0]

    # tree.swc: each tree rooted at its first inlet; the builder's inlet points replaced by this run's inlets
    n = len(out.nodname)
    e = out.segnodname - 1
    graph = coo_matrix((np.ones(len(e)), tuple(e.T)), shape=(n, n)).tocsr()
    parent = np.full(n, -1)
    for t in report["trees"]:
        root = t["inlets"][0]["node"] - 1
        reached, predecessor = breadth_first_order(graph, root, directed=False)
        parent[reached[1:]] = predecessor[reached[1:]]
    inlet_points = "; ".join(
        " ".join(repr(float(v)) for v in out.cnode[i["node"] - 1]) for t in report["trees"] for i in t["inlets"]
    )
    header = [line for line in swc_lines if line.startswith("#") and not line.startswith("# inlet points")]
    at = max(len(header) - 1, 0)  # before the column line
    header[at:at] = [
        f"# end boundaries by scripts/set_end_boundaries.py from {args.tree} with labels {args.end_labels}; each "
        + "tree rooted at its first inlet",
        f"# inlet points (x y z um, the inlet nodes of this run, tree by tree): {inlet_points}",
    ]
    lines = header + [
        f"{i + 1} 0 {x:.6f} {y:.6f} {z:.6f} {r:.6f} {parent[i] + 1 if parent[i] >= 0 else -1}"
        for i, ((x, y, z), r) in enumerate(zip(out.cnode, new_radius))
    ]

    output.mkdir(parents=True, exist_ok=True)
    out.to_file(output / "Network.dat")
    smallest = min(i["inflow_nl_min"] for t in report["trees"] for i in t["inlets"])
    rheology.qtol = 1e-6 * smallest
    rheology.to_file(output / "RheolParams.dat")
    (output / "ContourParams.dat").write_bytes(contour)
    (output / "tree.swc").write_text("\n".join(lines) + "\n", encoding="utf-8")
    zyx, radius_out, parent_out = read_swc(output / "tree.swc")
    tables = skeleton_tables(
        np.arange(1, n + 1), zyx[:, ::-1], radius_out, parent_out, netflow.Network.from_file(output / "Network.dat")
    )
    for name, table in zip(("tree.nodes.csv", "tree.segments.csv"), tables):
        with open(output / name, "w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(table)
    with open(output / "end_boundaries.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(END_COLUMNS)
        for row in report["ends"]:
            writer.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in row])
    sources = []
    for path in (tree, args.end_labels.resolve()):
        try:
            sources.append(Path(os.path.relpath(path, output)).as_posix())
        except ValueError:  # Windows: no path from one drive to another
            sources.append(str(path))
    summary = {
        "input_folder": sources[0],
        "labels_file": sources[1],
        "inlet_pressure_mmhg": args.inlet_pressure_mmhg,
        "venous_pressure_mmhg": args.venous_pressure_mmhg,
        "inlet_velocity_cm_s": velocity,
        **{k: v for k, v in report.items() if k != "ends"},
    }
    (output / "end_boundaries.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    for t in report["trees"]:
        inflows = ", ".join(f"node {i['node']} {i['inflow_nl_min']:.4g}" for i in t["inlets"])
        print(
            f"tree {t['tree']}: inlets {inflows} nl/min; {t['outlets']} outlets ({t['capped_outlets']} capped), "
            f"outflow {t['total_outflow_nl_min']:.6g} nl/min"
        )
    print(f"c = {report['c']:.6g} nl/min/mmHg/um^3 ({'found' if report['c_found'] else 'given'}); wrote {output}")
    return summary


if __name__ == "__main__":
    main()
