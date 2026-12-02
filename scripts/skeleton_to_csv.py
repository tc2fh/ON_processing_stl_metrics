#!/usr/bin/env python3
"""Export an SWC skeleton as two CSV tables from which vessel geometry can be rebuilt and meshed.

Input is an SWC file (columns id type x y z radius parent, um) and, optionally, the NetFlow Network.dat made
from it by scripts/swc_to_netflow.py. Two files come out, both utf-8 with a header row:

PREFIX.nodes.csv, one row per SWC node in file order: node_id (SWC id), x_um, y_um, z_um (position), radius_um,
tree_id (1-based connected component, numbered by first row), degree (number of connected nodes), node_type
(isolated, end, path or branch for degree 0, 1, 2 or >= 3), neighbor_ids (ids of connected nodes, ascending,
joined with ";"). With --network also bc_flow_nl_min (boundary flow in nl/min, positive into the network, on
nodes with a flow boundary condition) and bc_pressure_mmhg (boundary pressure in mmHg, on pressure nodes).

PREFIX.segments.csv, one row per edge: segment_id, start_node and end_node (node_id values), diameter_um
(vessel diameter), length_um (straight distance between the end nodes), branch_id (1-based id of the unbranched
run of segments, numbered by first segment; segments belong to one branch when they meet at a degree 2 node).
Without --network a segment is made for each non-root SWC node (start) and its parent (end) with diameter equal
to the sum of the end radii, the rule swc_to_netflow.py applies to its cleaned radii. With --network the ids,
ends (in the Network.dat's start to end order) and diameters are those of the Network.dat, whose node names and
connectivity must equal the SWC file's and whose coordinates must agree within 1e-5 um; the diameters are not
compared with the radii.

All values are exported as read, written with six decimals; nothing is cleaned or repaired.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import netflow
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scripts.swc_to_netflow import read_swc

NODE_TYPES = ("isolated", "end", "path", "branch")


def skeleton_tables(
    ids: np.ndarray,
    xyz: np.ndarray,
    radius: np.ndarray,
    parent: np.ndarray,
    network: netflow.Network | None = None,
) -> tuple[list[list[str]], list[list[str]]]:
    """Build the node and segment tables of a skeleton, checked against a Network.dat when one is given.

    Args:
        ids: (N,) unique SWC ids in file order.
        xyz: (N, 3) node positions (x, y, z) in um.
        radius: (N,) node radii in um.
        parent: (N,) row index of each node's parent, -1 for roots.
        network: Optional network whose node names are the SWC ids; it supplies the segments and the boundary
            columns.

    Returns:
        The nodes table and the segments table, each a list of string rows whose first row is the header.

    Raises:
        ValueError: If a child-parent pair of the SWC file repeats or a node is its own parent, or if the
            network differs from the SWC file in node names, coordinates (more than 1e-5 um) or the set of
            undirected node pairs, repeats a node name or a node pair, or has a boundary node that is not a node
            or is listed twice.
    """
    count = len(ids)
    children = np.flatnonzero(parent >= 0)
    swc_pairs = np.column_stack([children, parent[children]])
    swc_keys = np.sort(swc_pairs, axis=1)
    if (swc_keys[:, 0] == swc_keys[:, 1]).any() or len(np.unique(swc_keys, axis=0)) != len(swc_keys):
        raise ValueError("a child-parent pair of the SWC file repeats or a node is its own parent")
    order = np.argsort(ids)

    def rows_of(names: np.ndarray) -> np.ndarray:
        """Find the SWC row of node ids.

        Args:
            names: Integer array of node ids, any shape.

        Returns:
            Array of the same shape with the row of each id, -1 where the id is not a node.
        """
        position = np.minimum(np.searchsorted(ids[order], names), count - 1)
        return np.where(ids[order][position] == names, order[position], -1)

    if network is None:
        edges = swc_pairs
        segment_id = np.arange(1, len(edges) + 1)
        diameter = radius[edges[:, 0]] + radius[edges[:, 1]]
    else:
        names = np.asarray(network.nodname, dtype=np.int64)
        if not np.array_equal(np.sort(names), ids[order]):
            raise ValueError(
                f"Network.dat node names differ from the SWC ids: {len(set(names.tolist()) - set(ids.tolist()))} "
                f"only in Network.dat, {len(set(ids.tolist()) - set(names.tolist()))} only in the SWC file, "
                f"{len(names) - len(set(names.tolist()))} repeated in Network.dat"
            )
        row = rows_of(names)
        worst = np.abs(xyz[row] - network.cnode).max() if count else 0.0
        if not worst <= 1e-5:  # also true for a NaN coordinate
            raise ValueError(f"Network.dat node coordinates differ from the SWC file by up to {worst:g} um")
        edges = rows_of(np.asarray(network.segnodname, dtype=np.int64))
        keys = np.sort(edges, axis=1)
        if len(np.unique(keys, axis=0)) != len(keys):
            raise ValueError("Network.dat has a segment whose node pair repeats")
        swc_set, net_set = set(map(tuple, swc_keys.tolist())), set(map(tuple, keys.tolist()))
        if swc_set != net_set:
            raise ValueError(
                f"Network.dat segments differ from the SWC edges: {len(net_set - swc_set)} only in Network.dat, "
                f"{len(swc_set - net_set)} only in the SWC file"
            )
        segment_id = np.asarray(network.segname, dtype=np.int64)
        diameter = np.asarray(network.diam, dtype=float)
    length = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)

    def components(size: int, links: np.ndarray) -> np.ndarray:
        """Label the connected components of an undirected graph.

        Args:
            size: Number of graph nodes.
            links: (E, 2) pairs of graph node indices.

        Returns:
            (size,) component label of each graph node, 1-based and numbered in order of first appearance.
        """
        graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(size, size))
        labels = connected_components(graph, directed=False)[1]
        _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
        return np.argsort(np.argsort(first))[inverse.ravel()] + 1

    degree = np.bincount(swc_pairs.ravel(), minlength=count)
    tree_id = components(count, swc_pairs)
    ends = np.argsort(edges.ravel(), kind="stable")
    sorted_nodes, sorted_segments = edges.ravel()[ends], ends // 2
    first = np.searchsorted(sorted_nodes, np.arange(count))
    path = np.flatnonzero(degree == 2)
    links = np.column_stack([sorted_segments[first[path]], sorted_segments[first[path] + 1]])
    branch_id = components(len(edges), links)

    neighbors = [[] for _ in range(count)]
    for a, b in swc_pairs.tolist():
        neighbors[a].append(int(ids[b]))
        neighbors[b].append(int(ids[a]))
    header = ["node_id", "x_um", "y_um", "z_um", "radius_um", "tree_id", "degree", "node_type", "neighbor_ids"]
    flow = [""] * count
    pressure = [""] * count
    if network is not None:
        header += ["bc_flow_nl_min", "bc_pressure_mmhg"]
        boundary = rows_of(np.asarray(network.bcnodname, dtype=np.int64))
        if (boundary < 0).any() or len(np.unique(boundary)) != len(boundary):
            raise ValueError("Network.dat has a boundary node that is not a node or that is listed twice")
        for node, kind, value in zip(boundary.tolist(), network.bctyp, network.bcprfl):
            (pressure if kind == 0 else flow)[node] = f"{value:.6f}"
    nodes = [header]
    for i in range(count):
        row = [
            str(ids[i]),
            *(f"{c:.6f}" for c in xyz[i]),
            f"{radius[i]:.6f}",
            str(tree_id[i]),
            str(degree[i]),
            NODE_TYPES[min(degree[i], 3)],
            ";".join(map(str, sorted(neighbors[i]))),
        ]
        nodes.append(row + [flow[i], pressure[i]] if network is not None else row)
    segments = [["segment_id", "start_node", "end_node", "diameter_um", "length_um", "branch_id"]]
    for s in range(len(edges)):
        segments.append(
            [
                str(segment_id[s]),
                str(ids[edges[s, 0]]),
                str(ids[edges[s, 1]]),
                f"{diameter[s]:.6f}",
                f"{length[s]:.6f}",
                str(branch_id[s]),
            ]
        )
    return nodes, segments


def main() -> None:
    """Parse the command line, read the SWC file (and Network.dat) and write the nodes and segments CSV files.

    The segments whose exported length is zero and the nodes whose exported radius is not positive are counted
    on stdout, because a geometry builder cannot use them as they are.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("swc", type=Path, help="input SWC file (um)")
    parser.add_argument("--network", type=Path, help="Network.dat made from this SWC file; supplies the segments")
    parser.add_argument("--output-prefix", type=Path, help="output path prefix (default: the SWC path without suffix)")
    args = parser.parse_args()
    prefix = args.output_prefix or args.swc.with_suffix("")
    try:
        zyx, radius, parent = read_swc(args.swc)
        ids = np.loadtxt(args.swc, comments="#", ndmin=2)[:, 0].astype(np.int64)
        network = netflow.Network.from_file(args.network) if args.network else None
        nodes, segments = skeleton_tables(ids, zyx[:, ::-1], radius, parent, network)
        paths = [Path(f"{prefix}.nodes.csv"), Path(f"{prefix}.segments.csv")]
        for path, table in zip(paths, (nodes, segments)):
            with open(path, "w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, lineterminator="\n").writerows(table)
    except (OSError, ValueError) as err:
        parser.error(" ".join(str(err).split()))
    print(
        f"nodes {len(nodes) - 1}, segments {len(segments) - 1}, trees {max(int(r[5]) for r in nodes[1:])}, "
        f"branches {max((int(r[5]) for r in segments[1:]), default=0)}, wrote {paths[0]} and {paths[1]}"
    )
    print(
        f"values a geometry builder must handle: {sum(float(r[4]) == 0 for r in segments[1:])} zero-length "
        f"segments, {sum(not float(r[4]) > 0 for r in nodes[1:])} radii that are not positive"
    )


if __name__ == "__main__":
    main()
