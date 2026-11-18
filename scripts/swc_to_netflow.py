#!/usr/bin/env python3
"""Convert the largest tree of an SWC skeleton into NetFlow input files (no GUI dependencies).

read_swc loads and validates an SWC file. The tree is cleaned (zero-length edges merged, radii median filtered
along branches and floored at a minimum), turned into a NetFlow network (one segment per skeleton edge, diameter = sum of the end
radii), given an inflow at the leaf with the largest x and outlets at all other leaves, and
written as Network.dat, RheolParams.dat and ContourParams.dat plus the converted tree as tree.swc.

The inflow is the inlet velocity times the lumen area of the inlet's tip vessel. The tip diameter of a
leaf is twice the median raw radius over its terminal branch (the leaf up to, not including, the branch
point or leaf at the other end of the branch), at least twice the minimum radius; it is robust against
radius spikes at the very end of a branch. The default inlet velocity, 3.4 cm/s, is the mean velocity in
the central retinal artery: total retinal blood flow 44.0 uL/min (Garhofer et al. 2012,
doi 10.1167/iovs.11-8624) through a 166 um lumen (Pemp et al. 2013, doi 10.1111/aos.12069). The simulated
inlet segment keeps its filtered diameter, so the simulated inlet velocity differs slightly from the
requested one (33.1 vs 34 mm/s on the real tree).

Outlets follow one of two rules. With "pressure" every outlet is held at the same pressure, which lets
most of the flow leave through the outlets closest to the inlet. With "murray" the inflow is divided
among the outlets in proportion to the cube of their tip diameter, each capped at the inlet's tip diameter
because no daughter vessel is wider than its parent (Murray 1926, Proc Natl Acad Sci 12:207-214); one
outlet, the leaf with the smallest x, holds the pressure reference and carries its own share.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import netflow
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PERCENTILES = (1, 5, 50, 95, 99, 100)


def read_swc(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read and validate an SWC file, reversing its xyz coordinates to napari's (z, y, x) order.

    Args:
        path: SWC file (columns id type x y z radius parent, '#' comment lines). Ids and parent ids must be
            integral, ids unique and coordinates finite; radii may be non-finite. A root has parent -1; any other
            parent id (including 0, unless a node has id 0) must be the id of a node of the file.

    Returns:
        (N, 3) zyx coordinates in um, (N,) radii in um and (N,) row index of each node's parent
        (-1 for roots).

    Raises:
        ValueError: If the file cannot be parsed, has no data rows or fewer than 7 columns, has non-integral
            or duplicate ids, non-finite coordinates or a parent id that is neither -1 nor a node id.
        OSError: If the file cannot be read.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # numpy warns about a file without data rows
            table = np.loadtxt(path, comments="#", ndmin=2)
    except ValueError as error:
        raise ValueError(f"{path}: cannot parse SWC file: {error}") from error
    if not table.size:
        raise ValueError(f"{path}: SWC file has no data rows")
    if table.shape[1] < 7:
        raise ValueError(f"{path}: SWC rows need 7 columns (id type x y z radius parent), found {table.shape[1]}")
    if not (np.isfinite(table[:, [0, 6]]).all() and (table[:, [0, 6]] == np.round(table[:, [0, 6]])).all()):
        raise ValueError(f"{path}: SWC ids and parent ids must be integers")
    if not np.isfinite(table[:, 2:5]).all():
        raise ValueError(f"{path}: SWC coordinates must be finite")
    ids, parent_ids = table[:, 0].astype(np.int64), table[:, 6].astype(np.int64)
    unique_ids, counts = np.unique(ids, return_counts=True)
    if (counts > 1).any():
        raise ValueError(f"{path}: duplicate node id {unique_ids[counts > 1][0]}")
    order = np.argsort(ids)
    parent = np.full(len(ids), -1, dtype=np.int64)
    has_parent = parent_ids != -1
    position = np.minimum(np.searchsorted(ids[order], parent_ids[has_parent]), len(ids) - 1)
    unknown = ids[order][position] != parent_ids[has_parent]
    if unknown.any():
        raise ValueError(
            f"{path}: parent id {parent_ids[has_parent][unknown][0]} is not a node of the file "
            "(roots must use parent -1)"
        )
    parent[has_parent] = order[position]
    return table[:, 2:5][:, ::-1].copy(), table[:, 5].copy(), parent


def _components(count: int, edges: np.ndarray) -> tuple[int, np.ndarray]:
    """Label the connected components of an undirected graph.

    Args:
        count: Number of nodes.
        edges: (E, 2) node index pairs.

    Returns:
        The number of components and the (count,) component label of each node.
    """
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    return connected_components(graph, directed=False)


def swc_tree_to_network(
    coordinates_xyz: np.ndarray,
    radius: np.ndarray,
    parent: np.ndarray,
    *,
    inlet_velocity_cm_s: float,
    outlet_pressure_mmhg: float,
    inlet_hematocrit: float,
    min_radius_um: float,
    median_window: int,
    outlet_rule: str,
) -> tuple[netflow.Network, np.ndarray, dict]:
    """Clean the largest tree of an SWC skeleton and build the NetFlow network for it.

    Args:
        coordinates_xyz: (N, 3) node positions (x, y, z) in um.
        radius: (N,) raw node radii in um; non-finite values are ignored by the median filter.
        parent: (N,) row index of each node's parent, -1 for roots.
        inlet_velocity_cm_s: Mean velocity at the inlet in cm/s, converted to an inflow with the lumen area of
            the inlet tip diameter (so not exactly the velocity in the simulated inlet segment).
        outlet_pressure_mmhg: Pressure in mmHg at every outlet (rule "pressure") or at the reference outlet
            (rule "murray").
        inlet_hematocrit: Discharge hematocrit of all segments and boundary nodes.
        min_radius_um: Radius floor in um; it also floors the tip radii.
        median_window: Number of consecutive nodes of the running median along a branch.
        outlet_rule: "pressure" holds every outlet at outlet_pressure_mmhg; "murray" splits the inflow among all
            outlets in proportion to the cube of their tip diameter, capped at the inlet tip diameter, and
            holds the outlet with the smallest x at outlet_pressure_mmhg.

    Returns:
        The network (node and segment names start at 1), the filtered radius of each network node in um
        and a report dict (counts, the number of merged zero-length edges, the number of nodes whose filtered
        radius is the minimum radius because it was below it or no branch gave a finite vote, raw and filtered
        radius percentiles,
        inlet node name, coordinates, tip and segment diameter and inflow in nl/min, the outlet rule and, for
        "murray", the reference outlet, its share, the number of outlets capped at the inlet tip diameter, the
        share each of them gets and the five largest uncapped shares as (node name, tip diameter, share)).
        The simulated segment diameters are not affected by tip diameters and the cap; those only set the
        inflow and the flow split.

    The tip diameter of a leaf is twice the median of the finite raw radii of the nodes of its terminal
    branch, from the leaf up to but excluding the branch point or leaf at the other end of the branch,
    raised to twice min_radius_um (and equal to that if no radius is finite). A leaf attached directly to a
    branch point therefore uses its own radius, and one with a single interior node the mean of the two radii.
    A merged leaf contributes the largest finite radius of the nodes merged.

    Ties resolve to the lowest node index: of several equally large trees the one containing the lowest
    node is kept, and of several leaves with the same largest x the lowest becomes the inlet. A node
    merged from zero-length edges takes the largest finite raw radius of the nodes merged. A window
    without a finite radius votes NaN at a branch point; the minimum radius is used only when no
    branch gives a finite vote.

    Raises:
        ValueError: If a coordinate is not finite, outlet_rule is unknown, median_window is not an odd integer
            >= 1, the velocity or the minimum radius is not positive and finite, the outlet pressure is not finite,
            the hematocrit is outside [0, 1), the largest connected component is not a tree (it has a cycle, e.g.
            mutual or self parents) or it has fewer than two nodes after merging zero-length edges.
    """
    if not np.isfinite(coordinates_xyz).all():
        raise ValueError("node coordinates must be finite")
    if outlet_rule not in ("murray", "pressure"):
        raise ValueError(f"outlet rule must be 'murray' or 'pressure', not {outlet_rule!r}")
    if median_window < 1 or median_window % 2 == 0:
        raise ValueError("median window must be an odd integer >= 1")
    if not 0 < inlet_velocity_cm_s < np.inf:
        raise ValueError("inlet velocity must be positive and finite")
    if not np.isfinite(outlet_pressure_mmhg):
        raise ValueError("outlet pressure must be finite")
    if not 0 <= inlet_hematocrit < 1:
        raise ValueError("inlet hematocrit must be in [0, 1)")
    if not 0 < min_radius_um < np.inf:
        raise ValueError("minimum radius must be positive and finite")
    parent_edges = np.flatnonzero(parent >= 0)
    edges = np.column_stack([parent_edges, parent[parent_edges]])
    _, labels = _components(len(radius), edges)
    keep = np.flatnonzero(labels == np.bincount(labels).argmax())
    new_index = np.full(len(radius), -1)
    new_index[keep] = np.arange(len(keep))
    edges = new_index[edges[np.isin(edges[:, 0], keep)]]
    if len(edges) != len(keep) - 1:
        raise ValueError(f"the largest connected component is not a tree: {len(keep)} nodes but {len(edges)} edges")
    xyz, raw = coordinates_xyz[keep], np.where(np.isfinite(radius[keep]), radius[keep], np.nan)

    zero = np.all(xyz[edges[:, 0]] == xyz[edges[:, 1]], axis=1)
    count, merged_label = _components(len(keep), edges[zero])
    if count < 2:
        raise ValueError("the largest tree has fewer than two nodes after merging zero-length edges")
    merged_raw = np.full(count, np.nan)
    np.fmax.at(merged_raw, merged_label, raw)
    xyz, raw = xyz[np.unique(merged_label, return_index=True)[1]], merged_raw
    edges = merged_label[edges[~zero]]
    degree = np.bincount(edges.ravel(), minlength=count)
    neighbors = [[] for _ in range(count)]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)

    votes = [[] for _ in range(count)]
    tip = np.full(count, 2 * min_radius_um)
    for start in np.flatnonzero(degree != 2):
        for second in neighbors[start]:
            chain = [start, second]
            while degree[chain[-1]] == 2:
                chain.append(next(n for n in neighbors[chain[-1]] if n != chain[-2]))
            terminal = raw[chain[:-1]][np.isfinite(raw[chain[:-1]])]
            if degree[start] == 1 and len(terminal):
                tip[start] = max(2 * np.median(terminal), 2 * min_radius_um)
            if chain[-1] < start:
                continue
            values = raw[chain]
            for k, node in enumerate(chain):
                window = values[max(0, k - median_window // 2) : k - median_window // 2 + median_window]
                window = window[np.isfinite(window)]
                votes[node].append(np.median(window) if len(window) else np.nan)
    finite_votes = [[x for x in v if np.isfinite(x)] for v in votes]
    filtered = np.array([np.median(v) if v else np.nan for v in finite_votes])
    raised = int(np.sum(~(filtered >= min_radius_um)))
    filtered = np.where(filtered >= min_radius_um, filtered, min_radius_um)

    segment_diameter = filtered[edges[:, 0]] + filtered[edges[:, 1]]
    leaves = np.flatnonzero(degree == 1)
    inlet = leaves[np.argmax(xyz[leaves, 0])]
    inlet_diameter = segment_diameter[np.flatnonzero((edges == inlet).any(axis=1))[0]]
    inflow = inlet_velocity_cm_s * 1e4 * np.pi * tip[inlet] ** 2 / 4 * 60 / 1e6
    outlets = leaves[leaves != inlet]
    boundary = np.concatenate([[inlet], outlets])
    bctyp = np.where(boundary == inlet, 2, 0)
    bcprfl = np.where(boundary == inlet, inflow, outlet_pressure_mmhg)
    if outlet_rule == "murray":
        is_capped = tip[outlets] > tip[inlet]
        capped = np.minimum(tip[outlets], tip[inlet])
        share = capped**3 / np.sum(capped**3)
        reference = outlets[np.argmin(xyz[outlets, 0])]
        bctyp = np.where(boundary == reference, 0, 2)
        bcprfl = np.concatenate([[inflow], np.where(outlets == reference, outlet_pressure_mmhg, -inflow * share)])
    segments = len(edges)
    network = netflow.Network(
        title=f"Network from SWC tree with {count} nodes",
        box=tuple(np.maximum(np.ptp(xyz, axis=0), 1.0)),
        grid=(1, 1, 1),
        lb=0.0,
        maxl=float(np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1).max()),
        nodsegm=int(degree.max()),
        segname=np.arange(1, segments + 1),
        segtyp=np.full(segments, 5),
        segnodname=edges + 1,
        diam=segment_diameter,
        q=np.zeros(segments),
        hd=np.full(segments, inlet_hematocrit),
        nodname=np.arange(1, count + 1),
        cnode=xyz,
        bcnodname=boundary + 1,
        bctyp=bctyp,
        bcprfl=bcprfl,
        bchd=np.full(len(boundary), inlet_hematocrit),
    )
    report = {
        "nodes": count,
        "segments": segments,
        "leaves": len(leaves),
        "merged_zero_length_edges": int(zero.sum()),
        "raised_to_minimum": raised,
        "raw_percentiles": np.nanpercentile(raw, PERCENTILES),
        "filtered_percentiles": np.percentile(filtered, PERCENTILES),
        "inlet_node": int(inlet) + 1,
        "inlet_xyz": xyz[inlet],
        "inlet_tip_diameter": float(tip[inlet]),
        "inlet_diameter": float(inlet_diameter),
        "inlet_flow": float(inflow),
        "outlets": len(outlets),
        "outlet_rule": outlet_rule,
    }
    if outlet_rule == "murray":
        report |= {
            "reference_node": int(reference) + 1,
            "reference_xyz": xyz[reference],
            "reference_share": float(share[outlets == reference][0]),
            "capped_outlets": int(is_capped.sum()),
            "capped_share": float(tip[inlet] ** 3 / np.sum(capped**3)),
            "top_shares": [
                (int(outlets[i]) + 1, float(tip[outlets[i]]), float(share[i]))
                for i in np.flatnonzero(~is_capped)[np.argsort(-share[~is_capped])[:5]]
            ],
        }
    return network, filtered, report


def main() -> None:
    """Parse the command line, convert the SWC file and write the NetFlow input files and tree.swc.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swc", type=Path, help="input SWC file (um)")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for the output files")
    parser.add_argument(
        "--inlet-velocity-cm-s",
        type=float,
        default=3.4,
        help="mean inlet velocity in cm/s; the default is the mean velocity in the central retinal artery: "
        "total retinal blood flow 44.0 uL/min (Garhofer et al. 2012, doi 10.1167/iovs.11-8624) through a "
        "166 um lumen (Pemp et al. 2013, doi 10.1111/aos.12069)",
    )
    parser.add_argument("--outlet-pressure-mmhg", type=float, default=0.0)
    parser.add_argument("--outlet-rule", choices=("murray", "pressure"), default="murray")
    parser.add_argument("--inlet-hematocrit", type=float, default=0.45)
    parser.add_argument("--min-radius-um", type=float, default=6.0)
    parser.add_argument("--median-window", type=int, default=5)
    args = parser.parse_args()

    try:
        zyx, radius, parent = read_swc(args.swc)
        network, filtered, report = swc_tree_to_network(
            zyx[:, ::-1],
            radius,
            parent,
            inlet_velocity_cm_s=args.inlet_velocity_cm_s,
            outlet_pressure_mmhg=args.outlet_pressure_mmhg,
            inlet_hematocrit=args.inlet_hematocrit,
            min_radius_um=args.min_radius_um,
            median_window=args.median_window,
            outlet_rule=args.outlet_rule,
        )
    except (OSError, ValueError) as err:
        parser.error(" ".join(str(err).split()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    network.to_file(args.output_dir / "Network.dat")
    netflow.RheolParams(
        consthd=args.inlet_hematocrit, qtol=1e-6 * report["inlet_flow"], phaseseparation=False
    ).to_file(args.output_dir / "RheolParams.dat")
    low, high = network.cnode.min(axis=0), network.cnode.max(axis=0)
    z = network.cnode[:, 2].mean()
    corners = [(low[0], low[1]), (high[0], low[1]), (low[0], high[1])]
    labels = ["origin of plane slice", "corner of plane slice", "corner of plane slice"]
    (args.output_dir / "ContourParams.dat").write_text(
        "".join(f"{x:f} {y:f} {z:f}\t{text}\n" for (x, y), text in zip(corners, labels)),
        encoding="latin-1",
        newline="\n",
    )
    tree_parent = np.zeros(len(filtered), dtype=int)
    tree_parent[network.segnodname[:, 0] - 1] = network.segnodname[:, 1]
    swc_lines = [
        f"# largest tree of {args.swc} converted by scripts/swc_to_netflow.py",
        "# units: um (x y z radius); radii median filtered; ids = Network.dat node names; parent -1 = root",
        "# id type x y z radius parent",
    ]
    for i, ((node_x, node_y, node_z), r) in enumerate(zip(network.cnode, filtered)):
        swc_lines.append(
            f"{i + 1} 0 {node_x:.6f} {node_y:.6f} {node_z:.6f} {r:.6f} {tree_parent[i] if tree_parent[i] else -1}"
        )
    (args.output_dir / "tree.swc").write_text("\n".join(swc_lines) + "\n", encoding="utf-8")

    print(f"nodes {report['nodes']}, segments {report['segments']}, leaves {report['leaves']}")
    print(
        f"merged zero-length edges {report['merged_zero_length_edges']}, "
        f"radii raised to minimum {report['raised_to_minimum']}"
    )
    print("radius percentiles (um)      " + "  ".join(f"p{p}" if p < 100 else "max" for p in PERCENTILES))
    for name in ("raw", "filtered"):
        print(f"  {name:<8} " + "  ".join(f"{v:.2f}" for v in report[f"{name}_percentiles"]))
    print(
        f"inlet node {report['inlet_node']} at xyz {np.round(report['inlet_xyz'], 2).tolist()}, "
        f"tip diameter {report['inlet_tip_diameter']:.2f} um, segment diameter {report['inlet_diameter']:.2f} um, "
        f"inflow {report['inlet_flow']:.4f} nl/min, outlets {report['outlets']}"
    )
    if report["outlet_rule"] == "pressure":
        print(f"outlet rule pressure: every outlet at {args.outlet_pressure_mmhg} mmHg")
    else:
        print(
            f"outlet rule murray, reference outlet node {report['reference_node']} at xyz "
            f"{np.round(report['reference_xyz'], 2).tolist()}, share {report['reference_share']:.2%}"
        )
        capped = f"outlets capped at the inlet tip diameter: {report['capped_outlets']}"
        print(capped + (f", each with share {report['capped_share']:.2%}" if report["capped_outlets"] else ""))
        print("largest uncapped shares (node, tip diameter um, share):")
        for node, diameter, share in report["top_shares"]:
            print(f"  {node} {diameter:.2f} {share:.2%}")


if __name__ == "__main__":
    main()
