"""Tests for scripts/visualize_top_bodies_skeleton_hover.py: terminal-branch pruning and SWC export."""

import numpy as np

from scripts.visualize_top_bodies_skeleton_hover import prune_terminal_branches, write_swc


def test_prune_terminal_branches_removes_only_short_leaf_paths() -> None:
    edges = np.array(
        [
            [0, 1],
            [0, 2],
            [2, 3],
            [3, 4],
            [0, 5],
            [5, 6],
            [6, 7],
            [7, 8],
        ]
    )

    kept_nodes, kept_edges, branch_count = prune_terminal_branches(edges, 9, 3)

    assert branch_count == 2
    assert kept_nodes.tolist() == [0, 5, 6, 7, 8]
    assert kept_edges.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4]]


def test_prune_terminal_branches_preserves_unbranched_tree() -> None:
    edges = np.array([[0, 1], [1, 2]])

    kept_nodes, kept_edges, branch_count = prune_terminal_branches(edges, 3, 3)

    assert branch_count == 0
    assert kept_nodes.tolist() == [0, 1, 2]
    assert kept_edges.tolist() == edges.tolist()


def read_back(path) -> tuple[set[frozenset], int]:
    """Parse an SWC file into its set of undirected edges (as xyz coordinate pairs) and its root count."""
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    xyz = {int(row[0]): tuple(map(float, row[2:5])) for row in rows}
    edges = {frozenset((xyz[int(row[0])], xyz[int(row[6])])) for row in rows if row[6] != "-1"}
    return edges, sum(row[6] == "-1" for row in rows)


def test_write_swc_roundtrips_the_edge_set_and_lists_parents_first(tmp_path) -> None:
    """Every edge of a forest is stored exactly once, ids are 1-based and parents precede children."""
    coordinates = np.arange(15, dtype=float).reshape(5, 3)
    radii = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    edges = np.array([[2, 1], [1, 0], [4, 3]])
    path = tmp_path / "skeleton.swc"

    write_swc(path, coordinates, radii, edges, "unit test")

    text = path.read_text(encoding="utf-8")
    assert "units: um" in text and "unit test" in text and "close cycles: 0" in text
    rows = [line.split() for line in text.splitlines() if not line.startswith("#")]
    assert [int(row[0]) for row in rows] == [1, 2, 3, 4, 5]
    assert all(int(row[6]) < int(row[0]) for row in rows)
    expected = {frozenset((tuple(coordinates[a]), tuple(coordinates[b]))) for a, b in edges}
    assert read_back(path) == (expected, 2)
    by_xyz = {tuple(map(float, row[2:5])): row for row in rows}
    assert float(by_xyz[(0.0, 1.0, 2.0)][5]) == 1.0


def test_write_swc_drops_and_reports_cycle_closing_edges(tmp_path, capsys) -> None:
    """A triangle plus a tail keeps a spanning tree, drops one edge, and says so in the header and on stdout."""
    coordinates = np.arange(12, dtype=float).reshape(4, 3)
    edges = np.array([[0, 1], [1, 2], [2, 0], [2, 3]])
    path = tmp_path / "cycle.swc"

    write_swc(path, coordinates, np.ones(4), edges, "cycle test")

    kept, roots = read_back(path)
    assert roots == 1 and len(kept) == 3
    assert "# edges dropped because they close cycles: 1" in path.read_text(encoding="utf-8")
    assert "dropped 1 edge" in capsys.readouterr().out
