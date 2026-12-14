"""Tests for scripts/skeleton_to_csv.py: node and segment tables, the Network.dat cross-check and the command line."""

import csv
import sys
from pathlib import Path

import netflow
import numpy as np
import pytest

from scripts.skeleton_to_csv import main
from scripts.swc_to_netflow import swc_tree_to_network

# A Y: node 1 is the root, 2-3 and 4-5 are arms of two nodes, 6 is a one-node arm; all along axes with a 3-4-5 step.
Y_SWC = """# Y tree
1 0 0 0 0 5 -1
2 0 3 4 0 4 1
3 0 3 4 12 3 2
4 0 -10 0 0 2 1
5 0 -10 0 5 1 4
6 0 0 0 7 6 1
"""
OPTIONS = {
    "inlet_velocity_cm_s": 3.4,
    "outlet_pressure_mmhg": 2.0,
    "inlet_hematocrit": 0.4,
    "min_radius_um": 1.0,
    "median_window": 1,
    "outlet_rule": "murray",
}


def read_table(path: Path) -> list[dict[str, str]]:
    """Read a CSV file with a header row into a list of dicts."""
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run(monkeypatch: pytest.MonkeyPatch, *arguments: object) -> None:
    """Run main with the given command line arguments."""
    monkeypatch.setattr(sys, "argv", ["skeleton_to_csv", *map(str, arguments)])
    main()


def write_network(tmp_path: Path) -> Path:
    """Convert tmp_path/y.swc (ids 1..N) through swc_tree_to_network and return the Network.dat path."""
    table = np.loadtxt(tmp_path / "y.swc", comments="#", ndmin=2)
    parent = table[:, 6].astype(int) - 1
    network, _, _ = swc_tree_to_network(table[:, 2:5], table[:, 5], parent, **OPTIONS)
    path = tmp_path / "Network.dat"
    network.to_file(path)
    return path


@pytest.fixture
def y_files(tmp_path: Path) -> Path:
    """Write the Y tree as tmp_path/y.swc and return that path."""
    (tmp_path / "y.swc").write_text(Y_SWC)
    return tmp_path / "y.swc"


def test_y_tree_nodes_and_segments(y_files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Degrees, node types, neighbor ids, coordinates, diameters, lengths and branch ids of a Y tree."""
    run(monkeypatch, y_files)
    nodes = read_table(y_files.with_suffix(".nodes.csv"))
    segments = read_table(y_files.with_suffix(".segments.csv"))

    assert list(nodes[0]) == [
        "node_id", "x_um", "y_um", "z_um", "radius_um", "tree_id", "degree", "node_type", "neighbor_ids"
    ]  # fmt: skip
    assert [n["node_type"] for n in nodes] == ["branch", "path", "end", "path", "end", "end"]
    assert [n["degree"] for n in nodes] == ["3", "2", "1", "2", "1", "1"]
    assert [n["neighbor_ids"] for n in nodes] == ["2;4;6", "1;3", "2", "1;5", "4", "1"]
    assert {n["tree_id"] for n in nodes} == {"1"}
    assert nodes[2]["x_um"] == "3.000000" and nodes[2]["y_um"] == "4.000000" and nodes[2]["z_um"] == "12.000000"
    assert nodes[2]["radius_um"] == "3.000000"

    assert list(segments[0]) == ["segment_id", "start_node", "end_node", "diameter_um", "length_um", "branch_id"]
    assert [(s["segment_id"], s["start_node"], s["end_node"]) for s in segments] == [
        ("1", "2", "1"), ("2", "3", "2"), ("3", "4", "1"), ("4", "5", "4"), ("5", "6", "1")
    ]  # fmt: skip
    assert [s["diameter_um"] for s in segments] == ["9.000000", "7.000000", "7.000000", "3.000000", "11.000000"]
    assert [s["length_um"] for s in segments] == ["5.000000", "12.000000", "10.000000", "5.000000", "7.000000"]
    assert [s["branch_id"] for s in segments] == ["1", "1", "2", "2", "3"]


def test_two_trees_with_unordered_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ids need not be contiguous or sorted; they are preserved and trees are numbered by their first row."""
    path = tmp_path / "two.swc"
    path.write_text("90 0 0 0 0 1 -1\n7 0 1 0 0 1 90\n300 0 50 0 0 2 -1\n12 0 51 0 0 2 300\n8 0 2 0 0 1 7\n")
    run(monkeypatch, path, "--output-prefix", tmp_path / "out")
    nodes = read_table(tmp_path / "out.nodes.csv")
    segments = read_table(tmp_path / "out.segments.csv")

    assert [n["node_id"] for n in nodes] == ["90", "7", "300", "12", "8"]
    assert [n["tree_id"] for n in nodes] == ["1", "1", "2", "2", "1"]
    assert [n["neighbor_ids"] for n in nodes] == ["7", "8;90", "12", "300", "7"]
    assert [(s["start_node"], s["end_node"], s["branch_id"]) for s in segments] == [
        ("7", "90", "1"), ("12", "300", "2"), ("8", "7", "1")
    ]  # fmt: skip


def test_isolated_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A single node is an isolated node with no neighbors and no segments."""
    path = tmp_path / "one.swc"
    path.write_text("4 0 1 2 3 5 -1\n")
    run(monkeypatch, path)
    nodes = read_table(tmp_path / "one.nodes.csv")
    assert nodes[0]["node_type"] == "isolated" and nodes[0]["degree"] == "0" and nodes[0]["neighbor_ids"] == ""
    assert read_table(tmp_path / "one.segments.csv") == []


def test_network_supplies_segments_and_boundary_columns(y_files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With --network the segments come from the Network.dat and boundary values land in the right column."""
    dat = write_network(y_files.parent)
    network = netflow.Network.from_file(dat)
    run(monkeypatch, y_files, "--network", dat)
    nodes = read_table(y_files.with_suffix(".nodes.csv"))
    segments = read_table(y_files.with_suffix(".segments.csv"))

    assert [s["segment_id"] for s in segments] == [str(i) for i in network.segname]
    assert [(s["start_node"], s["end_node"]) for s in segments] == [(str(a), str(b)) for a, b in network.segnodname]
    assert [float(s["diameter_um"]) for s in segments] == pytest.approx(network.diam.tolist())
    assert [s["branch_id"] for s in segments] == ["1", "1", "2", "2", "3"]
    assert "bc_flow_nl_min" in nodes[0] and "bc_pressure_mmhg" in nodes[0]
    by_id = {int(n["node_id"]): n for n in nodes}
    assert {i for i, n in by_id.items() if n["bc_flow_nl_min"] or n["bc_pressure_mmhg"]} == set(network.bcnodname)
    for node, kind, value in zip(network.bcnodname, network.bctyp, network.bcprfl):
        filled, empty = ("bc_pressure_mmhg", "bc_flow_nl_min") if kind == 0 else ("bc_flow_nl_min", "bc_pressure_mmhg")
        assert float(by_id[node][filled]) == pytest.approx(value, abs=1e-6) and by_id[node][empty] == ""
    assert any(n["bc_flow_nl_min"] and float(n["bc_flow_nl_min"]) > 0 for n in nodes)
    assert [n["bc_pressure_mmhg"] for n in nodes if n["bc_pressure_mmhg"]] == ["2.000000"]


def test_segments_follow_a_network_that_orders_things_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Segment names, order, direction and diameters come from the Network.dat, and ids are matched by name.

    The SWC ids are unordered and not contiguous; the Network.dat lists the nodes in another order, reverses three
    of the four segments, names them arbitrarily and has diameters unrelated to the radii.
    """
    (tmp_path / "m.swc").write_text(
        "5 0 0 0 0 5 -1\n10 0 3 4 0 4 5\n30 0 3 4 12 3 10\n9 0 -10 0 0 2 5\n2 0 0 0 7 6 5\n"
    )
    netflow.Network(
        title="hand written",
        box=(13.0, 4.0, 12.0),
        grid=(1, 1, 1),
        lb=0.0,
        maxl=12.0,
        nodsegm=3,
        segname=np.array([40, 11, 7, 23]),
        segtyp=np.full(4, 5),
        segnodname=np.array([[5, 9], [10, 30], [5, 2], [10, 5]]),
        diam=np.array([1.5, 2.5, 3.5, 4.5]),
        q=np.zeros(4),
        hd=np.full(4, 0.4),
        nodname=np.array([30, 2, 5, 9, 10]),
        cnode=np.array([[3, 4, 12], [0, 0, 7], [0, 0, 0], [-10, 0, 0], [3, 4, 0]], dtype=float),
        bcnodname=np.array([30, 9, 2]),
        bctyp=np.array([0, 2, 2]),
        bcprfl=np.array([2.0, 12.5, -3.25]),
        bchd=np.full(3, 0.4),
    ).to_file(tmp_path / "Network.dat")
    run(monkeypatch, tmp_path / "m.swc", "--network", tmp_path / "Network.dat")
    assert [list(s.values()) for s in read_table(tmp_path / "m.segments.csv")] == [
        ["40", "5", "9", "1.500000", "10.000000", "1"],
        ["11", "10", "30", "2.500000", "12.000000", "2"],
        ["7", "5", "2", "3.500000", "7.000000", "3"],
        ["23", "10", "5", "4.500000", "5.000000", "2"],
    ]
    assert [list(n.values())[5:] for n in read_table(tmp_path / "m.nodes.csv")] == [
        ["1", "3", "branch", "2;9;10", "", ""],
        ["1", "2", "path", "5;30", "", ""],
        ["1", "1", "end", "10", "", "2.000000"],
        ["1", "1", "end", "5", "12.500000", ""],
        ["1", "1", "end", "5", "-3.250000", ""],
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("coordinate", "coordinates differ"),
        ("nan coordinate", "coordinates differ"),
        ("connectivity", "segments differ"),
        ("repeat", "repeats"),
        ("names", "node names differ"),
        ("node twice", "1 repeated in Network.dat"),
        ("boundary unknown", "boundary node that is not a node"),
        ("boundary twice", "listed twice"),
    ],
)
def test_network_mismatch_is_rejected(
    y_files: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, change: str, message: str
) -> None:
    """A Network.dat that differs from the SWC file or repeats a node or boundary node ends in a one-line error."""
    network = netflow.Network.from_file(write_network(y_files.parent))
    if change == "coordinate":
        network.cnode[2, 0] += 2e-5
    elif change == "nan coordinate":
        network.cnode[2, 0] = np.nan
    elif change == "connectivity":
        network.segnodname[4] = (6, 2)
    elif change == "repeat":
        network.segnodname[4] = network.segnodname[0][::-1]
    elif change == "names":
        network.nodname[5] = 99
    elif change == "node twice":
        network.nodname, network.cnode = np.append(network.nodname, 4), np.vstack([network.cnode, network.cnode[3]])
    elif change == "boundary unknown":
        network.bcnodname[0] = 99
    else:
        network.bcnodname[1] = network.bcnodname[0]
    bad = y_files.parent / "Bad.dat"
    network.to_file(bad)
    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, y_files, "--network", bad)
    error = capsys.readouterr().err.strip().splitlines()[-1]
    assert exit_info.value.code == 2 and message in error and "Traceback" not in error
    assert not y_files.with_suffix(".nodes.csv").exists()


def test_small_coordinate_difference_is_accepted(y_files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Coordinates that differ by less than 1e-5 um still match (Network.dat stores six decimals)."""
    network = netflow.Network.from_file(write_network(y_files.parent))
    network.cnode[2, 0] += 2e-6
    network.to_file(y_files.parent / "Near.dat")
    run(monkeypatch, y_files, "--network", y_files.parent / "Near.dat")
    assert len(read_table(y_files.with_suffix(".segments.csv"))) == 5


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "not found"),
        ("1 0 0 0 0 1\n", "need 7 columns"),
        ("1 0 0 0 0 1 2\n2 0 1 0 0 1 1\n", "repeats or a node is its own parent"),
        ("1 0 0 0 0 1 1\n", "repeats or a node is its own parent"),
    ],
    ids=["missing", "malformed", "mutual parents", "own parent"],
)
def test_main_reports_bad_input_as_a_one_line_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, text: str | None, message: str
) -> None:
    """A missing or malformed SWC file ends with exit code 2 and one error line."""
    path = tmp_path / "in.swc"
    if text is not None:
        path.write_text(text)
    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, path)
    error = capsys.readouterr().err
    assert exit_info.value.code == 2 and "Traceback" not in error and message in error.strip().splitlines()[-1]


def test_main_writes_expected_files_and_summary(
    y_files: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Main writes PREFIX.nodes.csv and PREFIX.segments.csv with \\n newlines and prints the two summary lines."""
    run(monkeypatch, y_files, "--output-prefix", y_files.parent / "custom")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[0].startswith("nodes 6, segments 5, trees 1, branches 3")
    assert "custom.nodes.csv" in lines[0] and "custom.segments.csv" in lines[0]
    assert lines[1].endswith("0 zero-length segments, 0 radii that are not positive")
    raw = (y_files.parent / "custom.nodes.csv").read_bytes()
    assert b"\r" not in raw and raw.startswith(b"node_id,x_um,")
    assert not y_files.with_suffix(".nodes.csv").exists()


def test_main_counts_and_exports_unusable_values_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """A zero-length segment and radii that are zero, negative or NaN are counted on stdout and exported as read."""
    (tmp_path / "bad.swc").write_text("1 0 0 0 0 0 -1\n2 0 0 0 0 -1 1\n3 0 0 0 9 nan 2\n4 0 0 0 12 2 3\n")
    run(monkeypatch, tmp_path / "bad.swc")
    assert capsys.readouterr().out.splitlines()[1].endswith("1 zero-length segments, 3 radii that are not positive")
    assert [n["radius_um"] for n in read_table(tmp_path / "bad.nodes.csv")] == [
        "0.000000",
        "-1.000000",
        "nan",
        "2.000000",
    ]
    assert [s["length_um"] for s in read_table(tmp_path / "bad.segments.csv")] == ["0.000000", "9.000000", "3.000000"]


REAL = Path(__file__).parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"


@pytest.mark.skipif(not (REAL / "tree.swc").exists() or not (REAL / "Network.dat").exists(), reason="no real data")
def test_real_tree_matches_its_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On the real largest tree the segments table reproduces the Network.dat rows exactly."""
    run(monkeypatch, REAL / "tree.swc", "--network", REAL / "Network.dat", "--output-prefix", tmp_path / "real")
    network = netflow.Network.from_file(REAL / "Network.dat")
    nodes = read_table(tmp_path / "real.nodes.csv")
    segments = read_table(tmp_path / "real.segments.csv")
    assert len(nodes) == 7786 and len(segments) == 7785
    assert [int(s["segment_id"]) for s in segments] == network.segname.tolist()
    assert [(int(s["start_node"]), int(s["end_node"])) for s in segments] == list(
        map(tuple, network.segnodname.tolist())
    )
    assert [float(s["diameter_um"]) for s in segments] == pytest.approx(network.diam.tolist(), abs=1e-6)
    assert sum(1 for n in nodes if n["bc_flow_nl_min"] or n["bc_pressure_mmhg"]) == len(network.bcnodname)
