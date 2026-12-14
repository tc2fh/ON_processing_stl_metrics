"""Tests for scripts/set_end_boundaries.py: closed ends, pressure inlets, end conductances c * d^3, calibration."""

import csv
import dataclasses
import json
import re
import sys
from pathlib import Path

import netflow
import numpy as np
import pytest

import scripts.set_end_boundaries as module
from scripts import swc_to_netflow
from scripts.set_end_boundaries import main, set_end_boundaries
from scripts.swc_to_netflow import read_swc

# a Y: inlet arm along +x (nodes 1, 2), outlet arms along +y (3, 4) and -x (5, 6), root 0
Y = (
    np.array([[0, 0, 0], [150, 0, 0], [300, 0, 0], [0, 120, 0], [0, 240, 0], [-100, 0, 0], [-200, 0, 0]], float),
    np.array([20, 20, 20, 14, 12, 10, 9], float),
    np.array([-1, 0, 1, 0, 3, 0, 5]),
)
# a trunk (radius 20) from a branch point at the origin to a fork at (400, 0, 0) with two thin spurs; two outlets at
# the origin's side
FORK = (
    np.array(
        [
            [0, 0, 0],
            [100, 0, 0],
            [200, 0, 0],
            [300, 0, 0],
            [400, 0, 0],
            [450, 30, 0],
            [450, -30, 0],
            [-80, 80, 0],
            [-80, -80, 0],
        ],
        float,
    ),
    np.array([20, 20, 20, 20, 20, 5, 5, 12, 8], float),
    np.array([-1, 0, 1, 2, 3, 4, 4, 0, 0]),
)


def shifted(tree: tuple, offset: tuple[float, float, float]) -> tuple:
    """The same tree moved by offset."""
    return tree[0] + offset, tree[1], tree[2]


def joined(*trees: tuple) -> tuple:
    """Several trees as one skeleton (node indices of the later ones shifted)."""
    starts = np.cumsum([0] + [len(t[1]) for t in trees[:-1]])
    parent = np.concatenate([np.where(t[2] >= 0, t[2] + s, -1) for t, s in zip(trees, starts)])
    return np.vstack([t[0] for t in trees]), np.concatenate([t[1] for t in trees]), parent


def make_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skeleton: tuple, inlets: list) -> Path:
    """A tree folder made by swc_to_netflow.py (no median filter) from the skeleton, one inlet point per tree."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    xyz, radius, parent = skeleton
    rows = [
        f"{i + 1} 0 {x} {y} {z} {r} {p + 1 if p >= 0 else -1}"
        for i, ((x, y, z), r, p) in enumerate(zip(xyz, radius, parent))
    ]
    (tmp_path / "raw.swc").write_text("\n".join(rows) + "\n")
    points = [str(v) for p in inlets for v in ("--inlet-xyz-um", *p)]
    argv = [
        "swc_to_netflow",
        str(tmp_path / "raw.swc"),
        "--output-dir",
        str(tmp_path / "tree"),
        "--median-window",
        "1",
        "--min-radius-um",
        "1",
        *points,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    swc_to_netflow.main()
    return tmp_path / "tree"


def run(tmp_path: Path, tree: Path, rows: list, *options: str, name: str = "out") -> tuple[Path, dict]:
    """Write the label rows (x, y, z, label, note) and run main into tmp_path / name."""
    labels = tmp_path / f"{name}.csv"
    with open(labels, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["x_um", "y_um", "z_um", "label", "note"], *rows])
    summary = main([str(tree), "--output-dir", str(tmp_path / name), "--end-labels", str(labels), *options])
    return tmp_path / name, summary


def ends(folder: Path) -> list[dict]:
    """The rows of end_boundaries.csv."""
    with open(folder / "end_boundaries.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def number(text: str) -> float:
    """A CSV field as a float (NaN when empty)."""
    return float(text) if text else np.nan


@pytest.fixture
def y_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The Y as a tree folder."""
    return make_folder(tmp_path, monkeypatch, Y, [[300, 0, 0]])


def test_y_against_an_independent_dense_solve(tmp_path: Path, y_folder: Path) -> None:
    """Pressures and flows at the ends agree to 1e-9 with a dense solve built here from netflow's conductances."""
    out, summary = run(tmp_path, y_folder, [[301, 0, 0, "inlet", "trunk"]])
    network = netflow.Network.from_file(out / "Network.dat")
    rows = ends(out)
    cond = netflow.simulate(network, netflow.RheolParams.from_file(out / "RheolParams.dat"), solver="direct").cond
    n, e = len(network.nodname), network.segnodname - 1
    matrix = np.zeros((n, n))
    for (a, b), c in zip(e, cond):
        matrix[[a, b], [a, b]] += c
        matrix[a, b] -= c
        matrix[b, a] -= c
    rhs = np.zeros(n)
    outlets = [r for r in rows if r["kind"] == "outlet"]
    for r in outlets:
        g = summary["c"] * number(r["capped_diameter_um"]) ** 3
        assert g == pytest.approx(number(r["conductance_nl_min_mmhg"]), rel=1e-6)
        matrix[int(r["node"]) - 1, int(r["node"]) - 1] += g
        rhs[int(r["node"]) - 1] += g * 6.0
    inlet = int(next(r["node"] for r in rows if r["kind"] == "inlet")) - 1
    matrix[inlet] = 0.0
    matrix[inlet, inlet], rhs[inlet] = 1.0, 62.0
    p = np.linalg.solve(matrix, rhs)
    for r in outlets:
        node = int(r["node"]) - 1
        assert number(r["pressure_mmhg"]) == pytest.approx(p[node], rel=1e-9, abs=1e-6)
        g = summary["c"] * number(r["capped_diameter_um"]) ** 3
        assert -number(r["flow_nl_min"]) == pytest.approx(g * (p[node] - 6.0), rel=1e-6)
    q = cond * (p[e[:, 0]] - p[e[:, 1]])
    inflow = q[(e == inlet).any(axis=1)].sum() * (1 if e[(e == inlet).any(axis=1)][0, 0] == inlet else -1)
    assert summary["trees"][0]["inlets"][0]["inflow_nl_min"] == pytest.approx(inflow, rel=1e-9)


def test_calibration_and_the_same_constant_given(tmp_path: Path, y_folder: Path) -> None:
    """The found c gives the calibration inlet velocity times its end area to 1e-9; giving that c reproduces the
    network byte for byte."""
    out, summary = run(tmp_path, y_folder, [[300, 0, 0, "inlet", ""]], "--inlet-velocity-cm-s", "2.0")
    inlet = next(r for r in ends(out) if r["kind"] == "inlet")
    d = float(inlet["end_diameter_um"])
    target = 2.0 * 1e4 * np.pi * d**2 / 4 * 60 / 1e6
    assert summary["c_found"] and summary["trees"][0]["inlets"][0]["inflow_nl_min"] == pytest.approx(target, rel=1e-9)
    again, second = run(tmp_path, y_folder, [[300, 0, 0, "inlet", ""]], "--end-constant", repr(summary["c"]), name="c")
    assert not second["c_found"] and second["inlet_velocity_cm_s"] is None
    assert (again / "Network.dat").read_bytes() == (out / "Network.dat").read_bytes()


def test_flows_scale_with_the_pressure_difference(y_folder: Path) -> None:
    """With the same c, halving inlet minus venous pressure (62 to 34 over 6) halves every end flow: the system is
    linear in the pressure difference."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    rheology = netflow.RheolParams.from_file(y_folder / "RheolParams.dat")
    _, _, full = set_end_boundaries(network, rheology, [INLET])
    _, _, half = set_end_boundaries(
        network, rheology, [INLET], inlet_pressure_mmhg=34.0, inlet_velocity_cm_s=None, end_constant=full["c"]
    )
    flows = [np.array([row[10] for row in report["ends"]], float) for report in (full, half)]
    assert np.allclose(flows[1], flows[0] / 2, rtol=1e-9, atol=0)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_closing_both_spurs_of_a_fork_makes_the_fork_the_inlet(tmp_path, monkeypatch, order) -> None:
    """Both spurs closed (in either row order): the fork is a leaf, an inlet row selects it, its end diameter is the
    trunk's (40 um), names run 1..N, the files agree, and the input folder is unchanged."""
    tree = make_folder(tmp_path, monkeypatch, FORK, [[-80, 80, 0]])
    before = {p.name: p.read_bytes() for p in tree.iterdir()}
    spurs = [[450, 30, 0, "closed", "spur a"], [450, -30, 0, "closed", "spur b"]]
    rows = [spurs[order[0]], spurs[order[1]], [400, 0, 0, "inlet", "fork"]]
    out, summary = run(tmp_path, tree, rows)
    assert {p.name: p.read_bytes() for p in tree.iterdir()} == before
    table = ends(out)
    assert sorted(r["kind"] for r in table) == ["closed", "closed", "inlet", "outlet", "outlet"]
    inlet = next(r for r in table if r["kind"] == "inlet")
    assert [number(inlet[c]) for c in ("x_um", "y_um", "z_um")] == [400, 0, 0]
    assert float(inlet["end_diameter_um"]) == pytest.approx(40.0) and inlet["note"] == "fork"
    assert all(r["node"] == "" for r in table if r["kind"] == "closed")
    network = netflow.Network.from_file(out / "Network.dat")
    assert network.nodname.tolist() == list(range(1, 8)) and network.segname.tolist() == list(range(1, 7))
    zyx, _, parent = read_swc(out / "tree.swc")
    assert np.allclose(zyx[:, ::-1], network.cnode) and parent[int(inlet["node"]) - 1] == -1
    assert {frozenset((i, p)) for i, p in enumerate(parent) if p >= 0} == {frozenset(s) for s in network.segnodname - 1}
    nodes, segments = (
        (out / name).read_text(encoding="utf-8").splitlines() for name in ("tree.nodes.csv", "tree.segments.csv")
    )
    segments = [line.split(",") for line in segments]
    assert len(nodes) == 8 and len(segments) == 7
    assert [float(s[3]) for s in segments[1:]] == pytest.approx(network.diam.tolist(), abs=1e-6)
    header = (out / "tree.swc").read_text().splitlines()
    assert any("set_end_boundaries.py" in line for line in header if line.startswith("#"))
    assert summary["labels"][2]["node"] == int(inlet["node"])


def test_spur_order_does_not_change_the_output(tmp_path, monkeypatch) -> None:
    """Closing the two spurs in either row order writes the same Network.dat and end table."""
    tree = make_folder(tmp_path, monkeypatch, FORK, [[-80, 80, 0]])
    a = [450, 30, 0, "closed", "spur"]
    b = [450, -30, 0, "closed", "spur"]
    inlet = [400, 0, 0, "inlet", "fork"]
    one, _ = run(tmp_path, tree, [a, b, inlet], name="one")
    two, _ = run(tmp_path, tree, [b, a, inlet], name="two")
    for name in ("Network.dat", "end_boundaries.csv", "tree.nodes.csv", "tree.segments.csv"):
        assert (one / name).read_bytes() == (two / name).read_bytes()
    swc = [
        [line for line in (f / "tree.swc").read_text().splitlines() if "set_end_boundaries" not in line]
        for f in (one, two)
    ]
    assert swc[0] == swc[1]  # all but the line naming the labels file


def test_two_trees_several_inlets_and_the_cap(tmp_path, monkeypatch) -> None:
    """Two Ys; the second has two inlets (its +x and -x arms). Every tree is solved with the one c, each outlet's
    diameter is capped at its own tree's largest inlet end, and the written network solved by netflow gives
    flow = g (p - p_venous) at every outlet and a mass balance per tree."""
    skeleton = joined(Y, shifted(Y, (0, 0, 1000)))
    tree = make_folder(tmp_path, monkeypatch, skeleton, [[300, 0, 0], [300, 0, 1000]])
    rows = [[300, 0, 0, "inlet", "first"], [300, 0, 1000, "inlet", "second a"], [-200, 0, 1000, "inlet", "second b"]]
    out, summary = run(tmp_path, tree, rows)
    first, second = summary["trees"]
    assert len(first["inlets"]) == 1 and len(second["inlets"]) == 2
    assert first["outlets"] == 2 and second["outlets"] == 1
    table = ends(out)
    # end diameters of the Y (medians of the terminal branch segments): +x 40, +y 30, -x 24.5 um. The first Y's inlet
    # (+x) is wider than its outlets: nothing capped; the second Y has inlets +x and -x, the widest (40) caps nothing
    assert first["capped_outlets"] == 0 and second["capped_outlets"] == 0
    narrow = [[-200, 0, 0, "inlet", "thin inlet"]]
    capped_out, capped = run(
        tmp_path, make_folder(tmp_path / "n", monkeypatch, Y, [[-200, 0, 0]]), narrow, name="capped"
    )
    assert capped["trees"][0]["capped_outlets"] == 2
    for r in ends(capped_out):
        if r["kind"] == "outlet":
            assert float(r["capped_diameter_um"]) == pytest.approx(24.5)  # the -x arm: median of 30 and 19
    network = netflow.Network.from_file(out / "Network.dat")
    result = netflow.simulate(network, netflow.RheolParams.from_file(out / "RheolParams.dat"), solver="direct")
    assert result.converged
    q = result.network.q
    e = network.segnodname - 1
    net = np.bincount(e[:, 1], q, len(network.nodname)) - np.bincount(e[:, 0], q, len(network.nodname))
    for r in table:
        if r["kind"] == "outlet":
            node = int(r["node"]) - 1
            g = number(r["conductance_nl_min_mmhg"])
            assert net[node] == pytest.approx(g * (result.nodpress[node] - 6.0), rel=1e-5)
    for number_of_tree, entry in enumerate(summary["trees"], start=1):
        mine = [int(r["node"]) - 1 for r in table if r["tree"] == str(number_of_tree) and r["node"]]
        assert net[mine].sum() == pytest.approx(0.0, abs=1e-6 * sum(i["inflow_nl_min"] for i in entry["inlets"]))
        assert entry["total_outflow_nl_min"] == pytest.approx(sum(i["inflow_nl_min"] for i in entry["inlets"]))
        own = [-number(r["flow_nl_min"]) for r in table if r["tree"] == str(entry["tree"]) and r["kind"] == "outlet"]
        assert entry["total_outflow_nl_min"] == np.sum(own)  # the sum of the outflows, not a copy of the inflow
    params = netflow.RheolParams.from_file(out / "RheolParams.dat")
    smallest = min(i["inflow_nl_min"] for t in summary["trees"] for i in t["inlets"])
    assert params.qtol == pytest.approx(1e-6 * smallest)
    report = json.loads((out / "end_boundaries.json").read_text())
    assert report["inlet_pressure_mmhg"] == 62.0 and report["venous_pressure_mmhg"] == 6.0
    # the inputs by their paths from the output folder: the same text on every machine
    assert (report["input_folder"], report["labels_file"]) == ("../tree", "../out.csv")
    assert [row["note"] for row in report["labels"]] == ["first", "second a", "second b"]
    # each tree rooted at its first inlet; tree numbers as in tree.nodes.csv
    parent = read_swc(out / "tree.swc")[2]
    roots = [[parent[i["node"] - 1] == -1 for i in entry["inlets"]] for entry in summary["trees"]]
    assert roots == [[True], [True, False]]
    points = next(line for line in (out / "tree.swc").read_text().splitlines() if line.startswith("# inlet points"))
    assert points.endswith(": 300.0 0.0 0.0; 300.0 0.0 1000.0; -200.0 0.0 1000.0")
    with open(out / "tree.nodes.csv", encoding="utf-8", newline="") as handle:
        tree_ids = {row["node_id"]: row["tree_id"] for row in csv.DictReader(handle)}
    assert all(r["tree"] == tree_ids[r["node"]] for r in table if r["node"])


def test_the_self_check_names_the_worst_end(tmp_path, y_folder, monkeypatch) -> None:
    """If netflow's end pressures differ from the direct solve, a RuntimeError names the end."""
    real = netflow.simulate
    calls = []

    def shaken(*args, **kwargs):
        """netflow.simulate, with the pressure of node 5 raised by 1 mmHg on the second call."""
        result = real(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            result.nodpress[4] += 1.0
        return result

    monkeypatch.setattr(module.netflow, "simulate", shaken)
    network = netflow.Network.from_file(y_folder / "Network.dat")
    rheology = netflow.RheolParams.from_file(y_folder / "RheolParams.dat")
    labels = [{"x_um": 300.0, "y_um": 0.0, "z_um": 0.0, "label": "inlet", "note": ""}]
    with pytest.raises(RuntimeError, match="end node 5"):
        set_end_boundaries(network, rheology, labels)


INLET = {"x_um": 300.0, "y_um": 0.0, "z_um": 0.0, "label": "inlet", "note": ""}


@pytest.mark.parametrize(
    ("change", "rows", "message"),
    [
        ({"inlet_pressure_mmhg": np.nan}, [INLET], "inlet pressure must be finite"),
        ({"venous_pressure_mmhg": np.inf}, [INLET], "venous pressure must be finite"),
        ({"inlet_pressure_mmhg": 6.0}, [INLET], "must be above venous pressure"),
        ({"end_constant": 1e-5}, [INLET], "exactly one of inlet velocity and end constant"),
        ({"inlet_velocity_cm_s": 0.0}, [INLET], "inlet velocity must be positive"),
        ({"inlet_velocity_cm_s": None, "end_constant": -1.0}, [INLET], "end constant must be positive"),
        ({"snap_distance_um": 0.0}, [INLET], "snap distance must be positive"),
        ({}, [{**INLET, "label": "outlet"}], "unknown label 'outlet'"),
        ({}, [{**INLET, "x_um": np.nan}], "must be finite numbers"),
        ({}, [{**INLET, "label": "closed"}], "the labels have no inlet row"),
        ({}, [{**INLET, "x_um": 400.0}], "inlet row 1 .* 100.0 um from the nearest leaf"),
        ({}, [INLET, {**INLET, "x_um": 310.0}], "label rows 1 and 2 select the same leaf"),
        ({"inlet_velocity_cm_s": 1e6}, [INLET], "target inflow .* is not below the inflow with every outlet"),
        (
            {},
            [INLET, {**INLET, "x_um": -200.0, "label": "closed"}, {**INLET, "x_um": -201.0, "label": "closed"}],
            "label rows 2 and 3 select the same leaf",
        ),
    ],
)
def test_errors(y_folder: Path, change: dict, rows: list, message: str) -> None:
    """Each invalid input raises a ValueError that says what was wrong."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    rheology = netflow.RheolParams.from_file(y_folder / "RheolParams.dat")
    with pytest.raises(ValueError, match=message):
        set_end_boundaries(network, rheology, rows, **change)


def test_errors_of_the_tree(tmp_path, monkeypatch) -> None:
    """Phase separation on, a closed branch that ends in a leaf, a removal that isolates a node, and a tree
    without an inlet are refused."""
    y = make_folder(tmp_path / "y", monkeypatch, Y, [[300, 0, 0]])
    network = netflow.Network.from_file(y / "Network.dat")
    rheology = netflow.RheolParams.from_file(y / "RheolParams.dat")
    with pytest.raises(ValueError, match="phase separation is on"):
        set_end_boundaries(network, dataclasses.replace(rheology, phaseseparation=True), [INLET])
    chain = (np.array([[0, 0, 0], [100, 0, 0], [200, 0, 0]], float), np.full(3, 10.0), np.array([-1, 0, 1]))
    c = make_folder(tmp_path / "c", monkeypatch, chain, [[200, 0, 0]])
    closed = {"x_um": 0.0, "y_um": 0.0, "z_um": 0.0, "label": "closed", "note": ""}
    with pytest.raises(ValueError, match="ends in another leaf"):
        set_end_boundaries(netflow.Network.from_file(c / "Network.dat"), rheology, [closed, {**INLET, "x_um": 200.0}])
    star = (
        np.array([[0, 0, 0], [100, 0, 0], [-100, 0, 0], [0, 100, 0]], float),
        np.full(4, 10.0),
        np.array([-1, 0, 0, 0]),
    )
    s = make_folder(tmp_path / "s", monkeypatch, star, [[100, 0, 0]])
    rows = [{**closed, "x_um": 100.0}, {**closed, "x_um": -100.0}, {**closed, "y_um": 100.0}, INLET]
    with pytest.raises(ValueError, match="leaves node 1 without segments"):
        set_end_boundaries(netflow.Network.from_file(s / "Network.dat"), rheology, rows)
    two = joined(Y, shifted(Y, (0, 0, 1000)))
    t = make_folder(tmp_path / "t", monkeypatch, two, [[300, 0, 0], [300, 0, 1000]])
    with pytest.raises(ValueError, match=r"the tree holding node 8 \(tree 2\) has no inlet"):
        set_end_boundaries(netflow.Network.from_file(t / "Network.dat"), rheology, [INLET])
    only_inlets = [{**INLET, "x_um": x, "y_um": y} for x, y in ((300.0, 0.0), (0.0, 240.0), (-200.0, 0.0))]
    with pytest.raises(ValueError, match=r"the tree holding node 1 \(tree 1\) has no open outlet"):
        set_end_boundaries(network, rheology, only_inlets)


def test_command_line_errors(tmp_path: Path, y_folder: Path) -> None:
    """The output must not be the input folder; the labels need the right header, five fields and numbers; velocity
    and constant exclude each other. Each ends with a one-line error and writes nothing."""
    with pytest.raises(SystemExit):
        run(tmp_path, y_folder, [[300, 0, 0, "inlet", ""]], name="tree")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    with pytest.raises(SystemExit):
        run(tmp_path, y_folder, [[300, 0, 0, "inlet", ""]], name="full")
    assert sorted(p.name for p in (tmp_path / "full").iterdir()) == ["x"]
    for name, text in (
        ("header", "x,y,z,label,note\n300,0,0,inlet,\n"),
        ("fields", "x_um,y_um,z_um,label,note\n300,0,0,inlet\n"),
        ("number", "x_um,y_um,z_um,label,note\nabc,0,0,inlet,\n"),
    ):
        (tmp_path / f"{name}.csv").write_text(text)
        with pytest.raises(SystemExit):
            main([str(y_folder), "--output-dir", str(tmp_path / name), "--end-labels", str(tmp_path / f"{name}.csv")])
        assert not (tmp_path / name).exists()
    with pytest.raises(SystemExit):
        run(
            tmp_path,
            y_folder,
            [[300, 0, 0, "inlet", ""]],
            "--inlet-velocity-cm-s",
            "3",
            "--end-constant",
            "1",
            name="both",
        )


def test_a_network_with_a_loop_is_refused(y_folder: Path) -> None:
    """A part of the network that is not a tree (here a segment closing a loop) is refused."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    network.segname = np.append(network.segname, len(network.segname) + 1)
    network.segtyp = np.append(network.segtyp, 5)
    network.segnodname = np.vstack([network.segnodname, [3, 5]])
    network.diam, network.q, network.hd = (np.append(v, v[0]) for v in (network.diam, network.q, network.hd))
    rheology = netflow.RheolParams.from_file(y_folder / "RheolParams.dat")
    with pytest.raises(ValueError, match="not a set of trees"):
        set_end_boundaries(network, rheology, [INLET])


def network_of(
    xyz: np.ndarray, pairs: np.ndarray, diam: np.ndarray, names: np.ndarray | None = None
) -> netflow.Network:
    """A netflow network of the given nodes (named 1..N unless names are given) and segments (index pairs)."""
    names = np.arange(1, len(xyz) + 1) if names is None else names
    return netflow.Network(
        title="test",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=0.0,
        maxl=1.0,
        nodsegm=int(np.bincount(pairs.ravel()).max()),
        segname=np.arange(1, len(pairs) + 1),
        segtyp=np.full(len(pairs), 5),
        segnodname=names[pairs],
        diam=np.asarray(diam, float),
        q=np.zeros(len(pairs)),
        hd=np.full(len(pairs), 0.45),
        nodname=names,
        cnode=np.asarray(xyz, float),
        bcnodname=np.array([names[0]]),
        bctyp=np.array([0]),
        bcprfl=np.array([50.0]),
        bchd=np.array([0.45]),
    )


RHEOLOGY = netflow.RheolParams(consthd=0.45, phaseseparation=False)


def label(xyz, kind: str, note: str = "") -> dict:
    """A label row at a point."""
    return {"x_um": float(xyz[0]), "y_um": float(xyz[1]), "z_um": float(xyz[2]), "label": kind, "note": note}


def walk_ends(pairs: np.ndarray, count: int) -> dict[int, list[int]]:
    """Every leaf of a forest with the segments of its terminal branch in order from the leaf (written for the test)."""
    touching = {i: [] for i in range(count)}
    for s, (a, b) in enumerate(pairs):
        touching[a].append((b, s))
        touching[b].append((a, s))
    ends = {}
    for leaf in (i for i in range(count) if len(touching[i]) == 1):
        segments, previous, current = [], None, leaf
        while True:
            following, segment = next((m, s) for m, s in touching[current] if m != previous)
            segments.append(segment)
            if len(touching[following]) != 2:
                break
            previous, current = current, following
        ends[leaf] = segments
    return ends


def test_random_forests_against_a_dense_solve() -> None:
    """Random forests (random node names, node order with the trees interleaved, segment order and directions,
    several inlets per tree, closed ends anywhere in the rows) against a dense solve written here: the removed nodes,
    which nodes are inlets, the end diameters (the median of the last three segments), the caps, c from the
    calibration inlet, every end pressure and flow, and the tree numbers of tree.nodes.csv."""
    rng = np.random.default_rng(7)
    done = 0
    while done < 30:
        sizes = rng.integers(3, 10, rng.integers(1, 4))
        pairs, start = [], 0
        for size in sizes:
            pairs += [(start + i, start + int(rng.integers(0, i))) for i in range(1, size)]
            start += size
        count, pairs = start, np.array(pairs)
        pairs = pairs[rng.permutation(len(pairs))]
        flip = rng.random(len(pairs)) < 0.5
        pairs[flip] = pairs[flip][:, ::-1]
        names = rng.permutation(np.arange(1, 5 * count))[:count]
        xyz = np.round(rng.uniform(0, 5000, (count, 3)), 3)
        diam = np.round(np.exp(rng.uniform(np.log(12), np.log(300), len(pairs))), 3)
        position = rng.permutation(count)  # the trees' nodes interleaved in the input order
        pairs, part = position[pairs], np.empty(count, int)
        part[position] = np.repeat(np.arange(len(sizes)), sizes)
        ends_in = walk_ends(pairs, count)
        rows, inlet_leaves, closed_leaves = [], [], []
        for t in range(len(sizes)):
            leaves = [leaf for leaf in ends_in if part[leaf] == t]
            rng.shuffle(leaves)
            k = int(rng.integers(1, 3)) if len(leaves) > 2 else 1
            inlet_leaves += leaves[:k]
            closed_leaves += [leaf for leaf in leaves[k:-1] if rng.random() < 0.5]
        order = rng.permutation(len(inlet_leaves) + len(closed_leaves))
        kinds = [("inlet", leaf) for leaf in inlet_leaves] + [("closed", leaf) for leaf in closed_leaves]
        rows = [label(xyz[kinds[i][1]] + 1.0, kinds[i][0]) for i in order]
        try:
            out, new_index, report = set_end_boundaries(
                network_of(xyz, pairs, diam, names), RHEOLOGY, rows, inlet_velocity_cm_s=0.5
            )
        except ValueError as err:
            assert re.search("ends in another leaf|without segments|is not below", str(err)), err
            continue
        done += 1
        # the removal, written here: each closed leaf's branch up to its first node of degree other than 2
        touching = np.bincount(pairs.ravel(), minlength=count)
        gone = np.zeros(count, bool)
        for leaf in closed_leaves:
            node, previous = leaf, None
            while node == leaf or touching[node] == 2:
                gone[node] = True
                following = [b if a == node else a for a, b in pairs if node in (a, b) and previous not in (a, b)]
                previous, node = node, following[0]
        kept = np.flatnonzero(~gone)
        assert np.array_equal(new_index[kept], np.arange(len(kept))) and np.all(new_index[gone] == -1)
        assert np.array_equal(out.cnode, xyz[kept])
        e = out.segnodname - 1
        n = len(kept)
        ends = walk_ends(e, n)
        inlet_rows = [new_index[kinds[i][1]] for i in order if kinds[i][0] == "inlet"]
        assert sorted(out.bcnodname[out.bctyp == 0] - 1) == sorted(inlet_rows) and out.bcnodname[0] - 1 == inlet_rows[0]
        end_diameter = {leaf: np.median(out.diam[segments[:3]]) for leaf, segments in ends.items()}
        tree = part[kept]
        cap = {t: max(end_diameter[i] for i in inlet_rows if tree[i] == t) for t in set(tree)}
        outlets = [leaf for leaf in ends if leaf not in inlet_rows]
        c = report["c"]
        g = {leaf: c * min(end_diameter[leaf], cap[tree[leaf]]) ** 3 for leaf in outlets}
        cond = netflow.simulate(out, RHEOLOGY, solver="direct").cond
        matrix, rhs = np.zeros((n, n)), np.zeros(n)
        for (a, b), k in zip(e, cond):
            matrix[[a, b], [a, b]] += k
            matrix[[a, b], [b, a]] -= k
        inflow = {i: matrix[i].copy() for i in inlet_rows}  # Laplacian rows: (L p)_i is the inflow at inlet i
        for leaf, value in g.items():
            matrix[leaf, leaf] += value
            rhs[leaf] += value * 6.0
        for i in inlet_rows:
            matrix[i], matrix[i, i], rhs[i] = 0.0, 1.0, 62.0
        p = np.linalg.solve(matrix, rhs)
        inflow = {i: float(row @ p) for i, row in inflow.items()}
        target = 0.5 * 1e4 * np.pi * end_diameter[inlet_rows[0]] ** 2 / 4 * 60 / 1e6
        assert inflow[inlet_rows[0]] == pytest.approx(target, rel=1e-6)
        rows_out = {row[0] - 1: row for row in report["ends"] if row[0] != ""}
        assert sorted(rows_out) == sorted(ends)
        for leaf, row in rows_out.items():
            assert row[5] == ("inlet" if leaf in inlet_rows else "outlet")
            assert row[6] == pytest.approx(end_diameter[leaf], rel=1e-12)
            assert row[9] == pytest.approx(p[leaf], rel=1e-7, abs=1e-9)
            expected = inflow[leaf] if leaf in inlet_rows else -g[leaf] * (p[leaf] - 6.0)
            assert row[10] == pytest.approx(expected, rel=1e-6, abs=1e-12)
            if leaf in outlets:
                assert row[7] == pytest.approx(min(end_diameter[leaf], cap[tree[leaf]]), rel=1e-12)
        assert sum(row[5] == "closed" for row in report["ends"]) == len(closed_leaves)
        # tree numbers: the parts numbered by their first kept node, as tree.nodes.csv numbers them
        first = sorted({t: list(tree).index(t) for t in set(tree)}.items(), key=lambda item: item[1])
        number_of = {t: k + 1 for k, (t, _) in enumerate(first)}
        for row in report["ends"]:
            assert row[1] == number_of[part[np.flatnonzero((xyz == row[2:5]).all(axis=1))[0]]]
        assert [t["tree"] for t in report["trees"]] == list(dict.fromkeys(number_of[tree[i]] for i in inlet_rows))


def test_end_diameter_is_the_median_of_the_last_three_segments() -> None:
    """A chain of five segments from an outlet leaf (diameters 10, 40, 20 next to the leaf, then 80, 90) has end
    diameter 20 (not the whole branch's 40 nor the mean 23.3); a closed spur reads its own last three likewise."""
    xyz = np.array(
        [[0, 0, 0], [100, 0, 0], [-100, 0, 0], [-200, 0, 0], [-300, 0, 0], [-400, 0, 0], [-500, 0, 0], [0, 100, 0],
         [0, 200, 0], [0, 300, 0], [0, 400, 0], [0, -100, 0]], float,
    )  # fmt: skip
    pairs = np.array([[0, 1], [0, 2], [2, 3], [3, 4], [4, 5], [5, 6], [0, 7], [7, 8], [8, 9], [9, 10], [0, 11]])
    diam = np.array([200, 90, 80, 20, 40, 10, 60, 50, 30, 33, 15], float)
    rows = [label(xyz[1], "inlet"), label(xyz[10], "closed", "spur")]
    report = set_end_boundaries(
        network_of(xyz, pairs, diam), RHEOLOGY, rows, inlet_velocity_cm_s=None, end_constant=1e-6
    )[2]
    by_kind = {row[5]: row for row in report["ends"] if row[5] != "outlet"}
    outlet = next(row for row in report["ends"] if row[2:5] == [-500.0, 0.0, 0.0])
    assert outlet[6] == 20.0 and by_kind["closed"][6] == 33.0 and by_kind["closed"][11] == "spur"
    assert by_kind["inlet"][6] == 200.0


def two_star_forest() -> tuple[netflow.Network, list[dict]]:
    """Two stars: A (nodes 1 to 4) with its inlet 100 um wide and outlets 80 and 30; B (5 to 9) with inlets 20 and
    50 um and outlets 40 and 60. The first label row is B's narrow inlet, the calibration inlet."""
    xyz = np.array(
        [[0, 0, 0], [500, 0, 0], [0, 500, 0], [-500, 0, 0],
         [0, 0, 5000], [500, 0, 5000], [-500, 0, 5000], [0, 500, 5000], [0, -500, 5000]], float,
    )  # fmt: skip
    pairs = np.array([[0, 1], [0, 2], [0, 3], [4, 5], [4, 6], [4, 7], [4, 8]])
    diam = np.array([100, 80, 30, 20, 50, 40, 60], float)
    rows = [label(xyz[5], "inlet", "B narrow"), label(xyz[1], "inlet", "A"), label(xyz[6], "inlet", "B wide")]
    return network_of(xyz, pairs, diam, names=np.arange(11, 20)), rows


def test_caps_calibration_and_order_per_tree() -> None:
    """Each tree caps at its own widest inlet (B: 50, not A's 100 nor B's first 20); c is set at the first row's inlet;
    trees come in first inlet row order (B, then A) with their tree ids of tree.nodes.csv (B is 2), and the boundary
    rows are each tree's inlets in row order, then its outlets in node order."""
    network, rows = two_star_forest()
    out, _, report = set_end_boundaries(network, RHEOLOGY, rows, inlet_velocity_cm_s=1.0)
    assert out.bcnodname.tolist() == [6, 7, 8, 9, 2, 3, 4] and out.bctyp.tolist() == [0, 0, 2, 2, 0, 2, 2]
    assert [t["tree"] for t in report["trees"]] == [2, 1]
    capped = {row[0]: row[7] for row in report["ends"] if row[5] == "outlet"}
    assert capped == {3: 80.0, 4: 30.0, 8: 40.0, 9: 50.0}
    assert [t["capped_outlets"] for t in report["trees"]] == [1, 0]
    first = report["trees"][0]["inlets"][0]
    assert first["node"] == 6 and first["inflow_nl_min"] == pytest.approx(1e4 * np.pi * 20**2 / 4 * 60 / 1e6, rel=1e-9)
    assert first["first_segment_velocity_mm_s"] == pytest.approx(10.0, rel=1e-9)  # 1 cm/s in its own 20 um segment
    assert {row[0]: row[1] for row in report["ends"]} == {2: 1, 3: 1, 4: 1, 6: 2, 7: 2, 8: 2, 9: 2}
    assert [r["distance_um"] for r in report["labels"]] == [0.0, 0.0, 0.0]


def test_tiny_and_near_limit_targets(y_folder: Path) -> None:
    """A target of 1e-13 cm/s is met (the drop below the inlet pressure keeps small inflows exact); a target just
    below the limit is met or ends in a ValueError, never a hang."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    tiny = set_end_boundaries(network, RHEOLOGY, [INLET], inlet_velocity_cm_s=1e-13)[2]
    target = 1e-13 * 1e4 * np.pi * 40.0**2 / 4 * 60 / 1e6
    assert tiny["target_inflow_nl_min"] == pytest.approx(target, rel=1e-12)
    assert tiny["trees"][0]["inlets"][0]["inflow_nl_min"] == pytest.approx(target, rel=1e-9)
    limit = tiny["limit_inflow_nl_min"]
    velocity = (1 - 1e-6) * limit / (1e4 * np.pi * 40.0**2 / 4 * 60 / 1e6)
    near = set_end_boundaries(network, RHEOLOGY, [INLET], inlet_velocity_cm_s=velocity)[2]
    assert near["trees"][0]["inlets"][0]["inflow_nl_min"] == pytest.approx((1 - 1e-6) * limit, rel=1e-9)


def shake(monkeypatch: pytest.MonkeyPatch, mmhg: float) -> None:
    """Make netflow.simulate raise the pressure of node 5 by mmhg on its second call (the tool's self-check)."""
    real, calls = netflow.simulate, []

    def shaken(*args, **kwargs):
        """netflow.simulate, with the pressure of node 5 raised on the second call."""
        result = real(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            result.nodpress[4] += mmhg
        return result

    monkeypatch.setattr(module.netflow, "simulate", shaken)


def test_the_self_check_runs_on_the_written_flows_and_is_tight(y_folder, monkeypatch) -> None:
    """The written flows have the 6 decimals of the file, and a pressure 0.001 mmHg off (2e-5 of the 56 mmHg
    difference) already fails the check."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    out, _, report = set_end_boundaries(network, RHEOLOGY, [INLET], inlet_velocity_cm_s=1e-3)
    assert np.array_equal(out.bcprfl, np.round(out.bcprfl, 6)) and report["rounding_pressure_change_mmhg"] > 0
    shake(monkeypatch, 0.001)
    with pytest.raises(RuntimeError, match="end node 5 differs from the direct solve by 0.001 mmHg"):
        set_end_boundaries(network, RHEOLOGY, [INLET])


def test_the_check_says_when_the_target_is_near_the_limit(y_folder, monkeypatch) -> None:
    """A failing self-check with the target at 0.999 of the limit says that the target is near the limit."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    limit = set_end_boundaries(network, RHEOLOGY, [INLET])[2]["limit_inflow_nl_min"]
    velocity = 0.999 * limit / (1e4 * np.pi * 40.0**2 / 4 * 60 / 1e6)
    shake(monkeypatch, 1.0)
    with pytest.raises(RuntimeError, match="the target inflow is 0.999 of the limit"):
        set_end_boundaries(network, RHEOLOGY, [INLET], inlet_velocity_cm_s=velocity)


def test_the_flow_balance_check_sees_wrong_outflows(y_folder, monkeypatch) -> None:
    """Outflows half of g (p - p_venous) (here: the solve above the venous pressure halved) are refused by the tool's
    own check of each tree's written outflows against its inflow."""
    real = module.potentials

    def halved(laplacian, fixed, fixed_value, end_conductance, behind, withdrawn=None):
        """module.potentials, halved for the solve above the venous pressure."""
        x = real(laplacian, fixed, fixed_value, end_conductance, behind, withdrawn)
        return x / 2 if behind == 0.0 and withdrawn is None else x

    monkeypatch.setattr(module, "potentials", halved)
    network = netflow.Network.from_file(y_folder / "Network.dat")
    with pytest.raises(RuntimeError, match="tree 1: the written outflows sum to .* but the inflow is"):
        set_end_boundaries(network, RHEOLOGY, [INLET])


@pytest.mark.parametrize("given", [{"end_constant": 1e9}, {"end_constant": 1e12}, {"velocity_share": 1 - 1e-12}])
def test_huge_conductances_give_a_right_network_or_an_error(y_folder, given: dict) -> None:
    """With c = 1e9 or 1e12, or the target at 1 - 1e-12 of the limit, the end conductances dwarf the segments, and
    outflows taken as g (drop - u) would cancel (the tool's own flow balance check then raises). Here the tool writes a
    network whose outflows all leave, sum to the inflow and give netflow the end pressures of the table to 1e-6 of the
    pressure difference."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    options = {"inlet_velocity_cm_s": None, "end_constant": given.get("end_constant")}
    if "velocity_share" in given:
        limit = set_end_boundaries(network, RHEOLOGY, [INLET])[2]["limit_inflow_nl_min"]
        options = {"inlet_velocity_cm_s": given["velocity_share"] * limit / (1e4 * np.pi * 40.0**2 / 4 * 60 / 1e6)}
    out, _, report = set_end_boundaries(network, RHEOLOGY, [INLET], **options)
    rows = [row for row in report["ends"] if row[5] == "outlet"]
    assert all(row[10] < 0 for row in rows) and all(f < 0 for f in out.bcprfl[out.bctyp == 2])
    inflow = report["trees"][0]["inlets"][0]["inflow_nl_min"]
    assert -out.bcprfl[out.bctyp == 2].sum() == pytest.approx(inflow, rel=1e-9, abs=1e-6)
    pressure = netflow.simulate(out, RHEOLOGY, solver="direct").nodpress
    for row in report["ends"]:
        assert pressure[row[0] - 1] == pytest.approx(row[9], abs=1e-6 * 56)


def test_a_network_the_file_cannot_hold_is_refused() -> None:
    """The Y with every segment 2 um wide carries at most 0.0066 nl/min: the 6 decimals of its written flows move the
    end pressures by about 1e-3 mmHg, which the tool refuses as a network Network.dat cannot hold."""
    xyz, _, parent = Y
    thin = network_of(xyz, np.array([[i, parent[i]] for i in range(1, 7)]), np.full(6, 2.0))
    with pytest.raises(RuntimeError, match="6 decimals of the written flows move .* Network.dat cannot hold"):
        set_end_boundaries(thin, RHEOLOGY, [INLET], inlet_velocity_cm_s=None, end_constant=1e-3)


def test_small_points_of_the_inputs(tmp_path, y_folder) -> None:
    """Whole numbers given as int are label coordinates; c = 1e305 is refused naming c; an output path that is a file
    ends in a one-line error; a point equally near two leaves takes the lower index (here (300, 0, 0), node 3, not
    (0, 240, 0))."""
    network = netflow.Network.from_file(y_folder / "Network.dat")
    as_int = {"x_um": 300, "y_um": 0, "z_um": 0, "label": "inlet", "note": ""}
    assert set_end_boundaries(network, RHEOLOGY, [as_int])[2]["labels"][0]["node"] == 3
    with pytest.raises(ValueError, match="end conductances c d.3 are not finite with c = 1e"):
        set_end_boundaries(network, RHEOLOGY, [INLET], inlet_velocity_cm_s=None, end_constant=1e305)
    (tmp_path / "a_file").write_text("x")
    with pytest.raises(SystemExit):
        run(tmp_path, y_folder, [[300, 0, 0, "inlet", ""]], name="a_file")
    tie = {**INLET, "x_um": 150.0, "y_um": 120.0}
    report = set_end_boundaries(network, RHEOLOGY, [tie], snap_distance_um=500.0)[2]
    assert report["labels"][0]["node"] == 3 and report["labels"][0]["distance_um"] == pytest.approx(np.hypot(150, 120))


# a tree whose closed spur (nodes 1 and 2, 350 um segments, the longest) comes before the rest in the input order
SPUR = (
    np.array(
        [[0, 700, 0], [0, 350, 0], [0, 0, 0], [200, 0, 0], [400, 0, 0], [-200, 0, 0], [-400, 0, 0], [0, -200, 0]],
        float,
    ),
    np.array([3, 4, 20, 15, 14, 10, 9, 8], float),
    np.array([1, 2, -1, 2, 3, 2, 5, 2]),
)


def test_written_folder_after_removing_low_numbered_nodes(tmp_path, monkeypatch) -> None:
    """With the closed spur numbered first: tree.swc keeps the radii of the kept nodes and the builder's header with
    this run's inlet instead of the builder's, maxl is that of the kept segments, ContourParams.dat is copied,
    end_boundaries.csv holds the report's floats exactly, the closed row its note, diameter and input node name,
    and the json the velocity and distances used."""
    tree = make_folder(tmp_path, monkeypatch, SPUR, [[400, 0, 0]])
    rows = [[0, 703, 0, "closed", "spur"], [400, 40, 0, "inlet", "trunk"]]
    out, summary = run(tmp_path, tree, rows, "--inlet-velocity-cm-s", "2.0")
    _, radius, parent = read_swc(out / "tree.swc")
    assert radius.tolist() == [20, 15, 14, 10, 9, 8] and parent[2] == -1
    header = [line for line in (out / "tree.swc").read_text().splitlines() if line.startswith("#")]
    builder = [line for line in (tree / "tree.swc").read_text().splitlines() if line.startswith("#")]
    assert header[0] == builder[0] and header[-1] == builder[-1]
    assert [line for line in header if line.startswith("# inlet points")] == [
        "# inlet points (x y z um, the inlet nodes of this run, tree by tree): 400.0 0.0 0.0"
    ]
    network = netflow.Network.from_file(out / "Network.dat")
    assert network.maxl == pytest.approx(200.0)
    assert (out / "ContourParams.dat").read_bytes() == (tree / "ContourParams.dat").read_bytes()
    report = main(
        [str(tree), "--output-dir", str(tmp_path / "again"), "--end-labels", str(tmp_path / "out.csv"),
         "--inlet-velocity-cm-s", "2.0"]
    )  # fmt: skip
    table = ends(out)
    closed = next(r for r in table if r["kind"] == "closed")
    assert closed["note"] == "spur" and float(closed["end_diameter_um"]) == 15.5  # median of 7 and 24
    inlet = next(r for r in table if r["kind"] == "inlet")
    assert (
        float(inlet["pressure_mmhg"]) == 62.0
        and float(inlet["flow_nl_min"]) == report["trees"][0]["inlets"][0]["inflow_nl_min"]
    )
    for r in table:
        if r["kind"] == "outlet":
            assert float(r["conductance_nl_min_mmhg"]) / summary["c"] == pytest.approx(
                float(r["capped_diameter_um"]) ** 3, rel=1e-14
            )
    assert summary["inlet_velocity_cm_s"] == 2.0
    assert [(r["node"], r["node_numbering"], r["distance_um"]) for r in summary["labels"]] == [
        (1, "input", 3.0),
        (3, "output", 40.0),
    ]
    velocity = summary["trees"][0]["inlets"][0]["first_segment_velocity_mm_s"]
    assert velocity == pytest.approx(4000 / 60 * summary["trees"][0]["inlets"][0]["inflow_nl_min"] / (np.pi * 29**2))


def test_inputs_are_checked_before_anything_is_written(tmp_path, monkeypatch) -> None:
    """A tree folder without ContourParams.dat ends with a one-line error and no output folder."""
    tree = make_folder(tmp_path, monkeypatch, Y, [[300, 0, 0]])
    (tree / "ContourParams.dat").unlink()
    with pytest.raises(SystemExit):
        run(tmp_path, tree, [[300, 0, 0, "inlet", ""]])
    assert not (tmp_path / "out").exists()
    tree = make_folder(tmp_path / "ids", monkeypatch, Y, [[300, 0, 0]])
    swc = (tree / "tree.swc").read_text().splitlines()
    (tree / "tree.swc").write_text("\n".join(line for line in swc if not line.startswith("7 ")) + "\n")
    with pytest.raises(SystemExit):
        run(tmp_path, tree, [[300, 0, 0, "inlet", ""]], name="bad_ids")
    assert not (tmp_path / "bad_ids").exists()
