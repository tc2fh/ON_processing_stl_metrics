"""Tests for scripts/swc_to_netflow.py: tree selection, cleaning, network construction and a NetFlow run."""

import dataclasses
import subprocess
import sys
from pathlib import Path

import netflow
import numpy as np
import pytest

import scripts.swc_to_netflow as converter
from scripts.swc_to_netflow import main, read_swc, swc_tree_to_network

OPTIONS = dict(
    inlet_velocity_cm_s=10.0,
    outlet_pressure_mmhg=5.0,
    inlet_hematocrit=0.4,
    min_radius_um=1.0,
    median_window=1,
    outlet_rule="pressure",
)


def chain(radius: list[float], spacing: float = 100.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a straight chain along x with the given radii and each node's parent the previous node."""
    count = len(radius)
    xyz = np.column_stack([np.arange(count) * spacing, np.zeros(count), np.zeros(count)])
    return xyz, np.array(radius, dtype=float), np.arange(count) - 1


def convert(xyz: np.ndarray, radius: np.ndarray, parent: np.ndarray, **changes: float) -> tuple:
    """Run swc_tree_to_network with the test options, overridden by the keyword arguments."""
    return swc_tree_to_network(xyz, radius, parent, **{**OPTIONS, **changes})


def outflows(result: netflow.FlowResult, nodes: np.ndarray) -> np.ndarray:
    """Return the flow arriving at each named node through its segments, from the nodal mass balance (nl/min)."""
    seg = result.network
    return np.array(
        [
            sum(
                seg.q[i] if seg.segnodname[i, 1] == node else -seg.q[i]
                for i in np.flatnonzero((seg.segnodname == node).any(axis=1))
            )
            for node in nodes
        ]
    )


def simulate_network(network: netflow.Network, solver: str) -> netflow.FlowResult:
    """Simulate a converted network with constant viscosity and hematocrit and a tolerance scaled to the inflow."""
    params = netflow.RheolParams(varyviscosity=False, phaseseparation=False, qtol=1e-6 * abs(network.bcprfl[0]))
    return netflow.simulate(network, params, solver=solver)


def y_tree(radius: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a Y: root 0 at the origin, arms (1, 2), (3, 4), (5, 6) leaving in +x, +y and -x directions."""
    xyz = np.array(
        [[0, 0, 0], [10, 0, 0], [30, 0, 0], [0, 10, 0], [0, 30, 0], [-10, 0, 0], [-20, 0, 0]], dtype=float
    )
    return xyz, np.array(radius, dtype=float), np.array([-1, 0, 1, 0, 3, 0, 5])


def test_only_largest_tree_is_kept():
    """Of two trees only the one with more nodes is converted."""
    xyz, radius, parent = chain([5, 6, 7])
    xyz2, radius2, parent2 = chain([8, 9, 10, 11, 12])
    network, filtered, report = convert(
        np.vstack([xyz, xyz2 + 1000]),
        np.concatenate([radius, radius2]),
        np.concatenate([parent, np.where(parent2 >= 0, parent2 + 3, -1)]),
    )
    assert report["nodes"] == 5 and report["segments"] == 4
    assert np.allclose(sorted(filtered), [8, 9, 10, 11, 12])
    assert network.cnode[:, 0].min() >= 1000


def test_zero_length_edge_is_merged():
    """Two nodes joined by an edge of zero length become one node and no segment has zero length."""
    xyz, radius, parent = chain([5, 6, 7, 8])
    xyz[2] = xyz[1]
    network, filtered, report = convert(xyz, radius, parent)
    assert report["nodes"] == 3 and report["segments"] == 2 and report["merged_zero_length_edges"] == 1
    start, end = network.cnode[network.segnodname[:, 0] - 1], network.cnode[network.segnodname[:, 1] - 1]
    lengths = np.linalg.norm(start - end, axis=1)
    assert np.all(lengths > 0)
    assert np.allclose(filtered, [5, 7, 8])


def test_median_removes_spike_but_keeps_step():
    """A single-node radius spike on a chain is removed while a genuine step change is kept."""
    spike = [10.0] * 9
    spike[4] = 100.0
    _, filtered, _ = convert(*chain(spike), median_window=5)
    assert np.allclose(filtered, 10.0)
    step = [10.0] * 6 + [30.0] * 6
    _, filtered, _ = convert(*chain(step), median_window=5)
    assert np.allclose(filtered, step)


def test_branch_point_takes_median_of_branches():
    """A branch point gets the median, not the mean, of the values its three branches computed for it."""
    _, filtered, _ = convert(*y_tree([10, 20, 20, 30, 30, 70, 70]), median_window=5)
    assert np.allclose(filtered, [30, 20, 20, 30, 30, 70, 70])


def test_nan_window_does_not_vote_minimum_at_branch_point():
    """Branches whose window has no finite radius do not drag a branch point down to the minimum radius."""
    nan = np.nan
    _, filtered, _ = convert(*y_tree([nan, nan, nan, nan, nan, 50, 50]), min_radius_um=6.0, median_window=5)
    assert np.allclose(filtered, [50, 6, 6, 6, 6, 50, 50])


def test_tree_collapsing_to_one_node_is_rejected():
    """A tree whose nodes all coincide has fewer than two nodes after merging and raises ValueError."""
    xyz, radius, parent = chain([5, 5, 5])
    with pytest.raises(ValueError, match="fewer than two"):
        convert(np.zeros_like(xyz), radius, parent)


def test_minimum_radius_applies_and_non_finite_is_ignored():
    """Radii below the minimum are raised and counted, and a window without finite values gives the minimum."""
    _, filtered, report = convert(*chain([2, 2, 2]), min_radius_um=6.0, median_window=3)
    assert np.allclose(filtered, 6.0) and report["raised_to_minimum"] == 3
    _, filtered, _ = convert(*chain([10, np.nan, 10]), min_radius_um=6.0, median_window=3)
    assert np.allclose(filtered, 10.0)
    _, filtered, _ = convert(*chain([np.nan] * 4 + [10.0]), min_radius_um=6.0, median_window=3)
    assert np.allclose(filtered[:3], 6.0)


def test_inlet_is_max_x_leaf_with_formula_flow():
    """The inlet is the leaf with the largest x and its inflow is velocity times lumen area in nl/min."""
    network, _, report = convert(*y_tree([50] * 7))
    assert report["inlet_node"] == 3 and np.allclose(report["inlet_xyz"], [30, 0, 0])
    # 10 cm/s = 1e5 um/s through pi * 100^2 / 4 um^2 is 15000 * pi nl/min.
    assert report["inlet_flow"] == pytest.approx(15000 * np.pi, rel=1e-12)
    assert network.bctyp[0] == 2 and network.bcnodname[0] == 3
    assert network.bcprfl[0] == pytest.approx(15000 * np.pi, rel=1e-12)


def test_other_leaves_are_pressure_outlets():
    """Every leaf except the inlet is a pressure outlet at the requested pressure and the inlet hematocrit."""
    network, _, report = convert(*y_tree([50] * 7))
    assert sorted(network.bcnodname[1:]) == [5, 7] and report["outlets"] == 2
    assert np.all(network.bctyp[1:] == 0) and np.all(network.bcprfl[1:] == 5.0)
    assert np.all(network.bchd == 0.4) and np.all(network.hd == 0.4) and np.all(network.q == 0)


def test_segment_diameters_and_types():
    """Each segment diameter is the sum of its end radii and every segment has type 5."""
    network, _, _ = convert(*chain([10, 20, 40]))
    assert np.allclose(network.diam, [30, 60]) and np.all(network.segtyp == 5)
    assert list(network.segname) == [1, 2] and list(network.nodname) == [1, 2, 3]


SWC_TEXT = "# test\n5 0 10 20 30 2.0 -1\n7 0 10 20 50 3.0 5\n9 0 10 40 50 1.0 7\n"


def test_read_swc_reverses_xyz_and_resolves_parents(tmp_path: Path) -> None:
    """SWC columns come back as zyx, and parents are resolved by id even when ids are not 1..N."""
    path = tmp_path / "tree.swc"
    path.write_text(
        SWC_TEXT.replace("5 0 10 20 30", "20 0 10 20 30").replace("7 0 10 20 50 3.0 5", "7 0 10 20 50 3.0 20")
    )

    coordinates, radius, parent = read_swc(path)

    assert coordinates.tolist() == [[30, 20, 10], [50, 20, 10], [50, 40, 10]]
    assert radius.tolist() == [2.0, 3.0, 1.0]
    assert parent.tolist() == [-1, 0, 1]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# nothing here\n", "no data rows"),
        ("1 0 0 0 0 1 -1\n2 0 1 0 0 1 99\n", "parent id 99 is not a node of the file"),
        ("1 0 0 0 0 1 0\n2 0 1 0 0 1 1\n", "parent id 0 .*roots must use parent -1"),
        ("1 0 0 0 0 1 -2\n2 0 1 0 0 1 1\n", "parent id -2 .*roots must use parent -1"),
        ("1 0 0 0 0 1\n2 0 1 0 0 1\n", "need 7 columns .*found 6"),
        ("1 0 0 0 0 1 -1\n2 0 1 0 0 1\n", "cannot parse"),
        ("1 0 0 0 0 1 -1\n2 0 1 0 abc 1 1\n", "cannot parse"),
        ("1.5 0 0 0 0 1 -1\n2 0 1 0 0 1 1\n", "must be integers"),
        ("1 0 0 0 0 1 -1\n2 0 1 0 0 1 1.5\n", "must be integers"),
        ("1 0 0 0 0 1 -1\nnan 0 1 0 0 1 1\n", "must be integers"),
        ("1 0 0 0 0 1 -1\n1 0 5 0 0 1 -1\n2 0 1 0 0 1 1\n", "duplicate node id 1"),
        ("1 0 0 0 0 1 -1\n2 0 nan 0 0 1 1\n", "coordinates must be finite"),
        ("1 0 0 0 0 1 -1\n2 0 1 inf 0 1 1\n", "coordinates must be finite"),
    ],
)
def test_read_swc_rejects_malformed_files_naming_the_path(tmp_path: Path, text: str, message: str) -> None:
    """Each kind of malformed SWC file raises a ValueError that names the file and the problem."""
    path = tmp_path / "bad.swc"
    path.write_text(text)
    with pytest.raises(ValueError, match=message) as error:
        read_swc(path)
    assert str(error.value).startswith(f"{path}: ")


def test_read_swc_accepts_non_finite_radii_and_parent_zero_when_zero_is_a_node(tmp_path: Path) -> None:
    """A radius may be NaN or inf, and parent 0 is a valid parent when a node has id 0."""
    path = tmp_path / "zero.swc"
    path.write_text("0 0 0 0 0 nan -1\n1 0 1 0 0 inf 0\n")
    _, radius, parent = read_swc(path)
    assert np.isnan(radius[0]) and np.isinf(radius[1]) and parent.tolist() == [-1, 0]


def test_converter_module_does_not_import_the_gui_stack() -> None:
    """The converter and read_swc work without napari or Qt being imported."""
    code = (
        "import sys, scripts.swc_to_netflow\n"
        "sys.exit(any(name.split('.')[0] in ('napari', 'qtpy', 'PyQt6') for name in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1]).returncode == 0


@pytest.mark.parametrize(
    "parent",
    [[1, 2, 0], [1, 0, 0], [0, 0, 1], [-1, 2, 1]],
    ids=["3-cycle", "2-cycle with tail", "self parent", "2-cycle apart from a root"],
)
def test_non_tree_input_is_rejected_with_a_clear_error(parent: list[int]) -> None:
    """A component with a cycle raises ValueError instead of a bare StopIteration or an empty argmax."""
    xyz = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], dtype=float)
    with pytest.raises(ValueError, match="not a tree"):
        convert(xyz, np.full(3, 5.0), np.array(parent))


def test_non_finite_coordinates_are_rejected() -> None:
    """A NaN or inf coordinate raises ValueError instead of producing a network with NaN positions."""
    for bad in (np.nan, np.inf):
        xyz, radius, parent = chain([5, 5, 5])
        xyz[1, 1] = bad
        with pytest.raises(ValueError, match="coordinates must be finite"):
            convert(xyz, radius, parent)


def test_infinite_radius_does_not_beat_a_finite_radius_when_merging() -> None:
    """Nodes merged across a zero-length edge take the largest FINITE raw radius, not inf."""
    xyz, radius, parent = chain([np.inf, 30.0, 20.0, 20.0])
    xyz[1] = xyz[0]
    _, filtered, report = convert(xyz, radius, parent)
    assert np.allclose(filtered, [30.0, 20.0, 20.0]) and np.isfinite(report["raw_percentiles"]).all()


def test_merged_leaf_tip_radius_is_the_largest_finite_radius_merged() -> None:
    """A leaf merged from zero-length edges contributes its largest radius to the tip diameter (and so the inflow)."""
    xyz, radius, parent = chain([20.0, 20.0, 20.0, 50.0], spacing=10.0)
    xyz[3] = xyz[2]
    _, _, report = convert(xyz, radius, parent)
    # Terminal branch of the merged leaf: the leaf (radius 50) and the node next to it (20): median 35.
    assert report["inlet_tip_diameter"] == pytest.approx(70.0) and report["nodes"] == 3


def test_raised_to_minimum_counts_every_node_that_ends_at_the_minimum() -> None:
    """Nodes raised from a smaller radius and nodes without any finite vote are both counted, others are not."""
    _, filtered, report = convert(*chain([np.nan] * 4 + [10.0]), min_radius_um=6.0, median_window=3)
    assert filtered.tolist() == [6.0, 6.0, 6.0, 10.0, 10.0] and report["raised_to_minimum"] == 3
    _, filtered, report = convert(*chain([2.0, 2.0, 10.0, 10.0]), min_radius_um=6.0, median_window=1)
    assert filtered.tolist() == [6.0, 6.0, 10.0, 10.0] and report["raised_to_minimum"] == 2


@pytest.mark.parametrize(
    ("text", "message"),
    [(None, "not found"), ("1 0 0 0 0 1\n", "need 7 columns"), ("1 0 0 0 0 1 1\n2 0 5 0 0 1 1\n", "not a tree")],
    ids=["missing", "malformed", "non-tree"],
)
def test_main_reports_bad_input_as_a_one_line_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, text: str | None, message: str
) -> None:
    """A missing, malformed or non-tree SWC file ends with exit code 2 and one error line, no traceback."""
    path = tmp_path / "in.swc"
    if text is not None:
        path.write_text(text)
    monkeypatch.setattr(sys, "argv", ["swc_to_netflow", str(path), "--output-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as exit_info:
        main()
    error = capsys.readouterr().err
    assert exit_info.value.code == 2 and "Traceback" not in error and message in error.strip().splitlines()[-1]
    assert not (tmp_path / "out").exists()


def test_nodsegm_is_largest_degree():
    """nodsegm is the largest number of segments meeting at a node."""
    assert convert(*y_tree([5] * 7))[0].nodsegm == 3
    assert convert(*chain([5, 5, 5]))[0].nodsegm == 2


def test_murray_symmetric_y_splits_inflow_in_half():
    """With two equal outlets the Murray rule sends half of the inflow out through each."""
    network, _, report = convert(*y_tree([50] * 7), outlet_rule="murray")
    assert report["reference_node"] == 7 and sorted(network.bctyp) == [0, 2, 2]
    for solver in ("sor", "direct"):
        result = simulate_network(network, solver)
        assert result.converged
        assert outflows(result, network.bcnodname[1:]) == pytest.approx([network.bcprfl[0] / 2] * 2, rel=1e-6)


@pytest.mark.parametrize("solver", ["sor", "direct"])
def test_murray_outlet_flows_scale_with_cubed_diameter(solver):
    """Outlets with tip diameters 2:1 carry flows 8:1 and both really leave the network."""
    network, _, _ = convert(*y_tree([20, 20, 20, 20, 20, 10, 10]), outlet_rule="murray")
    result = simulate_network(network, solver)
    assert result.converged
    flows = dict(zip(network.bcnodname[1:], outflows(result, network.bcnodname[1:])))
    inflow = network.bcprfl[0]
    assert flows[5] > 0 and flows[7] > 0
    assert flows[5] / flows[7] == pytest.approx(8.0, rel=1e-6)
    assert flows[5] + flows[7] == pytest.approx(inflow, rel=1e-6)


THREE_OUTLETS = (
    np.array([[0, 0, 0], [50, 10, 5], [5, 60, 10], [2, 3, 70], [-5, 5, 5]], dtype=float),
    np.array([10.0, 40, 30, 35, 20]),
    np.array([-1, 0, 0, 0, 0]),
)
THREE_SHARES = np.array([60.0, 70.0, 40.0]) ** 3 / np.sum(np.array([60.0, 70.0, 40.0]) ** 3)


def test_murray_shares_with_three_outlets_and_reference_at_min_x():
    """Every outlet carries its cubed tip diameter share, and only the min-x leaf is the pressure reference."""
    network, _, report = convert(*THREE_OUTLETS, outlet_rule="murray", outlet_pressure_mmhg=7.0)
    assert report["inlet_node"] == 2 and report["reference_node"] == 5 and report["capped_outlets"] == 0
    assert list(network.bcnodname[network.bctyp == 0]) == [5] and (network.bctyp == 0).sum() == 1
    assert network.bcprfl[network.bctyp == 0] == pytest.approx(7.0)
    assert report["reference_share"] == pytest.approx(THREE_SHARES[2]) and report["top_shares"][0][0] == 4
    result = simulate_network(network, "direct")
    assert result.converged and result.nodpress[4] == pytest.approx(7.0)
    assert outflows(result, network.bcnodname[1:]) / network.bcprfl[0] == pytest.approx(THREE_SHARES, rel=1e-6)


def test_murray_reference_tie_goes_to_lowest_node():
    """Of several leaves with the smallest x the one with the lowest node index is the pressure reference."""
    xyz = np.array([[10, 0, 0], [30, 0, 0], [0, 5, 0], [0, -5, 0]], dtype=float)
    _, _, report = convert(xyz, np.full(4, 20.0), np.array([-1, 0, 0, 0]), outlet_rule="murray")
    assert report["reference_node"] == 3


def test_murray_single_outlet_carries_everything():
    """With one outlet the Murray rule makes it the pressure reference with share one."""
    network, _, report = convert(*chain([20] * 4), outlet_rule="murray")
    assert list(network.bctyp) == [2, 0] and report["reference_share"] == 1.0 and report["outlets"] == 1


def test_tip_diameter_ignores_spikes_at_the_branch_end():
    """Radius spikes at the end of a branch do not change its tip diameter, which also sets the inflow."""
    xyz = np.array(
        [[0, 0, 0]]
        + [[10 * i, 0, 0] for i in range(1, 5)]
        + [[0, 10 * i, 0] for i in range(1, 6)]
        + [[-10 * i, 0, 0] for i in range(1, 4)],
        dtype=float,
    )
    radius = np.array([20.0] + [20, 20, 20, 100] + [20, 20, 20, 100, 100] + [20, 20, 20])
    parent = np.array([-1, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11])
    network, _, report = convert(xyz, radius, parent, outlet_rule="murray")
    assert report["inlet_node"] == 5 and report["inlet_tip_diameter"] == pytest.approx(40.0)
    assert report["inlet_diameter"] == pytest.approx(120.0) and network.diam[3] == pytest.approx(120.0)
    assert report["inlet_flow"] == pytest.approx(2400 * np.pi, rel=1e-12)
    assert sorted((node, tip) for node, tip, _ in report["top_shares"]) == [(10, 40.0), (13, 40.0)]
    assert report["reference_share"] == pytest.approx(0.5)


def test_outlet_wider_than_inlet_is_capped():
    """An outlet wider than the inlet is capped at the inlet tip diameter and the simulated shares follow it."""
    network, _, report = convert(*y_tree([20, 10, 10, 30, 30, 10, 10]), outlet_rule="murray")
    assert report["capped_outlets"] == 1 and report["capped_share"] == pytest.approx(0.5)
    assert [(node, tip) for node, tip, _ in report["top_shares"]] == [(7, 20.0)]
    assert network.diam[3] == pytest.approx(60.0)
    result = simulate_network(network, "direct")
    assert outflows(result, network.bcnodname[1:]) / network.bcprfl[0] == pytest.approx([0.5, 0.5], rel=1e-6)


def test_pressure_rule_has_no_reference_outlet():
    """The pressure rule keeps every outlet at the pressure and reports no reference outlet."""
    network, _, report = convert(*THREE_OUTLETS, outlet_rule="pressure")
    assert np.all(network.bcprfl[1:] == 5.0) and "reference_node" not in report and "top_shares" not in report


@pytest.mark.parametrize(
    "change",
    [
        dict(outlet_rule="random"),
        dict(median_window=4),
        dict(median_window=0),
        dict(inlet_velocity_cm_s=0.0),
        dict(inlet_velocity_cm_s=-1.0),
        dict(inlet_velocity_cm_s=np.nan),
        dict(inlet_velocity_cm_s=np.inf),
        dict(outlet_pressure_mmhg=np.nan),
        dict(outlet_pressure_mmhg=np.inf),
        dict(inlet_hematocrit=np.nan),
        dict(min_radius_um=np.nan),
        dict(min_radius_um=np.inf),
        dict(inlet_hematocrit=1.0),
        dict(inlet_hematocrit=-0.1),
        dict(min_radius_um=0.0),
        dict(min_radius_um=-1.0),
    ],
)
def test_invalid_parameters_raise_value_error(change):
    """Out-of-range parameters raise ValueError."""
    with pytest.raises(ValueError):
        convert(*y_tree([20] * 7), **change)


def test_tip_radius_is_floored_after_the_median():
    """A tip diameter is twice the minimum radius when the median is below it, even if only one node is below."""
    # Terminal branch of the inlet arm: leaf radius 2 and interior radius 8, median 5 < 6 (flooring first gives 7).
    _, _, report = convert(*y_tree([20, 8, 2, 20, 20, 20, 20]), min_radius_um=6.0)
    assert report["inlet_tip_diameter"] == pytest.approx(12.0)
    _, _, report = convert(*y_tree([20, 8, 9, 20, 20, 20, 20]), min_radius_um=6.0)
    assert report["inlet_tip_diameter"] == pytest.approx(17.0)


def test_tip_diameter_without_finite_radius_is_twice_the_minimum():
    """A terminal branch without a finite radius gets a tip diameter of twice the minimum radius."""
    nan = np.nan
    _, _, report = convert(*y_tree([20, nan, nan, 20, 20, 20, 20]), min_radius_um=6.0)
    assert report["inlet_tip_diameter"] == pytest.approx(12.0)


def test_box_is_extent_of_the_tree_with_a_floor_of_one():
    """The box is the extent of the nodes in x, y and z, at least one um."""
    assert convert(*THREE_OUTLETS)[0].box == pytest.approx((55.0, 60.0, 70.0))
    assert convert(*chain([5, 5, 5]))[0].box == pytest.approx((200.0, 1.0, 1.0))


def test_hematocrit_zero_is_accepted():
    """A hematocrit of zero is inside [0, 1) and is accepted."""
    assert convert(*y_tree([20] * 7), inlet_hematocrit=0.0)[0].hd.max() == 0.0


def test_maxl_is_longest_segment():
    """maxl is the length of the longest segment."""
    assert convert(*chain([5, 5, 5]), outlet_rule="pressure")[0].maxl == pytest.approx(100.0)
    xyz, radius, parent = chain([5, 5, 5])
    xyz[2, 0] = 350.0
    assert convert(xyz, radius, parent)[0].maxl == pytest.approx(250.0)


def write_swc_file(path: Path, xyz: np.ndarray, radius: np.ndarray, parent: np.ndarray) -> None:
    """Write arrays as an SWC file with ids 1..N."""
    rows = [
        f"{i + 1} 0 {x} {y} {z} {r} {p + 1 if p >= 0 else -1}"
        for i, ((x, y, z), r, p) in enumerate(zip(xyz, radius, parent))
    ]
    path.write_text("\n".join(rows) + "\n")


def run_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree: tuple, *options: str) -> Path:
    """Write a tree as SWC, run main on it with the extra command line options and return the output directory."""
    write_swc_file(tmp_path / "in.swc", *tree)
    argv = ["swc_to_netflow", str(tmp_path / "in.swc"), "--output-dir", str(tmp_path / "out"), *options]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    return tmp_path / "out"


NO_FILTER = ("--median-window", "1", "--min-radius-um", "1")


def test_main_keeps_xyz_axes_and_writes_matching_tree_swc(tmp_path, monkeypatch):
    """Through main, Network.dat keeps the SWC xyz, the max-x leaf is the inlet and tree.swc matches the network."""
    xyz = np.array([[0, 0, 0], [50, 10, 5], [5, 60, 10], [2, 3, 70]], dtype=float)
    out = run_main(tmp_path, monkeypatch, (xyz, np.array([10.0, 20, 30, 40]), np.array([-1, 0, 0, 0])), *NO_FILTER)
    network = netflow.Network.from_file(out / "Network.dat")
    assert np.allclose(network.cnode, xyz) and network.bcnodname[0] == 2 and network.bctyp[0] == 2
    # The inlet segment joins radii 10 and 20 (30 um); the inflow uses the tip diameter, twice the leaf radius.
    assert network.diam[0] == pytest.approx(30.0)
    assert network.bcprfl[0] == pytest.approx(3.4 * 1e4 * np.pi * 40.0**2 / 4 * 60 / 1e6, rel=1e-6)
    z = xyz[:, 2].mean()
    contour = np.loadtxt(out / "ContourParams.dat", usecols=(0, 1, 2))
    assert np.allclose(contour, [[0, 0, z], [50, 0, z], [0, 60, z]])
    zyx, radius, parent = read_swc(out / "tree.swc")
    assert np.allclose(zyx[:, ::-1], network.cnode) and np.allclose(radius, [10, 20, 30, 40])
    assert np.loadtxt(out / "tree.swc", comments="#", usecols=0).tolist() == network.nodname.tolist()
    tree_edges = {frozenset(e) for e in enumerate(parent) if e[1] >= 0}
    assert tree_edges == {frozenset(e) for e in (network.segnodname - 1).tolist()}


def test_command_line_defaults(tmp_path, monkeypatch):
    """The command line defaults are 3.4 cm/s, murray, 0 mmHg, hematocrit 0.45, minimum radius 6 um, window 5."""
    calls = {}
    real = swc_tree_to_network
    monkeypatch.setattr(converter, "swc_tree_to_network", lambda *a, **k: (calls.update(k), real(*a, **k))[1])
    run_main(tmp_path, monkeypatch, y_tree([20] * 7))
    assert calls == dict(
        inlet_velocity_cm_s=3.4,
        outlet_pressure_mmhg=0.0,
        inlet_hematocrit=0.45,
        min_radius_um=6.0,
        median_window=5,
        outlet_rule="murray",
    )


@pytest.mark.parametrize(
    "option", [("--median-window", "4"), ("--median-window", "0"), ("--inlet-velocity-cm-s", "0"),
               ("--inlet-hematocrit", "1"), ("--inlet-hematocrit", "-0.1"), ("--min-radius-um", "0"),
               ("--outlet-rule", "random")]
)
def test_invalid_arguments_are_rejected(tmp_path, monkeypatch, option):
    """Out-of-range option values make the command line exit with an error."""
    with pytest.raises(SystemExit):
        run_main(tmp_path, monkeypatch, y_tree([20] * 7), *option)


def test_main_prints_report(tmp_path, monkeypatch, capsys):
    """The printed report names the inlet diameters, the Murray reference and the largest shares."""
    run_main(tmp_path, monkeypatch, THREE_OUTLETS, *NO_FILTER)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "nodes 5, segments 4, leaves 4"
    assert any(
        line.startswith("inlet node 2 at xyz [50.0, 10.0, 5.0], tip diameter 80.00 um, segment diameter 50.00 um")
        and line.endswith("outlets 3")
        for line in lines
    )
    assert "outlet rule murray, reference outlet node 5 at xyz [-5.0, 5.0, 5.0], share 10.27%" in lines
    assert "outlets capped at the inlet tip diameter: 0" in lines
    assert lines[-3:] == ["  4 70.00 55.06%", "  3 60.00 34.67%", "  5 40.00 10.27%"]


def test_main_prints_capped_group_and_uncapped_shares(tmp_path, monkeypatch, capsys):
    """Capped outlets are reported as one group with their common share, followed by the uncapped shares."""
    run_main(tmp_path, monkeypatch, y_tree([20, 10, 10, 30, 30, 10, 10]), *NO_FILTER)
    lines = capsys.readouterr().out.splitlines()
    assert "outlets capped at the inlet tip diameter: 1, each with share 50.00%" in lines
    assert lines[-2:] == ["largest uncapped shares (node, tip diameter um, share):", "  7 20.00 50.00%"]


def test_murray_round_trip_through_main(tmp_path, monkeypatch):
    """Murray boundary conditions survive the files and simulate to the Murray shares at the given pressure."""
    out = run_main(tmp_path, monkeypatch, THREE_OUTLETS, *NO_FILTER, "--outlet-pressure-mmhg", "7")
    network = netflow.Network.from_file(out / "Network.dat")
    params = netflow.RheolParams.from_file(out / "RheolParams.dat")
    assert list(network.bctyp) == [2, 2, 2, 0] and network.bcprfl[3] == 7.0
    assert network.box == pytest.approx((55.0, 60.0, 70.0))
    for solver in ("direct", "sor"):
        result = netflow.simulate(network, params, solver=solver)
        assert result.converged and result.nodpress[4] == pytest.approx(7.0)
        assert outflows(result, network.bcnodname[1:]) / network.bcprfl[0] == pytest.approx(THREE_SHARES, rel=1e-4)


def test_written_network_simulates_with_mass_balance(tmp_path, monkeypatch):
    """The written files load, the direct solver converges, the outflow equals the inflow and hd is the option."""
    out = run_main(tmp_path, monkeypatch, y_tree([20, 20, 15, 18, 12, 16, 10]), *NO_FILTER, "--inlet-hematocrit", "0.3")
    assert (out / "ContourParams.dat").read_text().count("\n") == 3
    network = netflow.Network.from_file(out / "Network.dat")
    params = netflow.RheolParams.from_file(out / "RheolParams.dat")
    assert params.phaseseparation is False and params.consthd == 0.3
    inflow = network.bcprfl[0]
    assert params.qtol == pytest.approx(1e-6 * inflow)
    result = netflow.simulate(network, params, solver="direct")
    assert result.converged and np.allclose(result.network.hd, 0.3)
    assert outflows(result, network.bcnodname[1:]).sum() == pytest.approx(inflow, rel=1e-6)


def test_chain_pressure_drop_is_poiseuille(tmp_path, monkeypatch):
    """On an unbranched chain with constant viscosity the pressure drop equals the sum of flow times resistance."""
    out = run_main(tmp_path, monkeypatch, chain([10, 12, 14, 16, 18]), *NO_FILTER)
    network = netflow.Network.from_file(out / "Network.dat")
    params = dataclasses.replace(netflow.RheolParams.from_file(out / "RheolParams.dat"), varyviscosity=False)
    result = netflow.simulate(network, params, solver="direct")
    assert result.converged
    facfp = netflow.get_scalars()["facfp"]
    inflow = network.bcprfl[0]
    expected = sum(inflow * 100.0 * params.constvisc / (facfp * d**4) for d in network.diam)
    inlet = network.bcnodname[0] - 1
    assert result.nodpress[inlet] - result.nodpress[network.bcnodname[1] - 1] == pytest.approx(expected, rel=1e-4)
