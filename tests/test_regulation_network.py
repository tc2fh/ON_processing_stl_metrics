"""Tests for flow_regulation/network.py and scripts/regulate_network.py on a small synthetic forest (a chain of five
segments and a branching tree of nine, one inlet each, every segment regulating) and a mixed tree (rigid trunk, a
segment with several D0 roots, one with its D0 outside the fit range), written by scripts/swc_to_netflow.py and
scripts/set_end_boundaries.py."""

import csv
import dataclasses
import itertools
import json
import shutil
import sys
from pathlib import Path

import netflow
import numpy as np
import pytest
from scipy.integrate import quad

from flow_regulation import MECHANISMS, MMHG, equilibrium_diameter, network, relax, wall_tension
from flow_regulation.network import L0_CM, P0_MMHG, UM, metabolic_signal, solve, walk, write_network
from scripts import regulate_network, swc_to_netflow
from scripts.set_end_boundaries import main as set_end_boundaries

CHAIN = (
    np.array([[0, 0, 0], [100, 0, 0], [200, 0, 0], [300, 0, 0], [400, 0, 0], [500, 0, 0]], float),
    np.array([42, 40, 38, 36, 34, 33], float),
    np.array([-1, 0, 1, 2, 3, 4]),
)
TREE = (
    np.array(
        [[0, 1000, 0], [100, 1000, 0], [200, 1000, 0], [300, 1100, 0], [400, 1200, 0], [300, 900, 0], [400, 800, 0],
         [500, 800, 0], [400, 950, 0], [500, 1000, 0]],
        float,
    ),
    np.array([45, 44, 43, 36, 34, 37, 33, 31, 30, 29], float),
    np.array([-1, 0, 1, 2, 3, 2, 5, 6, 5, 8]),
)  # fmt: skip
# a tree of eight segments: a wide trunk (no D0 root), a segment with three roots, one whose D0 lies above the fit
# range (161 um) and regulating segments; one inlet at the origin
MIXED = (
    np.array([[0, 0, 0], [100, 0, 0], [200, 0, 0], [300, 0, 0], [400, 0, 0], [500, 0, 0], [600, 0, 0], [200, 100, 0],
              [200, 200, 0]], float),
    np.array([160, 160, 150, 87, 70, 40, 35, 30, 28], float),
    np.array([-1, 0, 1, 2, 3, 4, 5, 2, 7]),
)  # fmt: skip
COMBINATIONS = [frozenset(c) for n in range(4) for c in itertools.combinations(sorted(MECHANISMS), n)]
MYO_SHEAR = frozenset({"myogenic", "shear"})


def make_folder(base: Path, skeleton: tuple, inlets: list) -> Path:
    """A folder of set_end_boundaries.py (inlets 62 mmHg, venous 6 mmHg) from a skeleton (positions, radii, parents)
    with one inlet point per tree, through swc_to_netflow.py without median filter."""
    xyz, radius, parent = skeleton
    rows = [f"{i + 1} 0 {x} {y} {z} {r} {p + 1 if p >= 0 else -1}" for i, ((x, y, z), r, p) in
            enumerate(zip(xyz, radius, parent))]  # fmt: skip
    (base / "raw.swc").write_text("\n".join(rows) + "\n")
    points = [str(v) for point in inlets for v in ("--inlet-xyz-um", *point)]
    argv = ["swc_to_netflow", str(base / "raw.swc"), "--output-dir", str(base / "tree"), "--median-window", "1",
            "--min-radius-um", "1", *points]  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", argv)
        swc_to_netflow.main()
    with open(base / "labels.csv", "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(
            [["x_um", "y_um", "z_um", "label", "note"], *[[*pt, "inlet", ""] for pt in inlets]]
        )
    set_end_boundaries(
        [str(base / "tree"), "--output-dir", str(base / "ends"), "--end-labels", str(base / "labels.csv")]
    )
    return base / "ends"


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The forest as a folder of set_end_boundaries.py (inlets at the two roots)."""
    xyz = np.vstack([CHAIN[0], TREE[0]])
    radius = np.concatenate([CHAIN[1], TREE[1]])
    parent = np.concatenate([CHAIN[2], np.where(TREE[2] >= 0, TREE[2] + len(CHAIN[1]), -1)])
    return make_folder(tmp_path_factory.mktemp("forest"), (xyz, radius, parent), [[0, 0, 0], [0, 1000, 0]])


@pytest.fixture(scope="module")
def mixed_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mixed tree as a folder of set_end_boundaries.py."""
    return make_folder(tmp_path_factory.mktemp("mixed"), MIXED, [[0, 0, 0]])


@pytest.fixture(scope="module")
def net(folder: Path) -> network.ControlNetwork:
    """The control state of the forest."""
    return network.control_state(folder)


def test_control_state_counts(net: network.ControlNetwork) -> None:
    """Every segment of the forest has one D0 root in the fit range and a stable control state, so all regulate; the
    D0 solves the control tension balance."""
    assert len(net.d_cs_um) == 14 and net.regulating.all()
    t_cs = (net.segment_pressure - net.p_out_mmhg) * MMHG * net.d_cs_um * UM / 2
    balance = wall_tension(net.d_cs_um * UM, 0.5, network._fits(net.d0_um))
    np.testing.assert_allclose(balance, t_cs, rtol=1e-12)


def test_conductance_law_against_netflow(folder: Path, net: network.ControlNetwork) -> None:
    """For random diameters of 5 to 700 um the law agrees with netflow's cond to 1.5e-6, not 1e-9: netflow rounds the
    diameters, the lengths and the viscosity to float32 (its own float32 viscosity, `netflow.viscor`, agrees with the
    float64 law to 1e-6 at diameters that float32 holds exactly)."""
    network_dat = netflow.Network.from_file(folder / "Network.dat")
    d = np.random.default_rng(3).uniform(5.0, 700.0, len(net.d_cs_um))
    network_dat.diam = d
    cond = netflow.simulate(network_dat, net.rheology, solver="direct").cond
    law = net.system["factor"] * d**4 / net.length_um / network.viscosity(d, net.rheology)
    np.testing.assert_allclose(law, cond, rtol=1.5e-6)
    d32 = d.astype(np.float32)
    viscor = netflow.viscor(d32, np.float32(net.rheology.consthd))
    np.testing.assert_allclose(network.viscosity(d32.astype(float), net.rheology), viscor, rtol=1e-6)


def test_control_state_is_reproduced(folder: Path, net: network.ControlNetwork) -> None:
    """At the control pressure every mechanism combination and capacity returns the control state at once, with the
    folder's flows at the outlets."""
    with open(folder / "end_boundaries.csv", encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"] == "outlet"]
    outflow = np.array([-float(r["flow_nl_min"]) for r in rows])
    for active, reg in itertools.product(COMBINATIONS, (0.0, 0.5, 1.0)):
        state = solve(net, net.p_cs_mmhg, active=active, reg=reg)
        assert state.steady and state.time_s == 0.0
        np.testing.assert_allclose(state.d_um, net.d_cs_um, rtol=1e-9)
        np.testing.assert_allclose(state.a, 0.5, rtol=1e-9)
        g = net.end_conductance * (state.node_pressure[net.outlets] - net.p_venous_mmhg)
        np.testing.assert_allclose(g, outflow, rtol=1e-6)


@pytest.mark.parametrize("pressure", [56.0, 68.0])
def test_agrees_with_stage_one_relax(net: network.ControlNetwork, pressure: float) -> None:
    """For every mechanism combination the steady state equals that of `wall.relax` driven by the same flow solve (a
    metabolic signal 2e-4 cm above control, so that the metabolic term acts)."""
    r = net.regulating
    s_meta = net.s_meta + 2e-4

    def environment(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Segment pressure, shear stress and signal of the regulating segments at their diameters d (cm)."""
        d_all = net.d_cs_um.copy()
        d_all[r] = d / UM
        _, p, _, shear, _ = network._flow(net, d_all, pressure)
        return p[r] * MMHG, shear[r], s_meta[r]

    for active in COMBINATIONS:
        state = solve(net, pressure, active=active, s_meta=s_meta)
        reference = relax(net.control.d, np.full(r.sum(), 0.5), environment, net.wall, net.control, active, 1.0,
                          net.p_out_mmhg * MMHG, 1.0, 20.0)  # fmt: skip
        assert state.steady and reference.steady
        np.testing.assert_allclose(state.d_um[r] * UM, reference.d, rtol=1e-6)
        np.testing.assert_allclose(state.a[r], reference.a, rtol=1e-6, atol=1e-7)


def test_walk_does_not_depend_on_the_step(net: network.ControlNetwork) -> None:
    """Steps of 2, 1 and 0.5 mmHg reach the same states at 59 and 65 mmHg (walked through the control pressure)."""
    walks = [walk(net, [59.0, 65.0], step_mmhg=step, active=MYO_SHEAR) for step in (2.0, 1.0, 0.5)]
    for states in walks[1:]:
        for state, reference in zip(states, walks[0]):
            assert state.inlet_pressure_mmhg == reference.inlet_pressure_mmhg
            np.testing.assert_allclose(state.d_um, reference.d_um, rtol=1e-6)
            np.testing.assert_allclose(state.flow, reference.flow, rtol=1e-6)


def test_passive_wall(net: network.ControlNetwork) -> None:
    """With reg = 0 the activation stays 0.5 and every diameter is the passive tension balance at its pressure."""
    for pressure in (48.0, 76.0):
        (state,) = walk(net, [pressure], reg=0.0)
        assert np.all(state.a == 0.5)
        transmural = (state.segment_pressure - net.p_out_mmhg) * MMHG
        expected = equilibrium_diameter(transmural, 0.5, network._fits(net.d0_um)) / UM
        np.testing.assert_allclose(state.d_um, expected, rtol=1e-6)


def test_direction_of_each_response(net: network.ControlNetwork) -> None:
    """Each term alone, from S_tone = Reg [C_myo (T - T_cs) - C_shear (tau - tau_cs) - C_meta (S - S_cs)]:
    - myogenic: a raised pressure raises T, so A and the active tension rise and the vessels narrow against the
      passive wall: the inflow at 72 mmHg lies between control and that of reg = 0; at 52 mmHg likewise from below;
    - shear: a raised pressure raises the flow and tau, so A falls and the vessels widen beyond the passive wall: the
      inflow at 72 mmHg is above that of reg = 0;
    - metabolic: a signal raised above control lowers S_tone and A: at the control pressure every vessel dilates and
      the inflow rises."""
    passive = {p: walk(net, [p], reg=0.0)[0].inflow for p in (52.0, 72.0)}
    myogenic = {p: walk(net, [p], active=frozenset({"myogenic"}))[0].inflow for p in (52.0, 72.0)}
    assert np.all((net.inflow < myogenic[72.0]) & (myogenic[72.0] < passive[72.0]))
    assert np.all((passive[52.0] < myogenic[52.0]) & (myogenic[52.0] < net.inflow))
    shear = walk(net, [72.0], active=frozenset({"shear"}))[0]
    assert np.all(shear.inflow > passive[72.0])
    dilated = solve(net, net.p_cs_mmhg, active=frozenset({"metabolic"}), s_meta=net.s_meta + 1e-3)
    assert dilated.steady and np.all(dilated.d_um > net.d_cs_um) and np.all(dilated.inflow > net.inflow)


def test_state_that_does_not_settle_is_averaged(net: network.ControlNetwork) -> None:
    """With an unreachable tolerance the call returns steady False after max_windows windows, the Hann averages of
    the last (already settled) window equal to the steady state and an amplitude near zero."""
    steady = solve(net, 66.0, active=MYO_SHEAR)
    averaged = solve(net, 66.0, active=MYO_SHEAR, tol=1e-30, max_windows=2)
    assert not averaged.steady and averaged.time_s == pytest.approx(800.0)
    assert averaged.amplitude < 1e-8
    for name in ("d_um", "a", "node_pressure", "flow", "shear", "inflow"):
        np.testing.assert_allclose(getattr(averaged, name), getattr(steady, name), rtol=1e-6)


def test_metabolic_signal_on_the_chain(net: network.ControlNetwork) -> None:
    """Uniform PO2 and equal diameters: the signal at distance x above the chain's outlet is
    s L0 (1 - exp(-(x + L_C) / L0)), s = P0 / (P0 + PO2); a segment's value is its length average."""
    po2 = 40.0
    s = P0_MMHG / (P0_MMHG + po2)
    outlet = net.outlets[0]
    signal = metabolic_signal(net, np.full(14, 60.0), np.full(14, po2), [outlet], [po2], [po2], 500.0)
    chain = np.arange(5)  # segments of the chain, from the inlet; the last ends at the outlet
    upper = np.cumsum(net.length_um[chain][::-1])[::-1] * UM  # distance of each segment's upstream end
    lower = upper - net.length_um[chain] * UM
    capillary = 500.0 * UM
    expected = s * L0_CM * (1 - L0_CM * (np.exp(-(lower + capillary) / L0_CM) - np.exp(-(upper + capillary) / L0_CM))
                            / (upper - lower))  # fmt: skip
    np.testing.assert_allclose(signal[chain], expected, rtol=1e-12)


def ends_of(net: network.ControlNetwork, signal: np.ndarray, po2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signal at the downstream and upstream end of every segment, recovered from its length average."""
    ratio = net.length_um * UM / L0_CM
    average = -np.expm1(-ratio) / ratio
    s = P0_MMHG / (P0_MMHG + po2)
    down = (signal - s * L0_CM * (1 - average)) / average
    return down, down * np.exp(-ratio) - s * L0_CM * np.expm1(-ratio)


def test_metabolic_signal_branch_and_outlets(net: network.ControlNetwork) -> None:
    """At every node signal x diameter is conserved; an outlet's signal is the capillary path integral (against
    scipy quad); outlets without territory or venous value use the entering tension for the whole path."""
    rng = np.random.default_rng(5)
    po2 = rng.uniform(30.0, 70.0, 14)
    d = rng.uniform(40.0, 90.0, 14)
    tips = net.outlets[1:]  # the chain's outlet has no territory
    tip_in, tip_venous = np.array([65.0, 55.0, 60.0]), np.array([25.0, np.nan, 35.0])
    signal = metabolic_signal(net, d, po2, tips, tip_in, tip_venous, 400.0, p50=26.7, hill=2.7)
    down, up = ends_of(net, signal, po2)
    for node in range(len(net.node_name)):
        parents, daughters = net.downstream == node, net.upstream == node
        if parents.any() and daughters.any():
            np.testing.assert_allclose(down[parents] * d[parents].sum(), (up * d)[daughters].sum(), rtol=1e-12)

    def path(p_in: float, p_venous: float) -> float:
        """The capillary integral by quad."""
        sat = [p**2.7 / (p**2.7 + 26.7**2.7) for p in (p_in, p_venous)]

        def integrand(y: float) -> float:
            """S_loc exp(-y / L0) at y (cm) along the path."""
            x = sat[0] + (sat[1] - sat[0]) * y / (400.0 * UM)
            return P0_MMHG / (P0_MMHG + 26.7 * (x / (1 - x)) ** (1 / 2.7)) * np.exp(-y / L0_CM)

        return quad(integrand, 0.0, 400.0 * UM, epsabs=0, epsrel=1e-13)[0]

    terminal = {int(net.downstream[k]): k for k in range(14)}
    own = po2[terminal[int(net.outlets[0])]]
    expected = [path(own, own), path(65.0, 25.0), path(55.0, 55.0), path(60.0, 35.0)]
    for outlet, value in zip(net.outlets, expected):
        assert down[terminal[int(outlet)]] == pytest.approx(value, rel=1e-9)


def test_write_network(tmp_path: Path, folder: Path, net: network.ControlNetwork) -> None:
    """netflow on the written folder gives the state's pressures and flows; names and order are the input's; the
    summary and the segment table are complete; an existing folder is refused."""
    (state,) = walk(net, [70.0], active=MYO_SHEAR)
    out = write_network(net, state, tmp_path / "regulated")
    assert {p.name for p in out.iterdir()} == {"Network.dat", "RheolParams.dat", "ContourParams.dat",
                                               "regulation.json", "regulation.segments.csv"}  # fmt: skip
    written, source = netflow.Network.from_file(out / "Network.dat"), netflow.Network.from_file(folder / "Network.dat")
    for name in ("segname", "segnodname", "nodname", "bcnodname"):
        np.testing.assert_array_equal(getattr(written, name), getattr(source, name))
    result = netflow.simulate(written, netflow.RheolParams.from_file(out / "RheolParams.dat"), solver="direct")
    assert np.abs(result.nodpress - state.node_pressure).max() <= 1e-6 * (70.0 - 6.0)
    np.testing.assert_allclose(result.cond * (result.nodpress[net.ends[:, 0]] - result.nodpress[net.ends[:, 1]]),
                               state.flow, rtol=1e-5)  # fmt: skip
    summary = json.loads((out / "regulation.json").read_text(encoding="utf-8"))
    assert summary["steady"] and summary["mechanisms"] == ["myogenic", "shear"] and summary["regulating_segments"] == 14
    np.testing.assert_allclose(summary["inflow_nl_min"], state.inflow, rtol=1e-12)
    with open(out / "regulation.segments.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["segment"] for r in rows] == [str(v) for v in net.segment_name]
    columns = {"control_diameter_um": net.d_cs_um, "diameter_um": state.d_um, "activation": state.a,
               "flow_nl_min": state.flow, "d0_um": net.d0_um}  # fmt: skip
    for key, values in columns.items():
        np.testing.assert_array_equal([float(r[key]) for r in rows], values, err_msg=key)
    assert [int(r["regulating"]) for r in rows] == net.regulating.astype(int).tolist()
    # pressure and shear against netflow's own result on the written folder (mean node pressure, 1333 |dP| D / 4L)
    a, b = net.ends.T
    np.testing.assert_allclose([float(r["pressure_mmhg"]) for r in rows],
                               0.5 * (result.nodpress[a] + result.nodpress[b]), rtol=1e-7)  # fmt: skip
    np.testing.assert_allclose([float(r["shear_dyn_cm2"]) for r in rows], 1333.0 * np.abs(result.nodpress[a] -
                               result.nodpress[b]) * state.d_um / (4.0 * net.length_um), rtol=1e-5)  # fmt: skip
    assert np.abs(state.shear / net.shear - 1).min() > 1e-3
    with pytest.raises(FileExistsError):
        write_network(net, state, out)


def test_failed_self_check_leaves_no_folder(tmp_path: Path, net: network.ControlNetwork, monkeypatch) -> None:
    """A netflow result that differs from the state ends in RuntimeError and the folder is removed."""
    simulate = netflow.simulate

    def shifted(*args, **kwargs) -> netflow.FlowResult:
        """netflow's result with every pressure 1 mmHg higher."""
        result = simulate(*args, **kwargs)
        return dataclasses.replace(result, nodpress=result.nodpress + 1.0)

    monkeypatch.setattr(network.netflow, "simulate", shifted)
    with pytest.raises(RuntimeError, match="differs"):
        write_network(net, solve(net, 64.0), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_errors(tmp_path: Path, folder: Path, net: network.ControlNetwork) -> None:
    """Phase separation on, a missing end_boundaries.csv, bad arguments and a closing vessel."""
    copy = Path(shutil.copytree(folder, tmp_path / "copy"))
    rheology = netflow.RheolParams.from_file(copy / "RheolParams.dat")
    rheology.phaseseparation = True
    rheology.to_file(copy / "RheolParams.dat")
    with pytest.raises(ValueError, match="phase separation"):
        network.control_state(copy)
    (copy / "end_boundaries.csv").unlink()
    with pytest.raises(ValueError, match="end_boundaries.csv"):
        network.control_state(copy)
    for kwargs in ({"reg": 1.5}, {"active": frozenset({"tone"})}, {"s_meta": np.zeros(3)}, {"tol": 0.0}):
        with pytest.raises(ValueError):
            solve(net, 60.0, **kwargs)
    with pytest.raises(ValueError, match="above"):
        solve(net, 5.0)
    with pytest.raises(ValueError, match="step"):
        walk(net, [60.0], step_mmhg=0.0)
    crushed = dataclasses.replace(net, p_out_mmhg=80.0)  # the outside pressure above every vessel's: all collapse
    with pytest.raises(RuntimeError, match=r"segment \d+ closes .* at t = "):
        solve(crushed, 62.0, reg=0.0)


def oxygen_file(path: Path, net: network.ControlNetwork, po2: float) -> Path:
    """An oxygen run file with the keys the tool reads: uniform PO2, a territory at every outlet."""
    np.savez(path, segment_po2=np.full(14, po2), tip_node=net.outlets, tip_po2_in=np.full(4, po2),
             tip_po2_venous=np.full(4, po2 / 2))  # fmt: skip
    return path


def test_command_line(tmp_path: Path, folder: Path, net: network.ControlNetwork, capsys) -> None:
    """A walk to 66 mmHg saved and continued to 68 mmHg equals a walk to 68 mmHg; with oxygen files the metabolic
    mechanism runs (a lower PO2 than control raises the signal and the inflow); bad options are one-line errors with
    exit code 2."""
    state_file = tmp_path / "state.npz"
    base = [str(folder), "--pressure-step-mmhg", "1"]
    assert regulate_network.main([*base, "--output-dir", str(tmp_path / "a"), "--inlet-pressure-mmhg", "66",
                                  "--save-state", str(state_file)]) == 0  # fmt: skip
    assert "of control" in capsys.readouterr().out
    assert regulate_network.main([*base, "--output-dir", str(tmp_path / "b"), "--inlet-pressure-mmhg", "68",
                                  "--start", str(state_file)]) == 0  # fmt: skip
    (direct,) = walk(net, [68.0], step_mmhg=1.0, active=MYO_SHEAR)
    with open(tmp_path / "b" / "regulation.segments.csv", encoding="utf-8", newline="") as handle:
        np.testing.assert_allclose([float(r["diameter_um"]) for r in csv.DictReader(handle)], direct.d_um, rtol=1e-7)

    control_run, run = oxygen_file(tmp_path / "c.npz", net, 50.0), oxygen_file(tmp_path / "r.npz", net, 40.0)
    oxygen = ["--oxygen", str(run), "--control-oxygen", str(control_run)]
    assert regulate_network.main([str(folder), "--output-dir", str(tmp_path / "m"), "--inlet-pressure-mmhg", "62",
                                  "--mechanisms", "metabolic", *oxygen]) == 0  # fmt: skip
    summary = json.loads((tmp_path / "m" / "regulation.json").read_text(encoding="utf-8"))
    assert np.all(np.array(summary["inflow_nl_min"]) > net.inflow)

    bad = [
        ["--mechanisms", "metabolic"],
        ["--mechanisms", "myogenic,tone"],
        ["--oxygen", str(run)],
        ["--output-dir", str(tmp_path / "a")],
        ["--reg", "2"],
        ["--start", str(tmp_path / "missing.npz")],
    ]
    for options in bad:
        argv = [str(folder), "--output-dir", str(tmp_path / "x"), "--inlet-pressure-mmhg", "60", *options]
        with pytest.raises(SystemExit) as stop:
            regulate_network.main(argv)
        assert stop.value.code == 2
        assert len(capsys.readouterr().err.strip().splitlines()[-1]) > 0


def loop_signal(
    net: network.ControlNetwork,
    d: np.ndarray,
    po2: np.ndarray,
    tip_node: np.ndarray,
    tip_in: np.ndarray,
    tip_venous: np.ndarray,
    capillary_um: float,
    p50: float,
    hill: float,
) -> np.ndarray:
    """The first build's conduction (a Python loop over the segments in order of their downstream node's control
    pressure, the capillary path by quad), kept as the reference of the operator."""
    nseg, nnode = len(d), len(net.node_name)
    terminal = np.full(nnode, -1)
    terminal[net.downstream] = np.arange(nseg)
    node_signal = np.zeros(nnode)
    for k, outlet in enumerate(net.outlets):
        p_in = p_out = po2[terminal[outlet]]
        if outlet in tip_node:
            i = list(tip_node).index(outlet)
            if np.isfinite(tip_in[i]):
                p_in = p_out = tip_in[i]
                p_out = tip_venous[i] if np.isfinite(tip_venous[i]) else p_in
        sat = [p**hill / (p**hill + p50**hill) for p in (p_in, p_out)]

        def integrand(y: float, sat: list = sat) -> float:
            """S_loc exp(-y / L0) along the path."""
            x = sat[0] + (sat[1] - sat[0]) * y / (capillary_um * UM)
            return P0_MMHG / (P0_MMHG + p50 * (x / (1 - x)) ** (1 / hill)) * np.exp(-y / L0_CM)

        node_signal[outlet] = quad(integrand, 0.0, capillary_um * UM, epsabs=0, epsrel=1e-13)[0]
    parent_d = np.bincount(net.downstream, d, nnode)
    s_loc = P0_MMHG / (P0_MMHG + po2)
    ratio = net.length_um * UM / L0_CM
    average = -np.expm1(-ratio) / ratio
    is_outlet = np.isin(np.arange(nnode), net.outlets)
    signal = np.empty(nseg)
    for s in np.argsort(net.node_pressure[net.downstream], kind="stable"):
        v = net.downstream[s]
        down = node_signal[v] if is_outlet[v] else node_signal[v] / parent_d[v]
        signal[s] = down * average[s] + s_loc[s] * L0_CM * (1.0 - average[s])
        node_signal[net.upstream[s]] += (down * np.exp(-ratio[s]) - s_loc[s] * L0_CM * np.expm1(-ratio[s])) * d[s]
    return signal


def random_run(seed: int) -> tuple[np.ndarray, ...]:
    """Random segment tensions and tips: three of the four outlets with a territory, one venous tension NaN."""
    rng = np.random.default_rng(seed)
    tips = np.array([5, 13, 15])  # node indices of outlets (the chain's outlet 5 and two of the tree's)
    return (rng.uniform(30.0, 75.0, 14), tips, rng.uniform(55.0, 75.0, 3), np.array([rng.uniform(15.0, 35.0), np.nan,
            rng.uniform(15.0, 35.0)]))  # fmt: skip


def test_operator_matches_the_loop(net: network.ControlNetwork) -> None:
    """The sparse conduction operator equals the first build's loop at random diameters, tensions and tips."""
    assert set(random_run(0)[1]) < set(net.outlets.tolist())
    for seed in range(4):
        po2, tips, tip_in, tip_venous = random_run(seed)
        d = np.random.default_rng(seed + 10).uniform(30.0, 120.0, 14)
        fast = metabolic_signal(net, d, po2, tips, tip_in, tip_venous, 450.0, p50=26.7, hill=2.7)
        np.testing.assert_allclose(fast, loop_signal(net, d, po2, tips, tip_in, tip_venous, 450.0, 26.7, 2.7),
                                   rtol=1e-12)  # fmt: skip


@pytest.fixture(scope="module")
def coupled(folder: Path, net: network.ControlNetwork) -> tuple[network.ControlNetwork, network.Feedback, tuple]:
    """A control network whose control signal comes from a random oxygen run at the control diameters, and the
    Feedback of that run at its control state."""
    run = random_run(1)
    control_signal = metabolic_signal(net, net.d_cs_um, *run, p50=26.7, hill=2.7)
    coupled_net = network.control_state(folder, 4.0, control_signal)
    control = solve(coupled_net, coupled_net.p_cs_mmhg)
    return coupled_net, network.oxygen_feedback(coupled_net, control, *run, p50=26.7, hill=2.7), run


def test_feedback_at_its_reference_state(net: network.ControlNetwork) -> None:
    """At the diameters and flows of the run's state the Feedback equals metabolic_signal of the run."""
    (state,) = walk(net, [66.0], active=MYO_SHEAR)
    run = random_run(2)
    feedback = network.oxygen_feedback(net, state, *run, p50=26.7, hill=2.7)
    np.testing.assert_allclose(feedback.signal(state.d_um, state.flow),
                               metabolic_signal(net, state.d_um, *run, p50=26.7, hill=2.7), rtol=1e-12)  # fmt: skip


def test_feedback_saturation_rule(net: network.ControlNetwork) -> None:
    """Uptake held fixed: S_ven(Q) = S_in - (S_in - S_ven) Q_ref / Q, limited at 0, against a hand calculation for
    doubled and halved outlet flows (halving drives the third tip to the limit 0; the first tip loads its blood, so
    its venous saturation rises above the entering one, limited at 1); the outlet without territory and the one with
    a NaN venous tension do not change."""
    control = solve(net, net.p_cs_mmhg)
    po2 = np.full(14, 50.0)
    tips, tip_in, tip_venous = np.array([10, 13, 15]), np.array([30.0, 60.0, 65.0]), np.array([40.0, np.nan, 20.0])
    feedback = network.oxygen_feedback(net, control, po2, tips, tip_in, tip_venous, 400.0, p50=26.7, hill=2.7)

    def hill(p: float) -> float:
        """Saturation at tension p."""
        return p**2.7 / (p**2.7 + 26.7**2.7)

    for factor in (2.0, 0.5):
        signal = feedback.signal(net.d_cs_um, control.flow * factor)
        down, _ = ends_of(net, signal, po2)
        terminal = net.system["terminal"]
        for k, (p_in, p_venous) in enumerate([(50.0, 50.0), (30.0, 40.0), (60.0, 60.0), (65.0, 20.0)]):
            s_in = hill(p_in)
            s_out = s_in - (s_in - hill(p_venous)) / factor
            s_out = min(max(s_out, 0.0), s_in) if p_venous <= p_in else min(max(s_out, s_in), 1.0)
            if factor == 0.5 and k == 3:
                assert s_out == 0.0
            sat = (s_in, s_out)

            def integrand(y: float, sat: tuple = sat) -> float:
                """S_loc exp(-y / L0) along the path."""
                x = sat[0] + (sat[1] - sat[0]) * y / (400.0 * UM)
                return P0_MMHG / (P0_MMHG + 26.7 * (x / (1 - x)) ** (1 / 2.7)) * np.exp(-y / L0_CM)

            expected = quad(integrand, 0.0, 400.0 * UM, epsabs=0, epsrel=1e-13)[0]
            assert down[terminal[k]] == pytest.approx(expected, rel=1e-9)


def test_solve_with_feedback(coupled: tuple) -> None:
    """A Feedback built at the control state returns the control state at once; at 66 mmHg (all three mechanisms)
    the state settles and is self-consistent; with the metabolic mechanism off the Feedback changes nothing."""
    net, feedback, _ = coupled
    at_control = solve(net, net.p_cs_mmhg, s_meta=feedback)
    assert at_control.steady and at_control.time_s == 0.0
    np.testing.assert_allclose(at_control.d_um, net.d_cs_um, rtol=1e-9)
    np.testing.assert_allclose(at_control.s_meta, net.s_meta, rtol=1e-12)
    (state,) = walk(net, [66.0], s_meta=feedback)
    assert state.steady and np.any(state.s_meta != net.s_meta)
    np.testing.assert_allclose(state.s_meta, feedback.signal(state.d_um, state.flow), rtol=1e-12)
    without = solve(net, 64.0, active=MYO_SHEAR, s_meta=feedback)
    reference = solve(net, 64.0, active=MYO_SHEAR)
    np.testing.assert_array_equal(without.d_um, reference.d_um)
    with pytest.raises(ValueError, match="another network"):
        solve(network.control_state(net.folder), 64.0, s_meta=feedback)


def wall_tension_spec(d_um: np.ndarray, a: float, d0_um: np.ndarray) -> np.ndarray:
    """T_pass + A T_act_max (dyn/cm) with the fits of spec section 2 written out here (D, D0 in um)."""
    x = d_um / d0_um
    t_pass = 1.67 * d0_um * np.exp((-0.027 * d0_um + 12.52) * (x - 1))
    t_act = 1.30 * d0_um**1.48 * np.exp(-(((x - (-0.00146 * d0_um + 1.13)) / (-0.00146 * d0_um + 0.308)) ** 2))
    return t_pass + a * t_act


def classify(net: network.ControlNetwork) -> tuple[np.ndarray, ...]:
    """Root count, D0 (NaN unless one root), stability at fixed activation and regulating mask of every segment,
    from the spec formulas on a fine grid of D0 (one segment at a time, independent of control_state)."""
    grid = np.linspace(5.0, 205.0, 8001)
    roots, d0, stable = [], [], []
    for d, p in zip(net.d_cs_um, net.segment_pressure):
        transmural = (p - net.p_out_mmhg) * MMHG
        with np.errstate(over="ignore"):
            f = wall_tension_spec(d, 0.5, grid) - transmural * d * UM / 2
        k = np.flatnonzero(np.signbit(f[:-1]) != np.signbit(f[1:]))
        roots.append(len(k))
        if len(k) != 1:
            d0.append(np.nan)
            stable.append(False)
            continue
        root = quad_free_root(lambda x, d=d, t=transmural: wall_tension_spec(d, 0.5, x) - t * d * UM / 2, grid[k[0]],
                              grid[k[0] + 1])  # fmt: skip
        d0.append(root)
        excess = [transmural * x * UM / 2 - wall_tension_spec(x, 0.5, root) for x in (d * (1 - 1e-6), d * (1 + 1e-6))]
        stable.append(bool(excess[1] < excess[0]))
    d0, stable = np.array(d0), np.array(stable)
    return np.array(roots), d0, stable, stable & (np.nan_to_num(d0) >= 13.0) & (np.nan_to_num(d0) <= 151.0)


def quad_free_root(f, low: float, high: float) -> float:
    """Bisection root of f between low and high (f changes sign there)."""
    for _ in range(80):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if np.signbit(f(mid)) == np.signbit(f(low)) else (low, mid)
    return 0.5 * (low + high)


def test_classification_of_segments(tmp_path: Path, mixed_folder: Path) -> None:
    """Roots, D0, stability and the regulating mask agree with the spec formulas evaluated here. The mixed tree has
    rigid trunk segments without a root, one with several, one whose D0 lies above the fit range (stable, so only the
    fit range keeps it rigid); with one diameter set to 174 um and P_out 46 mmHg that segment is unstable at fixed
    activation. Rigid segments keep the control diameter and activation 0.5 at another pressure."""
    net = network.control_state(mixed_folder)
    roots, d0, stable, regulating = classify(net)
    np.testing.assert_array_equal(net.roots, roots)
    np.testing.assert_allclose(net.d0_um, d0, rtol=1e-9)
    np.testing.assert_array_equal(net.stable, stable)
    np.testing.assert_array_equal(net.regulating, regulating)
    assert (roots == 0).sum() >= 2 and (roots > 1).any() and (stable & (d0 > 151.0)).any() and regulating.any()
    (state,) = walk(net, [56.0], active=MYO_SHEAR)
    assert state.steady and np.all(state.d_um[~regulating] == net.d_cs_um[~regulating])
    assert np.all(state.a[~regulating] == 0.5) and np.all(state.d_um[regulating] != net.d_cs_um[regulating])

    copy = Path(shutil.copytree(mixed_folder, tmp_path / "unstable"))
    network_dat = netflow.Network.from_file(copy / "Network.dat")
    network_dat.diam = np.asarray(network_dat.diam, dtype=float)
    k = int(np.argmin(np.abs(network_dat.diam - 180.0)))
    network_dat.diam[k] = 174.0
    network_dat.to_file(copy / "Network.dat")
    unstable = network.control_state(copy, 46.0)
    roots, d0, stable, regulating = classify(unstable)
    assert roots[k] == 1 and not stable[k]
    np.testing.assert_array_equal(unstable.stable, stable)
    np.testing.assert_array_equal(unstable.regulating, regulating)


@pytest.mark.parametrize("which", ["forest", "mixed"])
def test_flow_against_a_dense_reference(folder: Path, mixed_folder: Path, which: str) -> None:
    """At random diameters the flow solve agrees with a dense solve built here from netflow's conductances and the
    end conductances of end_boundaries.csv: node pressures, segment pressure as the mean of the node pressures,
    flows, inflows, and the shear stress 1333 |dP| D / (4 L) (netflow's own formula, equal to 32 mu Q / (pi D^3))."""
    source = folder if which == "forest" else mixed_folder
    net = network.control_state(source)
    nseg, n = len(net.d_cs_um), len(net.node_name)
    d = np.random.default_rng(7).uniform(30.0, 300.0, nseg)
    network_dat = netflow.Network.from_file(source / "Network.dat")
    network_dat.diam = d
    cond = netflow.simulate(network_dat, net.rheology, solver="direct").cond
    matrix, rhs = np.zeros((n, n)), np.zeros(n)
    for (a, b), c in zip(net.ends, cond):
        matrix[[a, b], [a, b]] += c
        matrix[a, b] -= c
        matrix[b, a] -= c
    matrix[net.outlets, net.outlets] += net.end_conductance
    rhs[net.outlets] += net.end_conductance * net.p_venous_mmhg
    matrix[net.inlets] = 0.0
    matrix[net.inlets, net.inlets], rhs[net.inlets] = 1.0, 58.0
    p = np.linalg.solve(matrix, rhs)
    a, b = net.ends.T
    node_p, seg_p, q, shear, inflow = network._flow(net, d, 58.0)
    np.testing.assert_allclose(node_p, p, rtol=1e-6)
    np.testing.assert_allclose(seg_p, 0.5 * (p[a] + p[b]), rtol=1e-7)
    np.testing.assert_allclose(q, cond * (p[a] - p[b]), rtol=1e-5)
    np.testing.assert_allclose(shear, 1333.0 * np.abs(p[a] - p[b]) * d / (4.0 * net.length_um), rtol=1e-5)
    reference_inflow = [sum(q_s * (1 if a_s == i else -1) for q_s, a_s, b_s in zip(cond * (p[a] - p[b]), a, b)
                            if i in (a_s, b_s)) for i in net.inlets]  # fmt: skip
    np.testing.assert_allclose(inflow, reference_inflow, rtol=1e-5)


def test_intermediate_capacity(net: network.ControlNetwork) -> None:
    """At reg 0.5 the steady state satisfies the spec form A = 1 / (1 + exp(-S)),
    S = reg [C_myo (T - T_cs) - C_shear (tau - tau_cs)], with the tension balance T = T_pass + A T_act_max."""
    (state,) = walk(net, [68.0], active=MYO_SHEAR, reg=0.5)
    assert state.steady
    t = (state.segment_pressure - net.p_out_mmhg) * MMHG * state.d_um * UM / 2
    t_cs = (net.segment_pressure - net.p_out_mmhg) * MMHG * net.d_cs_um * UM / 2
    stimulus = 0.5 * (1.37 / net.d0_um * (t - t_cs) - 0.0258 * (state.shear - net.shear))
    np.testing.assert_allclose(state.a, 1.0 / (1.0 + np.exp(-stimulus)), rtol=0, atol=2e-7)
    np.testing.assert_allclose(wall_tension_spec(state.d_um, state.a, net.d0_um), t, rtol=1e-6)


def test_walk_steps_and_starts(net: network.ControlNetwork, monkeypatch) -> None:
    """walk calls solve at equal steps of at most step_mmhg (62 -> 57 in three, 57 -> 61 in two), each started from
    the state the previous call returned (the first from the control state)."""
    calls, real = [], network.solve

    def spy(*args, **kwargs) -> network.NetworkState:
        """solve, recording its pressure and start."""
        result = real(*args, **kwargs)
        calls.append((args[1], kwargs["start"], result))
        return result

    monkeypatch.setattr(network, "solve", spy)
    states = walk(net, [57.0, 61.0], step_mmhg=2.0, reg=0.0)
    np.testing.assert_allclose([c[0] for c in calls], [62 - 5 / 3, 62 - 10 / 3, 57.0, 59.0, 61.0], rtol=1e-12)
    assert calls[0][1] is None and all(c[1] is calls[k][2] for k, c in enumerate(calls[1:]))
    assert states[0] is calls[2][2] and states[1] is calls[4][2]


def test_transient_average(net: network.ControlNetwork) -> None:
    """A call that cannot settle (tol 1e-30, one window of 20 tau_a = 80 s with tau_d 1 s, tau_a 4 s) returns the
    Hann-weighted means over the window of the transient from the control state to 58 mmHg and the largest
    peak-to-peak amplitude of D / D_cs, against an LSODA integration of the same equations written here."""
    from scipy.integrate import solve_ivp

    from flow_regulation.wall import rates

    r = net.regulating
    averaged = solve(net, 58.0, active=MYO_SHEAR, tau_d=1.0, tau_a=4.0, tol=1e-30, max_windows=1)
    assert not averaged.steady and averaged.time_s == pytest.approx(80.0)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        """d(ln(D / D_cs), A)/dt of the regulating segments."""
        d = net.d_cs_um.copy()
        d[r] = net.d_cs_um[r] * np.exp(y[: r.sum()])
        _, p, _, shear, _ = network._flow(net, d, 58.0)
        d_rate, a_rate = rates(d[r] * UM, y[r.sum() :], p[r] * MMHG, shear[r], net.s_meta[r], net.wall, net.control,
                               MYO_SHEAR, 1.0, net.p_out_mmhg * MMHG, 1.0, 4.0)  # fmt: skip
        return np.concatenate([d_rate / (d[r] * UM), a_rate])

    samples = (np.arange(network.WINDOW_SAMPLES) + 0.5) / network.WINDOW_SAMPLES * 80.0
    weight = np.sin(np.pi * (np.arange(network.WINDOW_SAMPLES) + 0.5) / network.WINDOW_SAMPLES) ** 2
    weight /= weight.sum()
    y0 = np.concatenate([np.zeros(r.sum()), np.full(r.sum(), 0.5)])
    run = solve_ivp(rhs, (0.0, 80.0), y0, method="LSODA", t_eval=samples, rtol=1e-11, atol=1e-13)
    ratio = np.exp(run.y[: r.sum()])
    np.testing.assert_allclose(averaged.d_um[r], net.d_cs_um[r] * (ratio @ weight), rtol=1e-8)
    np.testing.assert_allclose(averaged.a[r], run.y[r.sum() :] @ weight, rtol=1e-8)
    assert averaged.amplitude == pytest.approx(np.max(ratio.max(axis=1) - ratio.min(axis=1)), rel=1e-5)
    assert averaged.amplitude > 1e-3


def test_turned_flow_is_refused(coupled: tuple) -> None:
    """A segment whose flow runs against its control direction (constructed by turning the stored control flow of
    one segment) ends a solve with a Feedback, and metabolic_signal, in a RuntimeError naming it."""
    net, _, run = coupled
    flipped = dataclasses.replace(net, flow=np.where(np.arange(14) == 3, -net.flow, net.flow))
    feedback = network.oxygen_feedback(flipped, solve(flipped, 62.0), *run, p50=26.7, hill=2.7)
    name = flipped.segment_name[3]
    with pytest.raises(RuntimeError, match=f"segment {name} flows against"):
        solve(flipped, 64.0, s_meta=feedback)
    with pytest.raises(RuntimeError, match=f"segment {name} flows against"):
        metabolic_signal(flipped, net.d_cs_um, *run, p50=26.7, hill=2.7)


def test_tip_and_default_rules(net: network.ControlNetwork) -> None:
    """The Hill defaults are those of scripts/oxygen_defaults.py; a tip with NaN entering tension and a finite venous
    one counts as no territory; negative tensions and a state of another network are refused."""
    from scripts.oxygen_defaults import NERVE_PARAMS

    po2, tips, tip_in, tip_venous = random_run(3)
    d = net.d_cs_um
    default = metabolic_signal(net, d, po2, tips, tip_in, tip_venous)
    np.testing.assert_array_equal(default, metabolic_signal(net, d, po2, tips, tip_in, tip_venous,
                                                            p50=NERVE_PARAMS.p50, hill=NERVE_PARAMS.fn))  # fmt: skip
    assert (
        np.abs(default / metabolic_signal(net, d, po2, tips, tip_in, tip_venous, p50=40.0, hill=1.5) - 1).max() > 1e-3
    )
    nan_in = np.where(np.arange(3) == 0, np.nan, tip_in)
    np.testing.assert_array_equal(metabolic_signal(net, d, po2, tips, nan_in, tip_venous),
                                  metabolic_signal(net, d, po2, tips[1:], tip_in[1:], tip_venous[1:]))  # fmt: skip
    for args in ((-po2, tips, tip_in, tip_venous), (po2, tips, -tip_in, tip_venous), (po2, tips, tip_in, -tip_venous)):
        with pytest.raises(ValueError, match="negative"):
            metabolic_signal(net, d, *args)
    control = solve(net, net.p_cs_mmhg)
    foreign = dataclasses.replace(control, node_pressure=control.node_pressure[::-1].copy())
    with pytest.raises(ValueError, match="does not belong"):
        network.oxygen_feedback(net, foreign, po2, tips, tip_in, tip_venous)


def test_command_line_failure_in_writing(tmp_path: Path, folder: Path, monkeypatch, capsys) -> None:
    """A failure of write_network (here its self-check) is a one-line error with exit code 1, not a traceback."""

    def failing(*args, **kwargs) -> Path:
        """write_network whose self-check fails."""
        raise RuntimeError("netflow's pressure at node 1 differs")

    monkeypatch.setattr(regulate_network, "write_network", failing)
    code = regulate_network.main([str(folder), "--output-dir", str(tmp_path / "w"), "--inlet-pressure-mmhg", "62"])
    assert code == 1 and capsys.readouterr().err.strip() == "error: netflow's pressure at node 1 differs"
