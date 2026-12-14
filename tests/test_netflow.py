"""Tests for the netflow package: byte parity with the original NetFlowV2 program, agreement of the
SOR and direct solvers (bundled example and generated networks), an analytic Poiseuille check, file
round trips, input validation, error handling, thread safety and state isolation between runs.
"""

from __future__ import annotations

import dataclasses
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import netflow
import numpy as np
import pytest
from netflow import _netflow as nf
from netflow.simulate import _collect

UPSTREAM = Path(__file__).resolve().parents[1] / "NetFlowV2"
PARITY_FILES = [
    "NetworkNew.dat",
    "Results.out",
    "histogram-pressures.out",
    "histogram-logflows.out",
    "histogram-logvelocities.out",
    "histogram-logstress.out",
    "network.exnode",
    "network.exelem",
    "SegPress.ps",
]
NETWORK_ARRAYS = [
    "segname",
    "segtyp",
    "segnodname",
    "diam",
    "nodname",
    "cnode",
    "bcnodname",
    "bctyp",
    "bcprfl",
    "bchd",
] + ["nodsegm", "q", "hd"]
CONSTANT_PARAMS = netflow.RheolParams(varyviscosity=False, phaseseparation=False, constvisc=3.0)


def _copy_inputs(destination: Path) -> Path:
    """Copy the upstream example data files into a directory (network.dat becomes Network.dat).

    Args:
        destination: Directory to create or fill.

    Returns:
        The destination directory.
    """
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(UPSTREAM / "network.dat", destination / "Network.dat")
    shutil.copyfile(UPSTREAM / "RheolParams.dat", destination / "RheolParams.dat")
    shutil.copyfile(UPSTREAM / "ContourParams.dat", destination / "ContourParams.dat")
    return destination


def _series_network(bc: list[tuple[int, float]], lengths: tuple[float, float] = (100.0, 300.0)) -> netflow.Network:
    """Build one or more independent chains of two segments in series (diameter 10 um).

    Args:
        bc: (bctyp, bcprfl) for the first and last node of each chain, in chain order.
        lengths: Lengths of the two segments of every chain in um.

    Returns:
        The network, with q zero, hd 0.4 and segtyp 5.
    """
    chains = len(bc) // 2
    nodes = np.arange(1, 3 * chains + 1)
    x = np.tile([0.0, lengths[0], lengths[0] + lengths[1]], chains)
    y = np.repeat(1000.0 * np.arange(chains), 3)
    starts = np.array([3 * c + k for c in range(chains) for k in (1, 2)])
    return netflow.Network(
        title="series test",
        box=(1000.0, 1000.0, 10.0),
        grid=(1, 1, 1),
        lb=100.0,
        maxl=150.0,
        nodsegm=2,
        segname=np.arange(1, 2 * chains + 1),
        segtyp=np.full(2 * chains, 5),
        segnodname=np.stack([starts, starts + 1], axis=1),
        diam=np.full(2 * chains, 10.0),
        q=np.zeros(2 * chains),
        hd=np.full(2 * chains, 0.4),
        nodname=nodes,
        cnode=np.stack([x, y, np.zeros(3 * chains)], axis=1),
        bcnodname=np.array([3 * c + k for c in range(chains) for k in (1, 3)]),
        bctyp=np.array([t for t, _ in bc]),
        bcprfl=np.array([v for _, v in bc]),
        bchd=np.full(2 * chains, 0.4),
    )


def _y_network() -> netflow.Network:
    """Build a Y shaped network (inlet 1, junction 2, outlets 3 and 4) with pressure boundaries.

    Returns:
        The network.
    """
    return netflow.Network(
        title="y test",
        box=(1000.0, 1000.0, 10.0),
        grid=(1, 1, 1),
        lb=100.0,
        maxl=150.0,
        nodsegm=3,
        segname=np.array([1, 2, 3]),
        segtyp=np.full(3, 5),
        segnodname=np.array([[1, 2], [2, 3], [2, 4]]),
        diam=np.array([20.0, 15.0, 12.0]),
        q=np.zeros(3),
        hd=np.full(3, 0.45),
        nodname=np.array([1, 2, 3, 4]),
        cnode=np.array([[0.0, 0, 0], [100, 0, 0], [200, 50, 0], [200, -80, 0]]),
        bcnodname=np.array([1, 3, 4]),
        bctyp=np.zeros(3, dtype=int),
        bcprfl=np.array([60.0, 20.0, 25.0]),
        bchd=np.full(3, 0.45),
    )


def _junction_network(order: str, spur: bool) -> netflow.Network:
    """Build a diverging bifurcation: inlet A, junction J, outlets B and C, optionally a dead-end spur S on J.

    Args:
        order: The letters A, J, B, C (and S when spur) in the order the nodes are numbered 1, 2, ...
        spur: Add the segment J-S (diameter 40 um, no boundary condition at S), listed last.

    Returns:
        The network, with pressure boundaries 60, 20 and 25 mmHg at A, B and C.
    """
    xyz = {"A": [0, 0, 0], "J": [100, 0, 0], "B": [200, 50, 0], "C": [200, -80, 0], "S": [100, 120, 0]}
    number = {letter: i + 1 for i, letter in enumerate(order)}
    segments = [("A", "J", 20.0), ("J", "B", 15.0), ("J", "C", 12.0)] + ([("J", "S", 40.0)] if spur else [])
    return netflow.Network(
        title="junction",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=1.0,
        maxl=1.0,
        nodsegm=4,
        segname=np.arange(len(segments)) + 1,
        segtyp=np.full(len(segments), 5),
        segnodname=np.array([[number[a], number[b]] for a, b, _ in segments]),
        diam=np.array([d for *_, d in segments]),
        q=np.zeros(len(segments)),
        hd=np.full(len(segments), 0.45),
        nodname=np.arange(len(order)) + 1,
        cnode=np.array([xyz[letter] for letter in order], dtype=float),
        bcnodname=np.array([number[letter] for letter in "ABC"]),
        bctyp=np.zeros(3, dtype=int),
        bcprfl=np.array([60.0, 20.0, 25.0]),
        bchd=np.full(3, 0.45),
    )


def _grid_network(seed: int) -> netflow.Network:
    """Build a seeded random 5 x 4 grid network with loops, non-sequential names and mixed boundaries.

    Six stub segments at random edge nodes carry the boundary conditions: one pressure of 60 mmHg, one of
    15 mmHg and four flows between -1 and 1.5 nl/min. Rows are shuffled and names are positive but not sequential.

    Args:
        seed: Seed of the random generator.

    Returns:
        The network.
    """
    rng = np.random.default_rng(seed)
    nx, ny = 5, 4
    grid = [(i, j) for i in range(nx) for j in range(ny)]
    xy = {(i, j): (100.0 * i + rng.uniform(-20, 20), 100.0 * j + rng.uniform(-20, 20)) for i, j in grid}
    edges = [g for g in grid if g[0] in (0, nx - 1) or g[1] in (0, ny - 1)]
    stubs = [edges[k] for k in rng.choice(len(edges), 6, replace=False)]
    coords = [(*xy[g], 0.0) for g in grid]
    segments = [(a, b) for a in grid for b in grid if (b[0] - a[0], b[1] - a[1]) in ((1, 0), (0, 1))]
    segments = [(grid.index(a), grid.index(b)) for a, b in segments]
    for k, g in enumerate(stubs):
        dx = -100.0 if g[0] == 0 else 100.0 if g[0] == nx - 1 else 0.0
        dy = -100.0 if g[1] == 0 else 100.0 if g[1] == ny - 1 else 0.0
        coords.append((xy[g][0] + dx, xy[g][1] + dy, 0.0))
        segments.append((grid.index(g), len(grid) + k))
    names = rng.permutation(np.arange(1, len(coords) + 1)) * 7 + 3
    order = rng.permutation(len(segments))
    bc_values = [(0, 60.0), (0, 15.0)] + [(2, rng.uniform(-1.0, 1.5)) for _ in range(4)]
    bc_order = rng.permutation(6)
    return netflow.Network(
        title=f"grid {seed}",
        box=(500.0, 400.0, 10.0),
        grid=(1, 1, 1),
        lb=100.0,
        maxl=150.0,
        nodsegm=4,
        segname=np.arange(1, len(segments) + 1),
        segtyp=np.full(len(segments), 5),
        segnodname=np.array([[names[segments[i][0]], names[segments[i][1]]] for i in order]),
        diam=rng.uniform(6.0, 20.0, len(segments)),
        q=np.zeros(len(segments)),
        hd=rng.uniform(0.2, 0.5, len(segments)),
        nodname=names,
        cnode=np.array(coords),
        bcnodname=np.array([names[len(grid) + k] for k in bc_order]),
        bctyp=np.array([bc_values[k][0] for k in bc_order]),
        bcprfl=np.array([bc_values[k][1] for k in bc_order]),
        bchd=rng.uniform(0.2, 0.55, 6),
    )


def _lattice_network(size: int, seed: int) -> netflow.Network:
    """Build a jittered 3-D lattice with 25 percent of its edges removed and pressure stubs on two faces.

    Args:
        size: Number of lattice nodes along each axis.
        seed: Seed of the random generator.

    Returns:
        The network (size**3 nodes plus the boundary stubs).
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(size**3).reshape(size, size, size)
    pts = np.stack(np.meshgrid(*[np.arange(size) * 80.0] * 3, indexing="ij"), -1).reshape(-1, 3)
    pts = pts + rng.normal(0, 10, (size**3, 3))
    edges = np.concatenate(
        [
            np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),
            np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
            np.stack([idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()], 1),
        ]
    )
    edges = edges[rng.random(len(edges)) < 0.75]
    inlet, outlet = idx[0].ravel()[::3], idx[-1].ravel()[::3]
    stubs = np.concatenate([inlet, outlet])
    new = np.arange(len(stubs)) + size**3
    is_inlet = np.arange(len(stubs)) < len(inlet)
    pts = np.concatenate([pts, pts[stubs] + np.where(is_inlet[:, None], [-60.0, 0, 0], [60.0, 0, 0])])
    edges = np.concatenate([edges, np.stack([new, stubs], 1)])
    return netflow.Network(
        title="lattice",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=1.0,
        maxl=1.0,
        nodsegm=7,
        segname=np.arange(len(edges)) + 1,
        segtyp=np.full(len(edges), 5),
        segnodname=edges + 1,
        diam=rng.uniform(5, 20, len(edges)),
        q=np.zeros(len(edges)),
        hd=np.full(len(edges), 0.4),
        nodname=np.arange(len(pts)) + 1,
        cnode=pts,
        bcnodname=new + 1,
        bctyp=np.zeros(len(new), dtype=int),
        bcprfl=np.where(is_inlet, 60.0, 20.0),
        bchd=np.full(len(new), 0.45),
    )


def _blob_network(with_blob: bool) -> netflow.Network:
    """Build a pressure-driven chain 1-2-3, optionally with a triangle 4-5-6 hanging off node 2 by a bridge.

    Args:
        with_blob: Add the bridge 2-4 and the triangle, which has no boundary node and so carries no flow.

    Returns:
        The network.
    """
    segs = [(1, 2), (2, 3)] + ([(2, 4), (4, 5), (5, 6), (6, 4)] if with_blob else [])
    nodes = 6 if with_blob else 3
    xyz = np.array([[0, 0, 0], [100, 0, 0], [200, 50, 0], [100, 100, 0], [150, 150, 0], [50, 150, 0]], float)
    return netflow.Network(
        title="blob",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=1.0,
        maxl=1.0,
        nodsegm=3,
        segname=np.arange(len(segs)) + 1,
        segtyp=np.full(len(segs), 5),
        segnodname=np.array(segs),
        diam=np.full(len(segs), 12.0),
        q=np.zeros(len(segs)),
        hd=np.full(len(segs), 0.4),
        nodname=np.arange(nodes) + 1,
        cnode=xyz[:nodes],
        bcnodname=np.array([1, 3]),
        bctyp=np.array([0, 0]),
        bcprfl=np.array([60.0, 20.0]),
        bchd=np.array([0.45, 0.45]),
    )


def _load(network: netflow.Network, params: netflow.RheolParams | None = None) -> None:
    """Load parameters and a network and run setuparrays1 and analyzenet (no flowtest, no flow).

    Args:
        network: The network to load.
        params: Parameters; defaults to RheolParams().

    Returns:
        None.
    """
    nf.reset()
    nf.set_params(**dataclasses.asdict(params or netflow.RheolParams()))
    nf.set_network(**{name: getattr(network, name) for name in NETWORK_ARRAYS})
    nf.setuparrays1()
    nf.analyzenet()


def _assert_networks_equal(a: netflow.Network, b: netflow.Network) -> None:
    """Assert that two Network objects hold identical data.

    Args:
        a: First network.
        b: Second network.

    Returns:
        None.
    """
    for field in dataclasses.fields(netflow.Network):
        left, right = getattr(a, field.name), getattr(b, field.name)
        assert np.array_equal(left, right), field.name
        assert type(left) is type(right), field.name


@pytest.fixture(autouse=True)
def _clean_state(tmp_path: Path):
    """Reset NetFlow state around every test and point its working directory at the test's tmp_path.

    Files NetFlow writes with relative names (Current/..., histograms) therefore never land in the repository.
    """
    nf.reset()
    nf.set_workdir(str(tmp_path))
    nf.set_echo(True)
    yield
    nf.reset()
    nf.set_workdir("")
    nf.set_echo(True)


@pytest.fixture(scope="module")
def parity(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the original program and run_main on separate copies of the example data.

    Args:
        tmp_path_factory: pytest factory for temporary directories.

    Returns:
        Dict with the directories "ref" and "py" and the FlowResult "result" of run_main.
    """
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is not on PATH, so the original NetFlowV2 program cannot be built for the parity test")
    root = tmp_path_factory.mktemp("parity")
    exe = root / "netflow_ref.exe"
    sources = sorted(str(p) for p in UPSTREAM.glob("*.cpp"))
    # upstream uses <experimental/filesystem> on Linux
    link = ["-static"] if sys.platform == "win32" else ["-lstdc++fs"]
    subprocess.run([compiler, "-O2", "-w", "-o", str(exe), *sources, *link], check=True, timeout=600)
    ref = _copy_inputs(root / "ref")
    subprocess.run([str(exe)], cwd=ref, check=True, timeout=600, capture_output=True)
    py = _copy_inputs(root / "py")
    result = netflow.run_main(py, echo=False)
    return {"ref": ref, "py": py, "result": result}


# --- parity with the original program ---------------------------------------------------------------


@pytest.mark.parametrize("name", PARITY_FILES)
def test_run_main_output_is_byte_identical_to_original(parity: dict, name: str) -> None:
    """run_main writes exactly the bytes the original executable writes."""
    expected = (parity["ref"] / "Current" / name).read_bytes()
    actual = (parity["py"] / "Current" / name).read_bytes()
    assert len(expected) > 0
    assert actual == expected


def test_run_main_works_with_lowercase_file_name_and_restores_workdir(tmp_path: Path) -> None:
    """run_main works after Network.dat is renamed network.dat and restores the working directory.

    On a case-insensitive file system (Windows) the rename is invisible to run_main, so only the plain path
    runs here; the copy-to-Network.dat branch needs a case-sensitive file system.
    """
    root = _copy_inputs(tmp_path / "case")
    (root / "Network.dat").rename(root / "network.dat")
    nf.set_workdir(str(tmp_path))
    result = netflow.run_main(root, echo=False)
    assert Path(nf.get_workdir()) == tmp_path
    assert result.converged and (root / "Current" / "NetworkNew.dat").exists()


def test_simulate_sor_matches_original_networknew(parity: dict) -> None:
    """simulate(solver='sor') reproduces the flows, hematocrits and pressures of the original run."""
    reference = netflow.Network.from_file(parity["ref"] / "Current" / "NetworkNew.dat")
    network = netflow.Network.from_file(UPSTREAM / "network.dat")
    result = netflow.simulate(network, netflow.RheolParams.from_file(UPSTREAM / "RheolParams.dat"), solver="sor")
    assert np.array_equal(result.network.segtyp, reference.segtyp)
    assert np.abs(result.network.q - reference.q).max() <= 1e-6
    assert np.abs(result.network.hd - reference.hd).max() <= 1e-6
    assert np.allclose(parity["result"].nodpress, result.nodpress, rtol=0, atol=1e-9)


# --- solver agreement and analytic checks -----------------------------------------------------------


def test_sor_and_direct_solvers_agree_on_example_network() -> None:
    """The direct solver matches SOR on the bundled 1130 segment network."""
    network = netflow.Network.from_file(UPSTREAM / "network.dat")
    params = netflow.RheolParams.from_file(UPSTREAM / "RheolParams.dat")
    sor = netflow.simulate(network, params, solver="sor")
    direct = netflow.simulate(network, params, solver="direct")
    dq = np.abs(sor.network.q - direct.network.q).max()
    dhd = np.abs(sor.network.hd - direct.network.hd).max()
    dp = np.abs(sor.nodpress - direct.nodpress).max()
    print(f"sor vs direct: max |dq| = {dq:.3e} nl/min, max |dhd| = {dhd:.3e}, max |dp| = {dp:.3e} mmHg")
    assert sor.converged and direct.converged
    assert sor.iterations == direct.iterations
    assert np.array_equal(sor.flowing, direct.flowing)
    # Measured: dq 3.1e-5 (one float32 ulp at the largest flow, 6.1e-5), dhd 1.1e-6, dp 1.2e-5.
    assert dq < 2e-4
    assert dhd < 1e-5
    assert dp < 1e-4


@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_sor_and_direct_solvers_agree_on_random_grid_networks(seed: int, phase: bool) -> None:
    """SOR and the direct solver agree on seeded random grids with loops and mixed boundary conditions."""
    network = _grid_network(seed)
    params = netflow.RheolParams(phaseseparation=phase)
    sor = netflow.simulate(network, params, solver="sor")
    direct = netflow.simulate(network, params, solver="direct")
    scale = np.abs(sor.network.q).max()
    dq = np.abs(sor.network.q - direct.network.q).max() / scale
    dhd = np.abs(sor.network.hd - direct.network.hd).max()
    print(f"seed {seed} phase {phase}: relative dq = {dq:.3e}, dhd = {dhd:.3e}, iterations {sor.iterations}")
    assert sor.converged and direct.converged
    assert sor.iterations == direct.iterations
    assert np.array_equal(sor.flowing, direct.flowing)
    # Measured over 12 cases: relative dq <= 1.2e-7, dhd <= 1.9e-7 (float32 rounding, SOR tolerance 1e-10).
    assert dq < 1e-6
    assert dhd < 2e-6


@pytest.mark.parametrize("solver", ["sor", "direct"])
def test_series_network_matches_poiseuille(solver: str) -> None:
    """Two segments in series with constant viscosity reproduce the analytic Poiseuille result."""
    network = _series_network([(0, 60.0), (0, 20.0)], lengths=(100.0, 300.0))
    result = netflow.simulate(network, CONSTANT_PARAMS, solver=solver)
    facfp = nf.get_scalars()["facfp"]
    c1, c2 = (facfp * 10.0**4 / length / 3.0 for length in (100.0, 300.0))
    flow = 40.0 / (1 / c1 + 1 / c2)
    assert result.converged
    assert np.allclose(result.network.q, flow, rtol=1e-5)
    assert np.allclose(result.cond, [c1, c2], rtol=1e-5)
    assert np.allclose(result.nodpress, [60.0, 60.0 - flow / c1, 20.0], rtol=1e-5)
    assert np.allclose(result.network.hd, 0.4)
    assert np.allclose(result.velocity, 4000 / 60 * flow / (np.pi * 100.0), rtol=1e-5)
    drop = result.nodpress[:2] - result.nodpress[1:]
    assert np.allclose(result.tau, drop * 1333 * 10.0 / [100.0, 300.0] / 4, rtol=1e-5)
    assert np.allclose(result.viscosity, 3.0)


def test_direct_solver_handles_flow_boundary_and_floating_component() -> None:
    """A component with balanced flow boundaries is solved (pinned at 50 mmHg); an unbalanced one is rejected."""
    balanced = _series_network([(0, 60.0), (0, 20.0), (2, 1.0), (2, -1.0)])
    result = netflow.simulate(balanced, CONSTANT_PARAMS, solver="direct")
    facfp = nf.get_scalars()["facfp"]
    c1, c2 = (facfp * 10.0**4 / length / 3.0 for length in (100.0, 300.0))
    pressure_driven = 40.0 / (1 / c1 + 1 / c2)
    assert np.allclose(result.network.q, [pressure_driven, pressure_driven, 1.0, 1.0], rtol=1e-5)
    assert result.nodpress[3] == 50.0

    unbalanced = _series_network([(0, 60.0), (0, 20.0), (2, 1.0), (2, 0.5)])
    for solver in ("sor", "direct"):
        with pytest.raises(ValueError, match="no pressure boundary node"):
            netflow.simulate(unbalanced, CONSTANT_PARAMS, solver=solver)


@pytest.mark.parametrize("solver", ["sor", "direct"])
@pytest.mark.parametrize("order", ["AJBCS", "ASJBC", "SAJBC", "ABCSJ"])
def test_dead_end_spur_does_not_change_the_partition_at_its_junction(order: str, solver: str) -> None:
    """A spur (no boundary condition, zero flow) is removed, so the real segments match the network without it.

    Upstream flowtest keeps such a spur, and its hematocrit then changed the split at the junction depending on
    the node order and on the solver; with the spur removed both solvers give the no-spur result for any order.
    """
    base = netflow.simulate(_junction_network("AJBC", spur=False), solver="direct")
    result = netflow.simulate(_junction_network(order, spur=True), solver=solver)
    assert result.converged and not result.warnings
    assert result.flowing.tolist() == [True, True, True, False]
    assert np.allclose(result.network.q[:3], base.network.q, rtol=1e-5)
    assert np.allclose(result.network.hd[:3], base.network.hd, atol=1e-5)
    assert np.allclose(result.nodpress[[order.index(letter) for letter in "AJBC"]], base.nodpress, atol=1e-4)


def test_dead_end_removal_is_repeated_and_leaves_boundary_branches_alone() -> None:
    """A dead-end chain is removed from its tip inwards; a branch ending in a boundary node is kept."""
    network = _y_network()
    network.bcnodname, network.bctyp, network.bcprfl, network.bchd = (
        network.bcnodname[:2],
        network.bctyp[:2],
        network.bcprfl[:2],
        network.bchd[:2],
    )
    network.nodname = np.append(network.nodname, 5)
    network.cnode = np.vstack([network.cnode, [200.0, -160.0, 0.0]])
    network.segname = np.append(network.segname, 4)
    network.segtyp = np.append(network.segtyp, 5)
    network.segnodname = np.vstack([network.segnodname, [4, 5]])
    network.diam = np.append(network.diam, 10.0)
    network.q = np.append(network.q, 0.0)
    network.hd = np.append(network.hd, 0.45)
    for solver in ("sor", "direct"):
        result = netflow.simulate(network, solver=solver)
        assert result.flowing.tolist() == [True, True, False, False], solver
    network.bcnodname = np.append(network.bcnodname, 5)
    network.bctyp = np.append(network.bctyp, 0)
    network.bcprfl = np.append(network.bcprfl, 25.0)
    network.bchd = np.append(network.bchd, 0.45)
    assert netflow.simulate(network, solver="direct").flowing.all()


def test_exactly_zero_flow_segment_gets_zero_hematocrit() -> None:
    """A segment whose flow is exactly zero gets hematocrit 0 instead of NaN in the direct solver.

    Dead-end removal is switched off, because it would take the segment out of the calculation.
    """
    network = _series_network([(0, 60.0), (0, 20.0)])
    network.nodsegm = 3
    network.nodname = np.append(network.nodname, 4)
    network.cnode = np.vstack([network.cnode, [100.0, 100.0, 0.0]])
    network.segname = np.append(network.segname, 3)
    network.segtyp = np.append(network.segtyp, 5)
    network.segnodname = np.vstack([network.segnodname, [2, 4]])
    network.diam = np.append(network.diam, 10.0)
    network.q = np.append(network.q, 0.0)
    network.hd = np.append(network.hd, 0.4)
    result = netflow.simulate(network, netflow.RheolParams(), solver="direct", remove_zero_flow=False)
    assert result.flowing.all()
    assert result.network.q[2] == 0.0
    assert result.network.hd[2] == 0.0
    assert np.isfinite(result.network.hd).all()


def test_pressure_boundary_on_an_isolated_node_does_not_stand_in_for_a_real_one() -> None:
    """A part of the network with only flow boundaries that do not add up is rejected by both solvers.

    The only pressure boundary sits on a node without segments; it used to satisfy the "at least one pressure
    boundary" rule and SOR then returned pressures of 5e4 mmHg without any error.
    """
    network = _series_network([(2, 1.0), (2, -0.5)])
    network.nodname = np.append(network.nodname, 99)
    network.cnode = np.vstack([network.cnode, [5000.0, 5000.0, 0.0]])
    network.bcnodname = np.append(network.bcnodname, 99)
    network.bctyp = np.append(network.bctyp, 0)
    network.bcprfl = np.append(network.bcprfl, 33.0)
    network.bchd = np.append(network.bchd, 0.4)
    for solver in ("sor", "direct"):
        with pytest.raises(ValueError, match="no pressure boundary node but a nonzero net inflow"):
            netflow.simulate(network, CONSTANT_PARAMS, solver=solver)


def test_flow_boundary_without_flowing_segment_is_rejected_unless_it_injects_nothing() -> None:
    """Flow injected at a node no flowing segment touches could never enter the network, so it is an error."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    network.nodname = np.append(network.nodname, 99)
    network.cnode = np.vstack([network.cnode, [5000.0, 5000.0, 0.0]])
    network.bcnodname = np.append(network.bcnodname, 99)
    network.bctyp = np.append(network.bctyp, 2)
    network.bcprfl = np.append(network.bcprfl, 1.5)
    network.bchd = np.append(network.bchd, 0.4)
    for solver in ("sor", "direct"):
        with pytest.raises(ValueError, match="boundary node 99 injects flow but has no flowing segment"):
            netflow.simulate(network, CONSTANT_PARAMS, solver=solver)
    network.bcprfl[-1] = 0.0
    for solver in ("sor", "direct"):
        assert netflow.simulate(network, CONSTANT_PARAMS, solver=solver).converged


def test_isolated_pressure_boundary_node_keeps_its_pressure() -> None:
    """A pressure boundary node without flowing segment gets its boundary pressure with both solvers."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    network.nodname = np.append(network.nodname, 99)
    network.cnode = np.vstack([network.cnode, [5000.0, 5000.0, 0.0]])
    network.bcnodname = np.append(network.bcnodname, 99)
    network.bctyp = np.append(network.bctyp, 0)
    network.bcprfl = np.append(network.bcprfl, 33.0)
    network.bchd = np.append(network.bchd, 0.4)
    for solver in ("sor", "direct"):
        result = netflow.simulate(network, CONSTANT_PARAMS, solver=solver)
        assert result.nodpress[-1] == pytest.approx(33.0), solver


def test_type_zero_segment_may_have_zero_diameter_but_a_network_needs_flowing_segments() -> None:
    """Validation judges diameters and the segment count on type 4 and 5 segments only."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    network.nodsegm = 3
    network.nodname = np.append(network.nodname, 4)
    network.cnode = np.vstack([network.cnode, [100.0, 100.0, 0.0]])
    network.segname = np.append(network.segname, 3)
    network.segtyp = np.append(network.segtyp, 0)
    network.segnodname = np.vstack([network.segnodname, [2, 4]])
    network.diam = np.append(network.diam, 0.0)
    network.q = np.append(network.q, 0.0)
    network.hd = np.append(network.hd, 0.0)
    for solver in ("sor", "direct"):
        result = netflow.simulate(network, CONSTANT_PARAMS, solver=solver)
        assert result.flowing.tolist() == [True, True, False]
        assert np.isnan(result.tau[2])

    network.segtyp[:] = 0
    with pytest.raises(ValueError, match="no segments of type 4 or 5"):
        netflow.simulate(network, CONSTANT_PARAMS)
    network.segtyp[:] = 5
    network.diam[0] = 0.0
    with pytest.raises(ValueError, match="non-positive diameter"):
        netflow.simulate(network, CONSTANT_PARAMS)


def test_linear_solver_not_converging_marks_result_unconverged() -> None:
    """A linear iteration limit hit by SOR makes FlowResult.converged False."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    result = netflow.simulate(network, dataclasses.replace(CONSTANT_PARAMS, nitmax=1), solver="sor")
    assert "linear iteration not converged" in result.log
    assert any(line.startswith("*** Warning: linear iteration not converged") for line in result.warnings)
    assert result.converged is False


# --- files -------------------------------------------------------------------------------------------


def test_file_round_trips_and_upstream_input_reads_them(tmp_path: Path) -> None:
    """Network and RheolParams survive to_file/from_file and upstream input() reads the written files."""
    network = netflow.Network.from_file(UPSTREAM / "network.dat")
    network.to_file(tmp_path / "Network.dat")
    _assert_networks_equal(network, netflow.Network.from_file(tmp_path / "Network.dat"))

    params = netflow.RheolParams(
        bifpar=(1.0, 2.0, 3.0), nitmax=123, tol=1e-6, omega=1.5, nitmax1=7, constvisc=2.5, varyviscosity=False
    )
    params.to_file(tmp_path / "RheolParams.dat")
    assert netflow.RheolParams.from_file(tmp_path / "RheolParams.dat") == params
    assert netflow.RheolParams.from_file(UPSTREAM / "RheolParams.dat") == netflow.RheolParams()

    shutil.copyfile(UPSTREAM / "ContourParams.dat", tmp_path / "ContourParams.dat")
    nf.set_workdir(str(tmp_path))
    nf.input()
    scalars = nf.get_scalars()
    counts = (scalars["nseg"], scalars["nnod"], scalars["nnodbc"])
    assert counts == (len(network.segname), len(network.nodname), len(network.bcnodname))
    assert (scalars["nitmax"], scalars["nitmax1"], scalars["varyviscosity"], scalars["phaseseparation"]) == (
        123,
        7,
        0,
        1,
    )
    assert np.allclose(nf.get_array("bifpar"), [1.0, 2.0, 3.0])
    assert np.allclose(nf.get_array("diam"), network.diam, rtol=1e-6)
    assert np.array_equal(nf.get_array("segnodname"), network.segnodname)


def test_rheolparams_to_file_formats_numpy_scalars_as_plain_numbers(tmp_path: Path) -> None:
    """NumPy scalar fields are written as plain numbers, not as 'np.float64(...)'."""
    params = netflow.RheolParams(
        bifpar=(np.float64(0.964), np.float64(6.98), np.float64(-13.29)),
        nitmax=np.int64(5),
        tol=np.float64(1e-9),
        varyviscosity=np.True_,
        phaseseparation=np.False_,
    )
    params.to_file(tmp_path / "RheolParams.dat")
    assert "np." not in (tmp_path / "RheolParams.dat").read_text()
    read = netflow.RheolParams.from_file(tmp_path / "RheolParams.dat")
    assert read.bifpar == (0.964, 6.98, -13.29) and read.nitmax == 5 and read.tol == 1e-9
    assert read.varyviscosity is True and read.phaseseparation is False


def test_network_files_upstream_would_misread_are_rejected(tmp_path: Path) -> None:
    """Over-long lines and integers written as octal, hex or decimals are rejected on read and write."""
    path = tmp_path / "Network.dat"
    network = _series_network([(0, 60.0), (0, 20.0)])
    network.to_file(path)
    text = path.read_text()

    for line_index, replacement in ((0, "x" * 199), (4, "150. " + "x" * 200), (7, "x" * 199)):
        lines = text.split("\n")
        lines[line_index] = replacement
        path.write_text("\n".join(lines))
        with pytest.raises(ValueError, match="longer than 198"):
            netflow.Network.from_file(path)
    node_header = text.replace("Name x y z", "Name x y z " + "x" * 200)
    path.write_text(node_header)
    with pytest.raises(ValueError, match="longer than 198"):
        netflow.Network.from_file(path)

    for token in ("01", "0x1", "1.0"):
        path.write_text(text.replace("\n1 5 1 2 ", f"\n{token} 5 1 2 ", 1))
        with pytest.raises(ValueError, match="plain decimal integer"):
            netflow.Network.from_file(path)

    with pytest.raises(ValueError, match="longer than 198"):
        dataclasses.replace(network, title="t" * 199).to_file(path)
    dataclasses.replace(network, title="t" * 190).to_file(path)
    assert netflow.Network.from_file(path).title == "t" * 190
    long_header_rows = dataclasses.replace(network, title="t" * 150)
    long_header_rows.to_file(path)
    assert netflow.Network.from_file(path).title == "t" * 150


# --- validation and errors ---------------------------------------------------------------------------


def test_flow_before_setup_raises_runtime_error() -> None:
    """flow() on a fully loaded network that was then reset raises RuntimeError instead of touching freed memory."""
    _load(_y_network())
    assert nf.stage()["topology"] is True
    nf.reset()
    with pytest.raises(RuntimeError, match="no network is loaded"):
        nf.flow()


@pytest.mark.parametrize(
    ("field", "index", "value", "message"),
    [
        ("nodname", 1, 0, "positive integers"),
        ("nodname", 1, -3, "positive integers"),
        ("segnodname", (0, 0), 0, "below 1"),
        ("segnodname", (0, 0), 999, "unknown node"),
        ("bcnodname", 0, -1, "positive integers"),
        ("bcnodname", 1, 1, "listed more than once"),
        ("bchd", 0, 1.5, "hematocrit"),
        ("bchd", 0, -0.1, "hematocrit"),
        ("bchd", 1, np.nan, "hematocrit"),
        ("hd", 0, 45.0, "hematocrit"),
        ("hd", 0, np.nan, "hematocrit"),
        ("diam", 0, np.nan, "non-finite diameter"),
        ("diam", 0, np.inf, "non-finite diameter"),
        ("cnode", (0, 0), np.inf, "non-finite coordinate"),
        ("bcprfl", 0, np.nan, "non-finite"),
    ],
)
def test_invalid_network_values_raise_value_error(field: str, index: object, value: float, message: str) -> None:
    """Values that crash upstream or give NaN results are rejected with a ValueError naming the problem."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    getattr(network, field)[index] = value
    for solver in ("sor", "direct"):
        with pytest.raises(ValueError, match=message):
            netflow.simulate(network, solver=solver)


def test_other_invalid_networks_raise_value_error() -> None:
    """Too many segments at a node, no pressure boundary and an unknown solver raise ValueError."""
    too_many = _series_network([(0, 60.0), (0, 20.0)])
    too_many.nodsegm = 1
    with pytest.raises(ValueError, match="nodsegm"):
        netflow.simulate(too_many, CONSTANT_PARAMS)
    with pytest.raises(ValueError, match="pressure"):
        netflow.simulate(_series_network([(2, 1.0), (2, -1.0)]), CONSTANT_PARAMS)
    with pytest.raises(ValueError, match="solver"):
        netflow.simulate(_series_network([(0, 60.0), (0, 20.0)]), CONSTANT_PARAMS, solver="gauss")


@pytest.mark.parametrize("solver", ["sor", "direct"])
def test_non_finite_solution_raises_runtime_error(solver: str) -> None:
    """A zero viscosity gives infinite conductances; the failure is reported instead of NaN flows."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    with pytest.raises(RuntimeError, match="non-finite"):
        netflow.simulate(network, dataclasses.replace(CONSTANT_PARAMS, constvisc=0.0), solver=solver)


def test_failed_set_network_discards_the_network_but_keeps_parameters() -> None:
    """A network that fails validation is not left loaded; the parameters survive."""
    _load(_series_network([(0, 60.0), (0, 20.0)]))
    bad = _series_network([(0, 60.0), (0, 20.0)])
    bad.bchd[0] = 7.0
    with pytest.raises(ValueError, match="hematocrit"):
        nf.set_network(**{name: getattr(bad, name) for name in NETWORK_ARRAYS})
    state = nf.stage()
    assert state["network"] is False and state["params"] is True
    assert nf.live_allocations() > 0
    with pytest.raises(RuntimeError):
        nf.setuparrays1()


def test_derived_arrays_are_read_only_and_integer_arrays_reject_non_finite_values() -> None:
    """set_array refuses arrays computed by analyzenet or putrank and non-finite integer input."""
    netflow.simulate(_y_network())
    n = nf.get_scalars()
    for name, routine in (
        ("ista", "analyzenet"),
        ("nodtyp", "analyzenet"),
        ("bcnod", "analyzenet"),
        ("nodrank", "putrank"),
        ("nk", "putrank"),
        ("nodseg", "analyzenet"),
    ):
        with pytest.raises(ValueError, match=routine):
            nf.set_array(name, np.zeros(n["nseg"]))
    with pytest.raises(ValueError, match="finite integer"):
        nf.set_array("segtyp", np.full(n["nseg"], np.nan))
    with pytest.raises(ValueError, match="finite integer"):
        nf.set_array("segtyp", np.full(n["nseg"], 1e12))
    nf.set_array("segtyp", np.full(n["nseg"], 5))


def test_analyzeresults_and_solve_reject_unusable_state() -> None:
    """analyzeresults needs finite, nonzero flows; solve needs parameters and positive conductances."""
    _load(_y_network())
    with pytest.raises(RuntimeError, match="zero"):
        nf.analyzeresults()
    nf.set_array("q", np.array([1.0, np.nan, 1.0]))
    with pytest.raises(RuntimeError, match="not finite"):
        nf.analyzeresults()
    with pytest.raises(RuntimeError, match="conductance"):
        nf.solve()
    nf.reset()
    nf.set_network(**{name: getattr(_y_network(), name) for name in NETWORK_ARRAYS})
    with pytest.raises(RuntimeError):
        nf.solve()


def test_histogram_rejects_long_file_names_huge_values_and_negative_weights(tmp_path: Path) -> None:
    """histogram refuses what overflows upstream's buffers and bins, and weights below zero."""
    nf.set_workdir(str(tmp_path))
    values, weights = np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4)
    with pytest.raises(ValueError, match="negative"):
        nf.histogram(values, np.array([1.0, 1.0, -0.5, 1.0]), "h.out")
    with pytest.raises(ValueError, match="95 characters"):
        nf.histogram(values, weights, "h" * 96)
    with pytest.raises(ValueError, match="1e8"):
        nf.histogram(np.array([1.0, 2e9]), np.ones(2), "h.out")
    nf.histogram(values, weights, "h" * 95)
    nf.histogram(values, weights, "short.out")
    assert (tmp_path / "short.out").exists() and (tmp_path / "short.out.ps").exists()


def test_writeflow_needs_a_network_loaded_by_input(tmp_path: Path) -> None:
    """writeflow refuses a network built with set_network and works for one read by input()."""
    netflow.simulate(_y_network())
    with pytest.raises(RuntimeError, match="Network.to_file"):
        nf.writeflow()
    root = _copy_inputs(tmp_path / "files")
    nf.set_workdir(str(root))
    nf.input()
    for step in (nf.setuparrays1, nf.flowtest, nf.analyzenet, nf.flow, nf.writeflow):
        step()
    assert (root / "Current" / "NetworkNew.dat").exists()


def test_reset_zeroes_parameters_but_set_network_keeps_them() -> None:
    """reset() forgets the parameters and zeroes the writable scalars; loading a new network keeps them."""
    _load(_y_network())
    assert nf.get_scalars()["nitmax"] == 35000 and nf.stage()["params"]
    nf.set_network(**{name: getattr(_y_network(), name) for name in NETWORK_ARRAYS})
    assert nf.get_scalars()["nitmax"] == 35000 and nf.stage()["params"]
    nf.reset()
    scalars = nf.get_scalars()
    assert scalars["nitmax"] == 0 and scalars["facfp"] == 0.0 and scalars["varyviscosity"] == 0
    assert nf.stage()["params"] is False


def test_echo_setting_is_restored_by_simulate_and_run_main(tmp_path: Path) -> None:
    """simulate and run_main put the echo flag back, also when they fail."""
    for before in (True, False):
        nf.set_echo(before)
        netflow.simulate(_y_network(), echo=not before)
        assert nf.get_echo() is before
        bad = _y_network()
        bad.bchd[0] = 5.0
        with pytest.raises(ValueError):
            netflow.simulate(bad, echo=not before)
        assert nf.get_echo() is before
        netflow.run_main(_copy_inputs(tmp_path / f"run{before}"), echo=not before)
        assert nf.get_echo() is before
        with pytest.raises(FileNotFoundError):
            netflow.run_main(tmp_path / "missing", echo=not before)
        assert nf.get_echo() is before


def test_input_in_empty_workdir_raises_os_error(tmp_path: Path) -> None:
    """input() in a directory without data files raises OSError."""
    nf.set_workdir(str(tmp_path))
    with pytest.raises(OSError):
        nf.input()


def test_live_allocations_return_to_zero_after_reset() -> None:
    """reset() releases every NetFlow allocation."""
    netflow.simulate(netflow.Network.from_file(UPSTREAM / "network.dat"))
    assert nf.live_allocations() > 0
    nf.reset()
    assert nf.live_allocations() == 0


def test_calls_from_another_thread_raise_while_flow_runs() -> None:
    """While one thread is inside flow(), calls from another thread raise instead of racing."""
    netflow.simulate(netflow.Network.from_file(UPSTREAM / "network.dat"))
    nf.set_scalar("tol", 1e-30)
    nf.set_scalar("nitmax", 60000)
    nf.set_scalar("nitmax1", 3)
    errors: list[Exception] = []

    def work() -> None:
        """Run flow() in a worker thread."""
        try:
            nf.flow()
        except Exception as err:  # noqa: BLE001 - handed to the test's thread, which checks it
            errors.append(err)

    thread = threading.Thread(target=work)
    thread.start()
    deadline = time.time() + 60
    busy = False
    while thread.is_alive() and not busy and time.time() < deadline:
        try:
            nf.get_scalars()
        except RuntimeError as err:
            busy = "another thread" in str(err)
        time.sleep(0.001)
    assert busy, "never observed flow() running in the worker thread"
    for call in (nf.reset, nf.get_scalars, nf.stage, lambda: nf.set_scalar("tol", 1.0), lambda: nf.get_array("q")):
        with pytest.raises(RuntimeError, match="another thread"):
            call()
    thread.join()
    assert not errors
    assert nf.live_allocations() > 0


# --- state isolation and smoke tests -----------------------------------------------------------------


@pytest.mark.parametrize("solver", ["sor", "direct"])
def test_repeated_simulations_are_identical_and_do_not_leak(solver: str) -> None:
    """Repeated runs (also after a failed one) give identical results and a constant allocation count."""
    network = netflow.Network.from_file(UPSTREAM / "network.dat")
    first = netflow.simulate(network, solver=solver)
    allocations = nf.live_allocations()
    netflow.simulate(_series_network([(0, 60.0), (0, 20.0)]), solver=solver)
    with pytest.raises(ValueError):
        netflow.simulate(_series_network([(2, 1.0), (2, -1.0)]), solver=solver)
    second = netflow.simulate(network, solver=solver)
    assert nf.live_allocations() == allocations
    third = netflow.simulate(network, solver=solver)
    assert nf.live_allocations() == allocations
    for other in (second, third):
        for field in ("flowing", "nodpress", "segpress", "cond", "tau", "velocity", "viscosity"):
            assert np.array_equal(getattr(first, field), getattr(other, field), equal_nan=True), field
        _assert_networks_equal(first.network, other.network)
        assert (first.iterations, first.converged) == (other.iterations, other.converged)


def test_pipeline_routines_work_on_a_simulated_network(tmp_path: Path) -> None:
    """solve, putrank, dishem, dishem_generalized, histogram, cmgui, picturenetwork and the header writers run."""
    result = netflow.simulate(_y_network())
    nf.set_workdir(str(tmp_path))
    assert np.allclose(nf.solve(), result.nodpress, atol=1e-6)

    nf.putrank()
    assert nf.stage()["ranked"] and (nf.get_array("nodrank") >= 0).all()
    for routine in (nf.dishem, nf.dishem_generalized):
        routine()
        assert np.isfinite(nf.get_array("hd")).all()

    nf.histogram(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4), "hist.out")
    nf.cmgui(np.array([1.0, 2.0, 3.0]))
    nf.set_contour_plane((0.0, -100.0, 0.0), (300.0, -100.0, 0.0), (0.0, 100.0, 0.0))
    nf.picturenetwork(np.arange(4.0), np.array([1.0, 2.0, 3.0]), "Current/pic.ps")
    nf.write_exnode_header("head.exnode")
    nf.write_exelem_header("head.exelem")
    for name in (
        "hist.out",
        "hist.out.ps",
        "Current/network.exnode",
        "Current/network.exelem",
        "Current/pic.ps",
        "head.exnode",
        "head.exelem",
    ):
        assert (tmp_path / name).stat().st_size > 0, name
    assert nf.stage() == {
        "params": True,
        "contour_plane": True,
        "network": True,
        "arrays": True,
        "topology": True,
        "ranked": True,
    }
    assert {"q", "nodpress", "ista", "segnodname", "cnode"} <= set(nf.array_names())
    with pytest.raises(ValueError, match="read-only"):
        nf.set_scalar("nseg", 5)
    with pytest.raises(KeyError):
        nf.set_scalar("nonsense", 1)


def test_ordering_errors_raise_runtime_error() -> None:
    """Routines called before the state they need exists raise RuntimeError."""
    nf.reset()
    for routine in (
        nf.solve,
        nf.putrank,
        nf.dishem,
        nf.dishem_generalized,
        nf.analyzeresults,
        nf.picturenetwork,
        nf.cmgui,
        nf.writeflow,
        nf.analyzenet,
        nf.flowtest,
        nf.setuparrays1,
        lambda: nf.viscor(10.0, 0.4),
    ):
        with pytest.raises(RuntimeError):
            routine()
    _load(_y_network())
    with pytest.raises(RuntimeError, match="putrank"):
        nf.dishem()
    with pytest.raises(RuntimeError, match="projection plane"):
        nf.picturenetwork()


@pytest.mark.parametrize(("size", "seed", "converges"), [(6, 0, True), (6, 1, True), (8, 0, True), (8, 1, False)])
def test_lattice_with_phase_separation_agrees_between_solvers_and_conserves_mass(
    size: int, seed: int, converges: bool
) -> None:
    """On lattices full of dead ends and loops both solvers rank every node, conserve mass and agree.

    Dead-end branches are removed, so SOR no longer ends with NaN hematocrits. Upstream warns that the
    nonlinear iteration can fail to converge with phase separation; that happens for (8, 1), where both
    solvers must then fail in the same way (same flag, iteration count and first warning).
    """
    network = _lattice_network(size, seed)
    sor = netflow.simulate(network, solver="sor")
    direct = netflow.simulate(network, solver="direct")
    assert sor.converged is converges and direct.converged is converges
    assert sor.iterations == direct.iterations
    assert len(sor.warnings) == len(direct.warnings) and sor.warnings[:1] == direct.warnings[:1]
    assert "unprocessed node" not in sor.log and "unprocessed node" not in direct.log
    assert np.array_equal(sor.flowing, direct.flowing) and not sor.flowing.all()
    interior = np.ones(len(network.nodname), dtype=bool)
    interior[network.bcnodname - 1] = False
    scale = np.abs(sor.network.q).max()
    for result in (sor, direct):
        imbalance = np.zeros(len(network.nodname))
        np.add.at(imbalance, result.ista[result.flowing], -result.network.q[result.flowing])
        np.add.at(imbalance, result.iend[result.flowing], result.network.q[result.flowing])
        assert np.abs(imbalance[interior]).max() < 1e-6 * scale
    # Measured over the four cases: relative dq <= 1.1e-7, dhd <= 3.5e-6 (float32 rounding, SOR tolerance 1e-10).
    assert np.abs(sor.network.q - direct.network.q).max() < 1e-6 * scale
    assert np.abs(sor.network.hd - direct.network.hd).max() < 2e-5


def test_zero_flow_blob_does_not_disturb_the_chain_it_hangs_from() -> None:
    """A flowless triangle behind a bridge is partitioned without unranked nodes and leaves the chain unchanged."""
    with_blob = netflow.simulate(_blob_network(True), solver="direct", remove_zero_flow=False)
    chain = netflow.simulate(_blob_network(False), solver="direct", remove_zero_flow=False)
    assert "unprocessed node" not in with_blob.log
    assert with_blob.converged and np.isfinite(with_blob.network.hd).all()
    assert np.allclose(with_blob.network.q[:2], chain.network.q, rtol=1e-6)
    assert np.allclose(with_blob.network.hd[:2], chain.network.hd, atol=1e-6)
    assert np.all(with_blob.network.q[2:] == 0.0) and np.all(with_blob.network.hd[2:] == 0.0)


def test_converged_and_warnings_come_from_the_right_steps() -> None:
    """converged looks only at the flow step's "***" lines; warnings collects them from every step once."""
    network = _y_network()
    netflow.simulate(network)
    flow_text = "Flow: 3 iterations\n"
    flowtest_warning = "*** Warning: Flowtest - linear iteration not converged, maxerr = 1e-10 at node 4"
    result = _collect(network, f"title\n{flowtest_warning}\n{flow_text}", flow_text)
    assert result.converged is True and result.warnings == [flowtest_warning]
    for line in (
        "*** Error: unprocessed node 3 in putrank",
        "*** Error in dishem, 2 of 3 segments processed",
        "*** Warning: Nonlinear iteration not converged",
        "*** Warning: linear iteration not converged, maxerr = 1e-10 at node 4",
    ):
        flow_log = f"{line}\n{line}\n{flow_text}"
        result = _collect(network, flowtest_warning + "\n" + flow_log, flow_log)
        assert result.converged is False, line
        assert result.warnings == [flowtest_warning, line]


def test_run_main_title_with_warning_phrases_does_not_flip_converged(tmp_path: Path) -> None:
    """The Network.dat title is part of run_main's log, but only the flow step decides converged."""
    root = _copy_inputs(tmp_path / "title")
    lines = (root / "Network.dat").read_text().split("\n")
    lines[0] = "linear iteration not converged unprocessed node Nonlinear iteration not converged"
    (root / "Network.dat").write_text("\n".join(lines))
    result = netflow.run_main(root, echo=False)
    assert result.converged is True
    assert result.warnings == []


def test_analyzeresults_rejects_inconsistent_flows_and_pressures() -> None:
    """analyzeresults refuses constant, non-finite or huge nodal pressures that would make upstream index garbage."""
    netflow.simulate(_y_network())
    for pressures in (np.full(4, 50.0), np.array([np.nan, 1.0, 2.0, 3.0]), np.array([2e6, 1.0, 2.0, 3.0])):
        nf.set_array("nodpress", pressures)
        with pytest.raises(RuntimeError):
            nf.analyzeresults()
    netflow.simulate(_y_network())
    nf.analyzeresults()


def test_repeated_simulations_remove_the_same_marginal_segments() -> None:
    """flowtest's random pressures are reseeded per call, so identical simulate() calls are identical."""
    rungs = 25
    top, bottom = np.arange(1, rungs + 1), np.arange(rungs + 1, 2 * rungs + 1)
    stubs = np.array([2 * rungs + 1, 2 * rungs + 2])
    segs = np.concatenate(
        [
            np.stack([top[:-1], top[1:]], 1),
            np.stack([bottom[:-1], bottom[1:]], 1),
            np.stack([top, bottom], 1),
            [[stubs[0], top[0]], [stubs[1], bottom[-1]]],
        ]
    )
    x = np.arange(rungs) * 100.0
    coords = np.concatenate(
        [
            np.stack([x, np.zeros(rungs), np.zeros(rungs)], 1),
            np.stack([x, np.full(rungs, 100.0), np.zeros(rungs)], 1),
            [[-100.0, 0.0, 0.0], [x[-1] + 100.0, 100.0, 0.0]],
        ]
    )
    network = netflow.Network(
        title="ladder",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=1.0,
        maxl=1.0,
        nodsegm=3,
        segname=np.arange(len(segs)) + 1,
        segtyp=np.full(len(segs), 5),
        segnodname=segs,
        diam=np.full(len(segs), 10.0),
        q=np.zeros(len(segs)),
        hd=np.full(len(segs), 0.4),
        nodname=np.arange(len(coords)) + 1,
        cnode=coords,
        bcnodname=stubs,
        bctyp=np.zeros(2, dtype=int),
        bcprfl=np.array([60.0, 20.0]),
        bchd=np.full(2, 0.45),
    )
    results = [netflow.simulate(network) for _ in range(10)]
    for other in results[1:]:
        assert np.array_equal(other.flowing, results[0].flowing)
        assert np.array_equal(other.network.q, results[0].network.q)
        pattern = r"Flowtest: \d+ iterations"
        assert re.search(pattern, other.log).group() == re.search(pattern, results[0].log).group()


# --- sizes, integer arguments, exclusive runs and failed loads ---------------------------------------


class _HookedStdout:
    """A stand-in for sys.stdout that runs a callback whenever NetFlow's echoed output is written to it."""

    def __init__(self, on_write) -> None:
        """Remember the callback (a function without arguments)."""
        self.on_write = on_write

    def write(self, text: str) -> int:
        """Run the callback and pretend the text was written."""
        self.on_write()
        return len(text)

    def flush(self) -> None:
        """Do nothing."""


def _long_chain(nodes: int, nodsegm: int) -> netflow.Network:
    """Build a chain of nodes joined by segments, with pressure boundaries at both ends.

    Args:
        nodes: Number of nodes.
        nodsegm: The maximum number of segments per node to declare.

    Returns:
        The network.
    """
    names = np.arange(1, nodes + 1)
    return netflow.Network(
        title="long chain",
        box=(1.0, 1.0, 1.0),
        grid=(1, 1, 1),
        lb=1.0,
        maxl=1.0,
        nodsegm=nodsegm,
        segname=names[:-1],
        segtyp=np.full(nodes - 1, 5),
        segnodname=np.stack([names[:-1], names[1:]], axis=1),
        diam=np.full(nodes - 1, 10.0),
        q=np.zeros(nodes - 1),
        hd=np.full(nodes - 1, 0.4),
        nodname=names,
        cnode=np.stack([names * 50.0, np.zeros(nodes), np.zeros(nodes)], axis=1),
        bcnodname=np.array([1, nodes]),
        bctyp=np.zeros(2, dtype=int),
        bcprfl=np.array([60.0, 20.0]),
        bchd=np.full(2, 0.4),
    )


@pytest.mark.parametrize("nodsegm", [65536, 2**31 - 1])
def test_sizes_that_overflow_upstream_matrices_are_rejected(nodsegm: int) -> None:
    """nodsegm * nnod of 2**32 wraps upstream's 32-bit matrix size and crashed the process; now it is a ValueError."""
    network = _long_chain(65536, nodsegm)
    with pytest.raises(ValueError, match="too large"):
        netflow.simulate(network)
    with pytest.raises(ValueError, match="too large"):
        nf.set_network(**{name: getattr(network, name) for name in NETWORK_ARRAYS})
    assert nf.stage()["network"] is False


@pytest.mark.parametrize(
    ("nodsegm", "message"), [("0", "at least 1"), ("-1", "at least 1"), ("1073741824", "too large")]
)
def test_input_rejects_a_bad_nodsegm_before_anything_is_allocated(tmp_path: Path, nodsegm: str, message: str) -> None:
    """A nodsegm of 0 reached setuparrays1 and a huge one overflowed its matrices; input() now refuses both."""
    root = _copy_inputs(tmp_path / "nodsegm")
    lines = (root / "Network.dat").read_text().splitlines(keepends=True)
    lines[5] = f"{nodsegm} maximum number of segments per node\n"
    (root / "Network.dat").write_text("".join(lines))
    nf.set_workdir(str(root))
    with pytest.raises(ValueError, match=message):
        nf.input()
    assert not any(nf.stage().values())
    assert nf.live_allocations() == 0
    with pytest.raises(RuntimeError, match="no network is loaded"):
        nf.setuparrays1()


def test_failed_input_leaves_no_state_behind(tmp_path: Path) -> None:
    """input() without ContourParams.dat fails and must not leave zero-filled parameters reported as present."""
    root = _copy_inputs(tmp_path / "partial")
    (root / "ContourParams.dat").unlink()
    nf.set_workdir(str(root))
    with pytest.raises(OSError):
        nf.input()
    assert not any(nf.stage().values())
    assert nf.get_array("bifpar") is None and nf.get_scalars()["nseg"] == 0
    assert nf.live_allocations() == 0


@pytest.mark.parametrize(
    ("field", "index", "value"),
    [
        ("nodname", 1, 2**32 + 1),
        ("nodname", 1, 1.9),
        ("segtyp", 0, 5.9),
        ("bctyp", 0, 0.5),
        ("segname", 0, np.nan),
        ("segnodname", (0, 0), np.inf),
        ("bcnodname", 0, -(2**31) - 1),
    ],
)
def test_integer_arguments_must_be_integral_and_within_32_bits(field: str, index: object, value: float) -> None:
    """Names and types that an int cast would silently change (2**32 + 1 became 1, 5.9 became 5) are rejected."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    column = getattr(network, field).astype(np.int64 if isinstance(value, int) else np.float64)
    column[index] = value
    setattr(network, field, column)
    with pytest.raises(ValueError, match=f"argument '{field}'"):
        netflow.simulate(network)


def test_float_arrays_holding_integers_are_accepted_and_written_as_integers(tmp_path: Path) -> None:
    """Integral values in float arrays work like integers, also in Network.to_file; fractions are refused there."""
    network = _series_network([(0, 60.0), (0, 20.0)])
    fields = ("segname", "segtyp", "segnodname", "nodname", "bcnodname", "bctyp")
    as_float = dataclasses.replace(network, **{name: getattr(network, name).astype(np.float64) for name in fields})
    expected = netflow.simulate(network, CONSTANT_PARAMS)
    assert np.array_equal(netflow.simulate(as_float, CONSTANT_PARAMS).network.q, expected.network.q)
    as_float.to_file(tmp_path / "Network.dat")
    _assert_networks_equal(network, netflow.Network.from_file(tmp_path / "Network.dat"))
    as_float.segtyp[0] = 5.5
    with pytest.raises(ValueError, match="segtyp must hold integers"):
        as_float.to_file(tmp_path / "Network.dat")


def test_integer_scalars_reject_non_finite_fractional_and_huge_values() -> None:
    """set_scalar on an integer scalar refuses NaN, infinity, fractions and values beyond 32 bits."""
    for bad in (np.nan, np.inf, -np.inf, 1.5, 1e12):
        with pytest.raises(ValueError, match="integer value"):
            nf.set_scalar("nitmax", bad)
    nf.set_scalar("nitmax", 123.0)
    assert nf.get_scalars()["nitmax"] == 123


def test_a_second_run_is_refused_while_one_is_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """simulate and run_main hold one lock for their whole run; without it the runs interleaved and mixed results."""
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(sys, "stdout", _HookedStdout(lambda: (entered.set(), release.wait(60))))
    errors: list[BaseException] = []

    def work() -> None:
        """Run a simulation that blocks inside NetFlow while it echoes its output."""
        try:
            netflow.simulate(_y_network(), echo=True)
        except BaseException as err:  # noqa: BLE001 - handed to the test's thread, which checks it
            errors.append(err)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert entered.wait(60)
        with pytest.raises(RuntimeError, match="a NetFlow computation is already running in another thread"):
            netflow.simulate(_y_network())
        with pytest.raises(RuntimeError, match="a NetFlow computation is already running in another thread"):
            netflow.run_main(_copy_inputs(tmp_path / "busy"))
    finally:
        release.set()
        thread.join(60)
    assert not errors
    assert not (tmp_path / "busy" / "Current").exists()
    assert netflow.simulate(_y_network()).converged


def test_failing_to_restore_the_echo_setting_does_not_mask_the_real_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the run itself failed, its error is raised even if restoring echo fails too; otherwise the restore error
    is."""
    real, calls = nf.set_echo, []

    def flaky(echo: bool) -> None:
        """Set echo, but fail from the second call on (the restore at the end of a run)."""
        calls.append(echo)
        if len(calls) > 1:
            raise RuntimeError("restore failed")
        real(echo)

    monkeypatch.setattr(nf, "set_echo", flaky)
    bad = _y_network()
    bad.bchd[0] = 5.0
    with pytest.raises(ValueError, match="hematocrit"):
        netflow.simulate(bad)
    calls.clear()
    with pytest.raises(RuntimeError, match="restore failed"):
        netflow.simulate(_y_network())


def test_netflow_called_from_its_own_echo_output_is_refused_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stdout that calls NetFlow while NetFlow echoes into it gets a clear error instead of a double lock."""
    nf.set_workdir(str(_copy_inputs(tmp_path / "echo")))
    seen: list[str] = []

    def reenter() -> None:
        """Call a NetFlow function from inside the echo and record the error."""
        try:
            nf.last_output()
        except RuntimeError as err:
            seen.append(str(err))

    monkeypatch.setattr(sys, "stdout", _HookedStdout(reenter))
    nf.input()
    monkeypatch.undo()
    assert seen and all("called again by the thread that is already inside it" in text for text in seen)
    assert nf.stage()["network"] is True


def test_run_main_rejects_a_network_the_reader_refuses_before_writing_anything(tmp_path: Path) -> None:
    """The Network.dat check of the Python reader happens first, so nothing is copied or computed for a bad file."""
    root = _copy_inputs(tmp_path / "bad")
    lines = (root / "Network.dat").read_text().splitlines(keepends=True)
    lines[0] = "x" * 199 + "\n"
    (root / "Network.dat").write_text("".join(lines))
    with pytest.raises(ValueError, match="longer than 198"):
        netflow.run_main(root, echo=False)
    assert not (root / "Current").exists()
