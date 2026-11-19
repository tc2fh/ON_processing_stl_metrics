"""High level entry points of NetFlow: simulate() (in-memory run), run_main() (file based run
that reproduces upstream main.cpp) and the FlowResult they return.

Private helpers support them: _session() makes a run exclusive and restores the settings it
changes, _collect() turns the C++ global state into a FlowResult, _remove_dead_ends() drops
dead-end spurs, _balance() checks that a steady flow exists, _flow_direct() is the Python
version of upstream flow() that solves the pressure equations with a SciPy sparse direct
solver, and _partition() is its hematocrit partition step.
"""

from __future__ import annotations

import copy
import dataclasses
import re
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from . import _netflow as nf
from .model import Network, RheolParams

_NON_FINITE = (
    "flow produced non-finite flows, hematocrits or pressures; check the diameters, hematocrits and "
    "viscosity parameters"
)
# Held by simulate() and run_main() for their whole run: NetFlow keeps its state in globals, and the lock
# inside each bound call alone cannot stop two runs from interleaving their calls.
_RUNNING = threading.Lock()


@dataclass
class FlowResult:
    """Result of a flow computation. Derived arrays are NaN for non-flowing segments.

    Attributes:
        network: Copy of the input network with computed q, hd and the post-flowtest segtyp.
        flowing: True for segments with segtyp 4 or 5.
        ista: 0-based start node index per segment. Upstream flowtest, which runs when remove_zero_flow is
            True, fills it for every segment; without it a segment that is not flowing holds -1.
        iend: 0-based end node index per segment, with the same rule as ista.
        nodpress: Nodal pressure in mmHg.
        segpress: Segment pressure (mean of its end nodes) in mmHg.
        lseg: Segment length in um.
        cond: Segment conductance in nl/min/mmHg.
        tau: Wall shear stress in dyn/cm2.
        velocity: Mean blood velocity in mm/s.
        viscosity: Apparent viscosity in cP.
        converged: False if the flow step printed any "***" line (an iteration hit its limit or putrank
            could not rank every node, for instance); text printed by earlier steps does not count.
        iterations: Number of nonlinear iterations reported by NetFlow.
        warnings: Every line NetFlow printed that starts with "***", from all steps, without duplicates.
        log: Everything NetFlow printed.
    """

    network: Network
    flowing: np.ndarray
    ista: np.ndarray
    iend: np.ndarray
    nodpress: np.ndarray
    segpress: np.ndarray
    lseg: np.ndarray
    cond: np.ndarray
    tau: np.ndarray
    velocity: np.ndarray
    viscosity: np.ndarray
    converged: bool
    iterations: int
    warnings: list[str]
    log: str


@contextmanager
def _session(echo: bool, workdir: str | None = None) -> Iterator[None]:
    """Make a run exclusive and restore the NetFlow settings it changes, whatever happens.

    Args:
        echo: Forward NetFlow's console output to Python's stdout during the run.
        workdir: NetFlow working directory during the run, or None to leave it alone.

    Yields:
        Nothing; the body of the with block is the run.

    Raises:
        RuntimeError: If another thread is already inside a run. An error raised by the body is never
            replaced by a failure to restore the settings.
    """
    if not _RUNNING.acquire(blocking=False):
        raise RuntimeError("a NetFlow computation is already running in another thread")
    try:
        previous = nf.get_echo(), nf.get_workdir()
        nf.set_echo(echo)
        if workdir is not None:
            nf.set_workdir(workdir)
        pending = None
        try:
            yield
        except BaseException as err:  # noqa: BLE001 - kept and raised again after the settings are restored
            pending = err
        for restore, value in zip((nf.set_echo, nf.set_workdir), previous):
            try:
                restore(value)
            except Exception:
                if pending is None:
                    raise
        if pending is not None:
            raise pending
    finally:
        _RUNNING.release()


def _collect(network: Network, log: str, flow_log: str) -> FlowResult:
    """Build a FlowResult from the NetFlow state after flow() has run.

    Args:
        network: The network that was simulated; it is copied, not modified.
        log: Everything NetFlow printed in all steps.
        flow_log: The part of log printed by the flow step alone, including the "Flow: N iterations" line.

    Returns:
        The result, with segpress, tau and velocity computed like analyzeresults.cpp.
    """
    scalars = nf.get_scalars()
    segtyp = nf.get_array("segtyp").astype(np.int64)
    flowing = (segtyp == 4) | (segtyp == 5)
    ista, iend = nf.get_array("ista"), nf.get_array("iend")
    nodpress = nf.get_array("nodpress")
    diam = nf.get_array("diam").astype(np.float64)
    q = nf.get_array("q").astype(np.float64)
    hd = nf.get_array("hd").astype(np.float64)
    lseg = nf.get_array("lseg").astype(np.float64)
    cond = nf.get_array("cond").astype(np.float64)

    with np.errstate(all="ignore"):
        segpress = (nodpress[ista] + nodpress[iend]) / 2
        tau = (nodpress[ista] - nodpress[iend]) * 1333.0 * diam / lseg / 4.0
        velocity = 4000.0 / 60.0 * np.abs(q) / (np.pi * diam**2)
    viscosity = np.full(len(flowing), np.nan)
    if scalars["varyviscosity"] == 1:
        viscosity[flowing] = nf.viscor(diam[flowing], hd[flowing])
    else:
        viscosity[flowing] = scalars["constvisc"]
    for values in (segpress, lseg, cond, tau, velocity):
        values[~flowing] = np.nan

    result = copy.deepcopy(network)
    result.segtyp, result.q, result.hd = segtyp, q, hd
    return FlowResult(
        network=result,
        flowing=flowing,
        ista=ista,
        iend=iend,
        nodpress=nodpress,
        segpress=segpress,
        lseg=lseg,
        cond=cond,
        tau=tau,
        velocity=velocity,
        viscosity=viscosity,
        converged=not any(line.startswith("***") for line in flow_log.splitlines()),
        iterations=int(re.search(r"Flow: (\d+) iterations", flow_log).group(1)),
        warnings=list(dict.fromkeys(line for line in log.splitlines() if line.startswith("***"))),
        log=log,
    )


def _partition(flowing: np.ndarray, q: np.ndarray, ista: np.ndarray, iend: np.ndarray) -> tuple[np.ndarray, str]:
    """Run upstream putrank and dishem_generalized and store the resulting hematocrits.

    Args:
        flowing: Boolean mask of the flowing segments.
        q: Segment flows (float32) the partition is based on; the true values are left in the NetFlow state.
        ista: 0-based start node of every segment.
        iend: 0-based end node of every segment.

    Returns:
        The segment hematocrits (float32) and the text the two routines printed.
    """
    # Upstream putrank cannot rank a node downstream of a segment with q == 0 exactly (it needs q > 0 or q < 0),
    # which would skip everything below it. SOR never yields an exact zero, so give such segments a tiny
    # flow instead. Orienting it from the lower to the higher node index makes a directed cycle among
    # these segments impossible, which a constant sign would not.
    oriented = q.copy()
    zero = flowing & (q == 0)
    oriented[zero] = np.where(ista[zero] < iend[zero], 1e-30, -1e-30)
    nf.set_array("q", oriented)
    nf.putrank()
    out = nf.last_output()
    nf.dishem_generalized()
    out += nf.last_output()
    nf.set_array("q", q)
    hd = nf.get_array("hd")
    # A segment with exactly zero flow (a dead-end spur) has an undefined partition; its hematocrit
    # tends to 0, which is the value the SOR solver reaches with its tiny nonzero flow.
    hd[zero] = 0.0
    nf.set_array("hd", hd)
    return hd, out


def _remove_dead_ends() -> None:
    """Set segtyp to 0 for every segment that ends in a dead end, repeating until none is left.

    A dead end is a node with a single flowing segment that is not a boundary node. Such a branch carries
    exactly zero flow, but upstream flowtest keeps it (it gives every one-segment node a random pressure) and
    it would then take part in the hematocrit partition at its junction. Removed segments get segtyp 0, the
    value flowtest gives the segments it removes. Must run after flowtest and before analyzenet.

    Returns:
        None.
    """
    segtyp = nf.get_array("segtyp")
    ista, iend = nf.get_array("ista"), nf.get_array("iend")
    boundary = np.isin(nf.get_array("nodname"), nf.get_array("bcnodname"))
    flowing = np.isin(segtyp, (4, 5))
    keep = flowing.copy()
    while True:
        degree = np.bincount(np.concatenate([ista[keep], iend[keep]]), minlength=len(boundary))
        dead = keep & (((degree[ista] == 1) & ~boundary[ista]) | ((degree[iend] == 1) & ~boundary[iend]))
        if not dead.any():
            break
        keep &= ~dead
    segtyp[flowing & ~keep] = 0
    nf.set_array("segtyp", segtyp)


def _balance() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Check that every connected part of the flowing network can carry a steady flow.

    A part needs a pressure boundary node, or its injected flows must add up to zero. The network must
    already have passed analyzenet().

    Returns:
        inject: Flow injected at each node by flow boundary conditions.
        fixed: Boundary pressure of each node, NaN where none is set.
        label: Connected part (0-based) of each node.
        floating: The parts that have no pressure boundary node (their net inflow is zero).

    Raises:
        ValueError: If a part has no pressure boundary node but a nonzero net inflow.
    """
    nnod = nf.get_scalars()["nnod"]
    flowing = np.isin(nf.get_array("segtyp"), (4, 5))
    a, b = nf.get_array("ista")[flowing], nf.get_array("iend")[flowing]
    bcnod, bctyp = nf.get_array("bcnod"), nf.get_array("bctyp")
    bcprfl = nf.get_array("bcprfl").astype(np.float64)
    inject = np.zeros(nnod)
    np.add.at(inject, bcnod[bctyp != 0], bcprfl[bctyp != 0])
    fixed = np.full(nnod, np.nan)
    fixed[bcnod[bctyp == 0]] = bcprfl[bctyp == 0]
    active = np.zeros(nnod, dtype=bool)
    active[a] = active[b] = True
    count, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(nnod, nnod)), directed=False)
    has_pressure = np.zeros(count, dtype=bool)
    has_pressure[label[active & ~np.isnan(fixed)]] = True
    net = np.bincount(label, weights=inject, minlength=count)
    scale = np.bincount(label, weights=np.abs(inject), minlength=count)
    floating = np.setdiff1d(label[active], np.flatnonzero(has_pressure))
    unbalanced = floating[np.abs(net[floating]) > 1e-6 * scale[floating]]
    if len(unbalanced):
        node = nf.get_array("nodname")[np.flatnonzero(label == unbalanced[0])[0]]
        raise ValueError(
            f"{len(unbalanced)} connected part(s) of the network (for example the one containing node {node}) "
            "have no pressure boundary node but a nonzero net inflow, so no steady flow exists"
        )
    return inject, fixed, label, floating


def _flow_direct() -> str:
    """Run upstream flow() with a sparse direct pressure solve instead of SOR.

    Mirrors NetFlowV2/flow.cpp step by step (initial values, relaxation schedule,
    convergence test, final re-partition) and calls the upstream viscor, putrank
    and dishem_generalized through the bindings. The network must already have
    passed analyzenet(). Results are left in the NetFlow state.

    Returns:
        The text upstream flow() would print, plus any output of putrank and dishem_generalized.

    Raises:
        ValueError: If a connected part has no pressure boundary node but a nonzero net flow (see _balance).
        RuntimeError: If the flows, hematocrits or pressures become non-finite.
    """
    sc = nf.get_scalars()
    nseg, nnod = sc["nseg"], sc["nnod"]
    flowing = np.isin(nf.get_array("segtyp"), (4, 5))
    seg_number = np.flatnonzero(flowing) + 1
    ista, iend = nf.get_array("ista"), nf.get_array("iend")
    a, b = ista[flowing], iend[flowing]
    diam = nf.get_array("diam")
    lseg = nf.get_array("lseg").astype(np.float64)

    # Static part of the linear system: injected flows, fixed pressures, connected parts.
    inject, fixed, label, floating = _balance()
    # A part with no pressure node and zero net flow is determined up to a constant: pin it at 50.
    fixed[np.unique(label, return_index=True)[1][floating]] = 50.0
    known = ~np.isnan(fixed)  # includes pressure boundary nodes without any flowing segment
    active = np.zeros(nnod, dtype=bool)
    active[a] = active[b] = True
    unknown = np.flatnonzero(active & np.isnan(fixed))

    # Same initial values as flow().
    q = np.zeros(nseg, dtype=np.float32)
    hd = nf.get_array("hd")
    cond = nf.get_array("cond")
    nodpress = np.full(nnod, 50.0)
    nf.set_array("q", q)
    nf.set_array("nodpress", nodpress)
    relax = np.float32(1.0)
    max_q_error = max_hd_error = 0.0
    err_seg_q = err_seg_hd = 0
    out: list[str] = []
    for niter in range(1, sc["nitmax1"] + 1):
        if niter % 5 == 0:
            relax = np.float32(0.8 * float(relax))
        q_old, hd_old = q.copy(), hd.copy()
        visc = nf.viscor(diam[flowing], hd[flowing]) if sc["varyviscosity"] == 1 else sc["constvisc"]
        with np.errstate(divide="ignore", invalid="ignore"):
            cond[flowing] = sc["facfp"] * diam[flowing].astype(np.float64) ** 4 / lseg[flowing] / visc
        if not np.isfinite(cond[flowing]).all():
            raise RuntimeError(_NON_FINITE)
        nf.set_array("cond", cond)

        # Pressure solve: sum over flowing segments of cond * (p_node - p_neighbour) = injected flow.
        c = cond[flowing].astype(np.float64)
        laplacian = coo_matrix(
            (np.concatenate([c, c, -c, -c]), (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))),
            shape=(nnod, nnod),
        ).tocsr()
        nodpress = np.full(nnod, 50.0)
        nodpress[known] = fixed[known]
        if len(unknown):
            rhs = inject[unknown] - laplacian[unknown][:, np.flatnonzero(known)] @ fixed[known]
            nodpress[unknown] = spsolve(laplacian[unknown][:, unknown].tocsc(), rhs)
        nf.set_array("nodpress", nodpress)
        q[flowing] = (nodpress[a] - nodpress[b]) * c
        # Roundoff in the pressure solve leaves noise of random sign (about 1e-15 of the largest flow) on segments
        # that carry no flow, which would make their flow direction flip between iterations; treat it as exactly zero.
        q[np.abs(q) < 1e-12 * np.abs(q).max()] = 0.0
        if not (np.isfinite(q[flowing]).all() and np.isfinite(nodpress).all()):
            raise RuntimeError(_NON_FINITE)
        nf.set_array("q", q)

        if sc["phaseseparation"] == 1:
            hd, text = _partition(flowing, q, ista, iend)
            out.append(text)
        else:
            hd[flowing] = sc["consthd"]
        if not np.isfinite(hd[flowing]).all():
            raise RuntimeError(_NON_FINITE)

        q_change = np.abs(q - q_old)[flowing]
        hd_change = (hd - hd_old)[flowing]
        hd[flowing] = hd_old[flowing] + relax * hd_change
        nf.set_array("hd", hd)
        max_q_error, max_hd_error = q_change.max(), np.abs(hd_change).max()
        err_seg_q = seg_number[np.flatnonzero(q_change == max_q_error)[-1]]
        err_seg_hd = seg_number[np.flatnonzero(np.abs(hd_change) == max_hd_error)[-1]]
        if max_q_error < sc["qtol"] and max_hd_error < sc["hdtol"]:
            break
    else:
        niter = sc["nitmax1"] + 1
        out.append("*** Warning: Nonlinear iteration not converged\n")
        out.append(
            f"*** Flow error = {max_q_error:f} at segment {err_seg_q}, "
            f"h'crit error = {max_hd_error:f} at segment {err_seg_hd}\n"
        )
    out.append(f"Flow: {niter} iterations\n")

    if sc["phaseseparation"] == 1 and relax < 0.9999:
        out.append(_partition(flowing, q, ista, iend)[1])
    return "".join(out)


def simulate(
    network: Network,
    params: RheolParams | None = None,
    *,
    solver: str = "sor",
    remove_zero_flow: bool = True,
    echo: bool = False,
) -> FlowResult:
    """Compute flows, hematocrits and pressures of a network entirely in memory (no files).

    This resets the global NetFlow state; the echo setting of the bindings is restored afterwards.
    Only one run (this or run_main) can be active at a time, in any thread.

    Deviation from upstream: with remove_zero_flow, branches that end in a dead end (a node with one
    flowing segment that is not a boundary node) are removed too, repeatedly, by setting their segtyp to 0 like
    flowtest does for the segments it removes. They carry exactly zero flow, but upstream flowtest keeps them
    and their hematocrit then disturbs the partition at the junction they hang from, depending on node and
    segment numbering and differently in the two solvers. run_main() does not do this; it reproduces the
    original program exactly. A boundary node left without any flowing segment is accepted unless it injects
    flow, which would have nowhere to go (ValueError); in every connected part without a pressure boundary
    node the injected flows must add up to zero (ValueError), so no solver returns an arbitrary pressure.

    Args:
        network: The network to simulate; it is not modified.
        params: Rheology and solver parameters; defaults to RheolParams().
        solver: "sor" runs upstream flow() unchanged, "direct" replaces its pressure
            solve by a SciPy sparse direct solve.
        remove_zero_flow: Run upstream flowtest() first to drop segments that cannot carry flow, and
            remove dead-end branches as described above.
        echo: Forward NetFlow's console output to Python's stdout.

    Returns:
        The FlowResult.

    Raises:
        ValueError: If the solver name is unknown or the network is invalid.
        RuntimeError: If the solution contains NaN or infinity, or another thread is running NetFlow.
    """
    if solver not in ("sor", "direct"):
        raise ValueError(f"solver must be 'sor' or 'direct', not {solver!r}")
    params = params or RheolParams()
    with _session(echo):
        nf.reset()
        nf.set_params(**dataclasses.asdict(params))
        nf.set_network(
            network.segname,
            network.segtyp,
            network.segnodname,
            network.diam,
            network.nodname,
            network.cnode,
            network.bcnodname,
            network.bctyp,
            network.bcprfl,
            network.bchd,
            network.nodsegm,
            network.q,
            network.hd,
        )
        log = []
        nf.setuparrays1()
        log.append(nf.last_output())
        if remove_zero_flow:
            nf.flowtest()
            log.append(nf.last_output())
            _remove_dead_ends()
        nf.analyzenet()
        log.append(nf.last_output())
        _balance()
        if solver == "sor":
            nf.flow()
            flow_log = nf.last_output()
        else:
            flow_log = _flow_direct()
        log.append(flow_log)
        return _collect(network, "".join(log), flow_log)


def run_main(workdir: str | Path, *, echo: bool = True) -> FlowResult:
    """Reproduce upstream main() on the data files in a directory.

    Reads RheolParams.dat, Network.dat (or network.dat) and ContourParams.dat
    from `workdir`, copies them to `workdir/Current/` and writes NetworkNew.dat,
    Results.out, the histogram files, network.exnode, network.exelem and
    SegPress.ps there, exactly like the original program. If only network.dat
    exists it is copied to Network.dat in `workdir` first. Network.dat is parsed
    first, so a file this package's reader rejects fails before anything is written.
    The previous NetFlow working directory and echo setting are restored afterwards.
    Only one run (this or simulate) can be active at a time, in any thread.

    Args:
        workdir: Directory holding the three input files.
        echo: Forward NetFlow's console output to Python's stdout.

    Returns:
        The FlowResult.

    Raises:
        FileNotFoundError: If neither Network.dat nor network.dat exists.
        ValueError: If Network.dat is malformed.
        RuntimeError: If another thread is running NetFlow.
    """
    workdir = Path(workdir)
    with _session(echo, str(workdir)):
        source = workdir / "Network.dat"
        if not source.exists():
            source = workdir / "network.dat"
            if not source.exists():
                raise FileNotFoundError(f"no Network.dat or network.dat in {workdir}")
        network = Network.from_file(source)
        if source.name != "Network.dat":
            shutil.copyfile(source, workdir / "Network.dat")
        (workdir / "Current").mkdir(exist_ok=True)
        for name in ("ContourParams.dat", "Network.dat", "RheolParams.dat"):
            shutil.copyfile(workdir / name, workdir / "Current" / name)

        log = []
        nf.input()
        log.append(nf.last_output())
        for step in (nf.setuparrays1, nf.flowtest, nf.analyzenet):
            step()
            log.append(nf.last_output())
        nf.flow()
        flow_log = nf.last_output()
        log.append(flow_log)
        for step in (nf.writeflow, nf.analyzeresults):
            step()
            log.append(nf.last_output())
        flowing = np.isin(nf.get_array("segtyp"), (4, 5))
        segvar = np.where(flowing, nf.get_array("segpress"), nf.get_array("segvar"))
        nf.cmgui(segvar)
        log.append(nf.last_output())
        nf.picturenetwork(None, segvar, "Current/SegPress.ps")
        log.append(nf.last_output())
        return _collect(network, "".join(log), flow_log)
