"""Run the FFT Green's function solver on the whole real tree (milestone F2c) and write a JSON summary.

Usage: python -m greens_fft.whole_tree DOMAIN SPACING FACTOR OUT.json [DEVICE [RAMP]]
  DOMAIN hull (upstream's tissue domain) or box (every lattice point of the padded bounding box); SPACING is the
  lattice spacing in um; FACTOR scales the nerve maximum consumption (scripts.oxygen_defaults); RAMP is a comma list of consumption fractions for
  continuation (default 1).
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

TREE = (
    Path(__file__).resolve().parents[1]
    / "Harvard_Manual_Optic_decimated_1mfaces"
    / "netflow_largest_tree"
)


def main() -> None:
    """Build the whole-tree problem, solve it and write the summary (see the module docstring)."""
    import greens
    import netflow

    from greens_fft.problem import GreensProblem
    from greens_fft.solver import solve
    from scripts.netflow_to_greens import cut_box
    from scripts.oxygen_defaults import INLET_PO2, NERVE_PARAMS

    domain, spacing, factor = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    out, device = sys.argv[4], (sys.argv[5] if len(sys.argv) > 5 else "gpu")
    ramp = tuple(float(x) for x in sys.argv[6].split(",")) if len(sys.argv) > 6 else (1.0,)
    started = time.perf_counter()
    full = netflow.Network.from_file(TREE / "Network.dat")
    flow = netflow.simulate(
        full, netflow.RheolParams.from_file(TREE / "RheolParams.dat"), solver="direct"
    )
    corners = np.asarray(full.cnode)
    network, po2 = cut_box(
        full, flow, corners.min(0) - 50, corners.max(0) + 50, spacing, INLET_PO2
    )
    base = NERVE_PARAMS
    params = dataclasses.replace(
        base,
        errfac=1e-6,
        nmax=400,
        tissparam=(base.tissparam[0] * factor, *base.tissparam[1:]),
    )
    shape = tuple(network.grid)
    tissue = np.indices(shape, dtype=np.int32).reshape(3, -1).T if domain == "box" else None
    problem = GreensProblem(network, po2, params, greens.Resistance(), tissue)
    nnv, nnt = len(problem.ax), len(problem.tisspoints)
    print(f"built nnv {nnv} nnt {nnt} in {time.perf_counter() - started:.0f} s", flush=True)
    sol = solve(problem, tol=1e-3, device=device, verbose=True, ramp=ramp)
    summary = {
        "domain": domain, "spacing": spacing, "factor": factor, "nnv": nnv, "nnt": nnt,
        "converged": sol.converged, "newton": sol.iterations, "krylov": sol.krylov,
        "solve_seconds": sol.seconds, "total_seconds": time.perf_counter() - started,
        "g0": sol.g0, "sum_qv": float(sol.qv.sum()), "sum_qt": float(sol.qt.sum()),
        "mass_relative": float((sol.qv.sum() + sol.qt.sum()) / np.abs(sol.qt).sum()),
        "pt_min": float(sol.pt.min()), "pt_mean": float(sol.pt.mean()), "pt_max": float(sol.pt.max()),
        "pt_below_1": float((sol.pt < 1).mean()), "pv_min": float(sol.pv.min()), "pv_max": float(sol.pv.max()),
        "history": sol.history,
    }
    try:
        import resource

        summary["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except ImportError:
        pass
    Path(out).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
