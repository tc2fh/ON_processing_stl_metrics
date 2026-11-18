"""Run the FFT Green's function solver on the whole real tree (milestone F2c) and write a JSON summary and an .npz.

Usage: python -m greens_fft.whole_tree OUT.json [--domain near|hull|box] [--spacing 50] [--factor 1]
           [--distance 150] [--margin 100] [--max-length 50] [--device gpu] [--ramp 1]

The tissue lattice is the grid of oxygen_field.solve for the same network, spacing and margin (see build_problem), so
the two fields can be compared cell by cell. The domain is "near" (the default: lattice points within --distance um of
a vessel wall and outside every lumen, the mask oxygen_field.tissue_mask that the grid solver also uses), "hull"
(upstream's tissue domain, outboun.cpp method 1) or "box" (every lattice point). Parameters are scripts.oxygen_defaults
(NERVE_PARAMS with the maximum consumption times --factor, INLET_PO2). The statistics in the JSON are over tissue
points only: lattice points inside a lumen are left out whatever the domain. OUT.json is written next to OUT.npz.

OUT.npz holds (all float64 unless noted; positions in um in the coordinates of the input network; PO2 in mmHg;
oxygen flows in cm3 O2/s, the flux unit of upstream times 1e-12 cm3/um3):
  origin (3,), shape (3,), spacing: the lattice; cell (i, j, k) is centered at origin + (i + 0.5) * spacing per axis.
  tissue_po2 (nx, ny, nz) float32: tissue PO2, NaN outside the tissue points.
  point_position (nnv, 3), point_segment (nnv,) segment name, point_po2 (nnv,) blood PO2 (at a low-flow point, the mean
    extravascular PO2 of its subsegment, as upstream reports it), point_efflux (nnv,) oxygen leaving the blood there.
  segment_name (nseg,), segment_po2 (nseg,) mean blood PO2 over the points of each segment, segment_efflux (nseg,)
    oxygen leaving the blood along it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import greens
import netflow
import numpy as np

from greens_fft.problem import GreensProblem
from greens_fft.solver import Solution, solve
from oxygen_field import tissue_mask
from scripts.netflow_to_greens import cut_box
from scripts.oxygen_defaults import INLET_PO2, NERVE_PARAMS

TREE = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
DOMAINS = ("near", "hull", "box")
UM3_TO_CM3 = 1e-12


def build_problem(
    network: netflow.Network,
    flow: netflow.FlowResult,
    params: greens.SoluteParams,
    spacing: float = 50.0,
    margin: float = 100.0,
    domain: str = "near",
    distance: float | None = 150.0,
    inlet_po2: float = INLET_PO2,
    max_length: float = 50.0,
) -> tuple[GreensProblem, np.ndarray, np.ndarray]:
    """Build the Green's problem on the lattice of oxygen_field.solve and the shared near-vessel tissue domain.

    The lattice follows oxygen_field.solve(network, flow, spacing=spacing, margin=margin) exactly: the vessels' bounding
    box (flowing segments with a finite nonzero flow, widened by the largest radius and the margin) is covered with
    ceil(size / spacing) whole cells centered on it, which gives the grid shape and its low corner `origin`. The
    network is then cut to the box [origin, origin + shape * spacing] with the same spacing, so the greens lattice has
    that shape and its cell centers are origin + (index + 0.5) * spacing (up to the float32 rounding of upstream's
    plane coordinates, below 2e-3 um over 25 mm). tests/test_greens_fft_solver.py checks origin, shape and cell
    centers against oxygen_field.solve. The near domain is oxygen_field.tissue_mask itself on that lattice: one
    implementation, one lattice.

    Args:
        network: Geometry of the tree (netflow.Network). flow: its netflow.FlowResult.
        params: Oxygen parameters.
        spacing: Lattice spacing (um), also the largest distance between vessel points.
        margin: Tissue around the vessels (um), as the `margin` of oxygen_field.solve.
        domain: "near", "hull" or "box" (see the module docstring).
        distance: For "near": the largest distance (um) of a tissue point from a vessel wall; ignored otherwise.
        inlet_po2: Blood PO2 at the inflow nodes (mmHg).
        max_length: Largest distance between vessel points (um), independent of the lattice spacing. It was tied to the
            spacing before, which at 100 um put points 80 to 100 um apart on vessels 130 to 260 um wide and made the
            Newton iteration stall at 5 percent of the consumption (4 steps with 50 um, 7 with lumen points kept).

    Returns:
        The GreensProblem; the lattice origin (3,) in the network's coordinates (um); and a bool (nnt,) array that
        is True for the problem's tissue points outside every lumen (the points the statistics use).

    Raises:
        ValueError: If `domain` is not one of "near", "hull", "box", or "near" has no non-negative distance.
    """
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}, not {domain!r}")
    if domain == "near" and (distance is None or distance < 0.0):
        raise ValueError(f"the near domain needs a distance of at least 0 um, not {distance!r}")
    flowing = np.flatnonzero(flow.flowing & np.isfinite(flow.network.q) & (flow.network.q != 0.0))
    start, end = network.cnode[flow.ista[flowing]], network.cnode[flow.iend[flowing]]
    diam = network.diam[flowing].astype(float)
    lo = np.minimum(start, end).min(0) - diam.max() / 2.0 - margin
    hi = np.maximum(start, end).max(0) + diam.max() / 2.0 + margin
    shape = tuple(int(n) for n in np.ceil((hi - lo) / spacing - 1.0e-9))
    origin = lo - (np.array(shape) * spacing - (hi - lo)) / 2.0
    high = origin + np.array(shape) * spacing
    cut, boundary_po2 = cut_box(network, flow, origin, high, spacing, inlet_po2, max_length)
    tissue = None  # the hull of upstream
    if domain == "near":
        tissue = np.argwhere(tissue_mask(start, end, diam, origin, shape, spacing, distance))
    elif domain == "box":
        tissue = np.indices(shape, dtype=np.int32).reshape(3, -1).T
    problem = GreensProblem(cut, boundary_po2, params, greens.Resistance(), tissue)
    # Lumen cells are the cells within reach of distance 0 (center inside the wall) that the mask removes.
    lumen = tissue_mask(start, end, diam, origin, shape, spacing, 0.0, exclude_lumen=False) & ~tissue_mask(
        start, end, diam, origin, shape, spacing, 0.0
    )
    return problem, origin, ~lumen[tuple(problem.tisspoints.T)]


def summarize(
    problem: GreensProblem,
    solution: Solution,
    origin: np.ndarray,
    is_tissue: np.ndarray,
    spacing: float,
) -> tuple[dict, dict]:
    """Statistics over the tissue points and the arrays of the .npz file (see the module docstring).

    Args:
        problem: The solved GreensProblem. solution: Its greens_fft.solver.Solution.
        origin: Lattice origin (3,) in um, from build_problem. is_tissue: bool (nnt,), from build_problem.
        spacing: Lattice spacing (um).

    Returns:
        (summary, arrays): a JSON-ready dict of results and the dict of arrays for np.savez_compressed.
    """
    pt = solution.pt[is_tissue]
    low = problem.lowflow[problem.seg]
    names = np.asarray(problem.names)[problem.seg]
    efflux = solution.qv * UM3_TO_CM3
    per_segment = np.bincount(problem.seg, minlength=len(problem.flowing))
    summary = {
        "status": solution.status,
        "converged": solution.converged,
        "message": solution.message,
        "newton_steps": solution.iterations,
        "gmres_iterations": solution.krylov,
        "solve_seconds": solution.seconds,
        "nnv": len(problem.ax),
        "tissue_points_in_problem": len(problem.tisspoints),
        "tissue_points_in_statistics": int(is_tissue.sum()),
        "g0_mmHg": solution.g0,
        "mass_relative": float((solution.qv.sum() + solution.qt.sum()) / np.abs(solution.qt).sum()),
        "uptake_cm3_O2_per_s": float(-solution.qt.sum() * UM3_TO_CM3),
        "blood_supply_cm3_O2_per_s": float(solution.qv.sum() * UM3_TO_CM3),
        "tissue_po2_mmHg": {
            "mean": float(pt.mean()),
            "median": float(np.median(pt)),
            "p5": float(np.percentile(pt, 5)),
            "min": float(pt.min()),
            "max": float(pt.max()),
            "fraction_below_1": float((pt < 1.0).mean()),
            "fraction_below_10": float((pt < 10.0).mean()),
        },
        "blood_po2_min_mmHg": float(solution.pv[~low].min()),
        "blood_po2_max_mmHg": float(solution.pv[~low].max()),
        "low_flow_points": int(low.sum()),
        "history": [list(map(float, h)) for h in solution.history],
    }
    tissue_po2 = np.full(problem.shape, np.nan, dtype=np.float32)
    keep = problem.tisspoints[is_tissue]
    tissue_po2[tuple(keep.T)] = pt
    arrays = {
        "origin": origin,
        "shape": np.array(problem.shape),
        "spacing": np.float64(spacing),
        "tissue_po2": tissue_po2,
        "point_position": problem.ax + origin,
        "point_segment": names,
        "point_po2": solution.pv,
        "point_efflux": efflux,
        "segment_name": np.asarray(problem.names),
        "segment_po2": np.bincount(problem.seg, solution.pv, minlength=len(per_segment)) / per_segment,
        "segment_efflux": np.bincount(problem.seg, efflux, minlength=len(per_segment)),
    }
    return summary, arrays


def main() -> None:
    """Build the whole-tree problem, solve it and write OUT.json and OUT.npz (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", help="path of the JSON summary; the .npz is written next to it")
    parser.add_argument("--domain", choices=DOMAINS, default="near")
    parser.add_argument("--spacing", type=float, default=50.0, help="lattice spacing (um)")
    parser.add_argument("--factor", type=float, default=1.0, help="factor on the nerve maximum consumption")
    parser.add_argument("--distance", type=float, default=150.0, help="near domain: um from a vessel wall")
    parser.add_argument("--margin", type=float, default=100.0, help="tissue around the vessels (um)")
    parser.add_argument("--max-length", type=float, default=50.0, help="largest distance between vessel points (um)")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--ramp", default="1", help="comma list of consumption fractions, ending with 1")
    args = parser.parse_args()
    ramp = tuple(float(x) for x in args.ramp.split(","))
    started = time.perf_counter()
    full = netflow.Network.from_file(TREE / "Network.dat")
    flow = netflow.simulate(full, netflow.RheolParams.from_file(TREE / "RheolParams.dat"), solver="direct")
    params = dataclasses.replace(
        NERVE_PARAMS,
        errfac=1e-6,
        nmax=400,
        tissparam=(NERVE_PARAMS.tissparam[0] * args.factor, *NERVE_PARAMS.tissparam[1:]),
    )
    problem, origin, is_tissue = build_problem(
        full, flow, params, args.spacing, args.margin, args.domain, args.distance, max_length=args.max_length
    )
    built = time.perf_counter() - started
    print(f"built nnv {len(problem.ax)} nnt {len(problem.tisspoints)} in {built:.0f} s", flush=True)
    solution = solve(problem, tol=1e-3, device=args.device, verbose=True, ramp=ramp)
    summary, arrays = summarize(problem, solution, origin, is_tissue, args.spacing)
    summary |= {
        "domain": args.domain,
        "mask": (
            f"lattice points within {args.distance:g} um of a vessel wall (distance to the finite segment axis minus "
            "the radius) and outside every lumen (centre closer to an axis than its radius): oxygen_field.tissue_mask"
            if args.domain == "near"
            else "none; statistics leave out lattice points inside a lumen"
        ),
        "distance_um": args.distance if args.domain == "near" else None,
        "margin_um": args.margin,
        "max_vessel_point_spacing_um": args.max_length,
        "spacing_um": args.spacing,
        "lattice_origin_um": origin.tolist(),
        "lattice_shape": list(problem.shape),
        "consumption_factor": args.factor,
        "inlet_po2_mmHg": INLET_PO2,
        "ramp": list(ramp),
        "device": args.device,
        "tolerance": 1e-3,
        "params": dataclasses.asdict(params),
        "resistance": "greens.Resistance() default table",
        "build_seconds": built,
        "total_seconds": time.perf_counter() - started,
    }
    try:
        import resource

        summary["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB on Linux
    except ImportError:
        import psutil

        summary["peak_rss_gb"] = psutil.Process().memory_info().peak_wset / 2**30  # Windows
    if args.device == "gpu":
        import cupy

        summary["gpu_pool_gb"] = cupy.get_default_memory_pool().total_bytes() / 2**30
    out = Path(args.out)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
