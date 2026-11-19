"""Solver process of the napari viewer: run one pickled job and pickle the outcome (imports no GUI code).

Usage: python -m scripts.solver_worker JOB RESULT. JOB holds a pickled (kind, arguments) tuple:
  "netflow": (network, params, solver) -> netflow.FlowResult.
  "oxygen": (network, flow result, low xyz, high xyz, spacing, inlet PO2, SoluteParams, device) -> (cut network,
    boundary PO2, greens.OxygenResult, grid cells inside vessel lumens, solve seconds): the cut and the Green's
    function solve of that box.
  "whole_tree": a list of command line arguments [OUT.npz, options...] of scripts.oxygen_whole_tree -> OUT.npz as a
    string: the grid solver on the whole tree, run by that module's own `main` (same option parsing and checks as
    its command line); a run that did not converge still counts as delivered, its files are written and flagged.
RESULT is written atomically and holds (True, outcome), or (False, (tooltip, message)) if the job raised: the message
is the exception text on one line, the tooltip the exception type name and, if the exception carries one (greens
attaches the solver log), the last lines of that log.
"""

import contextlib
import io
import os
import pickle
import sys
import time

import netflow
import numpy as np

LOG_LINES = 20  # lines of a solver log that an error report carries
MAX_LENGTH = 50.0  # um, the largest distance between solver points along a vessel (greens maxl)


def lumen_mask(network: netflow.Network, axes: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Find the grid cell centers that lie inside a vessel lumen.

    The line-source model gives no meaningful tissue PO2 there (it exceeds the blood value), and vessels wider
    than the grid spacing contain grid points. A point is inside when its distance to a segment axis is below
    the segment radius.

    Args:
        network: Cut network (xyz um, same origin as the grid).
        axes: Sorted cell center coordinates (um) along x, y and z.

    Returns:
        Boolean array of shape (len(x), len(y), len(z)), True inside a lumen.
    """
    index = {int(name): i for i, name in enumerate(network.nodname)}
    start = network.cnode[[index[int(n)] for n in network.segnodname[:, 0]]]
    end = network.cnode[[index[int(n)] for n in network.segnodname[:, 1]]]
    inside = np.zeros([len(axis) for axis in axes], dtype=bool)
    for a, b, radius in zip(start, end, network.diam / 2, strict=True):
        picked = [
            np.arange(
                np.searchsorted(axis, min(a[k], b[k]) - radius, side="left"),
                np.searchsorted(axis, max(a[k], b[k]) + radius, side="right"),
            )
            for k, axis in enumerate(axes)
        ]
        if not all(len(p) for p in picked):
            continue
        points = np.stack(np.meshgrid(*[axis[p] for axis, p in zip(axes, picked, strict=True)], indexing="ij"), axis=-1)
        along = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        distance = np.linalg.norm(points - (a + along[..., None] * (b - a)), axis=-1)
        inside[np.ix_(*picked)] |= distance < radius
    return inside


def whole_tree(argv: list[str]) -> str:
    """Run scripts.oxygen_whole_tree on a command line and report its output file.

    Args:
        argv: Command line arguments without the program name; the first one is OUT.npz.

    Returns:
        The path OUT.npz (written together with OUT.json, also when the solve did not converge: exit code 1).

    Raises:
        ValueError: With the runner's one-line message when it rejects the options or the input files (exit code 2).
    """
    # imported here: it imports the GPU solver, which only this job kind needs
    from scripts.oxygen_whole_tree import main as runner

    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            runner(argv)
    except SystemExit as stop:
        if stop.code != 1:
            lines = [line for line in errors.getvalue().splitlines() if line.strip()]
            # argparse prefixes the program name, and the runner quotes paths with repr (doubled backslashes)
            message = lines[-1].split("error: ", 1)[-1].replace("\\\\", "\\") if lines else ""
            raise ValueError(message or f"the runner exited with code {stop.code}") from None
    return argv[0]


def main() -> None:
    """Run the job named by the first command line argument and write the outcome to the second.

    Returns:
        None.
    """
    job, result = sys.argv[1:3]
    with open(job, "rb") as file:
        kind, arguments = pickle.load(file)  # a file the viewer wrote itself into its own temp folder
    try:
        if kind == "netflow":
            network, params, solver = arguments
            outcome = netflow.simulate(network, params, solver=solver)
        elif kind == "whole_tree":
            outcome = whole_tree(arguments)
        else:
            import greens

            from scripts.netflow_to_greens import cut_box

            network, flow, low, high, spacing, inlet_po2, solute, device = arguments
            cut, boundary_po2 = cut_box(network, flow, low, high, spacing, inlet_po2, max_length=MAX_LENGTH)
            started = time.perf_counter()
            solved = greens.simulate(cut, boundary_po2, solute, device=device)
            seconds = time.perf_counter() - started
            outcome = (cut, boundary_po2, solved, lumen_mask(cut, (solved.axt, solved.ayt, solved.azt)), seconds)
        message = (True, outcome)
    except Exception as error:  # noqa: BLE001 - any failure must reach the viewer
        log = getattr(error, "log", "").strip().splitlines()[-LOG_LINES:]
        one_line = "; ".join(line.strip() for line in str(error).splitlines() if line.strip())
        message = (False, ("\n".join([type(error).__name__, *log]), one_line))
    with open(f"{result}.part", "wb") as file:
        pickle.dump(message, file)
    os.replace(f"{result}.part", result)


if __name__ == "__main__":
    main()
