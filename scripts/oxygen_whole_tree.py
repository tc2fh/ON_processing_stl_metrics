"""Command-line runner and comparison tool of the grid oxygen solver (`oxygen_field.solve`) on a whole NetFlow tree.

Run:      python -m scripts.oxygen_whole_tree OUT.npz [--tree DIR] [--spacing 50] [--capillary] [options]
Compare:  python -m scripts.oxygen_whole_tree --compare A.npz B.npz

A run solves the flow of the tree folder (Network.dat and RheolParams.dat), then the oxygen field, and writes
  OUT.npz  compressed arrays: every ndarray field of the `FieldResult` (`po2` as float32, `lumen`, `tissue`,
           `territory` and the tip arrays when capillaries are on, origin, every piece and segment array), `spacing`,
           and per segment of the input network `segment_diameter` (um) and `segment_flow` (|q|, nl/min, NaN for
           segments that do not flow);
  OUT.json every option and parameter used, the box of the grid (low and high corner, um), the solver outcome and
           the statistics of the consuming cells.
Units: po2 and tensions mmHg, lengths um, volumes mm3, oxygen rates cm3 O2/s, flows nl/min. `extraction` is the
fraction of the inflowing oxygen that does not leave with the venous blood, (inflow - venous_outflow) / inflow.
Tissue statistics cover the consuming cells (`tissue`); the volume is the cell count times the cell volume (cells next
to thin vessels count whole). With capillaries they are also given for `territory` cells and `band` cells outside
every territory. `load` returns the arrays and the JSON summary for the viewer and for comparisons.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import netflow
import numpy as np

from oxygen_field import solve
from scripts.oxygen_defaults import CAPILLARY_PARAMS, INLET_PO2, NERVE_PARAMS

TREE = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
# Capillary options that override single CapillaryParams fields (given only with --capillary).
CAPILLARY_OPTIONS = ("perfusion", "length_density", "shape", "sizing")
# Summary entries that `compare` prints side by side.
TOTALS = (
    "converged", "iterations", "uptake", "capillary_uptake", "consumption", "mass_balance_error", "inflow",
    "outflow", "venous_outflow", "extraction",
)  # fmt: skip


def tissue_stats(po2: np.ndarray, mask: np.ndarray, spacing: float) -> dict:
    """Statistics of the oxygen tension over the cells selected by a mask.

    Args:
        po2: Tissue tension (mmHg), float32 array.
        mask: Boolean array of the same shape, the cells to count.
        spacing: Cell size (um).

    Returns:
        Dict with count, volume_mm3, mean, median, p5 (5th percentile), fraction_below_1 and fraction_below_10
        (fractions of the selected cells below 1 and 10 mmHg); the tension entries are None for no cell.
    """
    values = po2[mask]
    stats = {"count": int(values.size), "volume_mm3": values.size * (spacing * 1e-3) ** 3}
    if values.size == 0:
        return stats | dict.fromkeys(("mean", "median", "p5", "fraction_below_1", "fraction_below_10"))
    p5, median = np.percentile(values, [5, 50])
    return stats | {
        "mean": float(values.mean(dtype=np.float64)),
        "median": float(median),
        "p5": float(p5),
        "fraction_below_1": float((values < 1.0).mean()),
        "fraction_below_10": float((values < 10.0).mean()),
    }


def run(args: argparse.Namespace) -> dict:
    """Solve the flow and the oxygen field of a tree folder and write OUT.npz and OUT.json.

    Args:
        args: Parsed options (see `main`): out (must end in .npz; its folder is created), tree, spacing, margin,
            box_like, tissue_distance, device, float32, inlet_po2, m0, km, capillary, perfusion, length_density,
            shape, sizing.

    Returns:
        The JSON summary that was written.
    """
    out = Path(args.out)
    if out.suffix != ".npz":
        raise ValueError(f"the output path must end in .npz, not {str(out)!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tree = Path(args.tree)
    network = netflow.Network.from_file(tree / "Network.dat")
    flow = netflow.simulate(network, netflow.RheolParams.from_file(tree / "RheolParams.dat"), solver="direct")
    flow_seconds = time.perf_counter() - started
    m0, km, third = NERVE_PARAMS.tissparam
    params = dataclasses.replace(
        NERVE_PARAMS, tissparam=(m0 if args.m0 is None else args.m0, km if args.km is None else args.km, third)
    )
    overrides = {k: v for k in CAPILLARY_OPTIONS if (v := getattr(args, k)) is not None}
    capillary = dataclasses.replace(CAPILLARY_PARAMS, **overrides) if args.capillary else None
    box = None
    if args.box_like is not None:
        like = Path(args.box_like).with_suffix(".npz")
        with np.load(like) as file:
            low, cell = file["origin"], float(file["spacing"])
        shape = json.loads(like.with_suffix(".json").read_text(encoding="utf-8"))["grid_shape"]
        box = (low, low + np.array(shape) * cell)
    result = solve(
        network, flow, params, spacing=args.spacing, inlet_po2=args.inlet_po2, margin=args.margin, box=box,
        tissue_distance=args.tissue_distance, device=args.device, capillary=capillary,
        multigrid={"dtype": np.float32} if args.float32 else None,
    )  # fmt: skip

    arrays = {f.name: v for f in dataclasses.fields(result) if isinstance(v := getattr(result, f.name), np.ndarray)}
    arrays["po2"] = arrays["po2"].astype(np.float32)
    flowing = np.isfinite(flow.network.q) & flow.flowing
    arrays["segment_diameter"] = network.diam.astype(float)
    arrays["segment_flow"] = np.where(flowing, np.abs(flow.network.q), np.nan)
    np.savez_compressed(out, spacing=np.float64(result.spacing), **arrays)

    stats = {"all": tissue_stats(arrays["po2"], result.tissue, result.spacing)}
    if capillary is not None:
        in_territory = result.territory >= 0
        stats["territory"] = tissue_stats(arrays["po2"], result.tissue & in_territory, result.spacing)
        stats["band"] = tissue_stats(arrays["po2"], result.tissue & ~in_territory, result.spacing)
    high = result.origin + np.array(result.po2.shape) * result.spacing
    summary = {
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "solute_params": dataclasses.asdict(params),
        "capillary_params": None if capillary is None else dataclasses.asdict(capillary),
        "converged": result.converged,
        "iterations": result.iterations,
        "linear_iterations": result.linear_iterations,
        "timings": {"flow": flow_seconds, **result.timings, "wall": time.perf_counter() - started},
        "gpu_memory": result.gpu_memory,
        "grid_shape": list(result.po2.shape),
        "box": {"low": result.origin.tolist(), "high": high.tolist()},
        "uptake": result.uptake,
        "capillary_uptake": result.capillary_uptake,
        "consumption": result.consumption,
        "mass_balance_error": result.mass_balance_error,
        "inflow": result.inflow,
        "outflow": result.outflow,
        "venous_outflow": result.venous_outflow,
        "extraction": (result.inflow - result.venous_outflow) / result.inflow,
        "junction_source": result.junction_source,
        "clamped": result.clamped,
        "overshoot": result.overshoot,
        "warnings": result.warnings,
        "tissue": stats,
    }
    text = json.dumps(summary, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist())
    out.with_suffix(".json").write_text(text, encoding="utf-8")
    return summary


def load(path: str | Path) -> dict:
    """Load a saved run: all arrays of OUT.npz plus the summary of the OUT.json next to it.

    Args:
        path: OUT.npz (or OUT, the suffix is set).

    Returns:
        Dict of the saved arrays by name (`spacing` as a float) with the JSON summary under the key "summary".
    """
    path = Path(path).with_suffix(".npz")
    with np.load(path) as file:
        data = {name: file[name] for name in file.files}
    data["spacing"] = float(data["spacing"])
    data["summary"] = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return data


def _difference(a: np.ndarray, b: np.ndarray) -> dict:
    """Statistics of b - a over the cells where both are finite.

    Args:
        a: Reference values (mmHg), with NaN where a cell does not count.
        b: Values (mmHg) of the same shape.

    Returns:
        Dict with count, mean_abs, rms, max_abs and mean_signed (b - a).
    """
    d = (b.astype(np.float64) - a)[np.isfinite(a) & np.isfinite(b)]
    return {
        "count": int(d.size),
        "mean_abs": float(np.abs(d).mean()), "rms": float(np.sqrt((d * d).mean())),
        "max_abs": float(np.abs(d).max()), "mean_signed": float(d.mean()),
    }  # fmt: skip


def compare(path_a: str | Path, path_b: str | Path) -> dict:
    """Compare two saved runs of the same tree (B against A), print a short table and return the numbers.

    Args:
        path_a: OUT.npz of run A (the coarse or reference run).
        path_b: OUT.npz of run B.

    Returns:
        Dict with "segments" (flow-weighted mean absolute blood tension difference |B - A| in mmHg, the worst segment
        with its index, diameter in um, flow in nl/min and difference), "totals" and "tissue" (side-by-side values
        {name: (A, B)}; tissue statistics are keyed "all", and "territory" and "band" when both runs have
        capillaries), and "cells": None when the grids differ, else {"kind": "same" or "blocks", ...} with the
        statistics of B - A on the common consuming cells; for "blocks" (B exactly twice as fine as A, same box) the
        mean of the 8 fine cells of each coarse cell, over the coarse cells where all 8 children consume.
    """
    a, b = load(path_a), load(path_b)
    valid = np.isfinite(a["segment_po2"]) & np.isfinite(b["segment_po2"])
    delta = np.where(valid, b["segment_po2"] - a["segment_po2"], np.nan)
    weight = np.where(valid, a["segment_flow"], 0.0)
    worst = int(np.nanargmax(np.abs(delta)))
    result = {
        "segments": {
            "count": int(valid.sum()),
            "flow_weighted_mean_abs": float((weight * np.abs(np.nan_to_num(delta))).sum() / weight.sum()),
            "worst_segment": worst, "worst_diameter": float(a["segment_diameter"][worst]),
            "worst_flow": float(a["segment_flow"][worst]), "worst_difference": float(delta[worst]),
        },
        "totals": {k: (a["summary"][k], b["summary"][k]) for k in TOTALS},
        "tissue": {},
        "cells": None,
    }  # fmt: skip
    for group, stats_a in a["summary"]["tissue"].items():
        if group in b["summary"]["tissue"]:
            stats_b = b["summary"]["tissue"][group]
            result["tissue"][group] = {k: (stats_a[k], stats_b[k]) for k in stats_a}

    shape_a, shape_b = a["po2"].shape, b["po2"].shape
    if shape_a == shape_b and np.allclose(a["origin"], b["origin"]) and a["spacing"] == b["spacing"]:
        kind, fine = "same", np.where(b["tissue"], b["po2"], np.nan)
        coarse = np.where(a["tissue"], a["po2"], np.nan)
    elif (
        shape_b == tuple(2 * n for n in shape_a) and np.isclose(b["spacing"] * 2, a["spacing"])
        and np.allclose(a["origin"], b["origin"], atol=1e-6 * a["spacing"])
    ):  # fmt: skip
        kind = "blocks"
        nx, ny, nz = shape_a
        children = (nx, 2, ny, 2, nz, 2)
        fine = np.where(b["tissue"], b["po2"], np.nan).reshape(children).mean(axis=(1, 3, 5), dtype=np.float64)
        coarse = np.where(a["tissue"], a["po2"], np.nan)
    else:
        kind = None
    if kind is not None:
        result["cells"] = {"kind": kind} | _difference(coarse, fine)

    print(f"A {path_a}\nB {path_b}")
    s = result["segments"]
    print(
        f"blood tension B - A over {s['count']} segments: flow-weighted mean |diff| {s['flow_weighted_mean_abs']:.4g} "
        f"mmHg, worst {s['worst_difference']:+.4g} mmHg (segment {s['worst_segment']}, diameter "
        f"{s['worst_diameter']:.3g} um, flow {s['worst_flow']:.3g} nl/min)"
    )
    print(f"{'total':<22}{'A':>14}{'B':>14}")
    for name, (x, y) in result["totals"].items():
        print(f"{name:<22}{x:>14.6g}{y:>14.6g}")
    for group, stats in result["tissue"].items():
        print(f"tissue, {group} cells")
        for name, (x, y) in stats.items():
            print(f"  {name:<20}" + "".join(f"{'none' if v is None else format(v, '.6g'):>14}" for v in (x, y)))
    c = result["cells"]
    if c is None:
        print("cells: the grids differ (not the same shape, nor B twice as fine as A), no cell comparison")
    else:
        print(
            f"cells B - A ({c['kind']}, {c['count']} common consuming cells): mean |diff| {c['mean_abs']:.4g}, rms "
            f"{c['rms']:.4g}, max |diff| {c['max_abs']:.4g}, mean {c['mean_signed']:+.4g} mmHg"
        )
    return result


def main(argv: list[str] | None = None) -> dict:
    """Parse the command line and run a solve or a comparison.

    Args:
        argv: Arguments (default: sys.argv[1:]).

    Returns:
        The run summary or the comparison dict.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?", type=Path, help="OUT.npz to write (OUT.json is written next to it)")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two saved runs instead of solving")
    parser.add_argument("--tree", type=Path, default=TREE, help="folder with Network.dat and RheolParams.dat")
    parser.add_argument("--spacing", type=float, default=50.0, help="cell size (um)")
    parser.add_argument(
        "--margin", type=float, default=100.0, help="tissue around the vessels (um); ignored with --box-like"
    )
    parser.add_argument(
        "--box-like", type=Path, metavar="A.npz",
        help="solve on exactly the box of the saved run A (its origin to origin + shape * spacing), e.g. a run at "
        "half the spacing then has exactly twice the cells per axis and `--compare` reports block means; --margin "
        "is ignored",
    )  # fmt: skip
    parser.add_argument(
        "--tissue-distance", default="150", help="um from a vessel wall within which cells consume, or none"
    )
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--float32", action="store_true", help="float32 multigrid preconditioner")
    parser.add_argument("--inlet-po2", type=float, default=INLET_PO2, help="inlet blood tension (mmHg)")
    parser.add_argument("--m0", type=float, help="maximum consumption (cm3 O2/cm3/s), default NERVE_PARAMS")
    parser.add_argument("--km", type=float, help="Michaelis constant (mmHg), default NERVE_PARAMS")
    parser.add_argument("--capillary", action="store_true", help="lumped capillary territories (CAPILLARY_PARAMS)")
    parser.add_argument("--perfusion", type=float, help="capillary: perfusion (ml/100 ml/min)")
    parser.add_argument("--length-density", type=float, help="capillary: length density (mm/mm3)")
    parser.add_argument("--shape", choices=("grown", "balls"), help="capillary: territory shape")
    parser.add_argument("--sizing", choices=("perfusion", "anatomy"), help="capillary: territory sizing")
    args = parser.parse_args(argv)
    if (args.out is None) == (args.compare is None):
        parser.error("give either OUT.npz to solve or --compare A.npz B.npz")
    if args.compare:
        return compare(*args.compare)
    if not args.capillary and any(getattr(args, k) is not None for k in CAPILLARY_OPTIONS):
        parser.error("--perfusion, --length-density, --shape and --sizing need --capillary")
    try:
        args.tissue_distance = None if args.tissue_distance.lower() == "none" else float(args.tissue_distance)
    except ValueError:
        parser.error("--tissue-distance must be a number or none")
    summary = run(args)
    print(f"wrote {args.out} and {args.out.with_suffix('.json')}: converged {summary['converged']}")
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
