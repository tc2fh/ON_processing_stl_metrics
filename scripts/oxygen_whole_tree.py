"""Command-line runner and comparison tool of the grid oxygen solver (`oxygen_field.solve`) on a whole NetFlow tree.

Run:      python -m scripts.oxygen_whole_tree OUT.npz [--tree DIR] [--spacing 50] [--capillary] [options]
Compare:  python -m scripts.oxygen_whole_tree --compare A.npz B.npz
Fixed territories: add --territories-from REFERENCE.npz (needs --capillary): every tip uses the territory cells and the
          exchange conductance of the same node in the reference run (a saved run with --capillary and the shape
          "grown"), only its flow, hematocrit and entering tension are the run's own, so runs with different flows
          (another inlet pressure, regulated diameters) can be compared; the grid is the reference's grid (as with
          --box-like) and the slow territory building is skipped. The conductance is `tip_conductance` of the
          reference where it is stored and else recomputed from the reference's .json (k_L rho_L V_i); the
          capillary parameters and the shape are the reference's, so --perfusion, --length-density, --shape and
          --sizing are refused; a run made with --territories-from cannot be a reference (use its own reference).
          Tips are matched by node and, where the reference stored `tip_position`, checked by position.
          OUT.json records "territories_from": the file, its SHA-256, which conductance was used, and the cells of
          the reference's territories that are tissue in this run ("cells") and those that are not ("not_tissue");
          "tissue.territory" is taken over the former (the cells of closed tips count, the dropped ones do not).
Advected: add --advected (needs --capillary): the capillary blood flows from cell to cell (oxygen_field/advection.py)
Regions:  add --regions nerve_regions.npz [--sheath-scale 0.1] [--gap-scale 1]
          [--territory-block nerve|sheath] (file of scripts/nerve_regions.py)

A run solves the flow of the tree folder (Network.dat and RheolParams.dat), then the oxygen field, and writes
  OUT.npz  compressed arrays: every ndarray field of the `FieldResult` (`po2` as float32, `lumen`, `tissue`,
           origin, every piece and segment array, and with capillaries `territory`, `capillary_source` and the tip
           arrays), `spacing`, and per segment of the input network `segment_diameter` (um) and `segment_flow`
           (|q|, nl/min, NaN for segments that do not flow);
  OUT.json every option and parameter used, the box of the grid (low and high corner, um), the solver outcome and
           the statistics of the consuming cells (strict JSON: NaN and infinity are written as null).
With --regions the cells of the nerve consume at their region's multiple of the nerve rate (core 1, gap --gap-scale,
sheath --sheath-scale; the surroundings keep the band and territory rule), capillary territories never claim a gap or
core cell (--territory-block sheath: nor a sheath cell), the box is the union of the usual box and the bounding
box of the labelled nerve (unless --box-like is
given), OUT.npz holds `regions` (uint8 label per cell: 3 core, 2 gap, 1 sheath, 0 surroundings) and OUT.json holds
  "regions_source": the label file, its SHA-256, the SHA-256 of the three masks it was built from, the extent of the
                    nerve and whether the box was widened;
  "regions": per region the tension statistics (as for "tissue"; the surroundings over their consuming cells, the
             nerve regions over all their non-lumen cells), `scale`, `consumption` (cm3 O2/s) and `demand` (scale
             times the nerve rate times the volume) with `fraction_of_demand`; for the core `depth` (mean PO2 in bins
             of one cell of depth below the core surface) and `depth_below_1`; and `nerve_inflow` (exact diffusive
             inflow into gap + core and into sheath + gap + core from the face fluxes, see `region_statistics`).
The box of a run with --regions also holds the labelled nerve padded by --margin.
With --advected OUT.npz also holds `capillary_po2` (tension of the capillary blood leaving each territory cell, NaN
elsewhere) and OUT.json holds "capillary_blood": its statistics (as for "tissue") over its finite cells, and
"capillary_flow": the quality of the capillary flow solve (`FieldResult.capillary_flow`).
The "tissue", "territory" and "band" statistics keep their meaning without regions: consuming cells outside the nerve
(label 0), so a run with regions compares with one without.
Units: po2 and tensions mmHg, lengths um, volumes mm3, oxygen rates cm3 O2/s, flows nl/min. `extraction` is the
fraction of the inflowing oxygen that does not leave with the venous blood, (inflow - venous_outflow) / inflow.
Tissue statistics cover the consuming cells (`tissue`); the volume is the cell count times the cell volume (cells next
to thin vessels count whole). With capillaries they are also given for `territory` cells and `band` cells outside
every territory. Without --regions all of these include the cells inside the nerve; with --regions they cover only
the consuming cells outside the nerve (label 0), the nerve itself is in "regions".
`load` returns the arrays and the JSON summary for the viewer and for comparisons.
A run that did not converge prints NOT CONVERGED and exits with code 1 after writing its files; bad options and
unusable input files are reported as one-line errors (exit code 2).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import netflow
import numpy as np
from greens import Resistance
from scipy import ndimage

from oxygen_field import (
    CapillaryParams,
    FieldResult,
    ReferenceTerritories,
    region_extent,
    region_labels,
    solve,
    solve_grid,
)
from oxygen_field.physics import DIFF_TO_UNIT, UNIT_TO_CM3_PER_S
from scripts.oxygen_defaults import (
    CAPILLARY_PARAMS,
    CORE_SCALE,
    GAP_SCALE,
    INLET_PO2,
    NERVE_PARAMS,
    SHEATH_SCALE,
)

TREE = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
# Capillary options that override single CapillaryParams fields (given only with --capillary).
CAPILLARY_OPTIONS = ("perfusion", "length_density", "shape", "sizing")
REGIONS = ("surroundings", "sheath", "gap", "core")  # names of the labels 0 to 3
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


def region_statistics(
    result: FieldResult,
    labels: np.ndarray,
    scales: np.ndarray,
    m0: float,
    d_alpha: float,
    rim: np.ndarray | None = None,
) -> dict:
    """Per-region statistics of a solve with nerve regions (see the module docstring).

    Args:
        result: The FieldResult (po2, lumen, tissue, cell_consumption, capillary_source, spacing).
        labels: Region label of every cell (uint8, shape of po2).
        scales: Consumption multiple of the labels 0 to 3 (the surroundings entry is ignored), shape (4,).
        m0: Maximum consumption of the nerve rate (cm3 O2/cm3/s).
        d_alpha: Tissue D alpha (U / (um mmHg), the solver's unit; `params.diff * DIFF_TO_UNIT`).
        rim: Optional bool array of the grid shape, True where the outline is unreliable (`rim_excluded` of the label
            file resampled to the grid); it adds the core entries described below.

    Returns:
        Dict by region name with the `tissue_stats` entries, scale, consumption (cm3 O2/s), demand, fraction_of_demand;
        the core also `depth` (list of {depth_um, count, mean} per bin of one cell: bin k holds the core cells whose
        centre is [k + 0.5, k + 1.5) cells from the centre of the nearest cell that is not core, i.e. the depth below
        the surface they share with gap, sheath or surroundings; the grid faces are not a surface) and `depth_below_1`
        (um: first bin whose mean PO2 is below 1 mmHg, interpolated linearly between bin centres; 0.0 means the first
        bin, centre h / 2, is already below 1 mmHg; None if no bin is). With `rim` the core has the same two entries
        again as `depth_reliable` and `depth_below_1_reliable`, over only the core cells
        whose nearest non-core cell (their nearest surface point) is not flagged, and `surface_excluded_fraction`:
        the fraction of the surface-layer core cells (bin 0) whose nearest non-core cell is flagged. `nerve_inflow`
        has the entries "gap_core" and "sheath_gap_core" (cm3 O2/s): `consumption` of the union, `inflow` the exact
        net diffusive inflow, the sum over
        the cell faces between a cell of the union and a cell outside it, both not lumen, of D alpha h (P_outside -
        P_inside) in the solver's face operator (a negative value is a net outflow; box faces carry no flux),
        `supplied_inside` = consumption - inflow (what vessels and capillaries give to the cells of the union, wall
        exchange of vessels attributed to cells as the solver does), `capillary` the capillary source in the union and
        `vessels` = supplied_inside - capillary.
    """
    h, po2 = result.spacing, result.po2.astype(np.float32)
    cell_cm3 = (h * 1e-4) ** 3
    out = {}
    for code, name in enumerate(REGIONS):
        mask = (labels == code) & (result.tissue if code == 0 else ~result.lumen)
        demand = (1.0 if code == 0 else scales[code]) * m0 * int(mask.sum()) * cell_cm3
        consumed = float(result.cell_consumption[labels == code].sum())
        out[name] = tissue_stats(po2, mask, h) | {
            "scale": None if code == 0 else float(scales[code]),
            "consumption": consumed,
            "demand": demand,
            "fraction_of_demand": consumed / demand if demand > 0 else None,
        }
    core = labels == 3
    if core.any():
        near = tuple(slice(max(int(a.min()) - 1, 0), int(a.max()) + 2) for a in np.nonzero(core))  # inside the grid
        edge, nearest = ndimage.distance_transform_edt(core[near], return_indices=True)  # array border: no surface
        depth = np.floor(edge[core[near]] - 0.5).astype(int)
        value = po2[near][core[near]]
        keep = [("", np.ones(len(depth), bool))]  # the variants: all core cells, then those with an unexcluded surface
        if rim is not None:
            excluded = rim[near][tuple(nearest[:, core[near]])]  # flag of the non-core cell nearest to each core cell
            keep.append(("_reliable", ~excluded))
            surface = depth == 0
            out["core"]["surface_excluded_fraction"] = float(excluded[surface].mean()) if surface.any() else None
        for suffix, use in keep:
            ok = np.isfinite(value) & use
            count = np.bincount(depth[ok], minlength=int(depth.max()) + 1)
            mean = np.bincount(depth[ok], weights=value[ok], minlength=len(count)) / np.maximum(count, 1)
            centre = (np.arange(len(count)) + 0.5) * h
            below = np.flatnonzero((mean < 1.0) & (count > 0))
            k = int(below[0]) if len(below) else None
            out["core"]["depth" + suffix] = [
                {"depth_um": float(c), "count": int(n), "mean": float(m)}
                for c, n, m in zip(centre, count, mean, strict=True)
            ]
            out["core"]["depth_below_1" + suffix] = (
                None if k is None else 0.0 if k == 0
                else float(centre[k - 1] + (centre[k] - centre[k - 1]) * (mean[k - 1] - 1.0) / (mean[k - 1] - mean[k]))
            )  # fmt: skip
    p, active = np.where(result.lumen, 0.0, result.po2), ~result.lumen
    out["nerve_inflow"] = {}
    for name, codes in (("gap_core", (2, 3)), ("sheath_gap_core", (1, 2, 3))):
        union, inflow = np.isin(labels, codes), 0.0
        for axis in range(3):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            both, step = active[lo] & active[hi], p[hi] - p[lo]  # step > 0: the low cell gains from the high cell
            inflow += float((step * (both & union[lo] & ~union[hi])).sum())
            inflow -= float((step * (both & union[hi] & ~union[lo])).sum())
        inflow *= d_alpha * h * UNIT_TO_CM3_PER_S
        consumed = float(result.cell_consumption[union].sum())
        capillary = 0.0 if result.capillary_source is None else float(result.capillary_source[union].sum())
        out["nerve_inflow"][name] = {
            "consumption": consumed, "inflow": inflow, "supplied_inside": consumed - inflow,
            "capillary": capillary, "vessels": consumed - inflow - capillary,
        }  # fmt: skip
    return out


def _strict(value: object) -> object:
    """Convert a nested value to strict JSON types.

    Args:
        value: Dict, list, tuple, Path, NumPy array or scalar, or a plain value.

    Returns:
        The same structure of plain Python values, with NaN and infinity replaced by None and paths by strings.
    """
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(v) for v in value]
    if isinstance(value, np.ndarray):
        return _strict(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def load_reference(path: str | Path) -> tuple[ReferenceTerritories, CapillaryParams, dict]:
    """Read the territories of a saved run for --territories-from.

    The conductance G_i of every tip is `tip_conductance` of the file when it has it (runs made after 2026-12-14);
    otherwise it is recomputed as k_L rho_L V_i from the capillary and solute parameters in the run's .json (the
    default wall resistance table, as every run of this runner uses), 0 for a tip that holds no cell. Only the arrays
    that are needed are read.

    Args:
        path: OUT.npz of the reference run (its .json must be next to it).

    Returns:
        (the ReferenceTerritories, the reference's CapillaryParams, {"file": absolute path, "sha256": of the .npz,
        "conductance": "stored" or "recomputed", "options": the reference's
        --tissue-distance and --regions}).

    Raises:
        ValueError: If a file is missing, the .json lacks usable capillary or solute parameters, the run had no
            capillaries, the shape "balls" (overlapping territories), or was itself made with --territories-from.
    """
    path = Path(path).with_suffix(".npz")
    if not (path.is_file() and path.with_suffix(".json").is_file()):
        raise ValueError(f"--territories-from needs the saved run {str(path)!r} and its .json next to it")
    summary = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if summary.get("territories_from") is not None:
        raise ValueError(
            f"--territories-from: the run {str(path)!r} was itself made with --territories-from (its closed tips "
            f"are not in its territories): use its reference {summary['territories_from']['file']!r} instead"
        )
    if summary.get("capillary_params") is None:
        raise ValueError(f"--territories-from: the run {str(path)!r} has no capillaries")
    try:
        params = CapillaryParams(**summary["capillary_params"])
        diff = summary["solute_params"]["diff"]
    except (KeyError, TypeError) as err:
        raise ValueError(f"--territories-from: the .json of {str(path)!r} has no usable parameters ({err!r})") from err
    if params.shape != "grown":
        raise ValueError(f"--territories-from: the territories of {str(path)!r} overlap (shape 'balls')")
    names = ("territory", "tip_node", "tip_volume", "tip_cells", "origin", "spacing", "tip_conductance", "tip_position")
    with np.load(path) as file:
        data = {name: file[name] for name in names if name in file.files}
    missing = {"territory", "tip_node", "tip_volume", "tip_cells", "origin", "spacing"} - data.keys()
    if missing:
        raise ValueError(f"--territories-from: {str(path)!r} lacks {sorted(missing)} (not a run with capillaries)")
    if "tip_conductance" in data:
        conductance, how = data["tip_conductance"], "stored"
    else:
        k_l = params.conductance(Resistance(), diff * DIFF_TO_UNIT)
        conductance = np.where(data["tip_cells"] > 0, k_l * params.length_density * 1.0e-6 * data["tip_volume"], 0.0)
        how = "recomputed"
    reference = ReferenceTerritories(
        data["tip_node"], data["territory"], conductance, data["tip_volume"], data["tip_cells"], data["origin"],
        float(data["spacing"]), data.get("tip_position"),
    )  # fmt: skip
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    options = {key: summary.get("options", {}).get(key) for key in ("tissue_distance", "regions")}
    return reference, params, {"file": path.resolve(), "sha256": sha256, "conductance": how, "options": options}


def run(args: argparse.Namespace) -> dict:
    """Solve the flow and the oxygen field of a tree folder and write OUT.npz and OUT.json.

    Args:
        args: Parsed options (see `main`): out (must end in .npz; its folder is created), tree, spacing, margin,
            box_like, tissue_distance (number or None), device, float32, inlet_po2, m0, km, capillary, perfusion,
            length_density, shape, sizing, advected, regions (file or None), sheath_scale, gap_scale,
            territories_from (file or None).

    Returns:
        The JSON summary that was written.

    Raises:
        ValueError: For an output path that does not end in .npz, a spacing that is not positive, a negative or
            non-finite margin or tissue distance, a tree folder without its two files, a missing --box-like run, or a
            spacing that does not divide the --box-like box into whole cells, a --territories-from run that cannot be
            used (`load_reference`), is the output file, or whose grid is not the grid of this run or whose tips do
            not match the tree's.
    """
    out, tree = Path(args.out), Path(args.tree)
    if out.suffix != ".npz":
        raise ValueError(f"the output path must end in .npz, not {str(out)!r}")
    if not (math.isfinite(args.spacing) and args.spacing > 0):
        raise ValueError(f"--spacing must be a positive number, not {args.spacing!r}")
    if not (math.isfinite(args.margin) and args.margin >= 0):
        raise ValueError(f"--margin must not be negative, not {args.margin!r}")
    for name in ("sheath_scale", "gap_scale"):
        value = getattr(args, name)
        if value is not None and not (math.isfinite(value) and value >= 0):
            raise ValueError(f"--{name.replace('_', '-')} must be a number of at least 0, not {value!r}")
    if args.regions is not None and not Path(args.regions).is_file():
        raise ValueError(f"--regions needs the label file {str(args.regions)!r} (scripts/nerve_regions.py writes it)")
    distance = args.tissue_distance
    if distance is not None and not (math.isfinite(distance) and distance >= 0):
        raise ValueError(f"--tissue-distance must be a number of at least 0 or none, not {distance!r}")
    missing = [name for name in ("Network.dat", "RheolParams.dat") if not (tree / name).is_file()]
    if missing:
        raise ValueError(f"the tree folder {str(tree)!r} has no {' and no '.join(missing)}")
    box = reference = reference_info = reference_params = None
    if args.territories_from is not None:
        reference, reference_params, reference_info = load_reference(args.territories_from)
        if out.resolve() == reference_info["file"]:
            raise ValueError("the output file must not be the reference file of --territories-from")
        if abs(reference.spacing - args.spacing) > 1e-9 * args.spacing:
            raise ValueError(
                f"the reference territories are on another grid (spacing {reference.spacing:g} um) than --spacing "
                f"{args.spacing:g}"
            )
    for name, option in (("--box-like", args.box_like), ("--territories-from", args.territories_from)):
        if option is None:
            continue
        like = Path(option).with_suffix(".npz")
        if not (like.is_file() and like.with_suffix(".json").is_file()):
            raise ValueError(f"{name} needs the saved run {str(like)!r} and its .json next to it")
        with np.load(like) as file:
            low, cell = file["origin"], float(file["spacing"])
        shape = json.loads(like.with_suffix(".json").read_text(encoding="utf-8"))["grid_shape"]
        like_box = (low, low + np.array(shape) * cell)
        cells = (like_box[1] - like_box[0]) / args.spacing
        if not np.allclose(cells, np.round(cells), rtol=0, atol=1e-9):
            raise ValueError(
                f"--spacing {args.spacing:g} does not divide the box of {str(like)!r} ({like_box[1] - like_box[0]} um) "
                "into whole cells"
            )
        if box is not None and not all(
            np.allclose(a, b, rtol=0, atol=1e-6) for a, b in zip(box, like_box, strict=True)
        ):
            raise ValueError("--box-like and --territories-from name runs with different grids")
        box = like_box
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    network = netflow.Network.from_file(tree / "Network.dat")
    flow = netflow.simulate(network, netflow.RheolParams.from_file(tree / "RheolParams.dat"), solver="direct")
    flow_seconds = time.perf_counter() - started
    m0, km, third = NERVE_PARAMS.tissparam
    params = dataclasses.replace(
        NERVE_PARAMS, tissparam=(m0 if args.m0 is None else args.m0, km if args.km is None else args.km, third)
    )
    overrides = {k: v for k in CAPILLARY_OPTIONS if (v := getattr(args, k)) is not None}
    base = CAPILLARY_PARAMS if reference_params is None else reference_params  # the reference's own parameters
    capillary = dataclasses.replace(base, advected=args.advected, **overrides) if args.capillary else None
    labels = scale = block = source = scales = None
    has_rim = False
    if args.regions is not None:
        args.sheath_scale = SHEATH_SCALE if args.sheath_scale is None else args.sheath_scale
        args.gap_scale = GAP_SCALE if args.gap_scale is None else args.gap_scale
        scales = np.array([np.nan, args.sheath_scale, args.gap_scale, CORE_SCALE])  # NaN: band and territory rule
        origin, shape = solve_grid(network, flow, args.spacing, args.margin, box)
        low, high = region_extent(args.regions)
        low, high = low - args.margin, high + args.margin
        widened = box is None and not (
            (low >= origin).all() and (high <= origin + np.array(shape) * args.spacing).all()
        )
        if widened:  # the box holds the tree with its margin and the whole labelled nerve
            box = (np.minimum(origin, low), np.maximum(origin + np.array(shape) * args.spacing, high))
            origin, shape = solve_grid(network, flow, args.spacing, args.margin, box)
        labels = region_labels(args.regions, origin, shape, args.spacing)
        with np.load(args.regions) as file:
            has_rim = "rim_excluded" in file.files
            source = {k: str(file[k]) for k in file.files if k.startswith("sha256_")}
        source |= {
            "file": Path(args.regions).resolve(),
            "sha256": hashlib.sha256(Path(args.regions).read_bytes()).hexdigest(),
            "nerve_low": low + args.margin,
            "nerve_high": high - args.margin,
            "box_widened": widened,
        }
        scale = scales[labels]
        args.territory_block = args.territory_block or "nerve"
        # "nerve": territories may claim the sheath but not gap or core; "sheath": not the sheath either
        block = labels >= (2 if args.territory_block == "nerve" else 1) if capillary is not None else None
    result = solve(
        network, flow, params, spacing=args.spacing, inlet_po2=args.inlet_po2, margin=args.margin, box=box,
        tissue_distance=distance, device=args.device, capillary=capillary,
        multigrid={"dtype": np.float32} if args.float32 else None,
        consumption_scale=scale, territory_block=block, reference_territories=reference,
    )  # fmt: skip

    if reference is not None:  # the tissue definition decides which cells consume: say when it is not the reference's
        asked = {"tissue_distance": distance, "regions": args.regions}
        differ = [
            f"--{key.replace('_', '-')} {asked[key]!r} here, {reference_info['options'][key]!r} in the reference"
            for key in asked
            if (asked[key] is None) != (reference_info["options"][key] is None)
            or (key == "tissue_distance" and asked[key] != reference_info["options"][key])
        ]
        if differ:
            note = "the tissue definition differs from the reference's (" + "; ".join(differ) + ")"
            result.warnings.append(note)
            print(f"warning: {note}", file=sys.stderr)
    arrays = {
        f.name: v for f in dataclasses.fields(result)
        if f.name != "cell_consumption" and isinstance(v := getattr(result, f.name), np.ndarray)
    }  # fmt: skip
    if labels is not None:
        arrays["regions"] = labels
    arrays["po2"] = arrays["po2"].astype(np.float32)
    flowing = np.isfinite(flow.network.q) & flow.flowing
    arrays["segment_diameter"] = network.diam.astype(float)
    arrays["segment_flow"] = np.where(flowing, np.abs(flow.network.q), np.nan)
    np.savez_compressed(out, spacing=np.float64(result.spacing), **arrays)

    outside = result.tissue if labels is None else result.tissue & (labels == 0)  # consuming cells outside the nerve
    stats = {"all": tissue_stats(arrays["po2"], outside, result.spacing)}
    if capillary is not None:
        in_territory = result.territory >= 0
        if reference is not None:  # the reference's cells that are tissue here (closed tips count, lumen cells do not)
            in_territory = reference.owner >= 0
            reference_info |= {
                "cells": int((outside & in_territory).sum()),
                "not_tissue": int((in_territory & ~result.tissue).sum()),
            }
        stats["territory"] = tissue_stats(arrays["po2"], outside & in_territory, result.spacing)
        stats["band"] = tissue_stats(arrays["po2"], outside & ~in_territory, result.spacing)
    blood = None
    if capillary is not None and capillary.advected:
        blood = tissue_stats(result.capillary_po2, np.isfinite(result.capillary_po2), result.spacing)
    regions = None
    if labels is not None:
        grid = (result.origin, labels.shape, args.spacing)
        rim = region_labels(args.regions, *grid, "rim_excluded") if has_rim else None
        regions = region_statistics(
            result, labels, scales, params.tissparam[0], params.diff * DIFF_TO_UNIT, None if rim is None else rim > 0
        )
    high = result.origin + np.array(result.po2.shape) * result.spacing
    summary = _strict({
        "options": vars(args),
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
        "extraction": (result.inflow - result.venous_outflow) / result.inflow if result.inflow > 0 else None,
        "junction_source": result.junction_source,
        "clamped": result.clamped,
        "overshoot": result.overshoot,
        "warnings": result.warnings,
        "tissue": stats,
        **({} if blood is None else {"capillary_blood": blood, "capillary_flow": result.capillary_flow}),
        "regions": regions,
        "regions_source": source,
        "territories_from": reference_info,
    })  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    if not summary["converged"]:
        print(f"NOT CONVERGED: {out} holds the last iterate, do not trust it (warnings: {summary['warnings']})")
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
        Dict with count, mean_abs, rms, max_abs and mean_signed (b - a); the statistics are None for no cell.
    """
    d = (b.astype(np.float64) - a)[np.isfinite(a) & np.isfinite(b)]
    if d.size == 0:
        return dict.fromkeys(("mean_abs", "rms", "max_abs", "mean_signed")) | {"count": 0}
    return {
        "count": int(d.size),
        "mean_abs": float(np.abs(d).mean()), "rms": float(np.sqrt((d * d).mean())),
        "max_abs": float(np.abs(d).max()), "mean_signed": float(d.mean()),
    }  # fmt: skip


def _text(value: object) -> str:
    """Table text of a value: 6 significant digits, True or False for booleans, none for None.

    Args:
        value: A number, bool or None.

    Returns:
        The text.
    """
    return "none" if value is None else str(value) if isinstance(value, bool) else format(value, ".6g")


def compare(path_a: str | Path, path_b: str | Path) -> dict:
    """Compare two saved runs of the same tree (B against A), print a short table and return the numbers.

    Args:
        path_a: OUT.npz of run A (the reference run; for a cell comparison across grids it is the coarse one, a
            finer A is rejected).
        path_b: OUT.npz of run B.

    Returns:
        Dict with "segments" (flow-weighted mean absolute blood tension difference |B - A| in mmHg, the worst segment
        with its index, diameter in um, flow in nl/min and signed difference B - A), "totals" and "tissue"
        (side-by-side values {name: (A, B)}; tissue statistics are keyed "all", and "territory" and "band" when both
        runs have capillaries), "converged" (A, B), and "cells": None when the grids differ, else {"kind": "same" or
        "blocks", ...} with the statistics of B - A on the common consuming cells (count 0 and None statistics when
        there is none); for "blocks" (B exactly twice as fine as A, same box) the mean of the 8 fine cells of each
        coarse cell, over the coarse cells where all 8 children consume. A run that did not converge is marked NOT
        CONVERGED in the printout.

    Raises:
        ValueError: If the runs are of different trees (segment diameters differ), no segment flows in both runs, or
            A is twice as fine as B.
    """
    a, b = load(path_a), load(path_b)
    if not np.array_equal(a["segment_diameter"], b["segment_diameter"]):
        raise ValueError("the runs are of different trees (the segment diameters differ)")
    valid = np.isfinite(a["segment_po2"]) & np.isfinite(b["segment_po2"])
    if not valid.any():
        raise ValueError("no segment carries flow in both runs")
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
        "converged": (a["summary"]["converged"], b["summary"]["converged"]),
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
    elif shape_a == tuple(2 * n for n in shape_b) and np.isclose(a["spacing"] * 2, b["spacing"]):
        raise ValueError("A is the finer run: give the coarse run as A and the fine run as B")
    else:
        kind = None
    if kind is not None:
        result["cells"] = {"kind": kind} | _difference(coarse, fine)

    for side, path, ok in zip("AB", (path_a, path_b), result["converged"], strict=True):
        print(f"{side} {path}" + ("" if ok else "  NOT CONVERGED: do not trust this run"))
    s = result["segments"]
    print(
        f"blood tension B - A over {s['count']} segments: flow-weighted mean |diff| {s['flow_weighted_mean_abs']:.4g} "
        f"mmHg, worst {s['worst_difference']:+.4g} mmHg (segment {s['worst_segment']}, diameter "
        f"{s['worst_diameter']:.3g} um, flow {s['worst_flow']:.3g} nl/min)"
    )
    print(f"{'total':<22}{'A':>14}{'B':>14}")
    for name, (x, y) in result["totals"].items():
        print(f"{name:<22}{_text(x):>14}{_text(y):>14}")
    for group, stats in result["tissue"].items():
        print(f"tissue, {group} cells")
        for name, (x, y) in stats.items():
            print(f"  {name:<20}{_text(x):>14}{_text(y):>14}")
    c = result["cells"]
    if c is None:
        print("cells: the grids differ (not the same shape, nor B twice as fine as A), no cell comparison")
    else:
        print(
            f"cells B - A ({c['kind']}, {c['count']} common consuming cells): mean |diff| {_text(c['mean_abs'])}, "
            f"rms {_text(c['rms'])}, max |diff| {_text(c['max_abs'])}, mean {_text(c['mean_signed'])} mmHg"
        )
    return result


def main(argv: list[str] | None = None) -> dict:
    """Parse the command line and run a solve or a comparison.

    Args:
        argv: Arguments (default: sys.argv[1:]).

    Returns:
        The run summary or the comparison dict. Exits with code 1 after writing the files when the solve did not
        converge, and with a one-line error (code 2) for bad options or unusable files.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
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
    parser.add_argument("--regions", type=Path, help="label file of scripts/nerve_regions.py: nerve core, gap, sheath")
    parser.add_argument("--sheath-scale", type=float, help=f"regions: sheath rate / nerve rate ({SHEATH_SCALE:g})")
    parser.add_argument("--gap-scale", type=float, help=f"regions: gap rate / nerve rate ({GAP_SCALE:g})")
    parser.add_argument(
        "--territory-block", choices=("nerve", "sheath"),
        help="regions with --capillary: territories may not claim gap and core (nerve, default) or also not the sheath",
    )  # fmt: skip
    parser.add_argument(
        "--territories-from", type=Path, metavar="REFERENCE.npz",
        help="capillary: use the territories (cells and conductances) of this saved run, with its grid (see the "
        "module docstring)",
    )  # fmt: skip
    parser.add_argument("--advected", action="store_true", help="capillary: blood flows from cell to cell")
    parser.add_argument("--perfusion", type=float, help="capillary: perfusion (ml/100 ml/min)")
    parser.add_argument("--length-density", type=float, help="capillary: length density (mm/mm3)")
    parser.add_argument("--shape", choices=("grown", "balls"), help="capillary: territory shape")
    parser.add_argument("--sizing", choices=("perfusion", "anatomy"), help="capillary: territory sizing")
    tokens = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(tokens)
    if (args.out is None) == (args.compare is None):
        parser.error("give either OUT.npz to solve or --compare A.npz B.npz")
    if args.compare and any(t.startswith("-") and t != "--compare" for t in tokens):
        parser.error("--compare takes no other options")
    if (
        not args.compare
        and args.regions is None
        and any(v is not None for v in (args.sheath_scale, args.gap_scale, args.territory_block))
    ):
        parser.error("--sheath-scale, --gap-scale and --territory-block need --regions")
    if (
        not args.compare
        and not args.capillary
        and (args.advected or args.territories_from or any(getattr(args, k) is not None for k in CAPILLARY_OPTIONS))
    ):
        parser.error(
            "--perfusion, --length-density, --shape, --sizing, --advected and --territories-from need --capillary"
        )
    if args.territories_from and any(getattr(args, k) is not None for k in CAPILLARY_OPTIONS):
        parser.error(
            "--perfusion, --length-density, --shape and --sizing have no effect with --territories-from "
            "(the reference's parameters are used)"
        )
    try:
        if args.compare:
            return compare(*args.compare)
        args.tissue_distance = None if args.tissue_distance.lower() == "none" else float(args.tissue_distance)
        summary = run(args)
    except (ValueError, OSError) as err:
        parser.error(" ".join(str(err).split()))
    print(f"wrote {args.out} and {args.out.with_suffix('.json')}: converged {summary['converged']}")
    if not summary["converged"]:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
