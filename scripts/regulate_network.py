#!/usr/bin/env python3
"""Regulate the vessel diameters of a tree folder of scripts/set_end_boundaries.py at a new inlet pressure and write
the regulated network as a new tree folder (flow_regulation/network.py; spec docs/autoregulation_spec.md section 7).

Run: python -m scripts.regulate_network TREE --output-dir OUT --inlet-pressure-mmhg P [--mechanisms myogenic,shear]
     [--reg 1.0] [--pressure-step-mmhg 2] [--outside-pressure-mmhg 4] [--start STATE.npz] [--save-state STATE.npz]
     [--oxygen RUN.npz --control-oxygen CONTROL.npz [--capillary-length-um 500]]

TREE, as written, is the control state. The pressure is walked from the control pressure (or from the pressure of
--start) to P in equal steps of at most --pressure-step-mmhg, each started from the previous state. --reg 0 is the
passive wall (activation 0.5). Without --oxygen the metabolic signal stays at its control value, so `metabolic` in
--mechanisms is an error; with --oxygen and --control-oxygen (files of scripts/oxygen_whole_tree.py with capillary
territories: segment_po2, tip_node, tip_po2_in, tip_po2_venous) the control signal comes from the control run at the
control diameters and the signal of this call from RUN at the diameters of --start (control diameters without it).
--save-state writes the state arrays (every field of `NetworkState` and the source folder) for a later --start.

OUT gets Network.dat, RheolParams.dat, ContourParams.dat, regulation.json and regulation.segments.csv
(`flow_regulation.network.write_network`). A line per inlet gives the inflow relative to control. Bad options and
unusable input are one-line errors (exit code 2); a closing vessel ends the run with a one-line error (exit code 1);
a state that did not settle is written and reported as NOT STEADY (exit code 1).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import numpy as np

from flow_regulation import MECHANISMS, NetworkState, metabolic_signal, network, walk, write_network

OXYGEN_KEYS = ("segment_po2", "tip_node", "tip_po2_in", "tip_po2_venous")


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, regulate, write the folder and print the summary.

    Args:
        argv: Command line arguments (None: sys.argv).

    Returns:
        Exit code: 0 for a steady state, 1 for one that did not settle or a closing vessel.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tree", type=Path, help="tree folder of scripts/set_end_boundaries.py (the control state)")
    parser.add_argument("--output-dir", type=Path, required=True, help="new folder for the regulated network")
    parser.add_argument("--inlet-pressure-mmhg", type=float, required=True, help="pressure at every inlet")
    parser.add_argument("--mechanisms", default="myogenic,shear", help="comma separated (myogenic,shear,metabolic)")
    parser.add_argument("--reg", type=float, default=1.0, help="capacity factor 0 to 1 (1)")
    parser.add_argument("--pressure-step-mmhg", type=float, default=2.0, help="largest pressure step of the walk (2)")
    parser.add_argument("--outside-pressure-mmhg", type=float, default=4.0, help="pressure outside the wall (4)")
    parser.add_argument("--start", type=Path, help="state file to start from (--save-state of an earlier call)")
    parser.add_argument("--save-state", type=Path, help="write the state to this .npz file")
    parser.add_argument("--oxygen", type=Path, help="oxygen run of the --start network (scripts/oxygen_whole_tree.py)")
    parser.add_argument("--control-oxygen", type=Path, help="oxygen run of the control network")
    parser.add_argument("--capillary-length-um", type=float, default=500.0, help="capillary path length (500)")
    args = parser.parse_args(argv)
    active = frozenset(m.strip() for m in args.mechanisms.split(",") if m.strip())
    if not active <= MECHANISMS:
        parser.error(f"unknown mechanisms {sorted(active - MECHANISMS)} (known: {', '.join(sorted(MECHANISMS))})")
    if (args.oxygen is None) != (args.control_oxygen is None):
        parser.error("give both --oxygen and --control-oxygen, or neither")
    if "metabolic" in active and args.oxygen is None:
        parser.error("the metabolic mechanism needs --oxygen and --control-oxygen")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} exists")
    if args.tree.resolve() == args.output_dir.resolve():
        parser.error("the output folder must not be the input folder")
    try:
        net = network.control_state(args.tree, args.outside_pressure_mmhg)
        start = None
        if args.start is not None:
            with np.load(args.start) as saved:
                fields = {f.name: saved[f.name] for f in dataclasses.fields(NetworkState)}
                source = str(saved["source_folder"])
            if source != str(net.folder):
                raise ValueError(f"{args.start}: the state belongs to {source}, not {net.folder}")
            scalars = {k: v.item() for k, v in fields.items() if v.ndim == 0}
            start = NetworkState(**{**fields, **scalars, "active": frozenset(fields["active"].tolist())})
        s_meta = None
        if args.oxygen is not None:
            runs = []
            for path in (args.control_oxygen, args.oxygen):
                with np.load(path) as run:
                    missing = [k for k in OXYGEN_KEYS if k not in run]
                    if missing:
                        raise ValueError(f"{path}: no {', '.join(missing)} (a run with --capillary is needed)")
                    runs.append([run[k] for k in OXYGEN_KEYS])
            control_signal = metabolic_signal(net, net.d_cs_um, *runs[0], args.capillary_length_um)
            net = network.control_state(args.tree, args.outside_pressure_mmhg, s_meta=control_signal)
            here = net.d_cs_um if start is None else start.d_um
            s_meta = metabolic_signal(net, here, *runs[1], args.capillary_length_um)
        (state,) = walk(
            net,
            [args.inlet_pressure_mmhg],
            step_mmhg=args.pressure_step_mmhg,
            start=start,
            active=active,
            reg=args.reg,
            s_meta=s_meta,
        )
        write_network(net, state, args.output_dir)
    except (OSError, KeyError, ValueError) as err:
        parser.error(" ".join(str(err).split()))
    except RuntimeError as err:
        print(f"error: {' '.join(str(err).split())}", file=sys.stderr)
        return 1
    if args.save_state is not None:
        arrays = {f.name: getattr(state, f.name) for f in dataclasses.fields(NetworkState)}
        arrays["active"] = np.array(sorted(state.active), dtype=str)
        np.savez(args.save_state, source_folder=str(net.folder), **arrays)
    for node, inflow, control in zip(net.node_name[net.inlets], state.inflow, net.inflow):
        print(f"inlet node {node}: inflow {inflow:.6g} nl/min, {inflow / control:.6f} of control")
    r = net.regulating
    ratio = state.d_um[r] / net.d_cs_um[r]
    print(
        f"{state.inlet_pressure_mmhg:g} mmHg, {','.join(sorted(active)) or 'no mechanism'}, reg {args.reg:g}: "
        f"{'steady' if state.steady else 'NOT STEADY'} (residuals {state.residual_tension:.2g}, "
        f"{state.residual_activation:.2g}); D/D_cs {ratio.min():.4f} to {ratio.max():.4f}, activation "
        f"{state.a[r].min():.4f} to {state.a[r].max():.4f}; {r.sum()} regulating segments; wrote {args.output_dir}"
    )
    return 0 if state.steady else 1


if __name__ == "__main__":
    sys.exit(main())
