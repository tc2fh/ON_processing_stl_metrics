"""Oxygen fields of a regulated vessel network: the loop between flow regulation and the oxygen solver.

Run:  python -m scripts.regulated_oxygen OUT_DIR --tree CONTROL_TREE --control-oxygen CONTROL.npz --name CASE
          --pressures 50 40 [--mechanisms myogenic,shear,metabolic] [--reg 1.0] [--max-iterations 12]
          [--relaxation 0.5] [--tolerance 1e-3] [--capillary-length-um 500] [--pressure-step-mmhg 2]
          [--outside-pressure-mmhg 4] [--tau-a-s 20] [--yz-x-um ...] -- OXYGEN OPTIONS

CONTROL_TREE is a folder of `scripts/set_end_boundaries.py` (the control state of `flow_regulation.network`) and
CONTROL.npz the saved oxygen run of that folder with capillary territories (`scripts/oxygen_whole_tree.py`). The
inlet pressures are visited in the order given, each started from the state of the one before (a walk from the
control state; give the pressures on one side of the control pressure, nearest first). Everything after `--` goes
to the oxygen runner unchanged (for example --regions FILE --sheath-scale 0.1 --gap-scale 1 --territory-block
nerve); `--capillary`, `--territories-from CONTROL.npz` and the tree are added here, so every run has the capillary
territories of the control run and a change of flow changes the tension, not the supplied volume.

At each pressure (spec docs/autoregulation_spec.md, sections 7.4 to 7.6):
  1. the wall equations are walked to the pressure;
  2. without the metabolic mechanism (or with --reg 0) the oxygen field of that network is solved once;
  3. with it, the metabolic signal acts inside the wall equations through an estimate built from the last oxygen run
     (`flow_regulation.network.oxygen_feedback`: the signal follows the diameters exactly and the tip flows with every
     territory's oxygen uptake held fixed). The loop "oxygen solve on the present network, estimate from that run,
     wall equations to their steady state" is repeated. The estimate holds the blood tension along the vessels
     fixed, and in branches of low flow that tension answers a diameter change strongly and with the opposite
     sign, so undamped passes swing between two states; each pass therefore moves the blood data of the estimate
     only by the share --relaxation towards the new run (`blend`). The loop ends when the largest relative change
     of a diameter in a pass is below --relaxation times --tolerance (at that point the old and the new blood
     data agree, so the signal is the oxygen solver's own), or when --max-iterations is reached (reported, exit
     code 1). The oxygen field kept is the one solved on the network that is written, so the two always belong
     together.
The steady states do not depend on the time constants of the wall equations, but whether the integration settles
into them does; --tau-a-s sets the one of the muscle activation (20 s in the 2008 to 2014 papers, 60 s in 2020).
Wall equations that do not settle (the diameters keep oscillating) end the case: on the way to a pressure no
oxygen field is solved and CASE_P.regulation.json names the pressure step where settling was lost; inside the loop
the last settled network and its oxygen field are kept and reported as not converged.

OUT_DIR receives, per pressure P: CASE_P.npz and CASE_P.json (the oxygen run), viz/CASE_P.viz.npz (its reduction,
`scripts/oxygen_reduce.py`), networks/CASE_P/ (the regulated tree folder with regulation.json and
regulation.segments.csv) and CASE_P.regulation.json (the passes of the loop: inflow, changes, steady flags).
A vessel that closes or an integration that fails ends the case there (one-line error, exit code 1); the pressures
reached before keep their files. Units: pressures mmHg, lengths um, flows nl/min, signals cm.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from flow_regulation import MECHANISMS, network
from scripts import oxygen_reduce, oxygen_whole_tree

KEYS = ("segment_po2", "tip_node", "tip_po2_in", "tip_po2_venous")


def blood(run: Path) -> tuple[np.ndarray, ...]:
    """Blood tensions of a saved oxygen run: segment_po2, tip_node, tip_po2_in, tip_po2_venous.

    Args:
        run: Saved run (.npz) of `scripts/oxygen_whole_tree.py` with capillary territories.

    Returns:
        The four arrays, in the order `flow_regulation.network.metabolic_signal` takes them.

    Raises:
        ValueError: If an array is missing or a segment has no blood tension (a segment that does not flow).
    """
    with np.load(run) as file:
        missing = [k for k in KEYS if k not in file.files]
        if missing:
            raise ValueError(f"{run} has no {', '.join(missing)} (not a run with capillary territories)")
        arrays = tuple(file[k] for k in KEYS)
    if not np.all(np.isfinite(arrays[0])):
        raise ValueError(f"{run} has {int((~np.isfinite(arrays[0])).sum())} segments without a blood tension")
    return arrays


def blend(old: network.Feedback, new: network.Feedback, share: float) -> network.Feedback:
    """The estimate `new` with its blood data moved back towards those of `old`: local signal, entering saturation
    and oxygen given up per outlet (saturation drop times flow) are share * new + (1 - share) * old; the reference
    flows are those of `new`. With share 1, or with equal data, it is `new`.

    Args:
        old: The estimate used so far.
        new: The estimate of the latest oxygen run (same network).
        share: Weight of `new`, in (0, 1].

    Returns:
        The blended estimate.
    """
    mix = lambda a, b: share * b + (1.0 - share) * a
    sat_in = mix(old.sat_in, new.sat_in)
    given_up = mix((old.sat_in - old.sat_venous) * old.q_ref, (new.sat_in - new.sat_venous) * new.q_ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        sat_venous = np.where(new.q_ref > 0, np.clip(sat_in - given_up / new.q_ref, 0.0, 1.0), sat_in)
    return dataclasses.replace(new, s_loc=mix(old.s_loc, new.s_loc), sat_in=sat_in, sat_venous=sat_venous)


def main(argv: list[str] | None = None) -> int:
    """Command line: walk the pressures of one case and solve the oxygen field at each (see the module docstring).

    Args:
        argv: Arguments without the program name (default: the command line).

    Returns:
        Exit code: 0; 1 if a loop did not converge, a state did not settle, an oxygen run did not converge or a
        vessel closed (the files of every pressure reached are written in all cases); 2 for unusable input.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    oxygen_options = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="folder for the results of this case")
    parser.add_argument("--tree", type=Path, required=True, help="control tree folder (scripts/set_end_boundaries.py)")
    parser.add_argument("--control-oxygen", type=Path, required=True, help="saved oxygen run of the control tree")
    parser.add_argument("--name", required=True, help="name of the case; files are called NAME_PRESSURE")
    parser.add_argument("--pressures", type=float, nargs="+", required=True, help="inlet pressures in walking order")
    parser.add_argument("--mechanisms", default="myogenic,shear,metabolic", help="comma separated, or none")
    parser.add_argument("--reg", type=float, default=1.0, help="capacity factor 0 to 1")
    parser.add_argument("--max-iterations", type=int, default=12, help="passes of the loop per pressure")
    parser.add_argument("--relaxation", type=float, default=0.5, help="share of the new blood data per pass")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="largest relative change of a diameter")
    parser.add_argument("--capillary-length-um", type=float, default=500.0, help="capillary path behind an outlet")
    parser.add_argument("--pressure-step-mmhg", type=float, default=2.0, help="largest pressure step of the walk")
    parser.add_argument("--outside-pressure-mmhg", type=float, default=4.0, help="pressure outside the vessel wall")
    parser.add_argument("--tau-a-s", type=float, default=20.0, help="time constant of the muscle activation (s)")
    parser.add_argument("--yz-x-um", type=float, nargs="*", default=[], help="cross sections kept by the reduction")
    args = parser.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    length = args.capillary_length_um
    try:
        active = frozenset(m for m in args.mechanisms.split(",") if m and m != "none")
        if not active <= MECHANISMS:
            raise ValueError(f"--mechanisms must name some of {sorted(MECHANISMS)} or none, not {args.mechanisms!r}")
        if not (args.max_iterations >= 1 and 0.0 <= args.reg <= 1.0 and args.tolerance > 0.0):
            raise ValueError("--reg must lie in [0, 1], --max-iterations be at least 1 and --tolerance positive")
        if not 0.0 < args.relaxation <= 1.0:
            raise ValueError("--relaxation must lie in (0, 1]")
        control_run = Path(args.control_oxygen).with_suffix(".npz")
        plain = network.control_state(args.tree, args.outside_pressure_mmhg)
        s_control = network.metabolic_signal(plain, plain.d_cs_um, *blood(control_run), length)
        net = network.control_state(args.tree, args.outside_pressure_mmhg, s_control)
        feedback = network.oxygen_feedback(net, network.solve(net, net.p_cs_mmhg), *blood(control_run), length)
        if not (all(p > net.p_venous_mmhg for p in args.pressures) and 0.0 < args.pressure_step_mmhg < np.inf):
            raise ValueError(
                f"the pressures must lie above the venous {net.p_venous_mmhg} mmHg and the step be positive"
            )
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    coupled = "metabolic" in active and args.reg > 0.0
    options = {"active": active, "reg": args.reg, "tau_a": args.tau_a_s}
    c_meta = np.zeros(len(net.d_cs_um))
    c_meta[net.regulating] = net.wall.c_meta
    (args.out / "networks").mkdir(parents=True, exist_ok=True)
    state, failed = None, False
    for pressure in args.pressures:
        stem = f"{args.name}_{pressure:g}"
        started = time.perf_counter()
        for old in (f"{stem}.npz", f"{stem}.json", f"{stem}.regulation.json", f"viz/{stem}.viz.npz"):
            (args.out / old).unlink(missing_ok=True)  # nothing of an earlier run may sit beside the new files
        shutil.rmtree(args.out / "networks" / stem, ignore_errors=True)
        report = {
            "case": args.name, "pressure_mmhg": pressure, "mechanisms": sorted(active), "reg": args.reg,
            "coupled": coupled, "converged": False, "tolerance": args.tolerance, "relaxation": args.relaxation,
            "capillary_length_um": length, "tau_a_s": args.tau_a_s, "control_inflow_nl_min": net.inflow.tolist(),
            "passes": [],
        }  # fmt: skip
        try:
            before = net.p_cs_mmhg if state is None else state.inlet_pressure_mmhg
            steps = max(1, math.ceil(abs(pressure - before) / args.pressure_step_mmhg - 1e-9))
            for step in range(1, steps + 1):  # as `network.walk`, but ending at the first step that does not settle
                target = before + (pressure - before) * step / steps
                trial = network.solve(net, target, start=state, s_meta=feedback if coupled else None, **options)
                if not trial.steady:
                    report |= {"unsettled_at_mmhg": target, "amplitude": float(trial.amplitude)}
                    (args.out / f"{stem}.regulation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
                    print(
                        f"error: {stem}: the wall equations do not settle at {target:g} mmHg (diameters oscillate "
                        f"by {trial.amplitude:.3g} of the control diameter, peak to peak); the case ends here",
                        file=sys.stderr, flush=True,
                    )  # fmt: skip
                    return 1
                state = trial
            passes = report["passes"]
            for k in range(args.max_iterations if coupled else 1):
                folder = args.out / "networks" / f"{stem}.pass{k}"
                shutil.rmtree(folder, ignore_errors=True)
                network.write_network(net, state, folder)
                try:
                    oxygen_whole_tree.main([
                        str(args.out / f"{stem}.npz"), "--tree", str(folder), "--capillary", "--territories-from",
                        str(control_run), *oxygen_options,
                    ])  # fmt: skip
                except SystemExit as stop:  # the runner exits with 1 after writing a run that did not converge
                    if stop.code != 1:
                        raise
                summary = json.loads((args.out / f"{stem}.json").read_text(encoding="utf-8"))
                entry = {
                    "pass": k, "inflow_nl_min": state.inflow.tolist(), "steady": bool(state.steady),
                    "amplitude": float(state.amplitude), "oxygen_converged": bool(summary["converged"]),
                    "diameter_ratio_min": float((state.d_um / net.d_cs_um).min()),
                    "diameter_ratio_max": float((state.d_um / net.d_cs_um).max()),
                    "activation_min": float(state.a.min()), "activation_max": float(state.a.max()),
                }  # fmt: skip
                done = not coupled
                if coupled:
                    exact = network.oxygen_feedback(net, state, *blood(args.out / f"{stem}.npz"), length)
                    error = args.reg * c_meta * (exact.signal(state.d_um, state.flow) - state.s_meta)
                    feedback = blend(feedback, exact, args.relaxation)
                    after = network.solve(net, pressure, start=state, s_meta=feedback, **options)
                    change = float(np.max(np.abs(after.d_um / state.d_um - 1.0)))
                    entry |= {"estimate_error_stimulus": float(np.max(np.abs(error))), "diameter_change": change}
                    entry["next_steady"] = bool(after.steady)
                    done = after.steady and change < args.relaxation * args.tolerance
                entry["seconds"] = time.perf_counter() - started
                started = time.perf_counter()
                passes.append(entry)
                print(f"{stem} pass {k}: {json.dumps(entry)}", flush=True)
                if done or (coupled and not after.steady) or k == args.max_iterations - 1:
                    break
                shutil.rmtree(folder)
                state = after
        except (RuntimeError, ValueError, OSError) as err:
            print(f"error: {stem}: {' '.join(str(err).split())}", file=sys.stderr, flush=True)
            return 1
        final = args.out / "networks" / stem
        shutil.rmtree(final, ignore_errors=True)
        folder.rename(final)
        oxygen_reduce.reduce(args.out / f"{stem}.npz", args.out / "viz" / f"{stem}.viz.npz", args.yz_x_um)
        ok = done and all(entry["oxygen_converged"] for entry in passes)
        failed |= not ok
        report["converged"] = bool(ok)
        (args.out / f"{stem}.regulation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"{stem}: {'done' if ok else 'NOT CONVERGED'} after {len(passes)} pass(es)", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
