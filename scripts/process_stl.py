#!/usr/bin/env python3
"""Run the complete STL-to-metrics pipeline with resumable outputs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def run_stage(name: str, script: str, args: list[object], outputs: list[Path], force: bool) -> None:
    if not force and all(path.is_file() for path in outputs):
        print(f"[{name}] already complete; skipping", flush=True)
        return
    command = [sys.executable, "-u", str(SCRIPTS / script), *(str(arg) for arg in args)]
    print(f"\n[{name}] {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--target-faces", type=int, default=100_000)
    parser.add_argument("--planes", type=int, default=1_000)
    parser.add_argument("--force", action="store_true", help="Rerun stages whose outputs already exist.")
    args = parser.parse_args()

    source = args.input.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    tag = f"{args.target_faces // 1000}k"
    reduced = source.with_name(f"{source.stem}.{tag}.surf.stl")
    reduced_report = reduced.with_name(f"{source.stem}.{tag}.decimate.report.json")
    cleaned = reduced.with_name(reduced.name.replace(".surf.stl", ".cleaned.surf.stl"))
    cleanup_report = cleaned.with_suffix(".report.json")
    tet_base = cleaned.name.removesuffix(".cleaned.surf.stl")
    msh = cleaned.with_name(f"{tet_base}.tet.msh")
    vtu = cleaned.with_name(f"{tet_base}.tet.vtu")
    tet_report = cleaned.with_name(f"{tet_base}.tet.report.json")
    figure = cleaned.with_suffix(".skeleton_metrics.png")
    csv = cleaned.with_suffix(".skeleton_metrics.csv")

    run_stage(
        "decimate",
        "decimate_stl.py",
        [source, "--target-faces", args.target_faces, "-o", reduced, "--report", reduced_report],
        [reduced, reduced_report],
        args.force,
    )
    run_stage(
        "repair",
        "cleanup_stl.py",
        [reduced, "-o", cleaned, "--report", cleanup_report],
        [cleaned, cleanup_report],
        args.force,
    )
    run_stage(
        "tetrahedralize",
        "tet_mesh_gmsh.py",
        [cleaned, "--msh", msh, "--vtu", vtu, "--report", tet_report],
        [msh, vtu, tet_report],
        args.force,
    )
    run_stage(
        "skeleton metrics",
        "skeletonize_stl_metrics.py",
        [cleaned, "--planes", args.planes, "--figure", figure, "--csv", csv],
        [figure, csv],
        args.force,
    )

    print(f"\nPipeline complete. Metrics: {csv}\nSummary figure: {figure}", flush=True)


if __name__ == "__main__":
    main()
