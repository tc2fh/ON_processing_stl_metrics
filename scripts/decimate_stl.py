#!/usr/bin/env python3
"""Reduce a large STL to a practical face count for the processing pipeline."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pyvista as pv


def default_output_path(input_path: Path, target_faces: int) -> Path:
    return input_path.with_name(f"{input_path.stem}.{target_faces // 1000}k.surf.stl")


def default_report_path(output_path: Path) -> Path:
    name = output_path.name
    if name.endswith(".surf.stl"):
        return output_path.with_name(name.removesuffix(".surf.stl") + ".decimate.report.json")
    return output_path.with_suffix(".decimate.report.json")


def mesh_summary(mesh: pv.PolyData) -> dict[str, object]:
    return {
        "points": int(mesh.n_points),
        "faces": int(mesh.n_cells),
        "bounds": [float(value) for value in mesh.bounds],
        "surface_area": float(mesh.area),
        "volume": float(mesh.volume),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--target-faces", type=int, default=100_000)
    parser.add_argument(
        "--no-volume-preservation",
        action="store_true",
        help="Disable the quadric decimator's volume-preservation term.",
    )
    args = parser.parse_args()

    if args.target_faces < 4:
        raise ValueError("--target-faces must be at least 4")
    if not args.input.is_file():
        raise FileNotFoundError(args.input)

    output_path = args.output or default_output_path(args.input, args.target_faces)
    report_path = args.report or default_report_path(output_path)
    if output_path.resolve() == args.input.resolve():
        raise ValueError("Output path must differ from the input path")

    print(f"Reading {args.input} ({args.input.stat().st_size / 2**30:.2f} GiB)...", flush=True)
    loaded = pv.read(args.input, progress_bar=True)
    mesh = loaded.extract_surface() if not isinstance(loaded, pv.PolyData) else loaded
    if mesh.n_cells == 0:
        raise ValueError(f"No faces found in {args.input}")
    if not mesh.is_all_triangles:
        mesh = mesh.triangulate(progress_bar=True)

    input_summary = mesh_summary(mesh)
    print(
        f"Loaded {input_summary['points']:,} points and {input_summary['faces']:,} faces.",
        flush=True,
    )

    if mesh.n_cells <= args.target_faces:
        reduced = mesh.copy()
        target_reduction = 0.0
        print("Input is already at or below the target face count; writing a binary copy.", flush=True)
    else:
        target_reduction = 1.0 - (args.target_faces / mesh.n_cells)
        print(
            f"Decimating to about {args.target_faces:,} faces "
            f"({target_reduction:.4%} reduction)...",
            flush=True,
        )
        reduced = mesh.decimate(
            target_reduction,
            volume_preservation=not args.no_volume_preservation,
            boundary_constraints=True,
            progress_bar=True,
        )

    output_summary = mesh_summary(reduced)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    reduced.save(output_path, binary=True, recompute_normals=True)

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "input": str(args.input),
        "output": str(output_path),
        "target_faces": args.target_faces,
        "target_reduction": target_reduction,
        "volume_preservation": not args.no_volume_preservation,
        "boundary_constraints": True,
        "input_summary": input_summary,
        "output_summary": output_summary,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"Wrote decimated STL: {output_path}", flush=True)
    print(f"Wrote decimation report: {report_path}", flush=True)
    print(
        f"Result: {output_summary['points']:,} points, {output_summary['faces']:,} faces",
        flush=True,
    )


if __name__ == "__main__":
    main()
