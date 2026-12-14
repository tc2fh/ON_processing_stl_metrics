#!/usr/bin/env python3
"""Export mesh bodies whose wavefront skeleton trees contain the most nodes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import numpy as np

import skeletor as sk
from scripts.preview_component_skeletons import (
    label_and_rank,
    output_path,
    read_surface,
    skeleton_node_ranks,
    to_trimesh,
)


def rank_tree_components(node_component_ranks: np.ndarray, component_count: int) -> tuple[np.ndarray, np.ndarray]:
    node_counts = np.bincount(node_component_ranks, minlength=component_count)
    area_ranks = np.arange(component_count)
    order = np.lexsort((area_ranks, -node_counts))
    return order, node_counts


def extract_component_ranks(labeled, component_ranks: np.ndarray):
    keep = np.isin(np.asarray(labeled.cell_data["AreaRank"]), component_ranks)
    return labeled.extract_cells(keep).extract_surface(algorithm="dataset_surface")


def write_ranking_csv(
    path: Path,
    records: list[dict[str, object]],
    order: np.ndarray,
    node_counts: np.ndarray,
    edge_counts: np.ndarray,
    tree_lengths: np.ndarray,
    selection_counts: list[int],
) -> None:
    node_rank = np.empty(len(records), dtype=np.int64)
    node_rank[order] = np.arange(1, len(records) + 1)
    rows = []
    for area_rank, record in enumerate(records):
        row = dict(record)
        row.update(
            {
                "tree_node_rank": int(node_rank[area_rank]),
                "skeleton_node_count": int(node_counts[area_rank]),
                "skeleton_edge_count": int(edge_counts[area_rank]),
                "skeleton_length": float(tree_lengths[area_rank]),
            }
        )
        row.update({f"included_top_{count}": node_rank[area_rank] <= count for count in selection_counts})
        rows.append(row)
    rows.sort(key=lambda row: int(row["tree_node_rank"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[10, 25, 50, 100])
    parser.add_argument("--step-size", type=int, default=1)
    parser.add_argument("--output-prefix", type=Path)
    args = parser.parse_args()

    selection_counts = sorted(set(args.counts))
    if not selection_counts or selection_counts[0] < 1:
        raise ValueError("--counts must contain positive integers")
    if args.step_size < 1:
        raise ValueError("--step-size must be at least 1")
    input_path = args.input.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    prefix = args.output_prefix or input_path.with_suffix("")

    started = time.perf_counter()
    mesh = read_surface(input_path)
    read_seconds = time.perf_counter() - started
    print(f"Loaded {mesh.n_points:,} points and {mesh.n_cells:,} faces in {read_seconds:.1f}s", flush=True)

    stage = time.perf_counter()
    labeled, records = label_and_rank(mesh)
    label_seconds = time.perf_counter() - stage
    if selection_counts[-1] > len(records):
        raise ValueError(f"Requested {selection_counts[-1]} trees but the mesh has only {len(records)} bodies")
    print(f"Labeled {len(records):,} connected bodies in {label_seconds:.1f}s", flush=True)

    stage = time.perf_counter()
    skeleton = sk.skeletonize.by_wavefront(
        to_trimesh(labeled),
        waves=1,
        step_size=args.step_size,
        progress=True,
    )
    skeleton_seconds = time.perf_counter() - stage
    node_area_ranks = skeleton_node_ranks(
        skeleton,
        np.asarray(labeled.point_data["AreaRank"], dtype=np.int64),
    )
    order, node_counts = rank_tree_components(node_area_ranks, len(records))

    edges = np.asarray(skeleton.edges, dtype=np.int64)
    edge_area_ranks = node_area_ranks[edges[:, 0]]
    if np.any(edge_area_ranks != node_area_ranks[edges[:, 1]]):
        raise RuntimeError("A skeleton edge unexpectedly crosses between mesh components")
    edge_lengths = np.linalg.norm(
        np.asarray(skeleton.vertices)[edges[:, 0]] - np.asarray(skeleton.vertices)[edges[:, 1]],
        axis=1,
    )
    edge_counts = np.bincount(edge_area_ranks, minlength=len(records))
    tree_lengths = np.bincount(edge_area_ranks, weights=edge_lengths, minlength=len(records))
    print(
        f"Skeletonized all bodies: {len(skeleton.roots):,} trees, "
        f"{len(skeleton.vertices):,} nodes in {skeleton_seconds:.1f}s",
        flush=True,
    )

    ranking_csv = output_path(prefix, ".tree_node_ranking.csv")
    write_ranking_csv(
        ranking_csv,
        records,
        order,
        node_counts,
        edge_counts,
        tree_lengths,
        selection_counts,
    )

    selections = []
    export_seconds: dict[str, float] = {}
    for count in selection_counts:
        stage = time.perf_counter()
        selected_ranks = order[:count]
        selected = extract_component_ranks(labeled, selected_ranks)
        selected_path = output_path(prefix, f".top{count}_trees_by_nodes.stl")
        selected.save(selected_path, binary=True, recompute_normals=True)
        export_seconds[str(count)] = time.perf_counter() - stage
        selection = {
            "tree_count": count,
            "face_count": int(selected.n_cells),
            "surface_area": float(sum(float(records[rank]["surface_area"]) for rank in selected_ranks)),
            "skeleton_node_count": int(node_counts[selected_ranks].sum()),
            "skeleton_edge_count": int(edge_counts[selected_ranks].sum()),
            "skeleton_length": float(tree_lengths[selected_ranks].sum()),
            "output": str(selected_path),
        }
        selections.append(selection)
        print(
            f"Wrote top {count} trees: {selected_path} "
            f"({selected.n_cells:,} faces, {selection['skeleton_node_count']:,} skeleton nodes)",
            flush=True,
        )

    report_path = output_path(prefix, ".tree_node_selection_report.json")
    report = {
        "input": str(input_path),
        "input_points": int(mesh.n_points),
        "input_faces": int(mesh.n_cells),
        "component_count": len(records),
        "ranking": "descending skeleton node count; ties resolved by descending surface area",
        "selections": selections,
        "outputs": {"ranking_csv": str(ranking_csv)},
        "timings_seconds": {
            "read": read_seconds,
            "label_and_rank": label_seconds,
            "skeletonize": skeleton_seconds,
            "exports": export_seconds,
            "total": time.perf_counter() - started,
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote ranking: {ranking_csv}", flush=True)
    print(f"Wrote report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
