#!/usr/bin/env python3
"""Rank STL bodies by area and preview nested selections with one skeletonization."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
CACHE_DIR = WORKSPACE / ".cache"
(CACHE_DIR / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

LOCAL_SKELETOR = WORKSPACE / "skeletor"
if (LOCAL_SKELETOR / "skeletor" / "__init__.py").exists():
    sys.path.insert(0, str(LOCAL_SKELETOR))

import numpy as np
import pyvista as pv
import trimesh

import skeletor as sk


def output_path(prefix: Path, suffix: str) -> Path:
    return Path(f"{prefix}{suffix}")


def selection_size(component_count: int, percentage: int) -> int:
    return max(1, math.ceil(component_count * percentage / 100))


def read_surface(path: Path) -> pv.PolyData:
    loaded = pv.read(path, progress_bar=True)
    mesh = loaded if isinstance(loaded, pv.PolyData) else loaded.extract_surface()
    return mesh if mesh.is_all_triangles else mesh.triangulate(progress_bar=True)


def label_and_rank(mesh: pv.PolyData) -> tuple[pv.PolyData, list[dict[str, object]]]:
    labeled = mesh.connectivity("all", label_regions=True, progress_bar=True)
    sized = labeled.compute_cell_sizes(
        length=False,
        area=True,
        volume=False,
        progress_bar=True,
    )

    cell_regions = np.asarray(sized.cell_data["RegionId"], dtype=np.int64)
    areas = np.asarray(sized.cell_data["Area"], dtype=float)
    component_count = int(cell_regions.max()) + 1
    face_counts = np.bincount(cell_regions, minlength=component_count)
    surface_areas = np.bincount(cell_regions, weights=areas, minlength=component_count)

    region_order = np.argsort(-surface_areas, kind="stable")
    rank_by_region = np.empty(component_count, dtype=np.int64)
    rank_by_region[region_order] = np.arange(component_count)
    sized.cell_data["AreaRank"] = rank_by_region[cell_regions]

    point_regions = np.asarray(sized.point_data["RegionId"], dtype=np.int64)
    sized.point_data["AreaRank"] = rank_by_region[point_regions]
    bounds_min = np.full((component_count, 3), np.inf)
    bounds_max = np.full((component_count, 3), -np.inf)
    np.minimum.at(bounds_min, point_regions, np.asarray(sized.points))
    np.maximum.at(bounds_max, point_regions, np.asarray(sized.points))

    records: list[dict[str, object]] = []
    for rank, region_id in enumerate(region_order):
        records.append(
            {
                "component_id": int(region_id),
                "area_rank": rank + 1,
                "surface_area": float(surface_areas[region_id]),
                "face_count": int(face_counts[region_id]),
                "bounds_x_min": float(bounds_min[region_id, 0]),
                "bounds_x_max": float(bounds_max[region_id, 0]),
                "bounds_y_min": float(bounds_min[region_id, 1]),
                "bounds_y_max": float(bounds_max[region_id, 1]),
                "bounds_z_min": float(bounds_min[region_id, 2]),
                "bounds_z_max": float(bounds_max[region_id, 2]),
            }
        )
    return sized, records


def extract_top(labeled: pv.PolyData, keep_count: int) -> pv.PolyData:
    keep = np.asarray(labeled.cell_data["AreaRank"]) < keep_count
    return labeled.extract_cells(keep).extract_surface(algorithm="dataset_surface")


def to_trimesh(mesh: pv.PolyData) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.points),
        faces=np.asarray(mesh.regular_faces),
        process=False,
    )


def skeleton_node_ranks(skeleton: sk.Skeleton, mesh_ranks: np.ndarray) -> np.ndarray:
    mesh_map = np.asarray(skeleton.mesh_map, dtype=np.int64)
    if len(mesh_map) != len(mesh_ranks) or np.any(mesh_map < 0):
        raise RuntimeError("Skeletor returned an incomplete mesh-to-skeleton mapping")
    node_ranks = np.full(len(skeleton.vertices), -1, dtype=np.int64)
    node_ranks[mesh_map] = mesh_ranks
    if np.any(node_ranks < 0):
        raise RuntimeError("Could not associate every skeleton node with a mesh component")
    return node_ranks


def skeleton_lines(skeleton: sk.Skeleton, edge_mask: np.ndarray) -> pv.PolyData:
    edges = np.asarray(skeleton.edges, dtype=np.int64)[edge_mask]
    lines = np.column_stack((np.full(len(edges), 2), edges)).ravel()
    return pv.PolyData(np.asarray(skeleton.vertices), lines=lines)


def html_subplot_overlay(selections: list[dict[str, object]]) -> tuple[str, str]:
    positions = (
        "left:8px;top:8px",
        "left:calc(50% + 8px);top:8px",
        "left:8px;top:calc(50% + 8px)",
        "left:calc(50% + 8px);top:calc(50% + 8px)",
    )
    labels = []
    for selection, position in zip(selections, positions):
        labels.append(
            f'<div class="subplot-info" style="{position}">'
            f'<strong>Top {selection["percentage"]}% by surface area rank</strong><br>'
            f'{selection["component_count"]:,} bodies &nbsp; '
            f'{selection["surface_area_fraction"]:.1%} of total area<br>'
            f'{selection["skeleton_tree_count"]:,} trees &nbsp; '
            f'{selection["skeleton_node_count"]:,} nodes &nbsp; '
            f'{selection["skeleton_length"]:,.0f} length</div>'
        )
    style = (
        "<style>.subplot-info{position:fixed;z-index:10;padding:7px 9px;"
        "color:#111;background:rgba(255,255,255,.82);font:14px/1.35 sans-serif;"
        "border-radius:3px;pointer-events:none}</style>"
    )
    return style, "".join(labels)


def add_html_subplot_labels(html_path: Path, selections: list[dict[str, object]]) -> None:
    style, labels = html_subplot_overlay(selections)
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("</head>", f"{style}</head>", 1)
    html = re.sub(r"(<body[^>]*>)", rf"\1{labels}", html, count=1)
    html_path.write_text(html, encoding="utf-8")


def add_png_subplot_labels(png_path: Path, selections: list[dict[str, object]]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.open(png_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    title_size = max(26, image.width // 70)
    detail_size = max(22, image.width // 82)
    try:
        title_font = ImageFont.truetype("arialbd.ttf", title_size)
        detail_font = ImageFont.truetype("arial.ttf", detail_size)
    except OSError:
        title_font = ImageFont.load_default(size=title_size)
        detail_font = ImageFont.load_default(size=detail_size)

    panel_width = image.width // 2
    panel_height = image.height // 2
    header_height = title_size + 2 * detail_size + 28
    for index, selection in enumerate(selections):
        x = (index % 2) * panel_width
        y = (index // 2) * panel_height
        draw.rectangle(
            (x + 2, y + 2, x + panel_width - 2, y + header_height),
            fill="white",
        )
        draw.text(
            (x + 10, y + 7),
            f'Top {selection["percentage"]}% by surface area rank',
            fill="#111111",
            font=title_font,
        )
        draw.text(
            (x + 10, y + title_size + 10),
            f'{selection["component_count"]:,} bodies    '
            f'{selection["surface_area_fraction"]:.1%} of total area',
            fill="#111111",
            font=detail_font,
        )
        draw.text(
            (x + 10, y + title_size + detail_size + 15),
            f'{selection["skeleton_tree_count"]:,} trees    '
            f'{selection["skeleton_node_count"]:,} nodes    '
            f'{selection["skeleton_length"]:,.0f} length',
            fill="#111111",
            font=detail_font,
        )
    image.save(png_path)


def render_figure(
    skeleton: sk.Skeleton,
    node_ranks: np.ndarray,
    records: list[dict[str, object]],
    percentages: list[int],
    figure_path: Path,
    html_path: Path,
    show: bool,
) -> list[dict[str, object]]:
    shape = (2, math.ceil(len(percentages) / 2))
    plotter = pv.Plotter(shape=shape, off_screen=not show, window_size=(1800, 1200))
    edges = np.asarray(skeleton.edges, dtype=np.int64)
    edge_lengths = np.linalg.norm(
        np.asarray(skeleton.vertices)[edges[:, 0]] - np.asarray(skeleton.vertices)[edges[:, 1]],
        axis=1,
    )
    edge_ranks = node_ranks[edges[:, 0]]
    total_area = sum(float(record["surface_area"]) for record in records)
    selection_records: list[dict[str, object]] = []

    for index, percentage in enumerate(percentages):
        plotter.subplot(index // shape[1], index % shape[1])
        keep_count = selection_size(len(records), percentage)
        edge_mask = edge_ranks < keep_count
        lines = skeleton_lines(skeleton, edge_mask)
        kept_area = sum(float(record["surface_area"]) for record in records[:keep_count])
        kept_faces = sum(int(record["face_count"]) for record in records[:keep_count])
        kept_nodes = int(np.count_nonzero(node_ranks < keep_count))
        kept_roots = int(np.count_nonzero(node_ranks[np.asarray(skeleton.roots)] < keep_count))

        plotter.set_background("white")
        plotter.add_mesh(lines, color="#c43c39", line_width=2.0)
        selection_records.append(
            {
                "percentage": percentage,
                "component_count": keep_count,
                "face_count": kept_faces,
                "surface_area": kept_area,
                "surface_area_fraction": kept_area / total_area,
                "skeleton_tree_count": kept_roots,
                "skeleton_node_count": kept_nodes,
                "skeleton_edge_count": int(edge_mask.sum()),
                "skeleton_length": float(edge_lengths[edge_mask].sum()),
            }
        )

    plotter.link_views()
    plotter.view_isometric()
    plotter.reset_camera()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.export_html(html_path)
    add_html_subplot_labels(html_path, selection_records)
    if show:
        plotter.show(screenshot=figure_path)
    else:
        plotter.show(screenshot=figure_path, auto_close=True)
    add_png_subplot_labels(figure_path, selection_records)
    return selection_records


def write_component_csv(
    path: Path,
    records: list[dict[str, object]],
    percentages: list[int],
) -> None:
    cutoffs = {percentage: selection_size(len(records), percentage) for percentage in percentages}
    rows = []
    for record in records:
        row = dict(record)
        rank = int(record["area_rank"])
        row.update({f"included_top_{p}": rank <= cutoffs[p] for p in percentages})
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--percentages", nargs="+", type=int, default=[10, 20, 30, 40])
    parser.add_argument("--step-size", type=int, default=1)
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument("--show", action="store_true", help="Open the linked four-panel viewer.")
    args = parser.parse_args()

    percentages = sorted(set(args.percentages))
    if not percentages or percentages[0] < 1 or percentages[-1] > 100:
        raise ValueError("--percentages must contain values from 1 through 100")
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
    labeling_seconds = time.perf_counter() - stage
    print(f"Found and ranked {len(records):,} connected bodies in {labeling_seconds:.1f}s", flush=True)

    csv_path = output_path(prefix, ".components.csv")
    write_component_csv(csv_path, records, percentages)

    export_seconds: dict[str, float] = {}
    top_mesh: pv.PolyData | None = None
    for percentage in percentages:
        stage = time.perf_counter()
        keep_count = selection_size(len(records), percentage)
        selected = extract_top(labeled, keep_count)
        selected_path = output_path(prefix, f".top{percentage}_area.stl")
        selected.save(selected_path, binary=True, recompute_normals=True)
        export_seconds[str(percentage)] = time.perf_counter() - stage
        print(
            f"Wrote top {percentage}%: {selected_path} "
            f"({keep_count:,} bodies, {selected.n_cells:,} faces)",
            flush=True,
        )
        if percentage == percentages[-1]:
            top_mesh = selected

    assert top_mesh is not None
    stage = time.perf_counter()
    preview_mesh = to_trimesh(top_mesh)
    skeleton = sk.skeletonize.by_wavefront(
        preview_mesh,
        waves=1,
        step_size=args.step_size,
        progress=True,
    )
    skeleton_seconds = time.perf_counter() - stage
    print(
        f"Skeletonized once: {len(skeleton.roots):,} trees, "
        f"{len(skeleton.vertices):,} nodes in {skeleton_seconds:.1f}s",
        flush=True,
    )

    node_ranks = skeleton_node_ranks(
        skeleton,
        np.asarray(top_mesh.point_data["AreaRank"], dtype=np.int64),
    )
    figure_path = output_path(prefix, ".skeleton_preview.png")
    html_path = output_path(prefix, ".skeleton_preview.html")
    stage = time.perf_counter()
    selections = render_figure(
        skeleton,
        node_ranks,
        records,
        percentages,
        figure_path,
        html_path,
        args.show,
    )
    render_seconds = time.perf_counter() - stage

    report_path = output_path(prefix, ".selection_report.json")
    report = {
        "input": str(input_path),
        "input_points": int(mesh.n_points),
        "input_faces": int(mesh.n_cells),
        "component_count": len(records),
        "ranking": "descending surface area; percentages retain that percentage of component count",
        "percentages": percentages,
        "selections": selections,
        "timings_seconds": {
            "read": read_seconds,
            "label_and_rank": labeling_seconds,
            "exports": export_seconds,
            "skeletonize": skeleton_seconds,
            "render": render_seconds,
            "total": time.perf_counter() - started,
        },
        "outputs": {
            "components_csv": str(csv_path),
            "figure": str(figure_path),
            "interactive_html": str(html_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote preview: {figure_path}", flush=True)
    print(f"Wrote interactive preview: {html_path}", flush=True)
    print(f"Wrote report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
