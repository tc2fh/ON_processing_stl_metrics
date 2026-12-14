#!/usr/bin/env python3
"""Show translucent area-ranked bodies over a skeleton with node-area hover labels."""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import numpy as np
import pyvista as pv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from scripts.preview_component_skeletons import (
    extract_top,
    label_and_rank,
    read_surface,
    to_trimesh,
)
from scripts.skeletonize_stl_metrics import skeletonize_mesh

MESH_COLOR = "#4c78a8"
MESH_OPACITY = 0.80
SKELETON_COLOR = "#f28e2b"
SKELETON_OPACITY = 0.60


def float32_base64(values: np.ndarray) -> str:
    packed = np.asarray(values, dtype="<f4").tobytes()
    return base64.b64encode(packed).decode("ascii")


def prune_terminal_branches(
    edges: np.ndarray,
    node_count: int,
    max_nodes: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove leaf-to-junction paths with at most ``max_nodes`` non-junction nodes."""
    edges = np.asarray(edges, dtype=np.int64)
    if max_nodes <= 0:
        return np.arange(node_count), edges.copy(), 0

    neighbors: list[set[int]] = [set() for _ in range(node_count)]
    for a, b in edges:
        neighbors[int(a)].add(int(b))
        neighbors[int(b)].add(int(a))

    degree = np.fromiter((len(items) for items in neighbors), dtype=np.int64)
    removed: set[int] = set()
    pruned_branches = 0
    for leaf in np.flatnonzero(degree == 1):
        path = [int(leaf)]
        previous = -1
        current = int(leaf)
        while True:
            following = [node for node in neighbors[current] if node != previous]
            if not following:
                endpoint = current
                break
            endpoint = following[0]
            if degree[endpoint] != 2:
                break
            path.append(endpoint)
            previous, current = current, endpoint

        if degree[endpoint] >= 3 and len(path) <= max_nodes:
            removed.update(path)
            pruned_branches += 1

    kept_edges = edges[
        np.array(
            [int(a) not in removed and int(b) not in removed for a, b in edges],
            dtype=bool,
        )
    ]
    if not len(kept_edges):
        raise ValueError("Short-branch pruning removed every skeleton edge.")
    kept_nodes = np.unique(kept_edges)
    remap = np.full(node_count, -1, dtype=np.int64)
    remap[kept_nodes] = np.arange(len(kept_nodes))
    return kept_nodes, remap[kept_edges], pruned_branches


def write_swc(
    path: Path,
    coordinates: np.ndarray,
    radii: np.ndarray,
    edges: np.ndarray,
    source: str,
) -> None:
    """Write a skeleton as an SWC file with one breadth-first tree per connected component.

    Edges that would close a cycle cannot be stored in SWC; they are dropped, counted in a header
    comment and reported on stdout.

    Args:
        path: Destination SWC file.
        coordinates: (N, 3) node positions (x, y, z) in um.
        radii: (N,) node radii in um.
        edges: (E, 2) undirected edges as node indices.
        source: Description of the input, written into the header.

    Returns:
        None.
    """
    count = len(coordinates)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    component_count, labels = connected_components(graph, directed=False)
    parent = np.full(count, -1, dtype=np.int64)
    order: list[np.ndarray] = []
    for root in np.unique(labels, return_index=True)[1]:
        visited, predecessors = breadth_first_order(graph, root, directed=False)
        parent[visited] = predecessors[visited]
        order.append(visited)
    distinct_edges = len(np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0))
    dropped = distinct_edges - (count - component_count)
    if dropped:
        print(f"SWC stores trees: dropped {dropped} edge(s) that close cycles")
    swc_id = np.empty(count, dtype=np.int64)
    visit_order = np.concatenate(order)
    swc_id[visit_order] = np.arange(1, count + 1)
    lines = [
        "# SWC skeleton exported by scripts/visualize_top_bodies_skeleton_hover.py",
        f"# source: {source}",
        "# units: um (x y z radius); type 0 = undefined",
        f"# {count} nodes, {component_count} trees, parent -1 = root",
        f"# edges dropped because they close cycles: {dropped}",
        "# id type x y z radius parent",
    ]
    for node in visit_order:
        x, y, z = coordinates[node]
        parent_id = swc_id[parent[node]] if parent[node] >= 0 else -1
        lines.append(f"{swc_id[node]} 0 {x:.4f} {y:.4f} {z:.4f} {radii[node]:.4f} {parent_id}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def inject_hover_ui(
    html_path: Path,
    coordinates: np.ndarray,
    areas: np.ndarray,
    title: str,
    details: str,
) -> None:
    coordinate_data = float32_base64(coordinates)
    area_data = float32_base64(areas)
    style = f"""<style id="skeleton-hover-style">
#skeleton-hover-info{{position:fixed;left:12px;top:12px;z-index:20;padding:9px 12px;
background:rgba(255,255,255,.9);border-radius:5px;box-shadow:0 1px 5px rgba(0,0,0,.18);
color:#17202a;font:14px/1.4 sans-serif;pointer-events:none}}
#skeleton-hover-info strong{{font-size:17px}}
#skeleton-hover-tooltip{{position:fixed;display:none;z-index:30;padding:6px 9px;
background:rgba(184,95,0,.94);color:white;border-radius:4px;font:13px/1.3 sans-serif;
white-space:nowrap;pointer-events:none;transform:translate(12px,12px)}}
#skeleton-hover-info .mesh-key{{color:{MESH_COLOR}}}
#skeleton-hover-info .skeleton-key{{color:{SKELETON_COLOR}}}
</style>"""
    info = (
        f'<div id="skeleton-hover-info"><strong>{title}</strong><br>{details}<br>'
        '<span class="mesh-key">Blue: translucent mesh</span> · '
        '<span class="skeleton-key">Orange: skeleton</span><br>'
        "Hover near an orange node for cross-sectional area<br>"
        "Drag: rotate · Middle-drag: pan · Wheel: zoom</div>"
        '<div id="skeleton-hover-tooltip"></div>'
    )
    info_json = json.dumps(info)
    script = f"""<script id="skeleton-hover-script">
(() => {{
  const uiMarkup = {info_json};
  const coordinateBase64 = "{coordinate_data}";
  const areaBase64 = "{area_data}";
  const decodeFloat32 = (encoded) => {{
    const binary = atob(encoded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }};
  const coordinates = decodeFloat32(coordinateBase64);
  const areas = decodeFloat32(areaBase64);
  let tooltip = null;
  const cellSize = 20;
  const hoverRadius2 = 12 * 12;
  let projected = null;
  let grid = null;
  let projectionDirty = true;

  const scene = () => {{
    const renderWindow = globalThis.renderWindow || globalThis.global?.renderWindow;
    if (!renderWindow || typeof renderWindow.getRenderers !== "function") return null;
    const renderers = renderWindow.getRenderers();
    const view = renderWindow.getViews()[0];
    const canvas = view?.getCanvas?.() || document.querySelector("canvas");
    const renderer = renderers.reduce((best, candidate) => {{
      const actorCount = candidate.getActors?.().length || 0;
      const bestCount = best?.getActors?.().length || 0;
      return actorCount > bestCount ? candidate : best;
    }}, null);
    const actorCount = renderer?.getActors?.().length || 0;
    return actorCount >= 3 && view && canvas ? {{ renderWindow, renderer, view, canvas }} : null;
  }};

  const rebuildProjection = (current) => {{
    const rect = current.canvas.getBoundingClientRect();
    const viewSize = current.view.getFramebufferSize?.() || current.view.getSize();
    if (!rect.width || !rect.height || !viewSize[0] || !viewSize[1]) return false;
    const count = areas.length;
    projected = new Float32Array(count * 2);
    grid = new Map();
    for (let index = 0; index < count; index += 1) {{
      const offset = index * 3;
      const display = current.view.worldToDisplay(
        coordinates[offset], coordinates[offset + 1], coordinates[offset + 2], current.renderer
      );
      const x = display[0] * rect.width / viewSize[0];
      const y = rect.height - display[1] * rect.height / viewSize[1];
      projected[index * 2] = x;
      projected[index * 2 + 1] = y;
      if (x < -cellSize || x > rect.width + cellSize ||
          y < -cellSize || y > rect.height + cellSize) continue;
      const key = `${{Math.floor(x / cellSize)}},${{Math.floor(y / cellSize)}}`;
      const bucket = grid.get(key);
      if (bucket) bucket.push(index); else grid.set(key, [index]);
    }}
    projectionDirty = false;
    return true;
  }};

  const nearestNode = (x, y) => {{
    const gx = Math.floor(x / cellSize);
    const gy = Math.floor(y / cellSize);
    let best = -1;
    let bestDistance2 = hoverRadius2;
    for (let dx = -1; dx <= 1; dx += 1) {{
      for (let dy = -1; dy <= 1; dy += 1) {{
        const bucket = grid.get(`${{gx + dx}},${{gy + dy}}`) || [];
        for (const index of bucket) {{
          const px = projected[index * 2];
          const py = projected[index * 2 + 1];
          const distance2 = (px - x) ** 2 + (py - y) ** 2;
          if (distance2 < bestDistance2) {{ best = index; bestDistance2 = distance2; }}
        }}
      }}
    }}
    return best;
  }};

  const attach = (attempt = 0) => {{
    const current = scene();
    if (!current) {{
      if (attempt < 300) setTimeout(() => attach(attempt + 1), 100);
      return;
    }}
    if (!document.getElementById("skeleton-hover-info")) {{
      document.body.insertAdjacentHTML("beforeend", uiMarkup);
    }}
    tooltip = document.getElementById("skeleton-hover-tooltip");
    current.renderer.getActiveCamera().onModified(() => {{
      projectionDirty = true;
      tooltip.style.display = "none";
    }});
    new ResizeObserver(() => {{ projectionDirty = true; }}).observe(current.canvas);
    current.canvas.addEventListener("pointermove", (event) => {{
      if (event.buttons) {{ tooltip.style.display = "none"; return; }}
      if (projectionDirty && !rebuildProjection(current)) return;
      const rect = current.canvas.getBoundingClientRect();
      const index = nearestNode(event.clientX - rect.left, event.clientY - rect.top);
      if (index < 0 || !Number.isFinite(areas[index])) {{
        tooltip.style.display = "none";
        return;
      }}
      tooltip.textContent = `Cross-sectional area: ${{areas[index].toLocaleString(undefined, {{maximumFractionDigits: 1}})}} µm²`;
      tooltip.style.left = `${{event.clientX}}px`;
      tooltip.style.top = `${{event.clientY}}px`;
      tooltip.style.display = "block";
    }});
    current.canvas.addEventListener("pointerleave", () => {{ tooltip.style.display = "none"; }});
    globalThis.skeletonHover = {{
      rebuild: () => rebuildProjection(current),
      nodeCount: areas.length,
      screenPosition: (index) => {{
        if (projectionDirty) rebuildProjection(current);
        return [projected[index * 2], projected[index * 2 + 1]];
      }}
    }};
  }};
  attach();
}})();
</script>"""

    html = html_path.read_text(encoding="utf-8")
    html = html.replace("</head>", f"{style}</head>", 1)
    html = re.sub(r"(<body[^>]*>)", rf"\1{info}", html, count=1)
    html = html.replace("</body>", f"{script}</body>", 1)
    html_path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--n-rays", type=int, default=20)
    parser.add_argument(
        "--prune-terminal-branch-nodes",
        type=int,
        default=0,
        metavar="N",
        help="remove terminal branches containing N or fewer non-junction nodes",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--swc", type=Path, help="also write the final skeleton as an SWC file")
    args = parser.parse_args()

    if args.count < 1 or args.n_rays < 1 or args.prune_terminal_branch_nodes < 0:
        raise ValueError("--count and --n-rays must be at least 1")
    input_path = args.input.resolve()
    prune_suffix = (
        f"_pruned{args.prune_terminal_branch_nodes}"
        if args.prune_terminal_branch_nodes
        else ""
    )
    output = args.output or input_path.with_name(
        f"{input_path.stem}.top{args.count}_bodies_skeleton{prune_suffix}_hover.html"
    )

    started = time.perf_counter()
    mesh = read_surface(input_path)
    labeled, records = label_and_rank(mesh)
    keep_count = min(args.count, len(records))
    selected = extract_top(labeled, keep_count)
    skeleton = skeletonize_mesh(
        to_trimesh(selected),
        waves=1,
        step_size=1,
        radius_method="ray",
        n_rays=args.n_rays,
        cleanup=True,
        mesh_fix=False,
    )
    original_coordinates = np.asarray(skeleton.vertices, dtype=np.float32)
    radii = skeleton.swc.set_index("node_id").loc[
        np.arange(len(original_coordinates)), "radius"
    ].to_numpy(dtype=np.float32)
    kept_node_ids, pruned_edges, pruned_branch_count = prune_terminal_branches(
        skeleton.edges,
        len(original_coordinates),
        args.prune_terminal_branch_nodes,
    )
    coordinates = original_coordinates[kept_node_ids]
    areas = np.pi * radii[kept_node_ids] ** 2

    line_cells = np.column_stack(
        (np.full(len(pruned_edges), 2, dtype=np.int64), pruned_edges)
    ).ravel()
    lines = pv.PolyData(coordinates, lines=line_cells)
    nodes = pv.PolyData(coordinates)
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    plotter.set_background("white")
    plotter.add_mesh(selected, color=MESH_COLOR, opacity=MESH_OPACITY, show_edges=False)
    plotter.add_mesh(
        lines,
        color=SKELETON_COLOR,
        opacity=SKELETON_OPACITY,
        line_width=2.5,
    )
    plotter.add_mesh(
        nodes,
        color=SKELETON_COLOR,
        opacity=SKELETON_OPACITY,
        point_size=5,
        render_points_as_spheres=True,
    )
    plotter.add_axes()
    plotter.view_isometric()
    plotter.reset_camera()
    output.parent.mkdir(parents=True, exist_ok=True)
    plotter.export_html(output)
    plotter.close()

    selected_area = sum(float(record["surface_area"]) for record in records[:keep_count])
    total_area = sum(float(record["surface_area"]) for record in records)
    area_percent = 100.0 * selected_area / total_area
    details = (
        f"{keep_count:,} largest bodies · {selected.n_cells:,} mesh faces · "
        f"{len(coordinates):,} skeleton nodes · "
        f"{pruned_branch_count:,} terminal branches pruned (≤{args.prune_terminal_branch_nodes} nodes) · "
        f"area = πr² ({args.n_rays}-ray radius)"
    )
    inject_hover_ui(output, coordinates, areas, input_path.stem, details)
    if args.swc:
        write_swc(
            args.swc,
            coordinates,
            radii[kept_node_ids],
            pruned_edges,
            f"{input_path.name}, top {keep_count} bodies, terminal branches <= "
            f"{args.prune_terminal_branch_nodes} nodes pruned",
        )
        print(f"Wrote SWC: {args.swc.resolve()}")

    report_path = output.with_suffix(".json")
    report = {
        "input": str(input_path),
        "output": str(output.resolve()),
        "selected_body_count": keep_count,
        "selected_mesh_face_count": int(selected.n_cells),
        "selected_surface_area_percent": area_percent,
        "original_skeleton_node_count": len(original_coordinates),
        "original_skeleton_edge_count": len(skeleton.edges),
        "skeleton_node_count": len(coordinates),
        "skeleton_edge_count": len(pruned_edges),
        "prune_terminal_branch_max_nodes": args.prune_terminal_branch_nodes,
        "pruned_terminal_branch_count": pruned_branch_count,
        "pruned_node_count": int(len(original_coordinates) - len(coordinates)),
        "radius_method": "ray",
        "n_rays": args.n_rays,
        "cross_sectional_area": "pi * radius^2",
        "finite_area_node_count": int(np.isfinite(areas).sum()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote HTML: {output.resolve()}")
    print(f"Wrote report: {report_path.resolve()}")
    print(details.replace("π", "pi").replace("≤", "<="))


if __name__ == "__main__":
    main()
