#!/usr/bin/env python3
"""Compare node-ranked trees over the area-ranked top-10% skeleton network."""

from __future__ import annotations

import argparse
import csv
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

import skeletor as sk
from scripts.export_top_trees_by_nodes import extract_component_ranks
from scripts.preview_component_skeletons import (
    label_and_rank,
    output_path,
    read_surface,
    selection_size,
    skeleton_lines,
    skeleton_node_ranks,
    to_trimesh,
)

AREA_COLOR = "#f2a65a"
TREE_COLOR = "#102a43"

TOGGLE_STYLE = f"""<style id="network-toggle-style">
#network-toggle-controls{{position:fixed;left:50%;bottom:14px;transform:translateX(-50%);
z-index:20;display:flex;align-items:center;gap:14px;padding:9px 13px;color:#17202a;
background:rgba(255,255,255,.94);border:1px solid #c8c8c8;border-radius:7px;
box-shadow:0 2px 8px rgba(0,0,0,.18);font:14px/1.2 sans-serif;user-select:none}}
#network-toggle-controls label{{display:flex;align-items:center;gap:6px;cursor:pointer;white-space:nowrap}}
#network-toggle-controls input{{width:17px;height:17px;margin:0;cursor:pointer}}
#network-toggle-controls .swatch{{width:22px;height:4px;border-radius:2px}}
#network-toggle-controls .orange{{background:{AREA_COLOR}}}
#network-toggle-controls .navy{{background:{TREE_COLOR}}}
#network-toggle-controls .interaction-hint{{padding-left:2px;color:#555;white-space:nowrap}}
@media(max-width:760px){{#network-toggle-controls{{gap:9px;font-size:12px}}
#network-toggle-controls .interaction-hint{{display:none}}}}
</style>"""

TOGGLE_CONTROLS = """<div id="network-toggle-controls" role="group" aria-label="Network visibility">
<label><input id="toggle-area-network" type="checkbox" checked><span class="swatch orange"></span>Light orange</label>
<label><input id="toggle-tree-network" type="checkbox" checked><span class="swatch navy"></span>Navy</label>
<span class="interaction-hint">Drag: rotate · Middle-drag: pan · Wheel: zoom</span>
</div>"""

TOGGLE_SCRIPT = f"""<script id="network-toggle-script">
(() => {{
  const targets = {{
    area: {{ color: [{int(AREA_COLOR[1:3], 16) / 255:.9f}, {int(AREA_COLOR[3:5], 16) / 255:.9f}, {int(AREA_COLOR[5:7], 16) / 255:.9f}], input: "toggle-area-network" }},
    tree: {{ color: [{int(TREE_COLOR[1:3], 16) / 255:.9f}, {int(TREE_COLOR[3:5], 16) / 255:.9f}, {int(TREE_COLOR[5:7], 16) / 255:.9f}], input: "toggle-tree-network" }}
  }};
  const state = {{ area: true, tree: true }};
  const matches = (actual, expected) => actual && actual.length >= 3 &&
    expected.every((value, index) => Math.abs(actual[index] - value) < 0.02);

  function applyVisibility() {{
    const renderWindow = globalThis.renderWindow || globalThis.global?.renderWindow;
    if (!renderWindow || typeof renderWindow.getRenderers !== "function") return 0;
    let matched = 0;
    renderWindow.getRenderers().forEach((renderer) => {{
      const actors = typeof renderer.getActors === "function" ? renderer.getActors() : [];
      actors.forEach((actor) => {{
        const property = typeof actor.getProperty === "function" ? actor.getProperty() : null;
        const color = property && typeof property.getColor === "function" ? property.getColor() : null;
        Object.entries(targets).forEach(([name, target]) => {{
          if (matches(color, target.color)) {{
            actor.setVisibility(state[name]);
            matched += 1;
          }}
        }});
      }});
    }});
    if (matched && typeof renderWindow.render === "function") renderWindow.render();
    return matched;
  }}

  Object.entries(targets).forEach(([name, target]) => {{
    const input = document.getElementById(target.input);
    input.addEventListener("change", () => {{
      state[name] = input.checked;
      applyVisibility();
    }});
  }});
  const controls = document.getElementById("network-toggle-controls");
  ["pointerdown", "pointerup", "click", "wheel"].forEach((eventName) =>
    controls.addEventListener(eventName, (event) => event.stopPropagation())
  );

  let attempts = 0;
  const waitForScene = () => {{
    const matched = applyVisibility();
    if (matched < 8 && attempts++ < 300) setTimeout(waitForScene, 100);
  }};
  waitForScene();
  globalThis.networkVisibility = {{ state, apply: applyVisibility }};
}})();
</script>"""


def tree_order_from_rows(rows) -> np.ndarray:
    ranked: list[tuple[int, int]] = []
    for row in rows:
        ranked.append((int(row["tree_node_rank"]), int(row["area_rank"]) - 1))
    ranked.sort()
    return np.asarray([area_rank for _, area_rank in ranked], dtype=np.int64)


def load_tree_order(path: Path) -> np.ndarray:
    with path.open(newline="") as stream:
        return tree_order_from_rows(csv.DictReader(stream))


def inject_html_toggles(html_path: Path) -> None:
    """Add independent area/tree visibility controls to an exported VTK.js view."""
    html = html_path.read_text(encoding="utf-8")
    style_pattern = r'<style\s+id="network-toggle-style"[^>]*>.*?</style>'
    controls_pattern = r'<div\s+id="network-toggle-controls"[^>]*>.*?</div>'
    script_pattern = r'<script\s+id="network-toggle-script"[^>]*>.*?</script>'
    if re.search(style_pattern, html, flags=re.DOTALL):
        html = re.sub(style_pattern, lambda _: TOGGLE_STYLE, html, count=1, flags=re.DOTALL)
    else:
        html = html.replace("</head>", f"{TOGGLE_STYLE}</head>", 1)
    if re.search(controls_pattern, html, flags=re.DOTALL):
        html = re.sub(
            controls_pattern,
            lambda _: TOGGLE_CONTROLS,
            html,
            count=1,
            flags=re.DOTALL,
        )
    else:
        html = re.sub(r"(<body[^>]*>)", rf"\1{TOGGLE_CONTROLS}", html, count=1)
    if re.search(script_pattern, html, flags=re.DOTALL):
        html = re.sub(script_pattern, lambda _: TOGGLE_SCRIPT, html, count=1, flags=re.DOTALL)
    else:
        html = html.replace("</body>", f"{TOGGLE_SCRIPT}</body>", 1)
    html_path.write_text(html, encoding="utf-8")


def inject_html_labels(html_path: Path, labels: list[dict[str, str]]) -> None:
    positions = (
        "left:8px;top:8px",
        "left:calc(50% + 8px);top:8px",
        "left:8px;top:calc(50% + 8px)",
        "left:calc(50% + 8px);top:calc(50% + 8px)",
    )
    blocks = []
    for label, position in zip(labels, positions):
        blocks.append(
            f'<div class="subplot-info" style="{position}">'
            f'<strong>{label["title"]}</strong><br>'
            f'<span style="color:{TREE_COLOR}">{label["tree_line"]}</span><br>'
            f'<span style="color:#b85f00">{label["area_line"]}</span></div>'
        )
    style = (
        "<style>.subplot-info{position:fixed;z-index:10;padding:7px 9px;"
        "color:#111;background:rgba(255,255,255,.84);font:14px/1.35 sans-serif;"
        "border-radius:3px;pointer-events:none}</style>"
    )
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("</head>", f"{style}</head>", 1)
    html = re.sub(r"(<body[^>]*>)", rf"\1{''.join(blocks)}", html, count=1)
    html_path.write_text(html, encoding="utf-8")
    inject_html_toggles(html_path)


def add_png_labels(png_path: Path, labels: list[dict[str, str]]) -> None:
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
    for index, label in enumerate(labels):
        x = (index % 2) * panel_width
        y = (index // 2) * panel_height
        draw.rectangle((x + 2, y + 2, x + panel_width - 2, y + header_height), fill="white")
        draw.text((x + 10, y + 7), label["title"], fill="#111111", font=title_font)
        draw.text(
            (x + 10, y + title_size + 10),
            label["tree_line"],
            fill=TREE_COLOR,
            font=detail_font,
        )
        draw.text(
            (x + 10, y + title_size + detail_size + 15),
            label["area_line"],
            fill="#b85f00",
            font=detail_font,
        )
    image.save(png_path)


def render_overlay(
    skeleton: sk.Skeleton,
    node_area_ranks: np.ndarray,
    tree_order: np.ndarray,
    background_count: int,
    counts: list[int],
    png_path: Path,
    html_path: Path,
) -> list[dict[str, object]]:
    edges = np.asarray(skeleton.edges, dtype=np.int64)
    edge_area_ranks = node_area_ranks[edges[:, 0]]
    edge_lengths = np.linalg.norm(
        np.asarray(skeleton.vertices)[edges[:, 0]] - np.asarray(skeleton.vertices)[edges[:, 1]],
        axis=1,
    )
    background_mask = edge_area_ranks < background_count
    background_lines = skeleton_lines(skeleton, background_mask)
    plotter = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(1800, 1200))
    labels: list[dict[str, str]] = []
    selections: list[dict[str, object]] = []

    for index, count in enumerate(counts):
        plotter.subplot(index // 2, index % 2)
        selected_ranks = tree_order[:count]
        node_mask = np.isin(node_area_ranks, selected_ranks)
        edge_mask = np.isin(edge_area_ranks, selected_ranks)
        top_lines = skeleton_lines(skeleton, edge_mask)
        node_count = int(node_mask.sum())
        length = float(edge_lengths[edge_mask].sum())
        plotter.set_background("white")
        plotter.add_mesh(background_lines, color=AREA_COLOR, line_width=1.2, opacity=0.62)
        plotter.add_mesh(top_lines, color=TREE_COLOR, line_width=2.5)
        labels.append(
            {
                "title": f"Top {count} trees by skeleton node count",
                "tree_line": f"Navy: {count} trees    {node_count:,} nodes    {length:,.0f} length",
                "area_line": f"Light orange: area-ranked top 10% ({background_count:,} trees)",
            }
        )
        selections.append(
            {
                "tree_count": count,
                "skeleton_node_count": node_count,
                "skeleton_edge_count": int(edge_mask.sum()),
                "skeleton_length": length,
            }
        )

    plotter.link_views()
    plotter.view_isometric()
    plotter.reset_camera()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.export_html(html_path)
    inject_html_labels(html_path, labels)
    plotter.show(screenshot=png_path, auto_close=True)
    add_png_labels(png_path, labels)
    return selections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--ranking-csv", type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=[10, 25, 50, 100])
    parser.add_argument("--step-size", type=int, default=1)
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument(
        "--update-html-only",
        action="store_true",
        help="add visibility controls to the existing HTML without rebuilding the skeleton",
    )
    args = parser.parse_args()

    counts = sorted(set(args.counts))
    if counts != [10, 25, 50, 100]:
        raise ValueError("This four-panel comparison expects --counts 10 25 50 100")
    input_path = args.input.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    prefix = args.output_prefix or input_path.with_suffix("")
    if args.update_html_only:
        html_path = output_path(prefix, ".tree_node_overlay_preview.html")
        if not html_path.is_file():
            raise FileNotFoundError(html_path)
        inject_html_toggles(html_path)
        print(f"Updated HTML controls: {html_path}")
        return
    ranking_csv = args.ranking_csv or output_path(prefix, ".tree_node_ranking.csv")
    if not ranking_csv.is_file():
        raise FileNotFoundError(ranking_csv)

    started = time.perf_counter()
    mesh = read_surface(input_path)
    labeled, records = label_and_rank(mesh)
    tree_order = load_tree_order(ranking_csv)
    if len(tree_order) != len(records):
        raise RuntimeError("Ranking CSV component count does not match the STL")

    background_count = selection_size(len(records), 10)
    union_ranks = np.union1d(np.arange(background_count), tree_order[: counts[-1]])
    union_mesh = extract_component_ranks(labeled, union_ranks)
    stage = time.perf_counter()
    skeleton = sk.skeletonize.by_wavefront(
        to_trimesh(union_mesh),
        waves=1,
        step_size=args.step_size,
        progress=True,
    )
    skeleton_seconds = time.perf_counter() - stage
    node_area_ranks = skeleton_node_ranks(
        skeleton,
        np.asarray(union_mesh.point_data["AreaRank"], dtype=np.int64),
    )

    png_path = output_path(prefix, ".tree_node_overlay_preview.png")
    html_path = output_path(prefix, ".tree_node_overlay_preview.html")
    selections = render_overlay(
        skeleton,
        node_area_ranks,
        tree_order,
        background_count,
        counts,
        png_path,
        html_path,
    )
    report_path = output_path(prefix, ".tree_node_overlay_report.json")
    report = {
        "input": str(input_path),
        "ranking_csv": str(ranking_csv),
        "background": {
            "ranking": "top 10% of bodies by descending surface area",
            "tree_count": background_count,
            "color": AREA_COLOR,
        },
        "foreground": {
            "ranking": "descending skeleton node count",
            "color": TREE_COLOR,
            "selections": selections,
        },
        "union_component_count": len(union_ranks),
        "union_face_count": int(union_mesh.n_cells),
        "timings_seconds": {
            "skeletonize_union": skeleton_seconds,
            "total": time.perf_counter() - started,
        },
        "outputs": {"png": str(png_path), "interactive_html": str(html_path)},
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Skeletonized {len(union_ranks):,} union bodies and {union_mesh.n_cells:,} faces "
        f"in {skeleton_seconds:.1f}s",
        flush=True,
    )
    print(f"Wrote PNG: {png_path}", flush=True)
    print(f"Wrote HTML: {html_path}", flush=True)
    print(f"Wrote report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
