#!/usr/bin/env python3
"""Export the largest mesh bodies by surface area as a standalone VTK.js HTML."""

from __future__ import annotations

import argparse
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

from scripts.preview_component_skeletons import (
    extract_top,
    label_and_rank,
    read_surface,
)


def add_html_overlay(path: Path, title: str, details: str) -> None:
    style = """<style id="largest-components-style">
#largest-components-info{position:fixed;left:12px;top:12px;z-index:10;padding:9px 12px;
background:rgba(255,255,255,.9);border-radius:5px;box-shadow:0 1px 5px rgba(0,0,0,.18);
color:#17202a;font:14px/1.4 sans-serif;pointer-events:none}
#largest-components-info strong{font-size:17px}
</style>"""
    block = (
        '<div id="largest-components-info">'
        f"<strong>{title}</strong><br>{details}<br>"
        "Drag: rotate · Middle-drag: pan · Wheel: zoom</div>"
    )
    html = path.read_text(encoding="utf-8")
    html = html.replace("</head>", f"{style}</head>", 1)
    html = re.sub(r"(<body[^>]*>)", rf"\1{block}", html, count=1)
    path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.count < 1:
        raise ValueError("--count must be at least 1")
    input_path = args.input.resolve()
    output = args.output or input_path.with_name(
        f"{input_path.stem}.top{args.count}_bodies_by_area.html"
    )

    started = time.perf_counter()
    mesh = read_surface(input_path)
    labeled, records = label_and_rank(mesh)
    keep_count = min(args.count, len(records))
    selected = extract_top(labeled, keep_count)
    selected.cell_data["Surface-area rank"] = (
        np.asarray(selected.cell_data["AreaRank"], dtype=np.int32) + 1
    )

    selected_area = sum(float(record["surface_area"]) for record in records[:keep_count])
    total_area = sum(float(record["surface_area"]) for record in records)
    area_percent = 100.0 * selected_area / total_area

    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    plotter.set_background("white")
    plotter.add_mesh(
        selected,
        scalars="Surface-area rank",
        preference="cell",
        cmap="tab20",
        categories=True,
        interpolate_before_map=False,
        show_edges=False,
        scalar_bar_args={"title": "Surface-area rank", "n_labels": keep_count},
    )
    plotter.add_axes()
    plotter.view_isometric()
    plotter.reset_camera()
    output.parent.mkdir(parents=True, exist_ok=True)
    plotter.export_html(output)
    plotter.close()

    details = (
        f"{keep_count:,} largest bodies · {selected.n_cells:,} faces · "
        f"{area_percent:.1f}% of total surface area"
    )
    add_html_overlay(output, input_path.stem, details)

    report_path = output.with_suffix(".json")
    report = {
        "input": str(input_path),
        "output": str(output.resolve()),
        "ranking": "descending connected-component surface area",
        "selected_body_count": keep_count,
        "total_body_count": len(records),
        "selected_face_count": int(selected.n_cells),
        "selected_surface_area": selected_area,
        "total_surface_area": total_area,
        "selected_surface_area_percent": area_percent,
        "elapsed_seconds": time.perf_counter() - started,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote HTML: {output.resolve()}")
    print(f"Wrote report: {report_path.resolve()}")
    print(details)


if __name__ == "__main__":
    main()
