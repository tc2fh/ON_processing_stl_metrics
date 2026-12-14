"""Export chosen mesh bodies, named by their surface-area rank, as a standalone VTK.js HTML page.

Companion of scripts/export_largest_components_html.py (which shows the N largest bodies): the bodies are ranked the
same way (connected components by descending surface area, rank 1 = largest) and keep the colour they have on the
"top 20" page (matplotlib tab20, colour number = rank - 1).

Usage:  python -m scripts.export_selected_bodies_html MESH.stl --ranks 1 3 [--output PAGE.html] [--stl BODIES.stl]
Writes the page and a small JSON report next to it; with --stl also the chosen bodies as one binary STL file.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.colors
import numpy as np
import pyvista as pv

from scripts.preview_component_skeletons import label_and_rank, read_surface


def add_overlay(path: Path, html: str) -> None:
    """Add an information box to an exported VTK.js page. The viewer replaces the content of the page body when it
    starts, so the box is put back by a script whenever it is no longer in the page.

    Args:
        path (Path): exported HTML file, changed in place.
        html (str): content of the box (HTML).
    """
    style = (
        "position:fixed;left:12px;top:12px;z-index:10;padding:9px 12px;background:rgba(255,255,255,.9);"
        "border-radius:5px;box-shadow:0 1px 5px rgba(0,0,0,.18);color:#17202a;font:14px/1.5 sans-serif;"
        "pointer-events:none"
    )
    script = (
        "<script>(function(){var box=document.createElement('div');box.style.cssText=" + json.dumps(style) + ";"
        "box.innerHTML=" + json.dumps(html) + ";function put(){if(document.body&&!box.isConnected)"
        "document.body.appendChild(box);}new MutationObserver(put).observe(document.documentElement,"
        "{childList:true,subtree:true});window.addEventListener('load',put);put();})();</script>"
    )
    page = path.read_text(encoding="utf-8")
    if "</head>" not in page:
        raise ValueError(f"{path} has no </head> to put the information box before")
    path.write_text(page.replace("</head>", script + "</head>", 1), encoding="utf-8")


def export(input_path: Path, ranks: list[int], output: Path, stl: Path | None = None) -> dict:
    """Write the page with the chosen bodies, and their mesh if asked for.

    Args:
        input_path (Path): surface mesh file (STL).
        ranks (list[int]): surface-area ranks of the bodies to show, 1 = largest; no repeats.
        output (Path): HTML file to write.
        stl (Path | None): binary STL file to write with the chosen bodies (in the order of their faces in the
            input mesh); None writes no mesh.

    Returns:
        dict: the report (also written as JSON next to the page): per body its rank, faces and surface area; the
            files by name only, so the report reads the same on every machine.

    Raises:
        ValueError: a rank is repeated, below 1 or above the number of bodies.
    """
    labeled, records = label_and_rank(read_surface(input_path))
    if len(set(ranks)) != len(ranks) or min(ranks) < 1 or max(ranks) > len(records):
        raise ValueError(f"ranks must be distinct and lie between 1 and {len(records)}, got {ranks}")
    cell_rank = np.asarray(labeled.cell_data["AreaRank"])
    colors = matplotlib.colormaps["tab20"].colors
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    plotter.set_background("white")
    bodies = []
    for rank in ranks:
        body = labeled.extract_cells(cell_rank == rank - 1).extract_surface(algorithm="dataset_surface")
        plotter.add_mesh(body, color=colors[(rank - 1) % len(colors)], show_edges=False)
        bodies.append(
            {"rank": rank, "faces": int(body.n_cells), "surface_area": float(records[rank - 1]["surface_area"])}
        )
    plotter.add_axes()
    plotter.view_isometric()
    plotter.reset_camera()
    output.parent.mkdir(parents=True, exist_ok=True)
    plotter.export_html(output)
    plotter.close()
    if stl is not None:
        chosen = np.isin(cell_rank, [rank - 1 for rank in ranks])
        stl.parent.mkdir(parents=True, exist_ok=True)
        labeled.extract_cells(chosen).extract_surface(algorithm="dataset_surface").save(stl, binary=True)

    total = sum(float(record["surface_area"]) for record in records)
    percent = 100.0 * sum(b["surface_area"] for b in bodies) / total
    names = ", ".join(str(r) for r in ranks[:-1]) + (" and " if len(ranks) > 1 else "") + str(ranks[-1])
    details = (
        f"Bod{'ies' if len(ranks) > 1 else 'y'} {names} by surface area · {sum(b['faces'] for b in bodies):,} faces · "
        f"{percent:.1f}% of total surface area"
    )
    legend = "".join(
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;'
        f'background:{matplotlib.colors.to_hex(colors[(r - 1) % len(colors)])}"></span>Body {r}<br>'
        for r in ranks
    )
    add_overlay(output, f"<strong>{input_path.stem}</strong><br>{details}<br>{legend}Drag: rotate · Wheel: zoom")
    report = {
        "input": input_path.name, "output": output.name, **({"stl": stl.name} if stl is not None else {}),
        "ranking": "descending connected-component surface area, rank 1 = largest",
        "bodies": bodies, "total_body_count": len(records), "total_surface_area": total,
        "selected_surface_area_percent": percent,
    }  # fmt: skip
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Command line entry.

    Args:
        argv (list[str] | None): arguments without the program name; None reads sys.argv.

    Returns:
        int: 0 when the page was written, 2 for a wrong rank or a missing mesh file.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path, help="surface mesh file (STL)")
    parser.add_argument("--ranks", type=int, nargs="+", required=True, help="surface-area ranks to show, 1 = largest")
    parser.add_argument("--output", type=Path, help="HTML file (default: next to the mesh, named by the ranks)")
    parser.add_argument("--stl", type=Path, help="also write the chosen bodies as one binary STL file")
    args = parser.parse_args(argv)
    input_path = args.input.resolve()
    tag = "_".join(str(r) for r in args.ranks)
    output = args.output or input_path.with_name(f"{input_path.stem}.bodies_{tag}_by_area.html")
    if not input_path.is_file():
        print(f"error: no mesh file {input_path}", file=sys.stderr)
        return 2
    try:
        report = export(input_path, args.ranks, output, args.stl)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"wrote {output.resolve()} ({report['selected_surface_area_percent']:.1f}% of the total surface area)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
