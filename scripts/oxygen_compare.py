"""Compare saved oxygen runs: one interactive page and a folder of figures for slides.

Run:  python -m scripts.oxygen_compare MANIFEST.json OUT_DIR

The manifest names the runs to compare (each reduced beforehand with `scripts/oxygen_reduce.py`) and holds every text
of the page, so this script knows nothing about a particular study:
  title, intro (HTML), status [{kind: info|warning|success, head, text}], method [{head, html}], notes {profile},
  findings (optional) [{head, text (HTML)}]: numbered statements shown under the status boxes,
  control {case, pressure_mmhg}: the run every difference refers to,
  tree (optional): folder with the Network.dat of the control network, for the picture of the vessels,
  zinn_haller {x_um, low_um, high_um}: where the circle of Zinn-Haller most likely lies along x and its range,
  cases [{id, label, dash?, neutral?}]: a case is one treatment of the vessels (for example "rigid");
        neutral cases are drawn grey, dashed ones with a dashed line,
  groups [{id, label, cases [ids], ordered?, note?}]: which cases are compared together; an ordered group (for
        example a regulation capacity of 0 to 100%) is drawn in one hue from light to dark,
  runs [{case, pressure_mmhg, viz, summary}]: the reduced file of a run and the .json that
        `scripts/oxygen_whole_tree.py` wrote next to it (paths relative to the manifest's folder).
OUT_DIR receives index.html (self-contained apart from the style sheets it loads from a CDN; the page template is
`scripts/oxygen_compare_page.html`), and figures/*.png with white background for slides:
  along_x_<group>_<pressure>mmHg_<cells>.png   summed tension of every YZ slice against x, one line per case
  along_x_<case>_pressures_<cells>.png         the same, one line per inlet pressure of one case
  along_x_..._<cells>_difference.png           the same lines minus the first one (same grid only)
  response_<group>.png                         measures against the inlet pressure (needs two pressures or more)
  autoregulation_<group>.png                   blood inflow in % of control against the inlet pressure, with the
                                               line of perfect autoregulation (needs a control run)
  distribution_<group>_<pressure>mmHg.png      cumulative distributions per region
  map_<plane>_<run>.png, map_<plane>_<run>_minus_control.png   the field in a plane and its difference to control
  vessels_<run>.png                            every segment coloured by its diameter change against control
                                               (runs whose diameters differ from control; needs `tree`)
<cells> is "tissue" (all tissue of the model) or "nerve" (sheath, gap and core).
The summed tension of a slice is the sum of PO2 over its cells times the cell cross-section, in mmHg mm2: it does not
depend on the grid spacing and is proportional to the dissolved oxygen per length.
Units: tensions mmHg, x in mm on the page and in the figures, flows ml/min, oxygen rates cm3 O2/s.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import sys
from pathlib import Path

import matplotlib
import netflow

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

TEMPLATE = Path(__file__).with_name("oxygen_compare_page.html")
PLANE_MAX = 128.0  # mmHg mapped to the 16 bit range of a plane image
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#ee7fac", "#6a4ce2", "#f2a600", "#008a17", "#ec4647")
RAMP = ("#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e")  # ordered cases or pressures, light to dark
NEUTRAL = "#666666"
TISSUE = {"tissue": ("surroundings", "sheath", "gap", "core"), "nerve": ("sheath", "gap", "core")}
MEASURES = (
    ("inflow_ml_min", "Blood inflow (ml/min)"), ("diameter_median", "Median change of vessel diameter (%)"),
    ("extraction", "Oxygen extraction"), ("tissue_mean", "Supplied surroundings: mean PO2 (mmHg)"),
    ("sheath_met", "Sheath: demand met (%)"), ("gap_met", "Gap: demand met (%)"),
    ("core_met", "Core: demand met (%)"), ("sheath_mean", "Sheath: mean PO2 (mmHg)"),
    ("hypoxic_10", "Supplied tissue below 10 mmHg (%)"),
)  # fmt: skip
SEQUENTIAL = LinearSegmentedColormap.from_list("po2", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("difference", ["#257de0", "#efefef", "#ec4647"])
VESSELS = LinearSegmentedColormap.from_list("vessels", ["#1757ac", "#257de0", "#b4b4b4", "#ec4647", "#a81f20"])
VESSEL_SCALE = 15.0  # % diameter change at the ends of the colour scale of the vessel figures


def load_runs(manifest: dict, folder: Path) -> list[dict]:
    """Read every run of the manifest and bring it to the form the page and the figures use.

    Args:
        manifest: The parsed manifest (see the module docstring).
        folder: Folder that the paths of the manifest are relative to.

    Returns:
        One dict per run, in the order of the manifest: id, case, pressure, label, metrics (numbers of the summary
        plus inflow_rel, the inflow in % of the control run's, and diameter_p5, diameter_median, diameter_p95, the
        change of the segment diameters against the control run in %; None without a comparable control run),
        diameter_change (% per segment, or None),
        profile {x (mm), sum {class: mmHg mm2 per slice}, area {class: mm2}}, cdf {class: cumulative share at the
        upper bin edges}, cdf_x, and planes {key: {field (mmHg, NaN in lumen; rows from high to low), classes (uint8,
        255 lumen), u, v, u0, du, v0, dv (um), note, title}}. A field finer than 50 um is block averaged to pairs of
        cells, so that its planes compare with those of a 50 um run.

    Raises:
        ValueError: If a run names a case the manifest does not define, or two runs have the same case and pressure.
    """
    labels = {c["id"]: c["label"] for c in manifest["cases"]}
    runs = []
    for entry in manifest["runs"]:
        if entry["case"] not in labels:
            raise ValueError(f"run of unknown case {entry['case']!r}")
        summary = json.loads((folder / entry["summary"]).read_text(encoding="utf-8"))
        with np.load(folder / entry["viz"]) as file:
            v = {k: file[k] for k in file.files}
        h, classes = float(v["spacing_um"]), [str(c) for c in v["classes"]]
        area = h * h * 1e-6  # mm2 per cell
        regions, tissue = summary["regions"] or {}, summary["tissue"]
        supplied = tissue.get("territory", tissue["all"])
        met = {k: 100.0 * regions[k]["fraction_of_demand"] if k in regions else None for k in ("sheath", "gap", "core")}
        cumulative = np.cumsum(v["histogram"], axis=1) / np.maximum(v["histogram"].sum(axis=1, keepdims=True), 1)
        planes = {}
        origin, coarse = v["origin_um"], 2 if h < 37.5 else 1
        sources = [("xy", v["plane_xy"], v["plane_xy_class"], ("x", "y"), f"z = {v['plane_xy_z_um'] / 1000:.2f} mm"),
                   ("xz", v["plane_xz"], v["plane_xz_class"], ("x", "z"), f"y = {v['plane_xz_y_um'] / 1000:.2f} mm")]  # fmt: skip
        sources += [
            (
                f"yz{round(float(x) / 500) * 500}",
                v["plane_yz"][i],
                v["plane_yz_class"][i],
                ("y", "z"),
                f"x = {x / 1000:.2f} mm",
            )
            for i, x in enumerate(v["plane_yz_x_um"])
        ]
        for key, field, kind, (u, w), where in sources:
            field = field.astype(np.float64)
            if coarse == 2:
                n0, n1 = field.shape[0] // 2 * 2, field.shape[1] // 2 * 2
                blocks = field[:n0, :n1].reshape(n0 // 2, 2, n1 // 2, 2)
                wet = np.isfinite(blocks)
                field = np.where(wet, blocks, 0.0).sum(axis=(1, 3)) / np.maximum(wet.sum(axis=(1, 3)), 1)
                field[~wet.any(axis=(1, 3))] = np.nan
                kinds = (
                    kind[:n0, :n1].reshape(n0 // 2, 2, n1 // 2, 2).transpose(0, 2, 1, 3).reshape(n0 // 2, n1 // 2, 4)
                )
                kind = np.where(np.isfinite(field), kinds.min(axis=2), 255).astype(np.uint8)
            axis = "xyz".index
            planes[key] = {
                "field": field.T[::-1], "classes": kind.T[::-1], "u": u, "v": w,
                "u0": float(origin[axis(u)]), "du": h * coarse, "v0": float(origin[axis(w)]), "dv": h * coarse,
                "title": f"{u}{w} plane at {where}", "note": f"Plane at {where}; cells of {h * coarse:g} um.",
            }  # fmt: skip
        runs.append({
            "id": f"{entry['case']}_{entry['pressure_mmhg']:g}", "case": entry["case"],
            "pressure": float(entry["pressure_mmhg"]),
            "label": f"{labels[entry['case']]}, {entry['pressure_mmhg']:g} mmHg",
            "metrics": {
                "inflow_ml_min": float(np.nansum(v["tip_flow"])) * 1e-6, "oxygen_in": summary["inflow"] * 1e4,
                "extraction": summary["extraction"], "supplied_mm3": supplied["volume_mm3"],
                "tissue_mean": supplied["mean"], "hypoxic_10": 100.0 * supplied["fraction_below_10"],
                "sheath_met": met["sheath"], "gap_met": met["gap"], "core_met": met["core"],
                "sheath_mean": regions["sheath"]["mean"] if "sheath" in regions else None,
                "converged": bool(summary["converged"]),
            },
            "profile": {
                "x": v["x_um"] / 1000.0,
                "sum": {c: v["profile_sum"][i] * area for i, c in enumerate(classes)},
                "area": {c: v["profile_count"][i] * area for i, c in enumerate(classes)},
            },
            "cdf": {c: cumulative[i, :-1] for i, c in enumerate(classes)},
            "cdf_x": np.arange(0.5, 100.5, 0.5),
            "planes": planes,
            "diameter": v.get("segment_diameter"),
        })  # fmt: skip
    at = (manifest["control"]["case"], float(manifest["control"]["pressure_mmhg"]))
    control = next((r for r in runs if (r["case"], r["pressure"]) == at), None)
    for r in runs:
        same = control is not None and r["diameter"] is not None and control["diameter"] is not None
        same = same and r["diameter"].shape == control["diameter"].shape
        change = 100.0 * (r["diameter"] / control["diameter"] - 1.0) if same else None
        low, mid, high = (float(x) for x in np.percentile(change, [5, 50, 95])) if same else (None, None, None)
        r["diameter_change"] = change
        r["metrics"] |= {
            "diameter_p5": low, "diameter_median": mid, "diameter_p95": high,
            "inflow_rel": 100.0 * r["metrics"]["inflow_ml_min"] / control["metrics"]["inflow_ml_min"] if control else None,
        }  # fmt: skip
    ids = [r["id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("two runs of the manifest have the same case and inlet pressure")
    return runs


def geometry(manifest: dict, folder: Path, runs: list[dict]) -> dict | None:
    """End points of the segments of the control network, for the pictures of the vessels.

    Args:
        manifest: The parsed manifest.
        folder: Folder that the paths of the manifest are relative to.
        runs: The runs from `load_runs`.

    Returns:
        None if the manifest names no `tree`; otherwise ends ((segments, 2, 3) positions in mm) and diameter (um).

    Raises:
        ValueError: If the diameters of the tree are not those of the control run (another network).
    """
    if "tree" not in manifest:
        return None
    network = netflow.Network.from_file(folder / manifest["tree"] / "Network.dat")
    index = {int(name): i for i, name in enumerate(network.nodname)}
    ends = np.array([[index[int(a)], index[int(b)]] for a, b in network.segnodname])
    diameter = np.asarray(network.diam, dtype=float)
    at = (manifest["control"]["case"], float(manifest["control"]["pressure_mmhg"]))
    control = next((r for r in runs if (r["case"], r["pressure"]) == at), None)
    known = None if control is None else control["diameter"]
    if known is None or known.shape != diameter.shape or not np.allclose(known, diameter, rtol=1e-6):
        raise ValueError(f"the tree {manifest['tree']} is not the network of the control run")
    return {"ends": np.asarray(network.cnode, dtype=float)[ends] / 1000.0, "diameter": diameter}


def colours(group: dict, cases: dict) -> dict:
    """Line colour of every case of a group: grey for neutral cases, one hue from light to dark for an ordered group,
    else the categorical hues in fixed order (colour follows the case, not its rank among the runs present).

    Args:
        group: A group of the manifest.
        cases: The manifest's cases by id.

    Returns:
        Colour (hex) by case id.
    """
    rest = [c for c in group["cases"] if not cases[c].get("neutral")]
    out = {}
    for c in group["cases"]:
        k = rest.index(c) if c in rest else 0
        if cases[c].get("neutral"):
            out[c] = NEUTRAL
        elif group.get("ordered"):
            out[c] = RAMP[round(k * (len(RAMP) - 1) / (len(rest) - 1)) if len(rest) > 1 else 2]
        else:
            out[c] = CATEGORICAL[k % len(CATEGORICAL)]
    return out


def figures(manifest: dict, runs: list[dict], folder: Path, vessels: dict | None = None) -> list[str]:
    """Write the figures for slides (white background, 200 dpi) into `folder`.

    Args:
        manifest: The parsed manifest.
        runs: The runs from `load_runs`.
        folder: Target folder (created).
        vessels: The network from `geometry` (None: no vessel figures).

    Returns:
        The names of the files written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    cases = {c["id"]: c for c in manifest["cases"]}
    by = {(r["case"], r["pressure"]): r for r in runs}
    pressures = sorted({r["pressure"] for r in runs})
    zh, written = manifest["zinn_haller"], []
    control = by[(manifest["control"]["case"], float(manifest["control"]["pressure_mmhg"]))]
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "axes.edgecolor": "#666666", "legend.frameon": False,
    })  # fmt: skip

    def save(fig: plt.Figure, name: str) -> None:
        """Save `fig` as figures/<name>.png and close it."""
        fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(f"{name}.png")

    def along_x(lines: list[tuple[dict, str, str, bool]], title: str, name: str) -> None:
        """One figure per tissue choice: summed tension per slice against x for (run, label, colour, dashed) lines,
        and one of the differences to the first line."""
        title = title[:1].upper() + title[1:]
        for cells, classes in TISSUE.items():
            fig, ax = plt.subplots(figsize=(11, 4.6))
            top = 0.0
            for run, label, colour, dashed in lines:
                y = sum(run["profile"]["sum"][c] for c in classes)
                top = max(top, float(np.max(y)))
                ax.plot(run["profile"]["x"], y, color=colour, lw=2, ls="--" if dashed else "-", label=label)
            ax.axvspan(zh["low_um"] / 1000, zh["high_um"] / 1000, color="#000000", alpha=0.06, lw=0)
            ax.axvline(zh["x_um"] / 1000, color="#191919", lw=1.5, ls=(0, (5, 4)))
            ax.annotate(
                f"Circle of Zinn-Haller\n(most likely near x = {zh['x_um'] / 1000:g} mm)", (zh["x_um"] / 1000, 1.0),
                xycoords=("data", "axes fraction"), xytext=(6, -4), textcoords="offset points", va="top", fontsize=10,
            )  # fmt: skip
            ax.set(xlabel="Distance along X (mm); globe on the left", xlim=(0, None), ylim=(0, 1.22 * top or 1.0),
                   ylabel="Summed oxygen in the YZ slice (mmHg mm$^2$)",
                   title=f"{title}: {'all tissue of the model' if cells == 'tissue' else 'nerve (sheath, gap, core)'}")  # fmt: skip
            ax.legend(loc="upper right")
            save(fig, f"{name}_{cells}")
            base = lines[0][0]["profile"]
            rest = [line for line in lines[1:] if len(line[0]["profile"]["x"]) == len(base["x"])]
            if not rest:
                continue
            fig, ax = plt.subplots(figsize=(11, 4.6))
            for run, label, colour, dashed in rest:
                y = sum(run["profile"]["sum"][c] - base["sum"][c] for c in classes)
                ax.plot(base["x"], y, color=colour, lw=2, ls="--" if dashed else "-", label=label)
            ax.axhline(0.0, color="#666666", lw=1)
            ax.axvspan(zh["low_um"] / 1000, zh["high_um"] / 1000, color="#000000", alpha=0.06, lw=0)
            ax.axvline(zh["x_um"] / 1000, color="#191919", lw=1.5, ls=(0, (5, 4)))
            ax.set(xlabel="Distance along X (mm); globe on the left, dashed: circle of Zinn-Haller (estimate)",
                   xlim=(0, None), ylabel="Difference in summed oxygen (mmHg mm$^2$)",
                   title=f"{title}\ndifference to {lines[0][1]}, "
                         f"{'all tissue of the model' if cells == 'tissue' else 'nerve (sheath, gap, core)'}")  # fmt: skip
            ax.legend(loc="best")
            save(fig, f"{name}_{cells}_difference")

    for group in manifest["groups"]:
        colour = colours(group, cases)
        for p in pressures:
            present = [c for c in group["cases"] if (c, p) in by]
            if len(present) < 2:
                continue
            lines = [(by[(c, p)], cases[c]["label"], colour[c], bool(cases[c].get("dash"))) for c in present]
            along_x(lines, f"{group['label']}, inlet {p:g} mmHg", f"along_x_{group['id']}_{p:g}mmHg")
            fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
            for ax, (cls, title, top) in zip(
                axes, (("surroundings", "Supplied surroundings", 60), ("sheath", "Sheath", 60), ("gap", "Gap", 30), ("core", "Core", 5))
            ):  # fmt: skip
                for run, label, col, dashed in lines:
                    ax.plot(
                        run["cdf_x"], 100 * run["cdf"][cls], color=col, lw=2, ls="--" if dashed else "-", label=label
                    )
                ax.set(title=title, xlim=(0, top), ylim=(0, 100), xlabel="Oxygen tension (mmHg)")
            axes[0].set_ylabel("Volume below (%)")
            axes[0].legend(loc="lower right", fontsize=9)
            fig.suptitle(f"{group['label']}, inlet {p:g} mmHg: cumulative distribution of the tension", y=1.03)
            save(fig, f"distribution_{group['id']}_{p:g}mmHg")
        curves = {c: [by[(c, p)] for p in pressures if (c, p) in by] for c in group["cases"]}
        if max((len(v) for v in curves.values()), default=0) >= 2:
            fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True)
            for ax, (key, title) in zip(axes.ravel(), MEASURES):
                for c, rs in curves.items():
                    values = [np.nan if r["metrics"][key] is None else r["metrics"][key] for r in rs]
                    ax.plot([r["pressure"] for r in rs], values, color=colour[c], lw=2, marker="o", ms=6,
                            ls="--" if cases[c].get("dash") else "-", label=cases[c]["label"])  # fmt: skip
                ax.set_title(title, fontsize=11)
            for ax in axes[-1]:
                ax.set_xlabel("Inlet pressure (mmHg)")
            axes[0, 0].legend(fontsize=9)
            fig.suptitle(f"{group['label']}: response to the inlet pressure", y=0.93)
            save(fig, f"response_{group['id']}")
            if all(r["metrics"]["inflow_rel"] is not None for rs in curves.values() for r in rs):
                fig, ax = plt.subplots(figsize=(7.5, 5))
                ax.axhline(100, color="#444444", lw=1.5, ls=":", label="Perfect autoregulation")
                for c, rs in curves.items():
                    ax.plot([r["pressure"] for r in rs], [r["metrics"]["inflow_rel"] for r in rs], color=colour[c],
                            lw=2, marker="o", ms=6, ls="--" if cases[c].get("dash") else "-", label=cases[c]["label"])  # fmt: skip
                ax.set(xlabel="Inlet pressure (mmHg)", ylabel="Blood inflow (% of control)")
                ax.set_title(
                    f"{group['label'][:1].upper()}{group['label'][1:]}:\nblood inflow against the inlet pressure"
                )
                ax.legend(fontsize=9)
                save(fig, f"autoregulation_{group['id']}")
    for c in cases:
        own = [by[(c, p)] for p in pressures if (c, p) in by]
        if len(own) >= 2:
            ramp = [RAMP[round(i * (len(RAMP) - 1) / (len(own) - 1))] for i in range(len(own))]
            along_x([(r, f"{r['pressure']:g} mmHg", ramp[i], False) for i, r in enumerate(own)],
                    f"{cases[c]['label']}, by inlet pressure", f"along_x_{c}_pressures")  # fmt: skip
    for run in runs:
        for key in ("xy", "xz"):
            plane, ref = run["planes"][key], control["planes"][key]
            extent = [plane["u0"] / 1000, (plane["u0"] + plane["du"] * plane["field"].shape[1]) / 1000,
                      plane["v0"] / 1000, (plane["v0"] + plane["dv"] * plane["field"].shape[0]) / 1000]  # fmt: skip
            both = run is not control and plane["field"].shape == ref["field"].shape
            for kind in ("field", "difference") if both else ("field",):
                fig, ax = plt.subplots(figsize=(12, 5.2))
                ax.grid(False)
                if kind == "field":
                    image = ax.imshow(plane["field"], extent=extent, cmap=SEQUENTIAL, vmin=0, vmax=60, aspect="equal")
                    title, bar = f"{run['label']}: oxygen tension, {plane['title']}", "PO$_2$ (mmHg)"
                else:
                    image = ax.imshow(plane["field"] - ref["field"], extent=extent, cmap=DIVERGING, vmin=-5, vmax=5,
                                      aspect="equal")  # fmt: skip
                    title, bar = f"{run['label']} minus {control['label']}, {plane['title']}", "Difference (mmHg)"
                ax.set_facecolor("#191919")
                ax.set(xlabel=f"{plane['u']} (mm)", ylabel=f"{plane['v']} (mm)", title=title)
                fig.colorbar(image, ax=ax, shrink=0.8, label=bar)
                save(fig, f"map_{key}_{run['id']}" + ("" if kind == "field" else "_minus_control"))
    for run in runs if vessels else []:
        change = run["diameter_change"]
        if change is None or np.abs(change).max() < 0.05:
            continue
        order = np.argsort(np.abs(change))  # the strongest changes are drawn last, on top
        ends, width = vessels["ends"][order], 0.35 + vessels["diameter"][order] / 160.0
        low, high = vessels["ends"].min(axis=(0, 1)) - 0.4, vessels["ends"].max(axis=(0, 1)) + 0.4
        spans = [high[1] - low[1], high[2] - low[2]]
        fig, axes = plt.subplots(
            2, 1, figsize=(12, 1.3 + 9.6 * sum(spans) / (high[0] - low[0])), height_ratios=spans, layout="constrained"
        )
        for ax, k, name in zip(axes, (1, 2), ("y", "z")):
            lines = LineCollection(ends[:, :, [0, k]], linewidths=width, cmap=VESSELS, capstyle="round")
            lines.set_array(change[order])
            lines.set_clim(-VESSEL_SCALE, VESSEL_SCALE)
            ax.add_collection(lines)
            ax.axvline(zh["x_um"] / 1000, color="#191919", lw=1.2, ls=(0, (5, 4)))
            ax.grid(False)
            ax.set(xlim=(low[0], high[0]), ylim=(low[k], high[k]), ylabel=f"{name} (mm)")
            ax.set_aspect("equal")
        axes[1].set_xlabel("x (mm); globe on the left, dashed: circle of Zinn-Haller (estimate)")
        low, mid, high = (run["metrics"][k] for k in ("diameter_p5", "diameter_median", "diameter_p95"))
        fig.suptitle(
            f"{run['label']}: vessel diameter against control\n"
            f"median {mid:+.1f}%, 5th to 95th percentile {low:+.1f} to {high:+.1f}%, "
            f"inflow {run['metrics']['inflow_rel']:.1f}% of control",
            fontsize=12,
        )
        fig.colorbar(lines, ax=axes, shrink=0.6, extend="both", label="Diameter change (%)")
        save(fig, f"vessels_{run['id']}")
    return written


def page(manifest: dict, runs: list[dict], vessels: dict | None = None) -> str:
    """Fill the page template with the runs.

    Args:
        manifest: The parsed manifest.
        runs: The runs from `load_runs`.
        vessels: The network from `geometry` (None: the page shows no vessels).

    Returns:
        The HTML document. Planes are embedded as PNG images (`images`, keyed by a hash of their bytes, so that equal
        planes are stored once) whose red and green bytes hold the tension (16 bit over
        0 to PLANE_MAX mmHg) and whose blue byte holds the cell class (255 for lumen).
    """

    def numbers(values: np.ndarray) -> list:
        """Round an array to five significant digits for the page; non-finite values become null."""
        return [None if not np.isfinite(x) else float(f"{x:.5g}") for x in np.asarray(values, float)]

    images = {}

    def image(plane: dict) -> dict:
        """One plane with the numbers the page needs to label it; its PNG goes into `images` under the key "png"
        (equal planes of several runs are stored once)."""
        field, kind = plane["field"], plane["classes"]
        code = np.rint(np.clip(np.nan_to_num(field, nan=0.0), 0.0, PLANE_MAX) / PLANE_MAX * 65535).astype(np.uint16)
        rgb = np.stack([(code >> 8).astype(np.uint8), (code & 255).astype(np.uint8), kind], axis=-1)
        buffer = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buffer, "PNG", optimize=True)
        key = hashlib.sha1(buffer.getvalue()).hexdigest()[:16]
        images[key] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        return {
            "png": key,
            "w": field.shape[1], "h": field.shape[0],
            **{k: plane[k] for k in ("u", "v", "u0", "du", "v0", "dv", "note")},
        }  # fmt: skip

    control = f"{manifest['control']['case']}_{manifest['control']['pressure_mmhg']:g}"
    if control not in [r["id"] for r in runs]:
        raise ValueError(f"the control run {control!r} is not among the runs")
    keys = list(dict.fromkeys(k for r in runs for k in r["planes"]))
    titles = {k: r["planes"][k]["title"] for r in runs for k in r["planes"]}
    zh = manifest["zinn_haller"]
    data = {
        "built": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "intro": manifest["intro"], "status": manifest["status"], "method": manifest["method"],
        "findings": manifest.get("findings", []),
        "notes": manifest["notes"], "cases": manifest["cases"], "groups": manifest["groups"],
        "pressures": sorted({r["pressure"] for r in runs}),
        "control_pressure": float(manifest["control"]["pressure_mmhg"]), "control_run": control,
        "zinn_haller": {"x_mm": zh["x_um"] / 1000, "lo_mm": zh["low_um"] / 1000, "hi_mm": zh["high_um"] / 1000},
        "x_max_mm": float(max(r["profile"]["x"][-1] for r in runs)) + 0.05,
        "cdf_x": runs[0]["cdf_x"].tolist(), "plane_max": PLANE_MAX, "plane_keys": [[k, titles[k]] for k in keys],
        "class_names": ["surroundings", "sheath", "gap", "core", "not tissue of the model"],
        "vessels": vessels and {
            "ends": np.round(vessels["ends"], 3).ravel().tolist(),
            "diameter": np.round(vessels["diameter"], 1).tolist(),
            "low": np.floor(vessels["ends"].min(axis=(0, 1))).tolist(),
            "high": np.ceil(vessels["ends"].max(axis=(0, 1))).tolist(),
        },
        "runs": [
            {
                "id": r["id"], "case": r["case"], "pressure": r["pressure"], "label": r["label"],
                "metrics": r["metrics"],
                "profile": {"x": numbers(r["profile"]["x"]),
                            "sum": {c: numbers(v) for c, v in r["profile"]["sum"].items()},
                            "area": {c: numbers(v) for c, v in r["profile"]["area"].items()}},
                "cdf": {c: numbers(v) for c, v in r["cdf"].items()},
                "planes": {k: image(p) for k, p in r["planes"].items()},
                "diameter_change": (
                    np.round(r["diameter_change"], 1).tolist()
                    if vessels and r["diameter_change"] is not None and np.abs(r["diameter_change"]).max() >= 0.05
                    else None
                ),
            }
            for r in runs
        ],
    }  # fmt: skip
    data["images"] = images
    text = json.dumps(data, allow_nan=False).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__TITLE__", manifest["title"]).replace("__DATA__", text)


def main(argv: list[str] | None = None) -> Path:
    """Command line: build the page and the figures of a manifest (see the module docstring).

    Args:
        argv: Arguments without the program name (default: the command line).

    Returns:
        The path of the page written.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("manifest", type=Path, help="manifest of the comparison (.json)")
    parser.add_argument("out", type=Path, help="folder for index.html and figures/")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        runs = load_runs(manifest, args.manifest.parent)
        vessels = geometry(manifest, args.manifest.parent, runs)
        html = page(manifest, runs, vessels)
        names = figures(manifest, runs, args.out / "figures", vessels)
    except (ValueError, KeyError, OSError) as err:
        print(f"error: {err!r}", file=sys.stderr)
        raise SystemExit(2) from err
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {args.out / 'index.html'} ({len(html) / 1e6:.1f} MB) and {len(names)} figures")
    return args.out / "index.html"


if __name__ == "__main__":
    main()
