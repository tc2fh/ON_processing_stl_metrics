"""Napari-free pieces shared by the napari viewers and the web viewer: vessel tube geometry and whole-tree results.

tube_mesh builds the tube surfaces of vessels and vessel_tubes those of a network colored by blood PO2 along each
vessel. check_tree refuses a whole-tree result (scripts.oxygen_whole_tree) that does not belong to a network and
tree_summary describes one in a few lines. spawn starts a solver process that dies with the viewer (a Windows job
object) and terminate kills it with everything it started. Nothing here imports napari or Qt.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from ctypes import wintypes

import greens
import netflow
import numpy as np

SIDES = 8
VERTICES_PER_TUBE = 2 * SIDES
# Arrays a whole-tree file must hold, and the ones a file with capillary territories holds besides.
TREE_ARRAYS = ("po2", "origin", "spacing", "tissue", "lumen", "piece_segment", "piece_position", "piece_po2",
               "segment_diameter", "summary")  # fmt: skip
TIP_ARRAYS = ("capillary_source", "tip_node", "tip_flow", "tip_po2_in", "tip_po2_venous", "tip_uptake", "tip_volume",
              "tip_cells")  # fmt: skip
# key, layer name (also the colorbar label), log10 color scale
QUANTITIES = (
    ("flow", "flow, log10 [nl/min]", True),
    ("pressure", "pressure [mmHg]", False),
    ("hematocrit", "hematocrit", False),
    ("shear", "shear, log10 [dyn/cm2]", True),
    ("velocity", "velocity, log10 [mm/s]", True),
    ("viscosity", "viscosity [cP]", False),
    ("diameter", "diameter [um]", False),
)
INFLOW_COLOR, OUTFLOW_COLOR, NO_FLOW_COLOR = "#2ecc71", "#e74c3c", "#95a5a6"
MODEL_LIMIT = (
    "Territory values are fed by fresh tip blood in every cell: hypoxia inside a territory cannot appear in this model."
)


def tube_mesh(
    start: np.ndarray, end: np.ndarray, start_radius: np.ndarray, end_radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build one open tube (a prism or cone frustum with SIDES sides) per segment.

    Tube i owns vertices [i * VERTICES_PER_TUBE, (i + 1) * VERTICES_PER_TUBE) (the ring around its
    start, then the ring around its end) and triangles [2 * SIDES * i, 2 * SIDES * (i + 1)).

    Args:
        start: (N, 3) segment start points.
        end: (N, 3) segment end points.
        start_radius: (N,) tube radius around the start point.
        end_radius: (N,) tube radius around the end point.

    Returns:
        (N * VERTICES_PER_TUBE, 3) vertices and (2 * SIDES * N, 3) triangle vertex indices.
    """
    axis = end - start
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.where(length > 0, axis / np.where(length > 0, length, 1.0), [1.0, 0.0, 0.0])
    helper = np.where(np.abs(axis[:, :1]) > 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angle = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)[None, :, None]
    ring = np.cos(angle) * u[:, None, :] + np.sin(angle) * v[:, None, :]
    vertices = np.concatenate(
        [
            start[:, None, :] + start_radius[:, None, None] * ring,
            end[:, None, :] + end_radius[:, None, None] * ring,
        ],
        axis=1,
    ).reshape(-1, 3)
    side = np.arange(SIDES)
    following = (side + 1) % SIDES
    local = np.concatenate(
        [
            np.stack([side, following, SIDES + side], axis=1),
            np.stack([following, SIDES + following, SIDES + side], axis=1),
        ]
    )
    offsets = VERTICES_PER_TUBE * np.arange(len(start))
    return vertices, (local[None] + offsets[:, None, None]).reshape(-1, 3)


def segment_ends(network: netflow.Network) -> tuple[np.ndarray, np.ndarray]:
    """Find the start and end point of every segment.

    Args:
        network: Any network (xyz um).

    Returns:
        (N, 3) start points and (N, 3) end points, one row per segment.
    """
    index = {int(name): i for i, name in enumerate(network.nodname)}
    start = network.cnode[[index[int(n)] for n in network.segnodname[:, 0]]]
    end = network.cnode[[index[int(n)] for n in network.segnodname[:, 1]]]
    return start, end


def vessel_tubes(
    cut: netflow.Network, result: greens.OxygenResult, low: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the tube mesh of the cut network colored by blood PO2 along each vessel.

    The solver cuts a segment into n equal pieces and reports one point (the piece center) per piece, so each
    piece becomes one tube whose end values are the means of neighboring points (the segment's end values at
    the segment ends). Points are ordered along their segment from its start node by their position.

    Args:
        cut: Cut network (xyz um, origin at the box minimum).
        result: Solver result for it (vessel point positions ax, segments mainseg, blood PO2 pv).
        low: Box minimum in the viewer's (z, y, x) um.

    Returns:
        Vertices (z, y, x um), triangle indices and one PO2 per vertex.
    """
    start, end = segment_ends(cut)
    axis = (end - start)[result.mainseg]
    along = np.einsum("ij,ij->i", result.ax - start[result.mainseg], axis) / np.einsum("ij,ij->i", axis, axis)
    order = np.lexsort((along, result.mainseg))
    segment, pv = result.mainseg[order], result.pv[order]
    count = np.bincount(segment, minlength=len(cut.segname))
    piece = np.arange(len(pv)) - (np.cumsum(count) - count)[segment]
    n = count[segment]
    a, b = start[segment], end[segment]
    vertices, faces = tube_mesh(
        (a + (b - a) * (piece / n)[:, None])[:, ::-1] + low,
        (a + (b - a) * ((piece + 1) / n)[:, None])[:, ::-1] + low,
        cut.diam[segment] / 2,
        cut.diam[segment] / 2,
    )
    first = np.where(piece > 0, (pv + np.roll(pv, 1)) / 2, pv)
    last = np.where(piece < n - 1, (pv + np.roll(pv, -1)) / 2, pv)
    values = np.concatenate([np.repeat(first[:, None], SIDES, axis=1), np.repeat(last[:, None], SIDES, axis=1)], axis=1)
    return vertices, faces, values.ravel()


def contrast_limits(values: np.ndarray) -> tuple[float, float]:
    """Choose color limits from the robust 1-99 percentile range of the finite values.

    Args:
        values: Any array of values; non-finite entries are ignored.

    Returns:
        (low, high) with low < high; equal percentiles are widened by 10 percent of the value
        (0.5 if the value is 0), and (0, 1) is returned when no value is finite.
    """
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    low, high = (float(x) for x in np.percentile(finite, (1, 99)))
    if low == high:
        padding = 0.1 * abs(low) or 0.5
        return low - padding, high + padding
    return low, high


def quantity_values(result: netflow.FlowResult) -> dict[str, np.ndarray]:
    """Give the value of every quantity of QUANTITIES on the flowing segments (before any log10).

    Args:
        result: A flow result.

    Returns:
        Quantity key to one value per flowing segment, in segment order.
    """
    net, flowing = result.network, result.flowing
    return {
        "flow": np.abs(net.q[flowing]),
        "pressure": result.segpress[flowing],
        "hematocrit": net.hd[flowing],
        "shear": np.abs(result.tau[flowing]),
        "velocity": result.velocity[flowing],
        "viscosity": result.viscosity[flowing],
        "diameter": net.diam[flowing],
    }


def describe_segment(result: netflow.FlowResult, segment: int, separator: str) -> str:
    """Describe one segment of a flow result.

    Args:
        result: The flow result.
        segment: Index into the network's segment arrays.
        separator: Text placed between the fields.

    Returns:
        Name, end nodes, diameter, length, signed flow, velocity, pressure, hematocrit, shear and viscosity with
        units.
    """
    net = result.network
    return separator.join(
        [
            f"segment {net.segname[segment]}",
            f"nodes {net.nodname[result.ista[segment]]} -> {net.nodname[result.iend[segment]]}",
            f"diameter {net.diam[segment]:.2f} um",
            f"length {result.lseg[segment]:.1f} um",
            f"flow {net.q[segment]:+.3f} nl/min",
            f"velocity {result.velocity[segment]:.3f} mm/s",
            f"pressure {result.segpress[segment]:.2f} mmHg",
            f"hematocrit {net.hd[segment]:.3f}",
            f"shear {abs(result.tau[segment]):.2f} dyn/cm2",
            f"viscosity {result.viscosity[segment]:.2f} cP",
        ]
    )


def number(value: float | None, spec: str = ".3g") -> str:
    """Format a number of a result summary, which holds null where a run diverged.

    Args:
        value: The number, or None.
        spec: Format specification.

    Returns:
        The formatted number, or "n/a" for None.
    """
    return "n/a" if value is None else format(value, spec)


def check_tree(data: dict, network: netflow.Network) -> None:
    """Refuse a whole-tree result that is incomplete or does not belong to the network.

    The file must hold the arrays of TREE_ARRAYS (and TIP_ARRAYS with territories), the segment count and diameters
    must equal the network's, and every blood piece must lie on its segment within a quarter of the cell size (a
    shifted or moved copy of the tree is refused).

    Args:
        data: Result of scripts.oxygen_whole_tree.load.
        network: The network of the viewer.

    Returns:
        None.

    Raises:
        ValueError: With a one-line reason.
    """
    needed = TREE_ARRAYS + (TIP_ARRAYS if "territory" in data else ())
    if missing := [name for name in needed if name not in data]:
        raise ValueError(f"the file lacks {', '.join(missing)} (written by another version of the runner?)")
    saved, diameters = data["segment_diameter"], network.diam
    if saved.shape != diameters.shape:
        raise ValueError(
            f"it belongs to another tree: {len(saved)} segments in the file, {len(diameters)} in this viewer's network"
        )
    if not np.array_equal(saved, diameters):
        raise ValueError("it belongs to another tree: its segment diameters differ from this viewer's network")
    start, end = segment_ends(network)
    segment, position = data["piece_segment"], data["piece_position"]
    axis = (end - start)[segment]
    length2 = np.maximum(np.einsum("ij,ij->i", axis, axis), 1e-12)
    along = np.einsum("ij,ij->i", position - start[segment], axis) / length2
    nearest = start[segment] + np.clip(along, 0.0, 1.0)[:, None] * axis
    if (np.linalg.norm(position - nearest, axis=1) > 0.25 * data["spacing"]).any():
        raise ValueError("it belongs to another tree: its vessels do not lie where this viewer's segments are")


def tree_summary(data: dict) -> str:
    """Describe a whole-tree result in a few lines, from its JSON summary and its tip arrays; numbers that a diverged
    run left null read n/a.

    Args:
        data: Result of scripts.oxygen_whole_tree.load.

    Returns:
        The text: convergence, spacing, band, the parameters used (inlet PO2, maximum consumption, Michaelis constant,
        and with capillaries perfusion, length density, shape and sizing), consuming volume, extraction, oxygen
        uptake of the vessels and of the capillaries, tension statistics of the consuming cells (all, territory
        cells, band cells outside territories), venous tension of the tips (5th percentile, median, 95th), the
        solver's warnings and the fixed model limit.
    """
    summary, stats = data["summary"], data["summary"]["tissue"]
    options, solute, capillary = summary["options"], summary["solute_params"], summary["capillary_params"]
    if summary["converged"]:
        lines = [f"converged after {summary['iterations']} iterations"]
    else:
        lines = [f"NOT CONVERGED after {summary['iterations']} iterations: do not interpret these values"]
    consuming = "every cell outside vessels consumes"
    if options["tissue_distance"] is not None:
        consuming = f"cells within {options['tissue_distance']:g} um of a vessel consume"
    lines.append(f"grid spacing {data['spacing']:g} um; {consuming}")
    lines.append(
        f"inlet PO2 {options['inlet_po2']:g} mmHg, maximum consumption {number(solute['tissparam'][0])} cm3 O2/cm3/s, "
        f"Michaelis constant {number(solute['tissparam'][1])} mmHg"
    )
    if capillary is not None:
        lines.append(
            f"capillaries: perfusion {capillary['perfusion']:g} ml/100 ml/min, length density "
            f"{capillary['length_density']:g} mm/mm3, shape {capillary['shape']}, sizing {capillary['sizing']}"
        )
    lines.append(f"consuming volume {number(stats['all']['volume_mm3'], '.1f')} mm3 ({stats['all']['count']:,} cells)")
    extraction = None if summary["extraction"] is None else 100 * summary["extraction"]
    lines.append(f"extraction {number(extraction, '.1f')} % of the inflowing oxygen")
    lines.append(
        f"oxygen uptake by the vessels {number(summary['uptake'])} cm3 O2/s, by the capillaries "
        f"{number(summary['capillary_uptake'])} cm3 O2/s"
    )
    labels = {"all": "tissue", "territory": "territory cells", "band": "band cells outside territories"}
    for group, values in stats.items():
        below = None if values["fraction_below_10"] is None else 100 * values["fraction_below_10"]
        lines.append(
            f"{labels[group]}: no cell"
            if values["count"] == 0
            else f"{labels[group]}: mean {number(values['mean'], '.1f')}, median {number(values['median'], '.1f')} "
            f"mmHg, {number(below, '.1f')} % below 10 mmHg"
        )
    if "tip_po2_venous" in data:
        venous = data["tip_po2_venous"][np.isfinite(data["tip_po2_venous"])]
        if venous.size:
            p5, median, p95 = np.percentile(venous, [5, 50, 95])
            lines.append(
                f"venous PO2 of {venous.size} tips: 5th percentile {p5:.1f}, median {median:.1f}, 95th {p95:.1f} mmHg"
            )
        if not data["tip_flow"].size or not data["tip_flow"].max() > 0:
            lines.append("no tip carries flow: there is no tips layer")
    if summary["warnings"]:
        lines.append(f"{len(summary['warnings'])} solver warning(s):")
        lines += [f"- {warning}" for warning in summary["warnings"]]
    return "\n".join([*lines, MODEL_LIMIT])


if sys.platform == "win32":
    # A job object with kill-on-close: every process in it dies when the last handle to it closes, which Windows
    # does for a viewer process that is killed without any cleanup. Descendants of a member join the job.
    _JOB_KILL_ON_CLOSE, _JOB_EXTENDED_LIMITS, _CREATE_SUSPENDED = 0x2000, 9, 0x4
    _OPEN_PROCESS_RIGHTS = 0x0100 | 0x0001 | 0x0800  # set quota, terminate, suspend and resume
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = ctypes.c_int32  # NTSTATUS: negative means failure

    class _BasicLimits(ctypes.Structure):
        """JOBOBJECT_BASIC_LIMIT_INFORMATION."""

        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        """JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""

        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


def spawn(command: list[str], **popen_arguments) -> tuple[subprocess.Popen, int | None]:
    """Start a process that dies with this one, even if this one is killed (on Windows; elsewhere only on kill).

    The process is created suspended, put into a new job object with kill-on-close and then resumed, so that it
    and everything it starts belong to the job from its first instruction.

    Args:
        command: Program and arguments.
        **popen_arguments: Further subprocess.Popen arguments (no creationflags).

    Returns:
        The process and its job handle (None if not on Windows).
    """
    if sys.platform != "win32":
        return subprocess.Popen(command, **popen_arguments), None
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _JOB_KILL_ON_CLOSE
        if not _kernel32.SetInformationJobObject(
            job, _JOB_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        process = subprocess.Popen(
            command, creationflags=subprocess.CREATE_NO_WINDOW | _CREATE_SUSPENDED, **popen_arguments
        )
        handle = _kernel32.OpenProcess(_OPEN_PROCESS_RIGHTS, False, process.pid)
        try:
            if not handle or not _kernel32.AssignProcessToJobObject(job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
            status = _ntdll.NtResumeProcess(handle)
            if status < 0:
                raise OSError(f"NtResumeProcess failed with NTSTATUS 0x{status & 0xFFFFFFFF:08X}: the child cannot run")
        except OSError:
            process.kill()
            process.wait()
            raise
        finally:
            if handle:
                _kernel32.CloseHandle(handle)
    except OSError:
        _kernel32.CloseHandle(job)
        raise
    return process, job


def terminate(process: subprocess.Popen, job: int | None) -> None:
    """Kill a process started by spawn together with everything it started, and wait until it is gone.

    Args:
        process: The process.
        job: Its job handle from spawn (closed here).

    Returns:
        None.
    """
    if job is not None:
        _kernel32.TerminateJobObject(job, 1)
        _kernel32.CloseHandle(job)
    process.kill()
    process.wait()
