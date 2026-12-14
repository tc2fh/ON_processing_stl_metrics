"""High level entry points of Greens: simulate() (oxygen transport for Python objects), run_main() (file based
run that reproduces upstream main.cpp), has_gpu() and the OxygenResult they return.

Private helpers: _validate() rejects networks upstream would index out of bounds with, _expected() lists the
numbers the extension must find again in what upstream's input() read, _run() calls the extension and attaches
the log to a failure, _result() turns what it returns into an OxygenResult.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netflow import Network

from . import _greens
from .files import (
    MAX_GRID_POINTS,
    MAX_NODSEGM,
    float32_text,
    float_array,
    read_contour,
    read_post,
    read_vary,
)
from .model import (
    Resistance,
    SoluteParams,
    _device_number,
    network_arrays,
    read_network,
    write_network,
)

# Largest number an upstream array dimension product may reach (Numerical Recipes multiplies in a 32 bit long).
_MAX_INDEX = 2**31 - 2
# Source strength sums (cm3 O2/cm3 * um3 / s) below which a mass balance check is meaningless.
_NOISE = 1e-2
# One message of the log that starts with "***": up to a line end or the next "***".
_MESSAGE = re.compile(r"\*\*\*\s*(Warning|Error)(?:(?!\*\*\*)[^\n])*")


@dataclass
class OxygenResult:
    """Result of an oxygen transport computation. Names follow the upstream variables; indices are 0-based.

    Per-segment arrays (shape (nseg,)) are NaN for segments that are not flowing (segtyp other than 4 or 5).

    Attributes:
        po2: Tissue PO2 on the full box grid, shape (mxx, myy, mzz), NaN outside the tissue domain (mmHg).
        nbou: Index into the per-tissue-point arrays for every grid point, -1 outside the domain.
        axt: x coordinates of the grid planes (um); likewise ayt and azt.
        ayt: y coordinates of the grid planes (um).
        azt: z coordinates of the grid planes (um).
        tisspoints: Grid indices (ix, iy, iz) of each tissue point, shape (nnt, 3).
        pt: PO2 at each tissue point (mmHg).
        qt: Source strength of each tissue point, negative for consumption (cm3 O2/cm3 * um3 / s).
        dtmin: Distance from each tissue point to the nearest vessel wall (um).
        mainseg: Segment index of each vessel point, shape (nnv,).
        ax: Position of each vessel point, shape (nnv, 3) (um).
        pv: Blood PO2 at each vessel point (mmHg).
        pev: PO2 just outside the vessel wall at each vessel point (mmHg).
        qv: Oxygen efflux from each vessel point into the tissue (cm3 O2/cm3 * um3 / s).
        cv: Blood oxygen concentration at each vessel point (cm3 O2/cm3).
        lseg: Segment length (um).
        gamma1: Intravascular resistance of each segment (mmHg.um.s / um3 O2).
        pvseg: Mean blood PO2 of each segment (mmHg).
        pevseg: Mean PO2 outside the wall of each segment (mmHg).
        qvseg: Total efflux of each segment (cm3 O2/cm3 * um3 / s).
        lowflow: 1.0 for segments treated as low-flow (their efflux follows the surrounding PO2), else 0.0.
        g0: Reference PO2 level of the infinite-domain solution (mmHg).
        qtsum: Sum of the tissue sources (negative).
        qvsum: Sum of the vessel sources; equals -qtsum when converged.
        pmeant: Mean tissue PO2 (mmHg).
        pmeanv: Mean blood PO2 over the vessel points (mmHg).
        vol: Volume represented by each tissue point (um3).
        converged: True only if the main loop reached its own convergence test before the iteration limit.
        iterations: Number of main iterations performed.
        warnings: Every distinct warning of the log ("*** Warning: ...", one message per entry).
        errors: Every distinct error message of the log ("*** Error: ..."). simulate() raises instead of
            returning a result that has any; run_main() returns them.
        log: Everything upstream printed.
    """

    po2: np.ndarray
    nbou: np.ndarray
    axt: np.ndarray
    ayt: np.ndarray
    azt: np.ndarray
    tisspoints: np.ndarray
    pt: np.ndarray
    qt: np.ndarray
    dtmin: np.ndarray
    mainseg: np.ndarray
    ax: np.ndarray
    pv: np.ndarray
    pev: np.ndarray
    qv: np.ndarray
    cv: np.ndarray
    lseg: np.ndarray
    gamma1: np.ndarray
    pvseg: np.ndarray
    pevseg: np.ndarray
    qvseg: np.ndarray
    lowflow: np.ndarray
    g0: float
    qtsum: float
    qvsum: float
    pmeant: float
    pmeanv: float
    vol: float
    converged: bool
    iterations: int
    warnings: list[str]
    errors: list[str]
    log: str


def has_gpu() -> bool:
    """Tell whether device="gpu" can work.

    Returns:
        True if this build has CUDA support and at least one CUDA device is present.
    """
    return _greens.gpu_count() > 0


def _validate(a: dict, boundary_po2: np.ndarray) -> None:
    """Reject networks that upstream would index out of bounds with or turn into NaN.

    Upstream prints a message for most of these cases and carries on into out-of-bounds accesses.

    Args:
        a: The checked fields of the network (see model.network_arrays).
        boundary_po2: PO2 per boundary node.

    Returns:
        None.

    Raises:
        ValueError: Describing the first problem found.
    """
    nseg, nnod, nbc = len(a["segname"]), len(a["nodname"]), len(a["bcnodname"])
    if boundary_po2.shape != (nbc,):
        raise ValueError(f"boundary_po2 needs one value per boundary node ({nbc})")
    if nseg < 1 or nnod < 2 or nbc < 1:
        raise ValueError("the network needs segments, at least two nodes and a boundary node")
    if not (a["box"] > 0).all():
        raise ValueError("box must be three positive finite lengths")
    if (a["grid"] < 1).any() or np.prod(a["grid"].astype(float)) > MAX_GRID_POINTS:
        raise ValueError(f"grid must be three positive counts with at most {MAX_GRID_POINTS} points in all")
    if (a["grid"][:2] < 2).any():
        raise ValueError("grid needs at least 2 points along x and along y (1 along z is the two-dimensional case)")
    if not (a["lb"] >= 0 and a["maxl"] > 0):
        raise ValueError("lb must not be negative and maxl must be positive")
    if not 1 <= a["nodsegm"] <= MAX_NODSEGM:
        raise ValueError(f"nodsegm must be between 1 and {MAX_NODSEGM}")
    if len(np.unique(a["nodname"])) != nnod:
        raise ValueError("node names must be unique")
    flowing = np.isin(a["segtyp"], (4, 5))
    if not flowing.any():
        raise ValueError("the network has no segments of type 4 or 5")
    index = {int(name): i for i, name in enumerate(a["nodname"])}
    ends = np.full((nseg, 2), -1)
    for i in np.flatnonzero(flowing):
        for k in (0, 1):
            ends[i, k] = index.get(int(a["segnodname"][i, k]), -1)
        if (ends[i] < 0).any():
            raise ValueError(f"segment {a['segname'][i]} refers to a node that is not in the node list")
        if ends[i, 0] == ends[i, 1]:
            raise ValueError(f"segment {a['segname'][i]} starts and ends at the same node")
    diam, hd, q = a["diam"][flowing], a["hd"][flowing], a["q"][flowing]
    if not (diam > 0).all():
        raise ValueError("flowing segments need positive finite diameters")
    if not ((hd >= 0).all() and (hd < 1).all()):
        raise ValueError("flowing segments need a hematocrit in [0, 1)")
    degree = np.bincount(ends[flowing].ravel(), minlength=nnod)
    if degree.max() > a["nodsegm"]:
        raise ValueError(f"a node has more than nodsegm = {a['nodsegm']} flowing segments; raise nodsegm")
    length = np.linalg.norm(a["cnode"][ends[flowing, 1]] - a["cnode"][ends[flowing, 0]], axis=1)
    if not (length > 0).all():
        raise ValueError("flowing segments need a positive length")
    if np.floor(length / a["maxl"]).sum() + flowing.sum() > _MAX_INDEX:
        raise ValueError("maxl is too small: the vessel point count would not fit upstream's 32 bit integers")
    if not (length * np.abs(q) * hd).sum() > 0:
        raise ValueError("the flows and hematocrits of the flowing segments are all zero")
    names = a["bcnodname"]
    if len(np.unique(names)) != nbc or not all(int(n) in index for n in names):
        raise ValueError("boundary nodes must be unique and in the node list")
    if not (degree[[index[int(n)] for n in names]] == 1).all():
        raise ValueError("every boundary node must have exactly one flowing segment")
    if not (boundary_po2 >= 0).all():
        raise ValueError("boundary_po2 must not be negative")


def _expected(
    a: dict, params: SoluteParams, nresis: int, use_gpu: int, contour: dict, vary: dict, post: dict
) -> dict:
    """List the numbers the extension must find again in what upstream's input() read.

    Args:
        a: The checked fields of the network (see model.network_arrays).
        params: The solute parameters.
        nresis: Number of points of the intravascular resistance table.
        use_gpu: The useGPU number in SoluteParams.dat.
        contour: What files.read_contour returned.
        vary: What files.read_vary returned.
        post: What files.read_post returned.

    Returns:
        A dict named after the upstream variables (see check_read in bindings.cpp).
    """
    return {
        "nsp": 1,
        "ntissparams": len(params.tissparam),
        "mxx": int(a["grid"][0]),
        "myy": int(a["grid"][1]),
        "mzz": int(a["grid"][2]),
        "nseg": len(a["segname"]),
        "nnod": len(a["nodname"]),
        "nnodbc": len(a["bcnodname"]),
        "nodsegm": a["nodsegm"],
        "nmaxvessel": int(params.nmaxvessel),
        "nmaxtissue": int(params.nmaxtissue),
        "nmax": int(params.nmax),
        "g0method": int(params.g0method),
        "linmethod": int(params.linmethod),
        "useGPU": use_gpu,
        "nresis": nresis,
        "permsolute": 1,
        "diffsolute": 1,
        "oxygen": 1,
        **contour,
        **vary,
        **post,
    }


def _result(raw: dict, log: str) -> OxygenResult:
    """Build an OxygenResult from what the extension returned.

    Args:
        raw: The dict returned by _greens.run.
        log: The console output of the run.

    Returns:
        The result, with the tissue PO2 scattered onto the full grid.

    Raises:
        RuntimeError: If the PO2 is not finite.
    """
    messages: dict[str, list[str]] = {"Warning": [], "Error": []}
    for match in _MESSAGE.finditer(log):
        text = match.group(0).rstrip()
        if text not in messages[match.group(1)]:
            messages[match.group(1)].append(text)
    if not (np.isfinite(raw["pt"]).all() and np.isfinite(raw["pv"]).all()):
        raise RuntimeError(
            "the computation produced non-finite PO2 values; check the flows (q0fac, low-flow segments) and the "
            "parameters" + "".join(f"\n{line}" for line in messages["Error"])
        )
    kmain, nmax = raw.pop("kmain"), raw.pop("nmax")
    supply, demand = raw["qvsum"], -raw["qtsum"]
    # A converged run supplies what the tissue consumes (the tests find 1e-3 at most). Below _NOISE the sums are
    # rounding noise (for example without consumption) and say nothing.
    scale = max(abs(supply), abs(demand))
    if kmain <= nmax and scale > _NOISE and abs(supply - demand) > 0.05 * scale:
        raise RuntimeError(
            f"the run reports convergence but the vessels supply {supply:.4g} and the tissue consumes {demand:.4g}: "
            "the linear systems are ill-conditioned; check the resistance table, the diameters, the flows and the "
            "parameters" + "".join(f"\n{line}" for line in messages["Error"])
        )
    po2 = np.full(raw["nbou"].shape, np.nan)
    ix, iy, iz = raw["tisspoints"].T
    po2[ix, iy, iz] = raw["pt"]
    return OxygenResult(
        po2=po2,
        converged=kmain <= nmax,
        iterations=min(kmain, nmax),
        warnings=messages["Warning"],
        errors=messages["Error"],
        log=log,
        **raw,
    )


def _run(workdir: Path, full: bool, use_gpu: int, echo: bool, expected: dict, *, strict: bool) -> OxygenResult:
    """Call the extension on a directory. The extension allows one computation at a time.

    Args:
        workdir: Directory with the input files.
        full: Reproduce all of upstream main() (see run_main).
        use_gpu: useGPU value, or -1 to keep the one in SoluteParams.dat.
        echo: Forward upstream's console output to Python's stdout while it is produced.
        expected: What upstream's input() must have read (see _expected).
        strict: Raise if upstream printed an error message instead of returning it in the result.

    Returns:
        The OxygenResult.

    Raises:
        RuntimeError: If another computation is running, the run aborted, CUDA failed, the PO2 is not finite or
            (strict) upstream printed an error. Any exception, KeyboardInterrupt included, carries the console
            output of the run as its `log` attribute.
    """
    log: list[str] = []
    try:
        result = _result(_greens.run(str(workdir), full, use_gpu, echo, expected, log), log[0] if log else "")
        if strict and result.errors:
            raise RuntimeError("upstream reported errors:\n" + "\n".join(result.errors))
    except BaseException as err:
        err.log = log[0] if log else ""
        raise
    return result


def simulate(
    network: Network,
    boundary_po2: np.ndarray,
    params: SoluteParams | None = None,
    resistance: Resistance | None = None,
    *,
    device: str = "cpu",
    echo: bool = False,
) -> OxygenResult:
    """Compute oxygen transport from a flowing vessel network into tissue (Green's function method).

    The inputs are written to a private temporary folder in full precision and upstream's own file reader is
    run on them, so the numbers are exactly those of run_main() on the same data. Only the numerical outputs are
    produced (no PostScript, CMGUI or histogram files). The upstream state is reset afterwards, so repeated
    calls in one process give identical results; only one computation can run at a time. Memory grows with the
    square of the number of vessel points: about 16 bytes times that square of host RAM, plus 8 bytes times it of
    GPU memory with device="gpu" (30000 points: 14 GB and 7 GB; on Windows the committed memory of a GPU run is
    about 24.6 bytes times that square as measured in review, while the RAM touched is the 16 bytes).
    A run that needs more than is free is refused with a ValueError that states the numbers; the free GPU memory
    is the system-wide figure of the driver's NVML where that exists, otherwise the CUDA runtime's own, which on
    Windows does not count other programs, and the message says so. Ctrl-C stops the CPU loops that print nothing
    for minutes through a check every 50 ms, so the run ends well below a second later (measured 0.02 to 0.07 s,
    also at 240000 tissue points); on the GPU it takes effect between solver iterations, and a single kernel
    launch or cuBLAS call cannot be interrupted. The log of a run is capped at 8 MiB (the first and the last
    half are kept); iteration limits are capped at 10000. If the process dies abruptly (power loss, a kill) the
    temporary folder greens_* in the system temp directory stays behind; it is not removed later because it
    cannot be told apart from the folder of a run that is still going on in another process.

    Args:
        network: Vessel network whose q (nl/min) and hd are set; lengths in um. Not modified. The title must be
            a single line of at most 98 characters.
        boundary_po2: PO2 in mmHg per boundary node, in network.bcnodname order (used at inflow nodes).
        params: Solute parameters; defaults to SoluteParams().
        resistance: Intravascular resistance table; defaults to Resistance().
        device: "cpu", or "gpu" for the first CUDA device (see has_gpu). The GPU path uses a different
            iteration scheme and relaxation factors upstream, so it agrees with the CPU path to solver tolerance,
            not bitwise.
        echo: Forward upstream's console output to Python's stdout while it runs.

    Returns:
        The OxygenResult.

    Raises:
        ValueError: If the inputs are invalid (wrong type, shape or range, too large for the free memory).
        RuntimeError: If another computation is running (also from the echo callback of a running one), the GPU
            is unavailable, the run aborted, CUDA failed, the PO2 is not finite or upstream printed an error
            message such as "Error in convect, 4 of 6 segments processed". The exception has the console output
            as its `log` attribute.
    """
    params = SoluteParams() if params is None else params
    resistance = Resistance() if resistance is None else resistance
    if not (isinstance(network, Network) and isinstance(params, SoluteParams) and isinstance(resistance, Resistance)):
        raise ValueError(  # noqa: TRY004
            "network must be a netflow.Network, params a SoluteParams and resistance a Resistance"
        )
    if not isinstance(echo, bool):
        raise ValueError(f"echo must be True or False, got {echo!r}")  # noqa: TRY004
    use_gpu = _device_number(device)
    boundary_po2 = float_array(boundary_po2, "boundary_po2")
    params.validate()
    resistance.validate()
    arrays = network_arrays(network)
    _validate(arrays, boundary_po2)
    box = arrays["box"]
    half = float32_text(box[2] / 2)
    contour = f"0. 0. {half} 1\n{float32_text(box[0])} 0. {half} 2\n0. {float32_text(box[1])} {half} 2\n0. 2. 35\n"
    expected = _expected(
        arrays,
        params,
        len(resistance.diameter),
        use_gpu,
        {"slsegdiv": 1, "nsl1": 2, "nsl2": 2, "nlevels": 35},
        read_vary(None, 0),
        read_post(None),
    )
    with tempfile.TemporaryDirectory(prefix="greens_") as tmp:
        work = Path(tmp)
        write_network(work / "Network.dat", network, boundary_po2)
        params.to_file(work / "SoluteParams.dat", device=device)
        resistance.to_file(work / "IntravascRes.dat")
        (work / "ContourParams.dat").write_text(contour)
        return _run(work, False, use_gpu, echo, expected, strict=True)


def run_main(workdir: str | Path, *, device: str | None = None, echo: bool = True) -> OxygenResult:
    """Reproduce upstream main() on the data files in a directory.

    Reads SoluteParams.dat, IntravascRes.dat, Network.dat (or network.dat), ContourParams.dat and the optional
    VaryParams.dat and PostGreensParams.dat from `workdir`, copies the input files to `workdir/Current/` and
    writes all output files there (GreensRes, VesselLevels, VesselSources, TissueLevels, TissueSources,
    Histogram, summary.out, PostScript and CMGUI files), exactly like the original program. If only network.dat
    exists it is copied to Network.dat first. With VaryParams.dat several runs are made; the result is that of the
    last one.

    The files are parsed and checked first, so input this package rejects fails before anything is written, and
    after upstream's input() has run its values are compared with the checked ones. The output is byte for byte
    that of a program built from upstream's own sources (apart from timings) for the accepted subset of the
    input formats. These are rejected although upstream would read them: blank lines between the lines of a
    parameter file, several table rows on one line, Fortran exponents such as 1.d-4, integers with leading
    zeros or a 0x prefix (scanf reads them as octal or hexadecimal), solute files for more than one solute,
    VaryParams.dat names other than q0fac, solutefac[1], diff[1], intravascfac[1], tissparam[i][1] and p50,
    title and header lines over 98 characters or containing "***" (which marks upstream's warnings and errors in
    the log), iteration limits above 10000, grids with fewer than 2 points along x or y, runs with fewer than two
    vessel points, and sizes beyond the limits of files.py (for example more than
    50000 contour plane points). Upstream's error messages ("*** Error: ...") do not stop this function; they are
    returned in the `errors` field of the result.

    Two VaryParams.dat parameters behave differently from the same parameter in SoluteParams.dat, in upstream
    (main.cpp) and, for parity, here:
      - diff[1] is used as written, in upstream's internal unit, which is 1e8 times the cm3 O2/cm/s/mmHg of
        SoluteParams.dat (input.cpp multiplies the SoluteParams.dat value by 1e8, main.cpp does not): write
        9.3749e-2 to get the 9.3749e-10 of SoluteParams.dat. The file value gives a meaningless field (measured on
        a six segment network: mean tissue PO2 -2510 mmHg, not converged).
      - p50 replaces the half-saturation PO2 in the Hill curve but not the limits and constants of its linear
        continuations (input.cpp sets them once from the p50 of SoluteParams.dat: below 0.1 p50, above 5 p50). The
        blood content then jumps at those two stale limits, and the run differs from one with the same p50 in
        SoluteParams.dat wherever blood PO2 is outside the Hill range of either value (measured with inlet blood at
        190 mmHg and p50 26.7 over a SoluteParams.dat p50 of 40.2: blood PO2 differs by up to 4.1 mmHg; no
        difference while blood stays between 4.02 and 133.5 mmHg).

    Args:
        workdir: Directory holding the input files.
        device: "cpu" or "gpu" to override the useGPU number in SoluteParams.dat, or None to follow the file
            (0 is the CPU, n > 0 the CUDA device n - 1).
        echo: Forward upstream's console output to Python's stdout while it runs.

    Returns:
        The OxygenResult.

    Raises:
        FileNotFoundError: If a required input file is missing.
        ValueError: If an input file is malformed or invalid, or the run needs more memory than is free.
        RuntimeError: If another computation is running, the GPU is unavailable, the run aborted, CUDA failed, the
            PO2 is not finite or a converged run's mass balance fails (the vessels do not supply what the tissue
            consumes: ill-conditioned linear systems). The exception has the console output as its `log`
            attribute.
    """
    if not isinstance(echo, bool):
        raise ValueError(f"echo must be True or False, got {echo!r}")  # noqa: TRY004
    workdir = Path(workdir)
    use_gpu = -1 if device is None else _device_number(device)
    source = next((p for p in (workdir / "Network.dat", workdir / "network.dat") if p.exists()), None)
    if source is None:
        raise FileNotFoundError(f"no Network.dat or network.dat in {workdir}")
    network, boundary_po2 = read_network(source)
    params, file_gpu = SoluteParams._read(workdir / "SoluteParams.dat")
    resistance = Resistance.from_file(workdir / "IntravascRes.dat")
    arrays = network_arrays(network)
    _validate(arrays, boundary_po2)
    if not (workdir / "ContourParams.dat").exists():
        raise FileNotFoundError(f"no ContourParams.dat in {workdir}")
    optional = [
        workdir / name if (workdir / name).exists() else None for name in ("VaryParams.dat", "PostGreensParams.dat")
    ]
    expected = _expected(
        arrays,
        params,
        len(resistance.diameter),
        file_gpu,
        read_contour(workdir / "ContourParams.dat"),
        read_vary(optional[0], len(params.tissparam)),
        read_post(optional[1]),
    )
    if source.name != "Network.dat":
        shutil.copyfile(source, workdir / "Network.dat")
    return _run(workdir, True, use_gpu, echo, expected, strict=False)
