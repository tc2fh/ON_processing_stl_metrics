"""Data model and file IO for Greens: SoluteParams (SoluteParams.dat), Resistance (IntravascRes.dat) and the
Network.dat variant that carries a PO2 per boundary node.

All classes read and write the file formats that the upstream GreensV4_GPU `input()` routine understands, and
reject the inputs it would silently misread or index out of bounds (see files.py for what the readers accept and
reject); no simulation logic lives here (see simulate.py). Only oxygen as the single solute is supported, because
the compiled-in tissrate.cpp.dat handles nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netflow import Network

from .files import (
    MAX_ITERATIONS,
    float32_text,
    float_array,
    integer,
    integers,
    read_lines,
    real,
    text_line,
    to_float,
    to_int,
    tokens,
)

# Number of points upstream reserves for the intravascular resistance table.
MAX_RESISTANCE_POINTS = 20


@dataclass
class SoluteParams:
    """Oxygen transport and reaction parameters; the defaults are those of GreensV4_GPU/SoluteParams.dat.

    Attributes:
        g0method: 1 includes g0 in the linear system (fastest), 2 uses theoretical estimates of dqsum/dg0.
        linmethod: Linear solver: 1 Gauss-Jordan, 2 LU, 3 biconjugate gradient (the only one the GPU speeds up).
        nmaxvessel: Iteration limit of the vessel source strengths (iterations).
        nmaxtissue: Iteration limit of the tissue source strengths (iterations).
        nmax: Iteration limit of the main loop (iterations).
        errfac: Overall relative convergence tolerance (dimensionless).
        lowflowcrit: Criterion for low-flow segments (dimensionless).
        p50: PO2 at half saturation of hemoglobin (mmHg).
        fn: Hill exponent (dimensionless).
        cs: Oxygen binding capacity of red cells (cm3 O2 / cm3).
        alphab: Oxygen solubility in blood (cm3 O2 / cm3 / mmHg).
        q0fac: Factor applied to all segment flows (dimensionless).
        pref: Typical maximum PO2, sets error bounds and histogram bins (mmHg).
        diff: Tissue D*alpha (cm3 O2 / cm / s / mmHg).
        tissparam: Michaelis-Menten parameters: maximum consumption (cm3 O2 / cm3 / s), Michaelis constant
            (mmHg), and optionally a third unused value.
        g0: Initial estimate of the reference level g0 (mmHg).
        g0fac: Relaxation factor of g0, normally 1.0 (dimensionless).
    """

    g0method: int = 1
    linmethod: int = 3
    nmaxvessel: int = 2
    nmaxtissue: int = 20
    nmax: int = 50
    errfac: float = 1.0e-4
    lowflowcrit: float = 50.0
    p50: float = 40.2
    fn: float = 2.59
    cs: float = 0.516
    alphab: float = 3.1e-5
    q0fac: float = 1.0
    pref: float = 100.0
    diff: float = 9.3749e-10
    tissparam: tuple[float, ...] = (0.00125, 10.5, 0.0)
    g0: float = 10.0
    g0fac: float = 1.0

    def validate(self) -> None:
        """Reject values upstream would divide by or index with, and values of the wrong type.

        Returns:
            None.

        Raises:
            ValueError: If a value is not a number of the right kind or is outside what the solver can handle.
        """
        for name in ("g0method", "linmethod", "nmaxvessel", "nmaxtissue", "nmax"):
            integer(getattr(self, name), name)
        if self.g0method not in (1, 2) or self.linmethod not in (1, 2, 3):
            raise ValueError("g0method must be 1 or 2 and linmethod 1, 2 or 3")
        if not all(1 <= getattr(self, name) <= MAX_ITERATIONS for name in ("nmaxvessel", "nmaxtissue", "nmax")):
            raise ValueError(f"nmaxvessel, nmaxtissue and nmax must be between 1 and {MAX_ITERATIONS}")
        if not isinstance(self.tissparam, (tuple, list, np.ndarray)) or len(self.tissparam) < 2:
            raise ValueError("tissparam needs at least the maximum consumption rate and the Michaelis constant")
        tissparam = [real(v, f"tissparam[{i}]") for i, v in enumerate(self.tissparam)]
        positive = {
            "errfac": self.errfac,
            "p50": self.p50,
            "fn": self.fn,
            "cs": self.cs,
            "alphab": self.alphab,
            "q0fac": self.q0fac,
            "pref": self.pref,
            "diff": self.diff,
            "michaelis": tissparam[1],
        }
        for name, value in positive.items():
            if real(value, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        real(self.g0, "g0"), real(self.g0fac, "g0fac")
        if real(self.lowflowcrit, "lowflowcrit") < 0 or tissparam[0] < 0:
            raise ValueError("lowflowcrit and the maximum consumption must not be negative")

    @classmethod
    def from_file(cls, path: str | Path) -> SoluteParams:
        """Read a SoluteParams.dat file for one oxygen solute (text after the numbers on a line is ignored).

        The fourth number of line 2 (useGPU) and the first one (rungreens) are checked but not stored: the device
        is chosen by the caller of simulate() and run_main().

        Args:
            path: Path of the file.

        Returns:
            The parsed parameters.

        Raises:
            ValueError: If the file is truncated, describes anything but one oxygen solute, has a title line over
                98 characters, a number upstream would read differently than Python does, or invalid values.
        """
        return cls._read(path)[0]

    @classmethod
    def _read(cls, path: str | Path) -> tuple[SoluteParams, int]:
        """Read a SoluteParams.dat file and also return its useGPU number.

        Args:
            path: Path of the file.

        Returns:
            The parameters and the useGPU value of line 2.

        Raises:
            ValueError: As for from_file.
        """
        path = Path(path)
        lines = read_lines(path)
        try:

            def row(i: int, n: int) -> list[str]:
                """Return the first n tokens of line i of this file.

                Args:
                    i: Index of the line.
                    n: Number of tokens wanted.

                Returns:
                    The tokens.
                """
                return tokens(lines, i, n)

            tokens(lines, 0, 0, fgets=True)
            tokens(lines, 11, 0, fgets=True)
            _, g0method, linmethod, use_gpu = (to_int(t) for t in row(1, 4))
            nmaxvessel, nmaxtissue, nmax = (to_int(t) for t in row(2, 3))
            counts = [to_int(t) for t in row(10, 2)]
            flags = [to_int(t) for t in row(12, 3)]
            if counts[0] != 1 or flags != [1, 1, 1]:
                raise ValueError("only one oxygen solute (permsolute, diffsolute, oxygen = 1 1 1) is supported")
            ntiss = counts[1]
            params = cls(
                g0method=g0method,
                linmethod=linmethod,
                nmaxvessel=nmaxvessel,
                nmaxtissue=nmaxtissue,
                nmax=nmax,
                errfac=to_float(row(3, 1)[0]),
                lowflowcrit=to_float(row(4, 1)[0]),
                p50=to_float(row(5, 1)[0]),
                fn=to_float(row(6, 1)[0]),
                cs=to_float(row(7, 1)[0]),
                alphab=to_float(row(8, 1)[0]),
                q0fac=to_float(row(9, 1)[0]),
                pref=to_float(row(13, 1)[0]),
                diff=to_float(row(14, 1)[0]),
                tissparam=tuple(to_float(row(15 + i, 1)[0]) for i in range(ntiss)),
                g0=to_float(row(15 + ntiss, 1)[0]),
                g0fac=to_float(row(16 + ntiss, 1)[0]),
            )
            if use_gpu < 0:
                raise ValueError("useGPU must not be negative")
        except ValueError as err:
            raise ValueError(f"{path}: malformed SoluteParams file: {err}") from err
        params.validate()
        return params, use_gpu

    def to_file(self, path: str | Path, *, device: str = "cpu") -> None:
        """Write the parameters in the layout upstream `input()` reads.

        Args:
            path: Destination file; overwritten if it exists.
            device: "cpu" writes useGPU = 0, "gpu" writes useGPU = 1 (the first CUDA device).

        Returns:
            None.

        Raises:
            ValueError: If the parameters are invalid or the device is unknown.
        """
        self.validate()
        use_gpu = _device_number(device)

        f = float32_text
        lines = [
            "Solute parameters",
            f"1 {int(self.g0method)} {int(self.linmethod)} {use_gpu}\trungreens, g0method, linmethod, useGPU",
            f"{int(self.nmaxvessel)} {int(self.nmaxtissue)} {int(self.nmax)}\tnmaxvessel, nmaxtissue, nmax",
            f"{f(self.errfac)}\terrfac",
            f"{f(self.lowflowcrit)}\tlowflowcrit",
            f"{f(self.p50)}\tP50 in mmHg",
            f"{f(self.fn)}\tn in Hill equation",
            f"{f(self.cs)}\toxygen binding capacity of red cells",
            f"{f(self.alphab)}\teffective solubility of oxygen in blood",
            f"{f(self.q0fac)}\tflow factor",
            f"1 {len(self.tissparam)}\tnumber of reacting species, number of tissue parameters per species",
            "Solute 1 - oxygen",
            "1 1 1\tpermsolute, diffsolute, oxygen",
            f"{f(self.pref)}\tpref",
            f"{f(self.diff)}\tdiff",
            *(f"{f(v)}\ttissparam[{i + 1}][1]" for i, v in enumerate(self.tissparam)),
            f"{f(self.g0)}\tg0",
            f"{f(self.g0fac)}\tg0fac",
        ]
        Path(path).write_text("\n".join(lines) + "\n", encoding="latin-1", newline="\n")


def _device_number(device: str) -> int:
    """Convert a device name to upstream's useGPU value.

    Args:
        device: "cpu" or "gpu".

    Returns:
        0 for the CPU, 1 for the first CUDA device.

    Raises:
        ValueError: If the name is unknown.
    """
    if device not in ("cpu", "gpu"):
        raise ValueError(f"device must be 'cpu' or 'gpu', not {device!r}")
    return int(device == "gpu")


@dataclass
class Resistance:
    """Intravascular resistance to oxygen transport versus vessel diameter; defaults are IntravascRes.dat.

    Attributes:
        diameter: Vessel diameters, strictly increasing, at most 20 values (um).
        resistance: Resistance K at those diameters (mmHg.um.s / um3 O2), same length.
    """

    diameter: tuple[float, ...] = (4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 40, 50)
    resistance: tuple[float, ...] = (
        2.45,
        2.0,
        1.74,
        1.44,
        1.27,
        1.16,
        1.08,
        1.02,
        0.974,
        0.935,
        0.895,
        0.853,
        0.815,
        0.779,
        0.75,
        0.73,
    )

    def validate(self) -> None:
        """Reject tables upstream would overrun or interpolate wrongly.

        Returns:
            None.

        Raises:
            ValueError: If the table is too long, mismatched, not increasing or not finite and nonnegative.
        """
        if not all(isinstance(v, (tuple, list, np.ndarray)) for v in (self.diameter, self.resistance)):
            raise ValueError("diameter and resistance must be sequences of numbers")
        if len(self.diameter) != len(self.resistance) or len(self.diameter) > MAX_RESISTANCE_POINTS:
            raise ValueError(
                f"the table needs matching diameter and resistance lists of at most {MAX_RESISTANCE_POINTS} points"
            )
        d = np.array([real(v, "diameter") for v in self.diameter])
        r = np.array([real(v, "resistance") for v in self.resistance])
        if not ((r >= 0).all() and (d > 0).all()):
            raise ValueError("diameters must be positive and resistances nonnegative and finite")
        if (np.diff(d) <= 0).any():
            raise ValueError("diameters must be strictly increasing")

    @classmethod
    def from_file(cls, path: str | Path) -> Resistance:
        """Read an IntravascRes.dat file for one solute.

        Args:
            path: Path of the file.

        Returns:
            The table (empty if the file declares zero points, meaning no resistance).

        Raises:
            ValueError: If the file is truncated, the first line is over 98 characters, a number would be read
                differently by upstream or the table is invalid.
        """
        path = Path(path)
        lines = read_lines(path)
        try:
            count = to_int(tokens(lines, 0, 1, fgets=True)[0])
            if count < 0 or count > MAX_RESISTANCE_POINTS:
                raise ValueError(f"the number of points must be between 0 and {MAX_RESISTANCE_POINTS}")
            if count > 0:
                tokens(lines, 1, 0, fgets=True)
            rows = [tokens(lines, 2 + i, 2) for i in range(count)]
            table = cls(tuple(to_float(r[0]) for r in rows), tuple(to_float(r[1]) for r in rows))
        except ValueError as err:
            raise ValueError(f"{path}: malformed IntravascRes file: {err}") from err
        table.validate()
        return table

    def to_file(self, path: str | Path) -> None:
        """Write the table in the layout upstream `input()` reads.

        Args:
            path: Destination file; overwritten if it exists.

        Returns:
            None.

        Raises:
            ValueError: If the table is invalid.
        """
        self.validate()
        lines = [f"{len(self.diameter)} Solute 1", "D (um)  K (mmHg.um.s/um3O2)"]
        lines += [f"{float32_text(d)} {float32_text(r)}" for d, r in zip(self.diameter, self.resistance)]
        Path(path).write_text("\n".join(lines) + "\n", encoding="latin-1", newline="\n")


def network_arrays(network: Network) -> dict[str, object]:
    """Check the type, range and shape of every field of a network that is written to a file.

    Args:
        network: The network; q and hd must be set.

    Returns:
        The validated fields: "title", "box" (3 floats), "grid" (3 ints), "lb", "maxl", "nodsegm", the integer
        arrays segname, segtyp, segnodname, nodname, bcnodname, bctyp as int64 and the float arrays diam, q, hd,
        cnode, bcprfl, bchd as float64.

    Raises:
        ValueError: If a field is not numeric, not finite, does not fit 32 bits (integers) or a float32 (floats),
            has the wrong shape, or the title is not a single line of at most 98 latin-1 characters.
    """
    out: dict[str, object] = {"title": text_line(network.title, "title")}
    out["box"] = float_array(network.box, "box")
    out["grid"] = integers(network.grid, "grid")
    for name in ("box", "grid"):
        if out[name].shape != (3,):
            raise ValueError(f"{name} must have 3 entries")
    out["lb"], out["maxl"] = real(network.lb, "lb"), real(network.maxl, "maxl")
    out["nodsegm"] = integer(network.nodsegm, "nodsegm")
    for name in ("segname", "segtyp", "segnodname", "nodname", "bcnodname", "bctyp"):
        out[name] = integers(getattr(network, name), name)
    for name in ("diam", "q", "hd", "cnode", "bcprfl", "bchd"):
        out[name] = float_array(getattr(network, name), name)
    nseg, nnod, nbc = len(out["segname"]), len(out["nodname"]), len(out["bcnodname"])
    shapes = {
        "segtyp": (nseg,), "segnodname": (nseg, 2), "diam": (nseg,), "q": (nseg,), "hd": (nseg,),
        "cnode": (nnod, 3), "bctyp": (nbc,), "bcprfl": (nbc,), "bchd": (nbc,),
    }  # fmt: skip
    for name, shape in shapes.items():
        if out[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {out[name].shape}")
    if out["segname"].ndim != 1 or out["nodname"].ndim != 1 or out["bcnodname"].ndim != 1:
        raise ValueError("segname, nodname and bcnodname must be one dimensional")
    return out


def read_network(path: str | Path) -> tuple[Network, np.ndarray]:
    """Read a Greens Network.dat: a NetFlow network plus the PO2 of every boundary node.

    Args:
        path: Path of the file; each boundary row is "node type pressure/flow hematocrit PO2".

    Returns:
        The network (with the q and hd of the file) and the boundary PO2 in mmHg, in bcnodname order.

    Raises:
        ValueError: If the file is malformed, a boundary row has no PO2, a header or title line is longer than 98
            characters (upstream reads them with a 99 character buffer) or a number would be read differently by
            upstream than by Python.
    """
    path = Path(path)
    lines = read_lines(path)
    try:

        def row(i: int, n: int) -> list[str]:
            """Return the first n tokens of line i of this file.

            Args:
                i: Index of the line.
                n: Number of tokens wanted.

            Returns:
                The tokens.
            """
            return tokens(lines, i, n)

        tokens(lines, 0, 0, fgets=True)
        title = lines[0]
        box = tuple(to_float(t) for t in row(1, 3))
        grid = tuple(to_int(t) for t in row(2, 3))
        lb, maxl = to_float(row(3, 1)[0]), to_float(row(4, 1)[0])
        nodsegm, nseg = to_int(row(5, 1)[0]), to_int(row(6, 1)[0])
        tokens(lines, 7, 0, fgets=True)
        segs = [row(8 + i, 7) for i in range(nseg)]
        at = 8 + nseg
        nnod = to_int(row(at, 1)[0])
        tokens(lines, at + 1, 0, fgets=True)
        nodes = [row(at + 2 + i, 4) for i in range(nnod)]
        bc_at = at + 2 + nnod
        nbc = to_int(row(bc_at, 1)[0])
        tokens(lines, bc_at + 1, 0, fgets=True)
        bcs = [row(bc_at + 2 + i, 5) for i in range(nbc)]
        if min(nseg, nnod, nbc) < 1:
            raise ValueError("the file needs at least one segment, node and boundary node")
        network = Network(
            title=title,
            box=box,
            grid=grid,
            lb=lb,
            maxl=maxl,
            nodsegm=nodsegm,
            segname=np.array([to_int(r[0]) for r in segs], dtype=np.int64),
            segtyp=np.array([to_int(r[1]) for r in segs], dtype=np.int64),
            segnodname=np.array([[to_int(r[2]), to_int(r[3])] for r in segs], dtype=np.int64),
            diam=np.array([to_float(r[4]) for r in segs]),
            q=np.array([to_float(r[5]) for r in segs]),
            hd=np.array([to_float(r[6]) for r in segs]),
            nodname=np.array([to_int(r[0]) for r in nodes], dtype=np.int64),
            cnode=np.array([[to_float(t) for t in r[1:4]] for r in nodes]),
            bcnodname=np.array([to_int(r[0]) for r in bcs], dtype=np.int64),
            bctyp=np.array([to_int(r[1]) for r in bcs], dtype=np.int64),
            bcprfl=np.array([to_float(r[2]) for r in bcs]),
            bchd=np.array([to_float(r[3]) for r in bcs]),
        )
        po2 = np.array([to_float(r[4]) for r in bcs])
    except ValueError as err:
        raise ValueError(f"{path}: malformed network file: {err}") from err
    return network, po2


def write_network(path: str | Path, network: Network, boundary_po2: np.ndarray) -> None:
    """Write a Greens Network.dat with full numeric precision (float32 values round trip exactly).

    Args:
        path: Destination file; overwritten if it exists.
        network: The network; q (nl/min) and hd must be set.
        boundary_po2: PO2 per boundary node in mmHg, in bcnodname order.

    Returns:
        None.

    Raises:
        ValueError: If a field has the wrong type, shape or range (see network_arrays), the title is over 98
            characters or boundary_po2 has the wrong length or holds a value that is not finite.
    """
    a = network_arrays(network)
    n = len(a["bcnodname"])
    boundary_po2 = float_array(boundary_po2, "boundary_po2")
    if boundary_po2.shape != (n,):
        raise ValueError(f"boundary_po2 needs one value per boundary node ({n}), got shape {boundary_po2.shape}")

    f = float32_text
    out = [
        a["title"],
        "{} {} {} box dimensions in microns".format(*(f(v) for v in a["box"])),
        "{} {} {} number of tissue points in x,y,z directions".format(*a["grid"]),
        f"{f(a['lb'])}\touter bound distance",
        f"{f(a['maxl'])}\tmax. segment length",
        f"{a['nodsegm']}\tmaximum number of segments per node",
        f"{len(a['segname'])}\ttotal number of segments",
        "SegName Type StartNode EndNode Diam Flow[nl/min] Hd",
    ]
    for i in range(len(a["segname"])):
        out.append(
            f"{a['segname'][i]} {a['segtyp'][i]} {a['segnodname'][i, 0]} {a['segnodname'][i, 1]} "
            f"{f(a['diam'][i])} {f(a['q'][i])} {f(a['hd'][i])}"
        )
    out += [f"{len(a['nodname'])} number of nodes", "Name x y z"]
    for i in range(len(a["nodname"])):
        out.append(f"{a['nodname'][i]} " + " ".join(f(v) for v in a["cnode"][i]))
    out += [f"{n} Total number of boundary nodes", "Node Bctype Press/Flow HD PO2"]
    for i in range(n):
        out.append(
            f"{a['bcnodname'][i]} {a['bctyp'][i]} {f(a['bcprfl'][i])} {f(a['bchd'][i])} {f(boundary_po2[i])}"
        )
    Path(path).write_text("\n".join(out) + "\n", encoding="latin-1", newline="\n")
