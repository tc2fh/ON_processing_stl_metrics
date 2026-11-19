"""Data model and file IO for NetFlow: RheolParams (RheolParams.dat) and Network (Network.dat).

Both classes are plain dataclasses. They read and write the file formats that the upstream NetFlowV2
`input()` routine understands (and reject the inputs it would silently misread); no simulation logic
lives here (see simulate.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Longest line upstream's 200 byte fgets buffer reads whole (newline included).
_MAX_LINE = 198
# A decimal integer. Upstream reads integers with scanf %i, which would take 010 as octal and 0x10 as hex.
_INTEGER = re.compile(r"[+-]?(0|[1-9][0-9]*)")


def _to_int(token: str) -> int:
    """Convert an integer token of a data file, refusing forms that scanf %i reads differently.

    Args:
        token: Text of the token.

    Returns:
        The integer value.

    Raises:
        ValueError: If the token is not a plain decimal integer without leading zeros.
    """
    if not _INTEGER.fullmatch(token):
        raise ValueError(f"{token!r} is not a plain decimal integer")
    return int(token)


def _integers(values: np.ndarray, name: str) -> np.ndarray:
    """Return an array of integers, refusing values that an integer conversion would change.

    Args:
        values: Integer array, or an array of any other dtype holding exactly integral finite values.
        name: Field name for the error message.

    Returns:
        The values as int64.

    Raises:
        ValueError: If a value is not finite or not integral.
    """
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer) and not (
        np.isfinite(values).all() and (values == np.floor(values)).all()
    ):
        raise ValueError(f"{name} must hold integers, but contains non-integral or non-finite values")
    return values.astype(np.int64)


@dataclass
class RheolParams:
    """Rheology and solver parameters; the defaults are those of NetFlowV2/RheolParams.dat.

    Attributes:
        bifpar: Bifurcation law parameters A, B, C (dimensionless).
        cpar: Parameters of the in-vivo viscosity law's diameter terms (dimensionless).
        viscpar: Parameters of the in-vivo viscosity law (dimensionless).
        nitmax: Iteration limit of the linear pressure solver (iterations).
        tol: Convergence tolerance of the linear solver (mmHg).
        omega: Over-relaxation factor of the linear solver (dimensionless).
        nitmax1: Iteration limit of the nonlinear flow/hematocrit iteration (iterations).
        qtol: Flow convergence tolerance of the nonlinear iteration (nl/min).
        hdtol: Hematocrit convergence tolerance of the nonlinear iteration (dimensionless).
        optw: W of the modified viscosity law (dimensionless).
        optlam: Lambda of the modified viscosity law (dimensionless).
        constvisc: Viscosity used when varyviscosity is False (cP).
        vplas: Plasma viscosity (cP).
        mcv: Mean red cell volume (um^3).
        consthd: Discharge hematocrit used when phaseseparation is False (dimensionless).
        varyviscosity: Use the in-vivo viscosity law instead of constvisc.
        phaseseparation: Model hematocrit partition at bifurcations instead of using consthd.
    """

    bifpar: tuple[float, float, float] = (0.964, 6.98, -13.29)
    cpar: tuple[float, float, float, float] = (0.80, -0.075, -11.0, 12.0)
    viscpar: tuple[float, float, float, float, float, float] = (6.0, -0.085, 3.2, -2.44, -0.06, 0.645)
    nitmax: int = 35000
    tol: float = 1.0e-10
    omega: float = 1.95
    nitmax1: int = 100
    qtol: float = 1.0e-3
    hdtol: float = 1.0e-3
    optw: float = 1.1
    optlam: float = 0.5
    constvisc: float = 3.0
    vplas: float = 1.0466
    mcv: float = 55.0
    consthd: float = 0.4
    varyviscosity: bool = True
    phaseseparation: bool = True

    @classmethod
    def from_file(cls, path: str | Path) -> RheolParams:
        """Read a RheolParams.dat file (ten lines; text after the numbers on a line is ignored).

        Args:
            path: Path of the RheolParams.dat file.

        Returns:
            The parsed parameters.

        Raises:
            ValueError: If the file has too few lines, a line has too few numbers or an integer
                is not a plain decimal integer.
        """
        lines = Path(path).read_text(encoding="latin-1").split("\n")
        try:
            row = [lines[i].split() for i in range(10)]
            return cls(
                bifpar=tuple(float(x) for x in row[0][:3]),
                cpar=tuple(float(x) for x in row[1][:4]),
                viscpar=tuple(float(x) for x in row[2][:6]),
                nitmax=_to_int(row[3][0]),
                tol=float(row[3][1]),
                omega=float(row[3][2]),
                nitmax1=_to_int(row[4][0]),
                qtol=float(row[4][1]),
                hdtol=float(row[4][2]),
                optw=float(row[5][0]),
                optlam=float(row[5][1]),
                constvisc=float(row[6][0]),
                vplas=float(row[6][1]),
                mcv=float(row[6][2]),
                consthd=float(row[7][0]),
                varyviscosity=_to_int(row[8][0]) == 1,
                phaseseparation=_to_int(row[9][0]) == 1,
            )
        except (IndexError, ValueError) as err:
            raise ValueError(f"{path}: malformed RheolParams file: {err}") from err

    def to_file(self, path: str | Path) -> None:
        """Write the parameters in the layout upstream `input()` reads.

        Args:
            path: Destination file; overwritten if it exists.

        Returns:
            None.
        """
        bif, cpar, visc = (" ".join(repr(float(v)) for v in t) for t in (self.bifpar, self.cpar, self.viscpar))
        lines = [
            f"{bif}\tbifpar (bifurcation law)",
            f"{cpar}\tcpar",
            f"{visc}\tviscpar",
            (
                f"{int(self.nitmax)} {float(self.tol)!r} {float(self.omega)!r}"
                "\tnitmax, tol, omega - parameters for linear solver"
            ),
            (
                f"{int(self.nitmax1)} {float(self.qtol)!r} {float(self.hdtol)!r}"
                "\tnitmax1, qtol, hdtol - parameters for nonlinear solver"
            ),
            f"{float(self.optw)!r} {float(self.optlam)!r}\toptw, optlam (W and lambda in modified viscosity law)",
            f"{float(self.constvisc)!r} {float(self.vplas)!r} {float(self.mcv)!r}\tconstvisc, vplas, mcv",
            f"{float(self.consthd)!r}\tconsthd, hematocrit used for constant hematocrit",
            f"{int(self.varyviscosity)}\tvaryviscosity",
            f"{int(self.phaseseparation)}\tphaseseparation",
        ]
        Path(path).write_text("\n".join(lines) + "\n", encoding="latin-1", newline="\n")


@dataclass(eq=False)
class Network:
    """A vessel network as stored in Network.dat. Node references use node names, not indices.

    Attributes:
        title: Free text first line of the file.
        box: Tissue box dimensions alx, aly, alz (um).
        grid: Number of tissue points in x, y, z.
        lb: Outer bound distance (um).
        maxl: Maximum segment length (um).
        nodsegm: Maximum number of segments meeting at one node.
        segname: Segment names, shape (nseg,).
        segtyp: Segment types, shape (nseg,); 4 and 5 are flowing, others are excluded.
        segnodname: Names of the start and end node of each segment, shape (nseg, 2).
        diam: Segment diameters, shape (nseg,) (um).
        q: Segment flows, shape (nseg,) (nl/min).
        hd: Segment discharge hematocrits, shape (nseg,) (dimensionless, in [0, 1)).
        nodname: Node names, shape (nnod,).
        cnode: Node coordinates, shape (nnod, 3) (um).
        bcnodname: Names of the boundary nodes, shape (nbc,).
        bctyp: Boundary condition types, shape (nbc,); 0 is a pressure, others a flow.
        bcprfl: Boundary pressure (mmHg) for type 0 or inflow (nl/min) otherwise, shape (nbc,).
        bchd: Hematocrit of the inflow at each boundary node, shape (nbc,) (dimensionless, in [0, 1)).
    """

    title: str
    box: tuple[float, float, float]
    grid: tuple[int, int, int]
    lb: float
    maxl: float
    nodsegm: int
    segname: np.ndarray
    segtyp: np.ndarray
    segnodname: np.ndarray
    diam: np.ndarray
    q: np.ndarray
    hd: np.ndarray
    nodname: np.ndarray
    cnode: np.ndarray
    bcnodname: np.ndarray
    bctyp: np.ndarray
    bcprfl: np.ndarray
    bchd: np.ndarray

    @classmethod
    def from_file(cls, path: str | Path) -> Network:
        """Read a Network.dat file using the line layout of upstream `input()`.

        The layout is: title, box, grid, lb, maxl, nodsegm, nseg, a column header,
        nseg segment rows, the node count, a header, the node rows, the boundary
        node count, a header and the boundary rows. Extra trailing columns on a
        row (a `*` marker, PO2) are ignored. Unlike upstream, input that upstream would
        misread silently is rejected: header lines longer than 198 characters and integers
        written with leading zeros, a 0x prefix or a decimal point.

        Args:
            path: Path of the Network.dat file.

        Returns:
            The parsed network.

        Raises:
            ValueError: If the file is truncated, a row cannot be parsed or the input is one of
                the cases above.
        """
        lines = Path(path).read_text(encoding="latin-1").split("\n")
        try:
            nseg = _to_int(lines[6].split()[0])
            segs = [lines[8 + i].split() for i in range(nseg)]
            seg_int = np.array([[_to_int(t) for t in r[:4]] for r in segs], dtype=np.int64).reshape(nseg, 4)
            seg_float = np.array([r[4:7] for r in segs], dtype=np.float64).reshape(nseg, 3)
            at = 8 + nseg
            nnod = _to_int(lines[at].split()[0])
            nodes = [lines[at + 2 + i].split() for i in range(nnod)]
            nod_name = np.array([_to_int(r[0]) for r in nodes], dtype=np.int64)
            nod_xyz = np.array([r[1:4] for r in nodes], dtype=np.float64).reshape(nnod, 3)
            bc_at = at + 2 + nnod
            nbc = _to_int(lines[bc_at].split()[0])
            bcs = [lines[bc_at + 2 + i].split() for i in range(nbc)]
            bc_int = np.array([[_to_int(t) for t in r[:2]] for r in bcs], dtype=np.int64).reshape(nbc, 2)
            bc_float = np.array([r[2:4] for r in bcs], dtype=np.float64).reshape(nbc, 2)
            headers = [*lines[:8], lines[at + 1], lines[bc_at + 1]]
            if any(len(line) > _MAX_LINE for line in headers):
                raise ValueError(f"a header line is longer than {_MAX_LINE} characters, which upstream cannot read")
            return cls(
                title=lines[0],
                box=tuple(float(x) for x in lines[1].split()[:3]),
                grid=tuple(_to_int(x) for x in lines[2].split()[:3]),
                lb=float(lines[3].split()[0]),
                maxl=float(lines[4].split()[0]),
                nodsegm=_to_int(lines[5].split()[0]),
                segname=seg_int[:, 0].copy(),
                segtyp=seg_int[:, 1].copy(),
                segnodname=seg_int[:, 2:4].copy(),
                diam=seg_float[:, 0].copy(),
                q=seg_float[:, 1].copy(),
                hd=seg_float[:, 2].copy(),
                nodname=nod_name,
                cnode=nod_xyz,
                bcnodname=bc_int[:, 0].copy(),
                bctyp=bc_int[:, 1].copy(),
                bcprfl=bc_float[:, 0].copy(),
                bchd=bc_float[:, 1].copy(),
            )
        except (IndexError, ValueError) as err:
            raise ValueError(f"{path}: malformed network file: {err}") from err

    def to_file(self, path: str | Path) -> None:
        """Write the network in the layout upstream `input()` reads.

        Args:
            path: Destination file; overwritten if it exists. Values are written with six decimals.

        Returns:
            None.

        Raises:
            ValueError: If any line (for example the title) is longer than 198 characters,
                which upstream's line buffer cannot read, or if a name, type or count is not an integer.
        """
        segname, segtyp = _integers(self.segname, "segname"), _integers(self.segtyp, "segtyp")
        segnodname = _integers(self.segnodname, "segnodname")
        nodname, bcnodname = _integers(self.nodname, "nodname"), _integers(self.bcnodname, "bcnodname")
        bctyp = _integers(self.bctyp, "bctyp")
        out = [
            self.title,
            "{:f} {:f} {:f} box dimensions in microns".format(*self.box),
            "{} {} {} number of tissue points in x,y,z directions".format(*self.grid),
            f"{self.lb:f}\touter bound distance",
            f"{self.maxl:f}\tmax. segment length",
            f"{_integers(self.nodsegm, 'nodsegm')}\tmaximum number of segments per node",
            f"{len(self.segname)}\ttotal number of segments",
            "SegName Type StartNode EndNode Diam Flow[nl/min] Hd",
        ]
        for i in range(len(segname)):
            out.append(
                f"{segname[i]} {segtyp[i]} {segnodname[i, 0]} {segnodname[i, 1]} "
                f"{self.diam[i]:f} {self.q[i]:f} {self.hd[i]:f}"
            )
        out += [f"{len(nodname)} number of nodes", "Name x y z"]
        for i in range(len(nodname)):
            out.append(f"{nodname[i]} {self.cnode[i, 0]:f} {self.cnode[i, 1]:f} {self.cnode[i, 2]:f}")
        out += [f"{len(bcnodname)} Total number of boundary nodes", "Node Bctype Press/Flow HD"]
        for i in range(len(bcnodname)):
            out.append(f"{bcnodname[i]} {bctyp[i]} {self.bcprfl[i]:f} {self.bchd[i]:f}")
        if max(len(line) for line in out) > _MAX_LINE:
            raise ValueError(f"a line is longer than {_MAX_LINE} characters, which upstream cannot read")
        Path(path).write_text("\n".join(out) + "\n", encoding="latin-1", newline="\n")
