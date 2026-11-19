"""Reading and writing helpers shared by the Greens file formats, and the readers of the files that only upstream's
`input()` parses (ContourParams.dat, VaryParams.dat, PostGreensParams.dat).

Upstream reads its input with scanf and fgets and checks almost nothing. The helpers here accept only text that
scanf reads exactly as Python does, so that what Python validates is what upstream will see: decimal integers
without leading zeros (scanf %i would read 010 as octal and 0x10 as hex) that fit an int, plain decimal floats
that fit a float32, lines that fit upstream's 99 character fgets buffer (98 characters and the line end), and no
NUL, Ctrl-Z or lone carriage return in a file. A file may use CR LF line ends. Everything else raises ValueError
with the file and line.

Deliberate rejections (upstream accepts these, the readers do not): blank lines between the lines of a file,
several table rows on one line, Fortran style exponents such as 1.d-4, hexadecimal or octal numbers, and
VaryParams.dat names that are not one of the six parameters, text lines that contain "***" (the marker of upstream's
own warnings and errors in the log), and iteration limits above MAX_ITERATIONS.
"""

from __future__ import annotations

import math
import numbers
import re
from pathlib import Path

import numpy as np

# Longest line upstream's fgets(bb, 100, ...) reads whole, line end excluded.
MAX_LINE = 98
# Limits that keep a run bounded: ContourParams.dat points (upstream's contour buffer ncmax = 100000 holds two
# crossing points per mesh edge, so at most 50000 plane points are safe), contour levels, segment subdivision,
# VaryParams.dat parameters and runs, PostGreensParams.dat counts, grid points (a 32 bit int sizes the GPU solver's
# single precision buffers in bytes, so at most 536,870,911 points), flowing segments per node.
MAX_CONTOUR_POINTS = 50_000
MAX_CONTOUR_LEVELS = 1000
MAX_SEGMENT_DIVISION = 100
MAX_VARIED = 10
MAX_RUNS = 1000
MAX_POST = 1000
MAX_GRID_POINTS = 536_870_911
MAX_NODSEGM = 1000
# Largest iteration limits (nmaxvessel, nmaxtissue, nmax): enough for any run that can converge, and a bound on
# runs that cannot (the log of 2**31 - 1 sweeps would not fit in memory).
MAX_ITERATIONS = 10_000
_INT_MAX = 2**31 - 1
_FLOAT_MAX = float(np.finfo(np.float32).max)
_INTEGER = re.compile(r"[+-]?(0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_TOKEN = re.compile(r"[^ \t\n\v\f\r]+")
_BAD_TEXT = re.compile(r"[\x00\x1a\r\n]")
# The parameter names of VaryParams.dat in the order upstream tests them: name, kind, offset of the index digit.
_VARIED = (
    ("q0fac", 1, 0),
    ("solutefac", 2, 10),
    ("diff", 3, 5),
    ("intravascfac", 4, 13),
    ("tissparam", 5, 10),
    ("p50", 6, 0),
)


def to_int(token: str) -> int:
    """Convert an integer token of a data file.

    Args:
        token: Text of the token.

    Returns:
        The integer value.

    Raises:
        ValueError: If scanf %i would read the token differently (leading zeros, 0x, a decimal point) or it does
            not fit an int.
    """
    if not _INTEGER.fullmatch(token) or abs(int(token)) > _INT_MAX:
        raise ValueError(f"{token!r} is not a plain decimal integer that fits 32 bits")
    return int(token)


def to_float(token: str) -> float:
    """Convert a float token of a data file.

    Args:
        token: Text of the token.

    Returns:
        The value.

    Raises:
        ValueError: If it is not a plain decimal number (no nan, inf, underscores, hexadecimal or Fortran
            exponent) or does not fit a float32.
    """
    if not _FLOAT.fullmatch(token) or abs(float(token)) > _FLOAT_MAX:
        raise ValueError(f"{token!r} is not a plain decimal number that fits a float32")
    return float(token)


def read_lines(path: str | Path) -> list[str]:
    """Read a text file the way upstream's stdio sees it, split at line feeds only.

    Args:
        path: The file.

    Returns:
        The lines (CR LF counted as one line end), the last one empty if the file ends with a line end.

    Raises:
        ValueError: If the file holds a NUL or Ctrl-Z byte (Windows stdio stops reading at Ctrl-Z) or a carriage
            return that is not part of CR LF.
        FileNotFoundError: If the file does not exist.
    """
    raw = Path(path).read_bytes()
    if b"\x00" in raw or b"\x1a" in raw:
        raise ValueError(f"{path}: contains a NUL or Ctrl-Z byte, which stdio treats as the end of the file")
    text = raw.decode("latin-1").replace("\r\n", "\n")
    if "\r" in text:
        raise ValueError(f"{path}: contains a carriage return that is not part of a CR LF line end")
    return text.split("\n")


def tokens(lines: list[str], index: int, count: int, *, fgets: bool = False) -> list[str]:
    """Return the first tokens of one line of a data file.

    Args:
        lines: All lines of the file (see read_lines).
        index: 0-based line number.
        count: Number of tokens needed (0 for a text line).
        fgets: True if upstream reads this line with fgets, so that it must fit the 99 character buffer.

    Returns:
        The first `count` whitespace separated tokens.

    Raises:
        ValueError: If the line is missing, has fewer tokens, or (with fgets) is longer than MAX_LINE characters
            or contains "***".
    """
    if index >= len(lines):
        raise ValueError(f"the file ends before line {index + 1}")
    if fgets and len(lines[index]) > MAX_LINE:
        raise ValueError(f"line {index + 1} is longer than {MAX_LINE} characters, which upstream cannot read")
    if fgets and "***" in lines[index]:
        raise ValueError(f"line {index + 1} contains '***', which marks upstream's own warnings and errors in the log")
    found = _TOKEN.findall(lines[index])[:count]
    if len(found) < count:
        raise ValueError(f"line {index + 1} needs {count} value(s)")
    return found


def float_array(value: object, name: str) -> np.ndarray:
    """Check numbers that will be written to a file read as float32 and round them as upstream will.

    Args:
        value: A number or array-like of numbers (integer or float dtype; no bool, string, object or masked array).
        name: Field name for the error message.

    Returns:
        The values as a float64 array holding the nearest float32 values, which are what upstream reads.

    Raises:
        ValueError: If the values are not real numbers, not finite, do not fit a float32 or are not zero but
            underflow to zero in a float32.
    """
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a masked array")  # noqa: TRY004
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must hold real numbers") from err
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers, not {array.dtype}")
    exact = array.astype(np.float64)
    if not np.isfinite(exact).all() or (np.abs(exact) > _FLOAT_MAX).any():
        raise ValueError(f"{name} must be finite and fit a float32, got {value!r}")
    rounded = exact.astype(np.float32)
    if ((rounded == 0) & (exact != 0)).any():
        raise ValueError(f"{name} holds a value too small for a float32 (it would be read as 0), got {value!r}")
    return rounded.astype(np.float64)


def real(value: object, name: str) -> float:
    """Check a number that will be written to a file read as float32.

    Args:
        value: The value; any real number type except bool.
        name: Field name for the error message.

    Returns:
        The nearest float32 value as a float.

    Raises:
        ValueError: If it is not a single real number, not finite, does not fit a float32 or underflows to zero.
    """
    array = float_array(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a single real number, got {value!r}")
    return float(array)


def float32_text(value: float) -> str:
    """Format a number as text that reads back as the same float32.

    Args:
        value: A finite number that fits a float32 (see real).

    Returns:
        The exact decimal repr of the nearest float32, for example '0.10000000149011612' for 0.1.
    """
    return repr(float(np.float32(value)))


def integer(value: object, name: str) -> int:
    """Check a whole number that will be written to a file read as an int.

    Args:
        value: The value; an integer type or a float with an integral value, not a bool.
        name: Field name for the error message.

    Returns:
        The value as an int.

    Raises:
        ValueError: If it is not a whole number or does not fit 32 bits.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a whole number, got {value!r}")  # noqa: TRY004
    if not math.isfinite(value) or value != int(value) or abs(int(value)) > _INT_MAX:
        raise ValueError(f"{name} must be a whole number that fits 32 bits, got {value!r}")
    return int(value)


def integers(values: object, name: str) -> np.ndarray:
    """Check an array of whole numbers that will be written to a file read as ints.

    Args:
        values: Array-like of integers, or of floats with integral values.
        name: Field name for the error message.

    Returns:
        The values as an int64 array.

    Raises:
        ValueError: If a value is not a whole number or does not fit 32 bits.
    """
    if isinstance(values, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a masked array")  # noqa: TRY004
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must hold whole numbers") from err
    if array.dtype.kind not in "iuf" or (
        array.dtype.kind == "f" and not (np.isfinite(array) & (array == np.floor(array))).all()
    ):
        raise ValueError(f"{name} must hold whole numbers")
    if array.size and np.abs(array.astype(np.float64)).max() > _INT_MAX:
        raise ValueError(f"{name} must hold values that fit 32 bits")
    return array.astype(np.int64)


def text_line(text: object, name: str) -> str:
    """Check a free text line (a title) that upstream reads with fgets.

    Args:
        text: The text.
        name: Field name for the error message.

    Returns:
        The text.

    Raises:
        ValueError: If it is not a string, has a line break, NUL, Ctrl-Z or "***" (upstream's marker of its own
            warnings and errors, which the log is searched for), is not latin-1, or is longer than MAX_LINE
            characters.
    """
    if not isinstance(text, str) or _BAD_TEXT.search(text) or "***" in text or len(text) > MAX_LINE:
        raise ValueError(
            f"{name} must be a single line of at most {MAX_LINE} characters without NUL, Ctrl-Z, '***' or line breaks"
        )
    try:
        text.encode("latin-1")
    except UnicodeEncodeError as err:
        raise ValueError(f"{name} must only use latin-1 characters") from err
    return text


def read_contour(path: str | Path) -> dict[str, int]:
    """Read ContourParams.dat (the plane of the contour plot) for one solute.

    Args:
        path: The file: three lines "x y z n" (origin with the segment subdivision, two corners with their point
            counts) and "levelmin levelstep nlevels".

    Returns:
        The integers upstream will read, as slsegdiv, nsl1, nsl2 and nlevels.

    Raises:
        ValueError: If the file is malformed, a plane edge has no length, or a count is outside its limit
            (MAX_SEGMENT_DIVISION, nsl1 and nsl2 at least 2 with at most MAX_CONTOUR_POINTS points in all,
            1 to MAX_CONTOUR_LEVELS levels).
    """
    lines = read_lines(path)
    try:
        corners = [[to_float(t) for t in tokens(lines, i, 3)] for i in range(3)]
        slsegdiv, nsl1, nsl2 = (to_int(tokens(lines, i, 4)[3]) for i in range(3))
        for t in tokens(lines, 3, 2):
            to_float(t)
        nlevels = to_int(tokens(lines, 3, 3)[2])
    except ValueError as err:
        raise ValueError(f"{path}: malformed ContourParams file: {err}") from err
    origin, edge1, edge2 = (np.array(c, dtype=np.float32) for c in corners)
    if not (np.linalg.norm(edge1 - origin) > 0 and np.linalg.norm(edge2 - origin) > 0):
        raise ValueError(f"{path}: the plane has an edge of length zero")
    if not 1 <= slsegdiv <= MAX_SEGMENT_DIVISION:
        raise ValueError(f"{path}: the segment subdivision must be between 1 and {MAX_SEGMENT_DIVISION}")
    if min(nsl1, nsl2) < 2 or nsl1 * nsl2 > MAX_CONTOUR_POINTS:
        raise ValueError(f"{path}: the plane needs at least 2 points per edge and at most {MAX_CONTOUR_POINTS} in all")
    if not 1 <= nlevels <= MAX_CONTOUR_LEVELS:
        raise ValueError(f"{path}: the number of contour levels must be between 1 and {MAX_CONTOUR_LEVELS}")
    return {"slsegdiv": slsegdiv, "nsl1": nsl1, "nsl2": nsl2, "nlevels": nlevels}


def read_vary(path: str | Path | None, ntissparams: int) -> dict[str, object]:
    """Read VaryParams.dat (parameters changed from run to run) for one solute.

    Args:
        path: The file, or None for no variation. Layout: three comment lines, "n ..." with the number of varied
            parameters, n lines each naming q0fac, solutefac[1], diff[1], intravascfac[1], tissparam[i][1] or
            p50, "nruns ...", a header line, and one line "run value1 ... valuen" per run.
        ntissparams: Number of tissue parameters (the largest valid tissparam index).

    Returns:
        The values upstream will read: nvaryparams, nruns, vary_ints (kind, index, solute index per parameter,
        flat) and vary_values (run by run, flat).

    Raises:
        ValueError: If the file is malformed, names an unknown parameter or a solute or tissue parameter that does
            not exist, has more than MAX_VARIED parameters or MAX_RUNS runs, or a value that cannot be used.
    """
    if path is None:
        return {"nvaryparams": 0, "nruns": 1, "vary_ints": [], "vary_values": []}
    lines = read_lines(path)
    try:
        for i in range(3):
            tokens(lines, i, 0, fgets=True)
        nvary = to_int(tokens(lines, 3, 1)[0])
        if not 0 <= nvary <= MAX_VARIED:
            raise ValueError(f"the number of varied parameters must be between 0 and {MAX_VARIED}")
        if nvary == 0:
            return {"nvaryparams": 0, "nruns": 1, "vary_ints": [], "vary_values": []}
        kinds: list[tuple[int, int, int]] = []
        for j in range(nvary):
            tokens(lines, 4 + j, 0, fgets=True)
            line = lines[4 + j]
            for name, kind, offset in _VARIED:
                at = line.find(name)
                if at >= 0:
                    break
            else:
                raise ValueError(f"line {5 + j} does not name a parameter that can be varied")
            # Upstream takes the solute and tissue parameter numbers from the character at a fixed offset.
            digits = [line[at + offset + extra : at + offset + extra + 1] for extra in (0, 3)]
            first = int(digits[0]) if kind in (2, 3, 4, 5) and digits[0].isdecimal() else 0
            second = int(digits[1]) if kind == 5 and digits[1].isdecimal() else 0
            solute_ok = kind not in (2, 3, 4) or first == 1
            tissue_ok = kind != 5 or (1 <= first <= ntissparams and second == 1)
            if not (solute_ok and tissue_ok):
                raise ValueError(f"line {5 + j} names a solute or tissue parameter that does not exist")
            kinds.append((kind, first, second))
        nruns = to_int(tokens(lines, 4 + nvary, 1)[0])
        if not 1 <= nruns <= MAX_RUNS:
            raise ValueError(f"the number of runs must be between 1 and {MAX_RUNS}")
        tokens(lines, 5 + nvary, 0, fgets=True)
        values: list[float] = []
        for run in range(nruns):
            row = tokens(lines, 6 + nvary + run, 1 + nvary)
            to_int(row[0])
            for (kind, first, _), token in zip(kinds, row[1:]):
                value = to_float(token)
                # q0fac, diff, p50 and the Michaelis constant (tissparam 2) must be positive; the factors and the
                # maximum consumption rate (tissparam 1) not negative.
                positive = kind in (1, 3, 6) or (kind == 5 and first == 2)
                nonnegative = kind in (2, 4) or (kind == 5 and first == 1)
                if (positive and value <= 0) or (nonnegative and value < 0):
                    raise ValueError(f"run {run + 1} has the value {token}, which that parameter cannot take")
                values.append(value)
    except ValueError as err:
        raise ValueError(f"{path}: malformed VaryParams file: {err}") from err
    return {
        "nvaryparams": nvary,
        "nruns": nruns,
        "vary_ints": [x for kind in kinds for x in kind],
        "vary_values": values,
    }


def read_post(path: str | Path | None) -> dict[str, int]:
    """Read PostGreensParams.dat (counts for upstream's postgreens step).

    Args:
        path: The file, or None if there is none. Layout: a title line, "nout ..." (number of output values),
            "nparams ..." (number of input values) and one line per input value.

    Returns:
        The integers upstream will read, as npostgreensout and npostgreensparams.

    Raises:
        ValueError: If the file is malformed or a count is outside 0 to MAX_POST.
    """
    if path is None:
        return {"npostgreensout": 0, "npostgreensparams": 0}
    lines = read_lines(path)
    try:
        tokens(lines, 0, 0, fgets=True)
        nout, nparams = (to_int(tokens(lines, i, 1)[0]) for i in (1, 2))
        if not (0 <= nout <= MAX_POST and 0 <= nparams <= MAX_POST):
            raise ValueError(f"the counts must be between 0 and {MAX_POST}")
        for i in range(nparams):
            to_float(tokens(lines, 3 + i, 1)[0])
    except ValueError as err:
        raise ValueError(f"{path}: malformed PostGreensParams file: {err}") from err
    return {"npostgreensout": nout, "npostgreensparams": nparams}
