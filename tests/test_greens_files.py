"""Tests of the file readers and value checkers of the greens package (greens.files, and the readers of
greens.model) one guard at a time: every check that protects the solver from a crash or a wrong result has a test
in which it is the layer that decides, so that removing it fails a test. Nothing here runs the solver.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import greens
import netflow
import numpy as np
import pytest
from greens import files, model

simulate = importlib.import_module("greens.simulate")  # `greens.simulate` is the function of that name

CONTOUR = "0. 0. 50. 1\n200. 0. 50. 2\n0. 200. 50. 2\n0. 2. 35\n"
VARY = (
    "VaryParams\nAllowable parameters\nline\n3 number of parameters\nq0fac - param1\ntissparam[2][1] - param2\n"
    "p50 - param3\n2 number of runs\nrun  param1 param2 param3\n1 1.0 10.5 40.2\n2 0.5 11.0 41.0\n"
)
POST = "Parameters needed for postgreens\n2 number of output parameters\n2  number of input parameters\n3.5 a\n4.5 b\n"


def _file(tmp_path: Path, text: str | bytes, name: str = "data.dat") -> Path:
    """Write a data file and return its path."""
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode("latin-1"))
    return path


# --- single tokens ----------------------------------------------------------------------------------


@pytest.mark.parametrize("token", ["0", "-7", "+5", "2147483647", "-2147483647"])
def test_to_int_accepts_plain_decimal_integers(token: str) -> None:
    """Plain decimal integers within 32 bits are read as Python reads them."""
    assert files.to_int(token) == int(token)


@pytest.mark.parametrize("token", ["007", "0x10", "1.0", "1e3", "", "abc", "2147483648", "-2147483648", "99999999999"])
def test_to_int_rejects_what_scanf_reads_differently(token: str) -> None:
    """Leading zeros (octal), hexadecimal, decimals, and values beyond 32 bits are not what upstream's %i reads."""
    with pytest.raises(ValueError, match="plain decimal integer"):
        files.to_int(token)


@pytest.mark.parametrize("token", ["0", "-1.5", ".5", "5.", "1e-3", "+2.5E+2", "3.4e38"])
def test_to_float_accepts_plain_decimal_numbers(token: str) -> None:
    """Plain decimal numbers that fit a float32 are read as Python reads them."""
    assert files.to_float(token) == float(token)


@pytest.mark.parametrize("token", ["nan", "inf", "1_0", "0x1p3", "1.d-4", "1.5abc", "abc1.5", "3.5e38", "1e39", "--1"])
def test_to_float_rejects_what_scanf_reads_differently(token: str) -> None:
    """Non-numbers, Fortran exponents, trailing text and values beyond the float32 range are refused."""
    with pytest.raises(ValueError, match="plain decimal number"):
        files.to_float(token)


# --- lines ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [b"a\x00b\n", b"a\x1ab\n", b"a\nb\x00", b"a\r b\n", b"a\rb", b"\r"])
def test_read_lines_rejects_bytes_stdio_treats_specially(tmp_path: Path, raw: bytes) -> None:
    """NUL, Ctrl-Z (end of file for Windows stdio) and a carriage return that is not part of CR LF are refused."""
    with pytest.raises(ValueError, match="NUL or Ctrl-Z|carriage return"):
        files.read_lines(_file(tmp_path, raw))


def test_read_lines_splits_at_line_feeds_only(tmp_path: Path) -> None:
    """Form feed, vertical tab and 0x85 are not line ends for upstream (Python's splitlines would break there),
    and CR LF counts as one line end."""
    path = _file(tmp_path, b"a\x0cb\x0bc\x85d\r\ne\n")
    assert files.read_lines(path) == ["a\x0cb\x0bc\x85d", "e", ""]


def test_tokens_checks_length_count_and_markers() -> None:
    """tokens returns the first tokens, and rejects a missing line, too few tokens and (for fgets lines) lines
    over 98 characters or with '***'."""
    lines = ["a b c", "x" * 98, "y" * 99, "t *** t", ""]
    assert files.tokens(lines, 0, 2) == ["a", "b"]
    assert files.tokens(lines, 1, 0, fgets=True) == []
    assert files.tokens(lines, 2, 1) == ["y" * 99]  # lines read with scanf have no length limit
    with pytest.raises(ValueError, match="longer than 98"):
        files.tokens(lines, 2, 0, fgets=True)
    with pytest.raises(ValueError, match=r"\*\*\*"):
        files.tokens(lines, 3, 0, fgets=True)
    assert files.tokens(lines, 3, 1) == ["t"]
    with pytest.raises(ValueError, match="needs 4 value"):
        files.tokens(lines, 0, 4)
    with pytest.raises(ValueError, match="ends before line 6"):
        files.tokens(lines, 5, 0)


# --- values written to files ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value", [True, np.True_, "1.5", None, [1.0, 2.0], float("nan"), float("inf"), 1e39, -1e39, 1e-50]
)
def test_real_rejects_what_cannot_be_read_back_as_a_float32(value: object) -> None:
    """Bool, text, arrays, non-finite values, values beyond the float32 range and values that underflow to 0."""
    with pytest.raises(ValueError, match="real number|finite|too small"):
        files.real(value, "x")


def test_real_returns_the_float32_value_and_keeps_exact_zero() -> None:
    """The value upstream will read is what the checks and the later arithmetic see; 0 stays 0."""
    assert files.real(0.1, "x") == float(np.float32(0.1)) != 0.1
    assert files.real(0, "x") == 0.0
    assert files.real(np.float32(3.4e38), "x") == float(np.float32(3.4e38))
    assert files.real(1e-45, "x") > 0


@pytest.mark.parametrize(
    "value",
    [
        np.ma.masked_array([1.0, 2.0], mask=[False, True]),
        ["1", "2"],
        np.array([True, False]),
        [object()],
        [[1.0], [2.0, 3.0]],
    ],
)
def test_float_array_rejects_masked_text_bool_and_ragged_input(value: object) -> None:
    """Masked arrays, numeric strings, booleans and ragged lists are not silently converted."""
    with pytest.raises(ValueError, match="masked|real numbers"):
        files.float_array(value, "x")


def test_float_array_rejects_a_single_value_underflowing_in_an_array() -> None:
    """One nonzero value that becomes 0 in float32 spoils the array."""
    with pytest.raises(ValueError, match="too small"):
        files.float_array([1.0, 1e-50], "x")
    assert files.float_array([1.0, 0.0], "x").tolist() == [1.0, 0.0]


@pytest.mark.parametrize("value", [True, np.True_, 1.5, 2**31, -(2**31), float("nan"), float("inf"), "3", None, [1]])
def test_integer_rejects_bool_fractions_and_values_beyond_32_bits(value: object) -> None:
    """Whole numbers that fit a 32 bit int only."""
    with pytest.raises(ValueError, match="whole number"):
        files.integer(value, "x")


def test_integer_accepts_whole_floats_and_numpy_integers() -> None:
    """3.0 and np.int64(3) are whole numbers; the largest int is accepted."""
    assert files.integer(3.0, "x") == files.integer(np.int64(3), "x") == 3
    assert files.integer(2**31 - 1, "x") == 2**31 - 1


@pytest.mark.parametrize(
    "values",
    [
        [1, 2.5],
        [2**31],
        [-(2**31)],
        [float("nan")],
        ["1"],
        [True, False],
        np.ma.masked_array([1, 2], mask=[0, 1]),
        None,
    ],
)
def test_integers_rejects_fractions_overflow_bool_text_and_masked(values: object) -> None:
    """Arrays of whole numbers within 32 bits only."""
    with pytest.raises(ValueError, match="whole numbers|fit 32 bits|masked"):
        files.integers(values, "x")


def test_integers_returns_int64() -> None:
    """Integral floats are converted; the largest int is accepted."""
    out = files.integers([1.0, 2**31 - 1], "x")
    assert out.dtype == np.int64 and out.tolist() == [1, 2**31 - 1]


@pytest.mark.parametrize("text", ["a" * 99, "a\nb", "a\rb", "a\x00b", "a\x1ab", "a***b", "caf€", 5, None, b"x"])
def test_text_line_rejects_each_unsafe_title(text: object) -> None:
    """A title must be one latin-1 line of at most 98 characters without NUL, Ctrl-Z, CR, LF or '***'."""
    with pytest.raises(ValueError, match="x must"):
        files.text_line(text, "x")


@pytest.mark.parametrize("text", ["a" * 98, "", "retina 50 \xb5m", "tab\there"])
def test_text_line_accepts_latin_1_up_to_98_characters(text: str) -> None:
    """Latin-1 characters beyond ASCII are fine; so is the longest allowed line."""
    assert files.text_line(text, "x") == text


# --- ContourParams.dat ------------------------------------------------------------------------------


def test_read_contour_reads_the_four_integers(tmp_path: Path) -> None:
    """The subdivision, the two point counts and the level count come from the 4th and 3rd tokens."""
    assert files.read_contour(_file(tmp_path, CONTOUR)) == {"slsegdiv": 1, "nsl1": 2, "nsl2": 2, "nlevels": 35}
    path = _file(tmp_path, "0 0 5 3\n9 0 5 4\n0 9 5 7\n0 2 11\n")
    assert files.read_contour(path) == {"slsegdiv": 3, "nsl1": 4, "nsl2": 7, "nlevels": 11}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("0 0 5 101\n9 0 5 4\n0 9 5 7\n0 2 11\n", "between 1 and 100"),
        ("0 0 5 0\n9 0 5 4\n0 9 5 7\n0 2 11\n", "between 1 and 100"),
        ("0 0 5 1\n9 0 5 1\n0 9 5 7\n0 2 11\n", "at least 2 points"),
        ("0 0 5 1\n9 0 5 4\n0 9 5 1\n0 2 11\n", "at least 2 points"),
        ("0 0 5 1\n9 0 5 224\n0 9 5 224\n0 2 11\n", "at most 50000"),
        ("0 0 5 1\n9 0 5 4\n0 9 5 7\n0 2 0\n", "between 1 and 1000"),
        ("0 0 5 1\n9 0 5 4\n0 9 5 7\n0 2 1001\n", "between 1 and 1000"),
        ("0 0 5 1\n0 0 5 4\n0 9 5 7\n0 2 11\n", "edge of length zero"),
        ("0 0 5 1\n9 0 5 4\n0 0 5 7\n0 2 11\n", "edge of length zero"),
        ("1 1 5 1\n1.000000000001 1 5 4\n0 9 5 7\n0 2 11\n", "edge of length zero"),  # equal as float32
        ("0 0 5 1.5\n9 0 5 4\n0 9 5 7\n0 2 11\n", "plain decimal integer"),
        ("0 0 5 01\n9 0 5 4\n0 9 5 7\n0 2 11\n", "plain decimal integer"),
        ("0 0 5\n9 0 5 4\n0 9 5 7\n0 2 11\n", "needs 4 value"),
        ("0 0 5 1\n9 0 5 4\n0 9 5 7\n", "needs 2 value"),
        ("0 0 5 1\n9 0 5 4\n0 9 5 7\n0 abc 11\n", "malformed"),
    ],
)
def test_read_contour_rejects(tmp_path: Path, text: str, message: str) -> None:
    """Each count and corner that upstream would turn into an out-of-bounds index or a degenerate plane."""
    with pytest.raises(ValueError, match=message):
        files.read_contour(_file(tmp_path, text))


def test_read_contour_accepts_the_largest_plane(tmp_path: Path) -> None:
    """50000 points (the limit of upstream's contour buffer) are fine."""
    path = _file(tmp_path, "0 0 5 100\n9 0 5 250\n0 9 5 200\n0 2 1000\n")
    assert files.read_contour(path) == {"slsegdiv": 100, "nsl1": 250, "nsl2": 200, "nlevels": 1000}


# --- VaryParams.dat ---------------------------------------------------------------------------------


def test_read_vary_without_a_file_means_one_run() -> None:
    """No VaryParams.dat: nothing varies and there is one run."""
    assert files.read_vary(None, 2) == {"nvaryparams": 0, "nruns": 1, "vary_ints": [], "vary_values": []}


def test_read_vary_returns_kinds_indices_and_values_in_run_order(tmp_path: Path) -> None:
    """Kind, solute or tissue index and second index per parameter, and the values run by run."""
    got = files.read_vary(_file(tmp_path, VARY), 3)
    assert got["nvaryparams"] == 3 and got["nruns"] == 2
    assert got["vary_ints"] == [1, 0, 0, 5, 2, 1, 6, 0, 0]
    assert got["vary_values"] == [1.0, 10.5, 40.2, 0.5, 11.0, 41.0]


def test_read_vary_with_zero_parameters_is_the_same_as_no_file(tmp_path: Path) -> None:
    """A file that declares no varied parameter makes one plain run, whatever follows."""
    path = _file(tmp_path, "a\nb\nc\n0 number of parameters\n")
    assert files.read_vary(path, 2)["nruns"] == 1


def test_read_vary_takes_the_first_name_in_upstream_order(tmp_path: Path) -> None:
    """A line naming two parameters is the one upstream tests first (q0fac before p50)."""
    text = VARY.replace("q0fac - param1", "q0fac p50 - param1")
    assert files.read_vary(_file(tmp_path, text), 3)["vary_ints"][:3] == [1, 0, 0]


def _vary(**changes: str) -> str:
    """Return the sample VaryParams.dat with each key's text replaced (keys are texts of VARY)."""
    text = VARY
    for old, new in changes.items():
        assert old in text
        text = text.replace(old, new)
    return text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_vary(**{"3 number of parameters": "11 number of parameters"}), "between 0 and 10"),
        (_vary(**{"3 number of parameters": "-1 number of parameters"}), "between 0 and 10"),
        (_vary(**{"2 number of runs": "0 number of runs"}), "between 1 and 1000"),
        (_vary(**{"2 number of runs": "1001 number of runs"}), "between 1 and 1000"),
        (_vary(**{"p50 - param3": "pressure - param3"}), "does not name a parameter"),
        (_vary(**{"p50 - param3": "solutefac[2] - param3"}), "does not exist"),
        (_vary(**{"p50 - param3": "diff[0] - param3"}), "does not exist"),
        (_vary(**{"p50 - param3": "intravascfac[3] - param3"}), "does not exist"),
        (_vary(**{"tissparam[2][1]": "tissparam[4][1]"}), "does not exist"),
        (_vary(**{"tissparam[2][1]": "tissparam[0][1]"}), "does not exist"),
        (_vary(**{"tissparam[2][1]": "tissparam[2][2]"}), "does not exist"),
        (_vary(**{"1 1.0 10.5 40.2": "1 -1.0 10.5 40.2"}), "cannot take"),
        (_vary(**{"1 1.0 10.5 40.2": "1 1.0 0 40.2"}), "cannot take"),  # the Michaelis constant is positive
        (_vary(**{"1 1.0 10.5 40.2": "1 1.0 10.5 0"}), "cannot take"),  # p50 is positive
        (_vary(**{"1 1.0 10.5 40.2": "1 1.0 10.5 abc"}), "plain decimal number"),
        (_vary(**{"1 1.0 10.5 40.2": "1 1.0 10.5 1e39"}), "plain decimal number"),
        (_vary(**{"1 1.0 10.5 40.2": "1.5 1.0 10.5 40.2"}), "plain decimal integer"),
        (_vary(**{"2 0.5 11.0 41.0\n": ""}), "needs 4 value"),
        (_vary(**{"1 1.0 10.5 40.2": "1 1.0 10.5"}), "needs 4 value"),
        (_vary(**{"VaryParams\n": "V" * 99 + "\n"}), "longer than 98"),
        (_vary(**{"Allowable parameters\n": "A" * 99 + "\n"}), "longer than 98"),
        (_vary(**{"q0fac - param1": "q0fac " + "x" * 99}), "longer than 98"),
        (_vary(**{"run  param1 param2 param3": "r" * 99}), "longer than 98"),
        (_vary(**{"line\n": "a ***\n"}), r"\*\*\*"),
    ],
)
def test_read_vary_rejects(tmp_path: Path, text: str, message: str) -> None:
    """Each count, name, index, value and text line that upstream would misread or index out of bounds with."""
    with pytest.raises(ValueError, match=message):
        files.read_vary(_file(tmp_path, text), 3)


def test_read_vary_accepts_the_limits(tmp_path: Path) -> None:
    """Ten parameters and a thousand runs are fine; so are zero values of the factors and the maximum consumption."""
    names = "".join("q0fac - p\n" if i == 0 else "solutefac[1] - p\n" for i in range(10))
    rows = "".join(f"{i + 1} 1.0" + " 0.0" * 9 + "\n" for i in range(1000))
    got = files.read_vary(_file(tmp_path, f"a\nb\nc\n10 n\n{names}1000 runs\nh\n{rows}"), 3)
    assert got["nvaryparams"] == 10 and got["nruns"] == 1000 and len(got["vary_values"]) == 10_000
    ok = _vary(**{"tissparam[2][1]": "tissparam[1][1]", "1 1.0 10.5 40.2": "1 1.0 0 40.2"})
    assert files.read_vary(_file(tmp_path, ok, "v2.dat"), 3)["vary_ints"][3:6] == [5, 1, 1]


# --- PostGreensParams.dat ---------------------------------------------------------------------------


def test_read_post_reads_the_counts(tmp_path: Path) -> None:
    """Number of outputs and of input values; no file means none of either."""
    assert files.read_post(_file(tmp_path, POST)) == {"npostgreensout": 2, "npostgreensparams": 2}
    assert files.read_post(None) == {"npostgreensout": 0, "npostgreensparams": 0}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("t\n-1 n\n0 n\n", "between 0 and 1000"),
        ("t\n1001 n\n0 n\n", "between 0 and 1000"),
        ("t\n1 n\n-1 n\n", "between 0 and 1000"),
        ("t\n1 n\n1001 n\n", "between 0 and 1000"),
        ("t\n1.5 n\n0 n\n", "plain decimal integer"),
        ("t\n1 n\n2 n\n3.5 a\n", "needs 1 value"),
        ("t\n1 n\n1 n\nabc\n", "plain decimal number"),
        ("T" * 99 + "\n1 n\n0 n\n", "longer than 98"),
        ("t ***\n1 n\n0 n\n", r"\*\*\*"),
    ],
)
def test_read_post_rejects(tmp_path: Path, text: str, message: str) -> None:
    """Counts outside 0 to 1000 and malformed lines."""
    with pytest.raises(ValueError, match=message):
        files.read_post(_file(tmp_path, text))


def test_read_post_accepts_the_limits(tmp_path: Path) -> None:
    """A thousand outputs and inputs are fine."""
    rows = "".join("1.5 a\n" for _ in range(1000))
    assert files.read_post(_file(tmp_path, f"t\n1000 o\n1000 i\n{rows}")) == {
        "npostgreensout": 1000,
        "npostgreensparams": 1000,
    }


# --- SoluteParams.dat and IntravascRes.dat ----------------------------------------------------------


def _solute_file(tmp_path: Path, edit=lambda s: s) -> Path:
    """Write the default SoluteParams.dat after applying an edit to its text."""
    path = tmp_path / "SoluteParams.dat"
    greens.SoluteParams().to_file(path)
    path.write_text(edit(path.read_text()), encoding="latin-1")
    return path


def _set_line(text: str, index: int, new: str) -> str:
    """Return the text with line `index` (0-based) replaced."""
    lines = text.split("\n")
    lines[index] = new
    return "\n".join(lines)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: s.replace("1 1 3 0\t", "1 1 3 -1\t"), "useGPU"),
        (lambda s: s.replace("1 1 3 0\t", "1 1 3 x\t"), "plain decimal integer"),
        (lambda s: s.replace("2 20 50\t", "2 20 10001\t"), "between 1 and 10000"),
        (lambda s: s.replace("2 20 50\t", "0 20 50\t"), "between 1 and 10000"),
        (lambda s: s.replace("2 20 50\t", "2 2147483647 50\t"), "between 1 and 10000"),
        (lambda s: _set_line(s, 4, "-5.0\tlowflowcrit"), "must not be negative"),
        (lambda s: _set_line(s, 15, "-0.1\ttissparam[1][1]"), "must not be negative"),
        (lambda s: s.replace("Solute parameters", "S" * 99), "longer than 98"),
        (lambda s: s.replace("Solute 1 - oxygen", "S" * 99), "longer than 98"),
        (lambda s: s.replace("Solute parameters", "title ***"), r"\*\*\*"),
        (lambda s: s.replace("40.2", "40.2abc"), "plain decimal number"),
    ],
)
def test_solute_params_file_rejects(tmp_path: Path, edit, message: str) -> None:
    """Each field of SoluteParams.dat is checked where the file is read."""
    with pytest.raises(ValueError, match=message):
        greens.SoluteParams.from_file(_solute_file(tmp_path, edit))


def test_solute_params_file_reads_every_line_from_its_own_line(tmp_path: Path) -> None:
    """g0 and g0fac are the two lines after the tissue parameters, pref and diff come before them."""
    path = _solute_file(tmp_path, lambda s: s.replace("10.0\tg0", "12.5\tg0"))
    params = greens.SoluteParams.from_file(path)
    assert (params.g0, params.g0fac, params.pref, params.diff) == (12.5, 1.0, 100.0, float(np.float32(9.3749e-10)))


def test_solute_params_validate_rejects_negative_lowflowcrit_and_consumption() -> None:
    """lowflowcrit and the maximum consumption rate (tissparam[0]) may be zero, not negative."""
    greens.SoluteParams(lowflowcrit=0.0, tissparam=(0.0, 10.5)).validate()
    with pytest.raises(ValueError, match="must not be negative"):
        greens.SoluteParams(lowflowcrit=-1.0).validate()
    with pytest.raises(ValueError, match="must not be negative"):
        greens.SoluteParams(tissparam=(-0.1, 10.5)).validate()


@pytest.mark.parametrize("field", ["nmaxvessel", "nmaxtissue", "nmax"])
@pytest.mark.parametrize("value", [0, 10_001, 2**31 - 1])
def test_solute_params_validate_bounds_every_iteration_limit(field: str, value: int) -> None:
    """A limit of 0 is nonsense and one of 2**31 - 1 would never end (and fill the log), for each of the three."""
    with pytest.raises(ValueError, match="between 1 and 10000"):
        greens.SoluteParams(**{field: value}).validate()
    greens.SoluteParams(**{field: 10_000}).validate()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: "21" + s[s.index(" ") :], "between 0 and 20"),
        (lambda s: "-1" + s[s.index(" ") :], "between 0 and 20"),
        (lambda s: "R" * 99 + "\n" + s.split("\n", 1)[1], "plain decimal integer|longer than 98"),
        (lambda s: s.replace("D (um)", "D" * 99, 1), "longer than 98"),
        (lambda s: s.replace("D (um)", "D ***", 1), r"\*\*\*"),
        (lambda s: s.replace("4.0 2.45", "4.0 2.45x"), "plain decimal number"),
    ],
)
def test_resistance_file_rejects(tmp_path: Path, edit, message: str) -> None:
    """Point count, header line and table values of IntravascRes.dat are checked where the file is read."""
    path = tmp_path / "IntravascRes.dat"
    greens.Resistance().to_file(path)
    text = path.read_text()
    assert "D (um)" in text and "4.0 2.45" in text
    path.write_text(edit(text))
    with pytest.raises(ValueError, match=message):
        greens.Resistance.from_file(path)


def test_resistance_file_first_line_is_an_fgets_line(tmp_path: Path) -> None:
    """The first line (count and comment) must fit upstream's fgets buffer."""
    path = _file(tmp_path, "2 " + "x" * 98 + "\nD K\n4 2.4\n5 2.0\n")
    with pytest.raises(ValueError, match="longer than 98"):
        greens.Resistance.from_file(path)


@pytest.mark.parametrize(
    "table",
    [
        greens.Resistance((1e-50, 2e-50), (1.0, 2.0)),
        greens.Resistance((5.0, 5.0000000001), (1.0, 2.0)),
        greens.Resistance((5.0, 10.0), (1e-50, 1.0)),
    ],
)
def test_resistance_validates_the_float32_values_upstream_will_read(table: greens.Resistance) -> None:
    """Values that underflow to 0 or tables that stop increasing after rounding to float32 are refused."""
    with pytest.raises(ValueError):
        table.validate()


def test_resistance_file_has_zero_points_when_declared(tmp_path: Path) -> None:
    """A table with no point means no intravascular resistance."""
    assert greens.Resistance.from_file(_file(tmp_path, "0 Solute 1\n")).diameter == ()


def test_resistance_and_params_files_hold_float32_text(tmp_path: Path) -> None:
    """Upstream reads float32; the files hold exactly the value it will read, not the double that rounds to it."""
    greens.Resistance().to_file(tmp_path / "r.dat")
    greens.SoluteParams().to_file(tmp_path / "s.dat")
    assert f"{float(np.float32(2.45))!r}" in (tmp_path / "r.dat").read_text()
    assert f"{float(np.float32(9.3749e-10))!r}" in (tmp_path / "s.dat").read_text()


# --- Network.dat ------------------------------------------------------------------------------------


def _network() -> tuple[netflow.Network, np.ndarray]:
    """Return a small valid network and its boundary PO2 (the network of test_greens.py)."""
    net = netflow.Network(
        title="small test network",
        box=(200.0, 200.0, 100.0),
        grid=(8, 8, 4),
        lb=30.0,
        maxl=40.0,
        nodsegm=3,
        segname=np.arange(1, 7),
        segtyp=np.full(6, 5),
        segnodname=np.array([[1, 2], [2, 3], [2, 4], [3, 5], [4, 5], [5, 6]]),
        diam=np.full(6, 8.0),
        q=np.array([1.0, 0.5, 0.5, 0.5, 0.5, 1.0]),
        hd=np.full(6, 0.4),
        nodname=np.arange(1, 7),
        cnode=np.array(
            [[10, 100, 50], [60, 100, 50], [100, 70, 50], [100, 130, 50], [140, 100, 50], [190, 100, 50]], float
        ),
        bcnodname=np.array([1, 6]),
        bctyp=np.array([5, 5]),
        bcprfl=np.array([1.0, 1.0]),
        bchd=np.array([0.4, 0.4]),
    )
    return net, np.array([60.0, 0.0])


def _network_text(tmp_path: Path) -> str:
    """Write the sample Network.dat and return its text."""
    path = tmp_path / "Network.dat"
    greens.write_network(path, *_network())
    return path.read_text()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("small test network", "n" * 99, "longer than 98"),
        ("small test network", "n ***", r"\*\*\*"),
        ("SegName Type StartNode EndNode Diam Flow[nl/min] Hd", "h" * 99, "longer than 98"),
        ("Name x y z", "h" * 99, "longer than 98"),
        ("Node Bctype Press/Flow HD PO2", "h" * 99, "longer than 98"),
        ("200.0 200.0 100.0 box", "200.0 200.0 1e39 box", "plain decimal number"),
        ("8 8 4 number", "8 8 4.5 number", "plain decimal integer"),
        ("3\tmaximum", "3.0\tmaximum", "plain decimal integer"),
    ],
)
def test_read_network_rejects(tmp_path: Path, old: str, new: str, message: str) -> None:
    """Each count, title, header line and number of Network.dat is checked where the file is read."""
    text = _network_text(tmp_path)
    if old not in text:
        pytest.skip(f"{old!r} is not in the file")
    (tmp_path / "Network.dat").write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=message):
        model.read_network(tmp_path / "Network.dat")


@pytest.mark.parametrize("empty", ["segments", "nodes", "boundary"])
def test_read_network_rejects_a_file_without_segments_nodes_or_boundary_nodes(tmp_path: Path, empty: str) -> None:
    """Upstream allocates arrays from these counts; zero of any of them is refused before it runs."""
    segs = "" if empty == "segments" else "1 5 1 2 8.0 1.0 0.4\n"
    nodes = "" if empty == "nodes" else "1 0 0 0\n2 9 9 9\n"
    bcs = "" if empty == "boundary" else "1 5 1.0 0.4 60.0\n"
    text = (
        f"t\n200 200 100 box\n8 8 4 n\n30 lb\n40 maxl\n3 nodsegm\n{len(segs.splitlines())} nseg\nhdr\n{segs}"
        f"{len(nodes.splitlines())} nnod\nhdr\n{nodes}{len(bcs.splitlines())} nbc\nhdr\n{bcs}"
    )
    with pytest.raises(ValueError, match="at least one segment, node and boundary node"):
        model.read_network(_file(tmp_path, text))


def test_write_network_writes_float32_text_and_a_title_line(tmp_path: Path) -> None:
    """Values are written as the float32 upstream reads (0.1 is 0.10000000149011612) and the title comes first."""
    net, po2 = _network()
    net.lb = 0.1
    greens.write_network(tmp_path / "n.dat", net, po2)
    lines = (tmp_path / "n.dat").read_text().splitlines()
    assert lines[0] == "small test network" and lines[3].startswith("0.10000000149011612")


@pytest.mark.parametrize("po2", [[60.0, np.nan], [60.0, 1e39], [60.0], [[60.0, 0.0]], ["1", "2"], [True, False]])
def test_write_network_rejects_unusable_boundary_po2(tmp_path: Path, po2: object) -> None:
    """The PO2 per boundary node must be finite, fit a float32, have the right length and be numbers."""
    with pytest.raises(ValueError):
        greens.write_network(tmp_path / "n.dat", _network()[0], po2)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("q", [1.0, 0.5, 0.5, 0.5, 0.5, 1e39], "float32"),
        ("diam", [8, 8, 8, 8, 8, 1e-50], "too small"),
        ("q", np.ma.masked_array(np.ones(6), mask=[1, 0, 0, 0, 0, 0]), "masked"),
        ("cnode", [["1", "2", "3"]] * 6, "real numbers"),
        ("box", np.array([200.0, 200.0]), "3 entries"),
        ("grid", (8, 8), "3 entries"),
        ("diam", np.full((6, 1), 8.0), "shape"),
        ("segname", np.ones((6, 1), int), "one dimensional"),
        ("title", "t" * 99, "98"),
        ("title", "a\nb", "98"),
        ("lb", True, "real number"),
        ("nodsegm", 2.5, "whole number"),
        ("grid", (8, 8, 2**31), "32 bits"),
    ],
)
def test_network_arrays_rejects(field: str, value: object, message: str) -> None:
    """Every field of a network is checked for type, range and shape before a file is written."""
    net, _ = _network()
    setattr(net, field, value)
    with pytest.raises(ValueError, match=message):
        model.network_arrays(net)


# --- what the extension must find again -------------------------------------------------------------


def test_expected_lists_everything_the_extension_checks() -> None:
    """simulate() hands the extension every integer that sizes an array or bounds a loop, and the variation tables."""
    net, _ = _network()
    arrays = model.network_arrays(net)
    got = simulate._expected(
        arrays,
        greens.SoluteParams(),
        16,
        0,
        {"slsegdiv": 1, "nsl1": 2, "nsl2": 2, "nlevels": 35},
        files.read_vary(None, 0),
        files.read_post(None),
    )
    assert {
        "nsp", "ntissparams", "mxx", "myy", "mzz", "nseg", "nnod", "nnodbc", "nodsegm", "nmaxvessel", "nmaxtissue",
        "nmax", "g0method", "linmethod", "useGPU", "nresis", "permsolute", "diffsolute", "oxygen", "slsegdiv",
        "nsl1", "nsl2", "nvaryparams", "nruns", "vary_ints", "vary_values", "npostgreensout", "npostgreensparams",
    } <= set(got)  # fmt: skip
    assert (got["mxx"], got["myy"], got["mzz"], got["nseg"], got["nnod"], got["nnodbc"], got["nresis"]) == (
        8,
        8,
        4,
        6,
        6,
        2,
        16,
    )
