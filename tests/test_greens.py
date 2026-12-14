"""Tests for the greens package: byte parity of run_main with the original GreensV4_GPU program, agreement
of simulate() with run_main(), file round trips, input validation, error handling, state isolation between runs,
the concurrency guard, physical consistency (mass balance, tissue domain, distances) and, when a CUDA device is
present, agreement of the GPU path with the CPU path.
"""

from __future__ import annotations

import _thread
import contextlib
import dataclasses
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import greens
import netflow
import numpy as np
import pytest
from greens import _greens

UPSTREAM = Path(__file__).resolve().parents[1] / "GreensV4_GPU"
STUBS = Path(__file__).resolve().parents[1] / "greens_py" / "src" / "cpp" / "gpu_stubs.cpp"
CONTOUR = "0. 0. 50. 1\n200. 0. 50. 2\n0. 200. 50. 2\n0. 2. 35\n"
PARITY_FILES = [
    "summary.out",
    "GreensRes001.out",
    "VesselLevels001.out",
    "VesselSources001.out",
    "TissueLevels001.out",
    "TissueSources001.out",
    "Histogram001.out",
    "NetNodesSegs.ps",
    "NetNodesOxygen001.ps",
    "Contour001.ps",
    "greens000.exelem",
    "greens000.exnode",
    "greens001.exelem",
    "greens001.exnode",
]
needs_gpu = pytest.mark.skipif(not greens.has_gpu(), reason="no CUDA device or no CUDA build")


def _network(grid: tuple[int, int, int] = (8, 8, 4), lb: float = 30.0) -> tuple[netflow.Network, np.ndarray]:
    """Build a small network: one inflow vessel that splits in two, which merge again into one outflow vessel.

    Args:
        grid: Number of tissue points in x, y, z.
        lb: Outer bound distance (um).

    Returns:
        The network (diameter 8 um, hematocrit 0.4, flows consistent at every node) and the boundary PO2.
    """
    net = netflow.Network(
        title="small test network",
        box=(200.0, 200.0, 100.0),
        grid=grid,
        lb=lb,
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


def _write_case(
    directory: Path,
    network: netflow.Network,
    po2: np.ndarray,
    params: greens.SoluteParams | None = None,
    device: str = "cpu",
) -> Path:
    """Write the input files of a run_main directory.

    Args:
        directory: Directory to create or fill.
        network: The network.
        po2: Boundary PO2.
        params: Solute parameters, default SoluteParams().
        device: Device written to SoluteParams.dat.

    Returns:
        The directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    greens.write_network(directory / "Network.dat", network, po2)
    (params or greens.SoluteParams()).to_file(directory / "SoluteParams.dat", device=device)
    greens.Resistance().to_file(directory / "IntravascRes.dat")
    (directory / "ContourParams.dat").write_text(CONTOUR)
    return directory


def _same(left: greens.OxygenResult, right: greens.OxygenResult) -> bool:
    """Tell whether two results hold identical numbers (NaN equals NaN) and flags."""
    for field in dataclasses.fields(left):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if field.name in ("log",):
            continue
        if isinstance(a, np.ndarray):
            if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                return False
        elif a != b:
            return False
    return True


def _run_original(exe: Path, case: Path, timeout: int = 600, env: dict | None = None) -> str:
    """Run an executable built from upstream's own files in a case folder.

    The Windows branch of upstream main() does not create Current/; its Linux branch needs BCparams.dat (which the
    solver never reads) to exist, and the copy is removed again so that Current/ holds what run_main writes.

    Args:
        exe: The executable.
        case: Folder holding the input files (also the working directory).
        timeout: Seconds to wait.
        env: Environment of the process, or None for the current one.

    Returns:
        What the program printed (its warnings are printed, not written to GreensLog.txt).
    """
    (case / "Current").mkdir(exist_ok=True)
    if sys.platform == "linux":
        (case / "BCparams.dat").touch()
    done = subprocess.run([str(exe)], cwd=case, check=True, timeout=timeout, capture_output=True, env=env)
    (case / "Current" / "BCparams.dat").unlink(missing_ok=True)
    return done.stdout.decode(errors="replace")


@pytest.fixture(scope="module")
def reference_exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the unmodified upstream program (GPU routines stubbed out) with the compiler of the extension.

    Args:
        tmp_path_factory: pytest factory for temporary directories.

    Returns:
        Path of the executable.
    """
    if sys.platform not in ("win32", "linux"):
        pytest.skip("upstream main.cpp has copy code for Windows and Linux only")
    root = tmp_path_factory.mktemp("greens_ref_build")
    exe = root / "greens_ref.exe"
    sources = [
        str(p)
        for p in sorted(UPSTREAM.glob("*.cpp"))
        if not p.stem.startswith(("tissueGPU", "bicgstabBLAS")) and p.stem != "testconvect"
    ] + [str(STUBS)]
    if _greens.compiler == "gnu":
        compiler = shutil.which("g++")
        if compiler is None:
            pytest.skip("g++ is not on PATH")
        # upstream's Linux branch: <experimental/filesystem>
        link = ["-static"] if sys.platform == "win32" else ["-lstdc++fs"]
        command = [compiler, "-O2", "-w", "-std=c++17", "-o", str(exe), f"-I{UPSTREAM}", *sources, *link]
        subprocess.run(command, check=True, timeout=900)
    else:
        vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
        if not vswhere.exists():
            pytest.skip("vswhere.exe not found, so MSVC cannot be located")
        install = subprocess.run(
            [str(vswhere), "-latest", "-property", "installationPath"], capture_output=True, text=True, check=True
        ).stdout.strip()
        vcvars = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        flags = f'/nologo /O2 /Ob2 /DNDEBUG /EHsc /MD /std:c++17 /W0 /I"{UPSTREAM}" /Fe:"{exe}"'
        script = root / "build.bat"
        sources_text = " ".join(f'"{s}"' for s in sources)
        script.write_text(f'call "{vcvars}" >nul\r\ncl {flags} {sources_text}\r\n')
        done = subprocess.run(
            ["cmd", "/c", str(script)], timeout=900, capture_output=True, text=True, cwd=root, check=False
        )
        assert done.returncode == 0, done.stdout + done.stderr
    return exe


@pytest.fixture(scope="module")
def parity(reference_exe: Path, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the original program and run_main on separate copies of the same small case.

    Args:
        reference_exe: The reference executable.
        tmp_path_factory: pytest factory for temporary directories.

    Returns:
        Dict with the directories "ref" and "py", the OxygenResult "result" of run_main and the case.
    """
    root = tmp_path_factory.mktemp("greens_parity")
    net, po2 = _network()
    ref = _write_case(root / "ref", net, po2)
    (ref / "tissrate.cpp.dat").write_text((UPSTREAM / "tissrate.cpp.dat").read_text())
    _run_original(reference_exe, ref)
    py = _write_case(root / "py", net, po2)
    (py / "tissrate.cpp.dat").write_text((UPSTREAM / "tissrate.cpp.dat").read_text())
    return {"ref": ref, "py": py, "result": greens.run_main(py, device="cpu", echo=False), "case": (net, po2)}


# --- parity with the original program ---------------------------------------------------------------


@pytest.mark.parametrize("name", PARITY_FILES)
def test_run_main_output_is_byte_identical_to_original(parity: dict, name: str) -> None:
    """run_main writes exactly the bytes the original executable writes (same compiler)."""
    expected = (parity["ref"] / "Current" / name).read_bytes()
    assert len(expected) > 0
    assert (parity["py"] / "Current" / name).read_bytes() == expected


def test_run_main_log_file_matches_original_except_timing(parity: dict) -> None:
    """GreensLog.txt is identical once the measured durations are removed."""

    def strip(case: Path) -> str:
        """Return the log text without the measured durations."""
        return re.sub(r"[\d.]+ seconds", "", (case / "Current" / "GreensLog.txt").read_text())

    assert strip(parity["py"]) == strip(parity["ref"])


def test_run_main_copies_inputs_to_current(parity: dict) -> None:
    """The input files are copied to Current/ like upstream main() does."""
    for name in ("SoluteParams.dat", "IntravascRes.dat", "ContourParams.dat", "Network.dat", "tissrate.cpp.dat"):
        assert (parity["py"] / "Current" / name).read_bytes() == (parity["py"] / name).read_bytes()


def test_simulate_reproduces_run_main(parity: dict) -> None:
    """simulate() on the same inputs gives bit-identical numbers to run_main()."""
    net, po2 = parity["case"]
    assert _same(greens.simulate(net, po2), parity["result"])


def test_result_matches_written_files(parity: dict) -> None:
    """The arrays of the result agree with TissueLevels/VesselLevels written by the same run (six decimals)."""
    result = parity["result"]
    tissue = np.loadtxt(parity["py"] / "Current" / "TissueLevels001.out", skiprows=11)
    vessel = np.loadtxt(parity["py"] / "Current" / "VesselLevels001.out", skiprows=11)
    assert np.allclose(tissue, result.pt, atol=1e-6, rtol=0)
    assert np.allclose(vessel, result.pv, atol=1e-6, rtol=0)
    sources = np.loadtxt(parity["py"] / "Current" / "VesselSources001.out", skiprows=2)
    assert np.allclose(sources, result.qv, atol=1e-6, rtol=0)


# --- file formats -----------------------------------------------------------------------------------


def test_defaults_equal_the_shipped_files() -> None:
    """SoluteParams() and Resistance() equal the files shipped with GreensV4_GPU."""
    assert greens.SoluteParams.from_file(UPSTREAM / "SoluteParams.dat") == greens.SoluteParams()
    assert greens.Resistance.from_file(UPSTREAM / "IntravascRes.dat") == greens.Resistance()


def _as_float32(obj: object) -> object:
    """Return a copy of a dataclass with every float (also inside tuples) rounded to float32, which is what the
    files hold and upstream reads."""

    def round32(value):
        if isinstance(value, tuple):
            return tuple(round32(v) for v in value)
        return float(np.float32(value)) if isinstance(value, float) else value

    return dataclasses.replace(obj, **{f.name: round32(getattr(obj, f.name)) for f in dataclasses.fields(obj)})


def test_params_file_round_trip(tmp_path: Path) -> None:
    """to_file then from_file returns the same parameters (as float32 numbers, the precision of the files), with
    the device number written to the file."""
    params = dataclasses.replace(greens.SoluteParams(), linmethod=2, nmax=7, p50=33.3, tissparam=(0.002, 9.0))
    params.to_file(tmp_path / "SoluteParams.dat", device="gpu")
    assert greens.SoluteParams.from_file(tmp_path / "SoluteParams.dat") == _as_float32(params)
    assert (tmp_path / "SoluteParams.dat").read_text().splitlines()[1].split()[3] == "1"


def test_resistance_file_round_trip(tmp_path: Path) -> None:
    """to_file then from_file returns the same table (as float32 numbers), including the empty one."""
    for table in (greens.Resistance(), greens.Resistance((5.0, 10.0), (2.0, 1.0)), greens.Resistance((), ())):
        table.to_file(tmp_path / "IntravascRes.dat")
        assert greens.Resistance.from_file(tmp_path / "IntravascRes.dat") == _as_float32(table)


def test_network_file_round_trip_keeps_float32_values(tmp_path: Path) -> None:
    """write_network keeps float32 values exactly and read_network returns them with the PO2 column."""
    net, po2 = _network()
    net.q = np.float32(np.array([0.123456789, 0.5, 0.5, 0.5, 0.5, 1e-5 + 0.123456789]))
    greens.write_network(tmp_path / "Network.dat", net, po2)
    back, back_po2 = greens.read_network(tmp_path / "Network.dat")
    assert np.array_equal(np.float32(back.q), np.float32(net.q))
    assert np.array_equal(back_po2, po2)
    assert back.grid == net.grid and back.nodsegm == net.nodsegm


def test_read_shipped_network() -> None:
    """The shipped network.dat reads with 38 boundary PO2 values of 50 mmHg."""
    net, po2 = greens.read_network(UPSTREAM / "network.dat")
    assert len(net.segname) == 4908 and net.grid == (32, 32, 32)
    assert po2.shape == (len(net.bcnodname),) and (po2 == 50.0).all()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: s.replace("1 1 1\t", "1 0 1\t"), "one oxygen solute"),
        (lambda s: s.replace("1 3\tnumber", "2 3\tnumber"), "one oxygen solute"),
        (lambda s: s.replace("1 1 3 0", "1 3 3 0"), "g0method"),
        (lambda s: s.replace("40.2", "-1"), "p50"),
        (lambda s: s.replace("1 1 3 0", "1 1 3 -1"), "useGPU must not be negative"),
    ],
)
def test_params_file_rejects_invalid_content(tmp_path: Path, edit, message: str) -> None:
    """from_file rejects configurations the compiled-in tissrate cannot handle and invalid values."""
    path = tmp_path / "SoluteParams.dat"
    greens.SoluteParams().to_file(path)
    path.write_text(edit(path.read_text()))
    with pytest.raises(ValueError, match=message):
        greens.SoluteParams.from_file(path)


def test_files_hold_the_float32_text_of_float64_values(tmp_path: Path) -> None:
    """Values are written as the exact text of the float32 that upstream reads (0.1 + 0.2 as 0.30000001192092896,
    not as 0.30000000000000004), in the SoluteParams and Network files."""
    value = 0.1 + 0.2
    exact = repr(float(np.float32(value)))
    greens.SoluteParams(p50=value).to_file(tmp_path / "SoluteParams.dat")
    assert f"\n{exact}\tP50" in (tmp_path / "SoluteParams.dat").read_text()
    net, po2 = _network()
    greens.write_network(tmp_path / "Network.dat", dataclasses.replace(net, lb=value), po2)
    text = (tmp_path / "Network.dat").read_text()
    assert exact in text.split() and "0.30000000000000004" not in text


def test_params_file_rejects_truncation(tmp_path: Path) -> None:
    """A truncated SoluteParams.dat raises ValueError instead of being read as zeros."""
    path = tmp_path / "SoluteParams.dat"
    path.write_text("title\n1 1 3 0\n2 20 50\n")
    with pytest.raises(ValueError, match="malformed"):
        greens.SoluteParams.from_file(path)


@pytest.mark.parametrize(
    "table",
    [
        greens.Resistance(tuple(range(1, 22)), tuple([1.0] * 21)),
        greens.Resistance((5.0, 5.0), (1.0, 1.0)),
        greens.Resistance((10.0, 5.0), (1.0, 1.0)),
        greens.Resistance((5.0, 10.0), (1.0,)),
        greens.Resistance((5.0, 10.0), (1.0, -1.0)),
    ],
)
def test_resistance_rejects_invalid_tables(table: greens.Resistance, tmp_path: Path) -> None:
    """More than 20 points (upstream's fixed size), unordered or negative values are rejected."""
    with pytest.raises(ValueError):
        table.to_file(tmp_path / "IntravascRes.dat")
    with pytest.raises(ValueError):
        greens.simulate(*_network(), resistance=table)


def test_resistance_file_with_too_many_points_is_rejected_before_upstream_reads_it(tmp_path: Path) -> None:
    """run_main refuses a 21 point IntravascRes.dat instead of letting upstream overrun its arrays."""
    case = _write_case(tmp_path, *_network())
    rows = "\n".join(f"{d} 1.0" for d in range(1, 22))
    (case / "IntravascRes.dat").write_text(f"21 Solute 1\nD K\n{rows}\n")
    with pytest.raises(ValueError, match="at most 20|between 0 and 20"):
        greens.run_main(case, echo=False)
    assert not (case / "Current").exists()


# --- computation ------------------------------------------------------------------------------------


def test_result_shapes_and_units() -> None:
    """Arrays have the documented shapes and plausible physical values."""
    net, po2 = _network()
    r = greens.simulate(net, po2)
    nnt, nnv = len(r.pt), len(r.pv)
    assert r.po2.shape == (8, 8, 4) and r.nbou.shape == (8, 8, 4)
    assert r.tisspoints.shape == (nnt, 3) and r.qt.shape == (nnt,) and r.dtmin.shape == (nnt,)
    assert r.ax.shape == (nnv, 3) and r.mainseg.shape == (nnv,) and nnv == 12
    assert r.pvseg.shape == (6,) and r.lseg.shape == (6,)
    assert np.allclose(r.axt, (np.arange(8) + 0.5) * 25.0) and np.allclose(r.azt, (np.arange(4) + 0.5) * 25.0)
    assert 0 < r.pmeant < 60 and (r.pt > 0).all() and (r.qt < 0).all()
    assert r.pvseg[0] > r.pvseg[5] and (r.pevseg <= r.pvseg + 1e-3).all()
    assert r.converged and 1 <= r.iterations < 50
    assert r.vol == pytest.approx(200 * 200 * 100 / 256)


def test_nan_mask_matches_tissue_domain() -> None:
    """po2 is finite exactly on the tissue points; every grid point near a vessel is inside the domain."""
    net, po2 = _network(grid=(10, 10, 5), lb=20.0)
    r = greens.simulate(net, po2)
    assert np.array_equal(np.isfinite(r.po2), r.nbou >= 0)
    assert np.isfinite(r.po2).sum() == len(r.pt) == (r.nbou >= 0).sum()
    ix, iy, iz = r.tisspoints.T
    assert np.array_equal(r.nbou[ix, iy, iz], np.arange(len(r.pt)))
    assert np.array_equal(r.po2[ix, iy, iz], r.pt)
    starts = net.cnode[net.segnodname[:, 0] - 1]
    ends = net.cnode[net.segnodname[:, 1] - 1]
    gx, gy, gz = np.meshgrid(r.axt, r.ayt, r.azt, indexing="ij")
    grid = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    along = ends - starts
    length = np.linalg.norm(along, axis=1)
    t = np.clip(((grid[:, None] - starts) * along).sum(-1) / length**2, 0, 1)
    nearest = np.linalg.norm(grid[:, None] - (starts + t[..., None] * along), axis=-1) - net.diam / 2
    distance = np.maximum(nearest.min(axis=1), 0).reshape(r.nbou.shape)
    assert (r.nbou[distance < 20.0 - 1e-3] >= 0).all()
    assert np.allclose(r.dtmin, distance[ix, iy, iz], atol=2e-4)


def test_mass_balance() -> None:
    """The vessel sources add up to minus the tissue sources, and to the per-segment sums."""
    r = greens.simulate(*_network())
    assert r.qtsum == pytest.approx(r.qt.sum(), rel=1e-4)
    assert r.qvsum == pytest.approx(r.qv.sum(), rel=1e-4)
    assert r.qvsum == pytest.approx(-r.qtsum, rel=2e-3)
    assert np.nansum(r.qvseg) == pytest.approx(r.qv.sum(), rel=1e-4)
    assert r.pmeant == pytest.approx(r.pt.mean(), rel=1e-5)


def test_convergence_flag_and_iteration_limit() -> None:
    """converged is False with a warning when the iteration limit is hit, True otherwise."""
    net, po2 = _network()
    limited = greens.simulate(net, po2, greens.SoluteParams(nmax=1))
    assert not limited.converged and limited.iterations == 1
    assert any("not converged" in w for w in limited.warnings)
    full = greens.simulate(net, po2)
    assert full.converged and full.iterations > 1


def test_flow_scale_and_boundary_po2_matter() -> None:
    """Higher inflow PO2 gives higher tissue PO2; q0fac scales the delivery."""
    net, _ = _network()
    low, high = (greens.simulate(net, [p, 0.0]).pmeant for p in (40.0, 80.0))
    assert high > low
    slow = greens.simulate(net, [60.0, 0.0], greens.SoluteParams(q0fac=0.5)).pmeant
    assert slow < greens.simulate(net, [60.0, 0.0]).pmeant


def test_converged_run_that_does_not_balance_raises() -> None:
    """A run that reports convergence while the vessels supply far less than the tissue consumes is refused."""
    net, po2 = _network()
    with pytest.raises(RuntimeError, match="reports convergence"):
        greens.simulate(dataclasses.replace(net, q=np.array([0.0, 0.5, 0.5, 0.5, 0.5, 1.0])), po2)


def test_nonfinite_result_raises() -> None:
    """When every segment counts as low-flow upstream returns NaN; that is an error, not a result."""
    with pytest.raises(RuntimeError, match="non-finite"):
        greens.simulate(*_network(), greens.SoluteParams(q0fac=0.2))
    assert greens.simulate(*_network()).converged


def test_repeated_calls_are_identical_and_leave_no_state() -> None:
    """Calls repeat bit for bit, also after a different run in between."""
    net, po2 = _network()
    first = greens.simulate(net, po2)
    greens.simulate(*_network(grid=(6, 6, 3)), greens.SoluteParams(linmethod=2))
    assert _same(first, greens.simulate(net, po2))


def test_upstream_exit_becomes_an_exception_and_state_is_reset(tmp_path: Path) -> None:
    """An abort inside upstream (here a bad range in a Numerical Recipes allocator, from a corrupt segment count)
    raises RuntimeError."""
    net, po2 = _network()
    case = _write_case(tmp_path, net, po2)
    text = (case / "Network.dat").read_text()
    (case / "Network.dat").write_text(text.replace("6\ttotal number of segments", "-5\ttotal number of segments"))
    with pytest.raises(RuntimeError, match="(?s)aborted.*bad range"):
        _greens.run(str(case), False, 0, False, {}, [])
    assert _same(greens.simulate(net, po2), greens.simulate(net, po2))


def test_failure_then_success_is_clean() -> None:
    """A run that fails inside upstream (empty tissue domain) does not disturb the next one."""
    net, po2 = _network()
    before = greens.simulate(net, po2)
    far = dataclasses.replace(net, cnode=net.cnode + 5000.0)
    with pytest.raises(ValueError, match="no tissue point"):
        greens.simulate(far, po2)
    assert _same(before, greens.simulate(net, po2))


def test_other_linear_solvers_agree() -> None:
    """Gauss-Jordan, LU and BiCGSTAB give the same PO2 to solver tolerance."""
    net, po2 = _network()
    results = [greens.simulate(net, po2, greens.SoluteParams(linmethod=m)).pt for m in (1, 2, 3)]
    assert np.abs(results[0] - results[1]).max() < 1e-2 and np.abs(results[0] - results[2]).max() < 1e-2
    other = greens.simulate(net, po2, greens.SoluteParams(g0method=2))  # converges or not depending on the compiler
    assert np.isfinite(other.pt).all()
    if other.converged:
        assert np.abs(other.pt - results[0]).max() < 0.1


def test_two_dimensional_case_runs() -> None:
    """A single layer of tissue points selects upstream's 2D mode and still converges."""
    net, po2 = _network(grid=(8, 8, 1))
    r = greens.simulate(net, po2)
    assert r.po2.shape == (8, 8, 1) and np.isfinite(r.pt).all()


def test_simulate_does_not_modify_inputs_or_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The network is untouched and nothing is written to the working directory."""
    net, po2 = _network()
    copy = dataclasses.replace(net, q=net.q.copy(), hd=net.hd.copy())
    monkeypatch.chdir(tmp_path)
    greens.simulate(net, po2)
    assert np.array_equal(net.q, copy.q) and np.array_equal(net.hd, copy.hd)
    assert list(tmp_path.iterdir()) == []


# --- validation -------------------------------------------------------------------------------------


def _edit(**changes):
    """Return the test network with some fields replaced, and the PO2."""
    net, po2 = _network()
    return dataclasses.replace(net, **changes), po2


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (_edit(segnodname=np.array([[1, 2], [2, 3], [2, 4], [3, 5], [4, 5], [5, 99]])), "not in the node list"),
        (_edit(segnodname=np.array([[1, 2], [2, 3], [2, 4], [3, 5], [4, 5], [5, 5]])), "same node"),
        (_edit(nodsegm=2), "nodsegm"),
        (_edit(diam=np.array([8, 8, 8, 8, 8, 0.0])), "diameters"),
        (_edit(hd=np.full(6, 1.0)), "hematocrit"),
        (_edit(hd=np.zeros(6)), "all zero"),
        (_edit(q=np.array([1, 0.5, np.nan, 0.5, 0.5, 1.0])), "finite"),
        (_edit(segtyp=np.zeros(6, int)), "no segments of type 4 or 5"),
        (_edit(grid=(0, 8, 4)), "grid"),
        (_edit(grid=(2**20, 2**20, 4)), "grid"),
        (_edit(box=(200.0, -1.0, 100.0)), "box must be three positive"),
        (_edit(nodsegm=0), "nodsegm must be between 1 and 1000"),
        (_edit(nodsegm=1001), "nodsegm must be between 1 and 1000"),
        (_edit(lb=-1.0), "lb must not be negative"),
        (_edit(maxl=0.0), "maxl must be positive"),
        (_edit(maxl=1e-9), "maxl is too small"),
        (_edit(nodname=np.array([1, 2, 3, 4, 5, 5])), "unique"),
        (_edit(cnode=np.full((6, 3), np.nan)), "finite"),
        (_edit(bcnodname=np.array([1, 3])), "exactly one"),
        (_edit(bcnodname=np.array([1, 77])), "node list"),
        (_edit(bcnodname=np.array([1, 1])), "unique"),
        (_edit(cnode=np.array([[10, 100, 50]] * 2 + [[100, 70, 50]] * 4, float)), "positive length"),
        (_edit(diam=np.full(5, 8.0)), "shape"),
    ],
)
def test_simulate_rejects_invalid_network(case, message: str) -> None:
    """Networks that upstream would index out of bounds with, or turn into NaN, raise ValueError."""
    net, po2 = case
    with pytest.raises(ValueError, match=message):
        greens.simulate(net, po2)


@pytest.mark.parametrize("po2", [[60.0], [60.0, -1.0], [60.0, np.inf], [[60.0, 0.0]]])
def test_simulate_rejects_invalid_boundary_po2(po2) -> None:
    """boundary_po2 needs one finite nonnegative value per boundary node."""
    with pytest.raises(ValueError):
        greens.simulate(_network()[0], po2)


@pytest.mark.parametrize(
    "params",
    [
        greens.SoluteParams(nmax=0),
        greens.SoluteParams(p50=0.0),
        greens.SoluteParams(q0fac=0.0),
        greens.SoluteParams(linmethod=4),
        greens.SoluteParams(g0method=3),
        greens.SoluteParams(tissparam=(0.001,)),
        greens.SoluteParams(alphab=float("nan")),
    ],
)
def test_simulate_rejects_invalid_params(params: greens.SoluteParams) -> None:
    """Parameters upstream would divide by zero with are rejected before anything runs."""
    with pytest.raises(ValueError):
        greens.simulate(*_network(), params)


@pytest.mark.parametrize(
    ("changes", "params", "message"),
    [
        ({"segnodname": [[1, 2]] * 6}, None, "nodsegm"),
        ({"title": "caf€"}, None, "latin-1"),
        ({"title": 5}, None, "title"),
        ({"q": ["a"] * 6}, None, "q must hold real numbers"),
        ({"box": ("a", "b", "c")}, None, "box must hold real numbers"),
        ({"grid": None}, None, "grid"),
        ({}, greens.SoluteParams(p50="40.2"), "p50 must hold real numbers"),
        ({}, greens.SoluteParams(tissparam=("a", "b")), "tissparam"),
        ({}, {"p50": 3}, "params a SoluteParams"),
    ],
)
def test_simulate_rejects_wrongly_typed_arguments(changes: dict, params, message: str) -> None:
    """Wrong argument types give a one-line ValueError instead of a crash or a misread file."""
    net, po2 = _network()
    with pytest.raises(ValueError, match=message):
        greens.simulate(dataclasses.replace(net, **changes), po2, params)


def test_simulate_rejects_unknown_device() -> None:
    """Only 'cpu' and 'gpu' are devices."""
    with pytest.raises(ValueError, match="device"):
        greens.simulate(*_network(), device="tpu")


@pytest.mark.skipif(greens.has_cuda, reason="a CUDA build can run the GPU path")
def test_gpu_without_cuda_build_raises_clear_error() -> None:
    """Without CUDA support device='gpu' says so instead of crashing."""
    assert not greens.has_gpu()
    with pytest.raises(RuntimeError, match="no CUDA support"):
        greens.simulate(*_network(), device="gpu")


# --- run_main ---------------------------------------------------------------------------------------


def test_run_main_resolves_paths_against_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files are read from and written to the given folder, whatever the process working directory is."""
    case = _write_case(tmp_path / "case", *_network())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    result = greens.run_main(case, echo=False)
    assert result.converged and (case / "Current" / "summary.out").exists()
    assert list(elsewhere.iterdir()) == []


def test_run_main_reports_missing_files(tmp_path: Path) -> None:
    """A folder without Network.dat, or without another required file, raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        greens.run_main(tmp_path, echo=False)
    case = _write_case(tmp_path / "case", *_network())
    (case / "ContourParams.dat").unlink()
    with pytest.raises(FileNotFoundError, match="no ContourParams.dat in"):
        greens.run_main(case, echo=False)
    (case / "IntravascRes.dat").unlink()
    with pytest.raises(OSError):
        greens.run_main(case, echo=False)


def test_run_main_accepts_lowercase_network_file(tmp_path: Path) -> None:
    """With only network.dat present the run works and Network.dat is available afterwards."""
    case = _write_case(tmp_path, *_network())
    (case / "Network.dat").rename(case / "network.dat")
    greens.run_main(case, echo=False)
    assert (case / "Current" / "Network.dat").exists()


def test_run_main_with_vary_params_makes_one_run_per_line(tmp_path: Path) -> None:
    """VaryParams.dat gives numbered outputs and a summary line per run; the result is that of the last run."""
    case = _write_case(tmp_path, *_network())
    (case / "VaryParams.dat").write_text(
        "VaryParams\nAllowable parameters\nline\n2 number of parameters\nq0fac - param1\np50 - param2\n"
        "2 number of runs\nrun  param1 param2\n1 1.0 40.2\n2 0.5 40.2\n"
    )
    result = greens.run_main(case, echo=False)
    summary = (case / "Current" / "summary.out").read_text().splitlines()
    assert len(summary) == 3 and (case / "Current" / "TissueLevels002.out").exists()
    assert result.pmeant < float(summary[1].split()[-1])


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("ContourParams.dat", "0 0 0 0\n1 0 0 2\n0 1 0 2\n0 2 35\n", "between 1 and 100"),
        ("ContourParams.dat", "0 0 0 1\n1 0 0 0\n0 1 0 2\n0 2 35\n", "at least 2 points"),
        ("VaryParams.dat", "a\nb\nc\n1 n\nsolutefac[7]\n1 n\nh\n1 2.0\n", "does not exist"),
        ("VaryParams.dat", "a\nb\nc\n1 n\nq0fac\n1 n\nh\n1 -2.0\n", "cannot take"),
    ],
)
def test_run_main_rejects_invalid_optional_files(tmp_path: Path, name: str, text: str, message: str) -> None:
    """Contour and variation files only upstream parses are checked before they are used as indices."""
    case = _write_case(tmp_path, *_network())
    (case / name).write_text(text)
    with pytest.raises(ValueError, match=message):
        greens.run_main(case, echo=False)
    assert greens.simulate(*_network()).converged


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        ("SoluteParams.dat", "2 20 50\t", "2 20 050\t", "decimal integer"),
        ("SoluteParams.dat", "2 20 50\t", "2 20 0x32\t", "decimal integer"),
        ("SoluteParams.dat", "2 20 50\t", "2 20 5000000000\t", "32 bits"),
        ("SoluteParams.dat", "Solute parameters", "S" * 120, "98"),
        ("SoluteParams.dat", "Solute 1 - oxygen", "S" * 120, "98"),
        ("Network.dat", "8 8 4 number", "8 8 04 number", "decimal integer"),
        ("Network.dat", "small test network", "n" * 120, "98"),
        ("Network.dat", "small test network", "n" * 20 + "\r" + "n" * 20, "carriage return"),
        ("IntravascRes.dat", None, None, "decimal integer"),
    ],
)
def test_run_main_rejects_files_upstream_would_read_differently(
    tmp_path: Path, name: str, old: str | None, new: str | None, message: str
) -> None:
    """Octal or hexadecimal integers, values beyond 32 bits, lines over upstream's 98 character fgets limit and lone
    carriage returns are refused before upstream sees them (they would size arrays or corrupt the heap)."""
    case = _write_case(tmp_path, *_network())
    text = (case / name).read_text()
    if old is None:  # the point count of the resistance table, written with a leading zero
        old, new = text.split(maxsplit=1)[0], "0" + text.split(maxsplit=1)[0]
    assert old in text
    (case / name).write_bytes(text.replace(old, new, 1).encode("latin-1"))
    with pytest.raises(ValueError, match=message):
        greens.run_main(case, echo=False)
    assert not (case / "Current").exists()


def test_echo_forwards_output_to_stdout(capsys: pytest.CaptureFixture) -> None:
    """echo=True prints the upstream console output while it is produced; the log is kept either way."""
    result = greens.simulate(*_network(), echo=True)
    assert "----- kmain = 1 -----" in capsys.readouterr().out
    assert "Total vessel points = 12" in result.log


# --- concurrency ------------------------------------------------------------------------------------


def test_second_computation_is_refused_while_one_runs() -> None:
    """A computation started in another thread makes a concurrent call raise RuntimeError cleanly."""
    started, errors = threading.Event(), []

    class Signal:
        """File-like object that signals when upstream output arrives."""

        def write(self, text: str) -> int:
            started.set()
            return len(text)

        def flush(self) -> None:
            pass

    net, po2 = _network(grid=(14, 14, 7), lb=50.0)

    def work() -> None:
        try:
            with contextlib.redirect_stdout(Signal()):
                greens.simulate(net, po2, echo=True)
        except (RuntimeError, ValueError, OSError) as err:  # reported through the assertion below
            errors.append(err)

    thread = threading.Thread(target=work)
    thread.start()
    assert started.wait(30)
    with pytest.raises(RuntimeError, match="already running"):
        greens.simulate(*_network())
    with pytest.raises(RuntimeError, match="already running"):
        _greens.run(".", False, 0, False, {"nsp": 1}, [])
    thread.join()
    assert errors == []
    assert greens.simulate(*_network()).converged


# --- every result field, on an asymmetric case -----------------------------------------------------


def _odd_network(grid: tuple[int, int, int] = (9, 7, 5)) -> tuple[netflow.Network, np.ndarray]:
    """Build an asymmetric network: node and segment names unrelated to their indices, a dead segment (type 0),
    one reversed flow, a very thick vessel and a boundary list in the reverse order of the node list.

    Args:
        grid: Number of tissue points in x, y, z.

    Returns:
        The network and the boundary PO2.
    """
    net = netflow.Network(
        title="odd network",
        box=(230.0, 170.0, 110.0),
        grid=grid,
        lb=25.0,
        maxl=17.0,
        nodsegm=4,
        segname=np.array([11, 7, 30, 4, 25, 9, 2, 40]),
        segtyp=np.array([5, 4, 5, 0, 5, 5, 4, 5]),
        segnodname=np.array([[101, 50], [50, 77], [12, 50], [77, 300], [77, 12], [12, 8], [8, 200], [77, 8]]),
        diam=np.array([12.0, 6.5, 5.0, 9.0, 7.3, 4.2, 15.0, 55.0]),
        q=np.array([2.0, 1.3, -0.7, 0.0, 0.4, 1.1, 2.0, 0.9]),
        hd=np.array([0.45, 0.45, 0.45, 0.4, 0.34, 0.41, 0.45, 0.5]),  # flow times hematocrit is conserved at nodes
        nodname=np.array([101, 50, 77, 12, 8, 200, 300]),
        cnode=np.array(
            [[5, 20, 15], [60, 40, 30], [120, 90, 55], [70, 120, 80], [170, 130, 60], [225, 160, 100], [150, 20, 20]],
            float,
        ),
        bcnodname=np.array([200, 101]),
        bctyp=np.array([0, 2]),
        bcprfl=np.array([20.0, 2.0]),
        bchd=np.array([0.45, 0.45]),
    )
    return net, np.array([33.0, 87.5])


def _domain_mask(
    net: netflow.Network, flowing: np.ndarray, start: np.ndarray, end: np.ndarray, axes: tuple
) -> np.ndarray:
    """Recompute the tissue domain like upstream's outboun (method 1) in float32: a grid point is outside if it lies
    beyond the slab of some direction a, b, c (a in 0..6, b and c in -6..6) that contains every flowing vessel
    enlarged by its radius and lb.

    Args:
        net: The network.
        flowing: Boolean per segment, True for segment types 4 and 5.
        start: Start coordinates of the flowing segments (float32).
        end: End coordinates of the flowing segments (float32).
        axes: The grid plane coordinates (axt, ayt, azt).

    Returns:
        Boolean array of the grid shape, True inside the domain.
    """
    f = np.float32
    radius, lb = (net.diam[flowing] / 2).astype(f), f(net.lb)
    x, y, z = np.meshgrid(*(a.astype(f) for a in axes), indexing="ij")
    inside = np.ones(x.shape, bool)
    for a in range(7):
        for b in range(-6, 7):
            for c in range(-6, 7):
                if a == b == c == 0:
                    continue
                aa, bb, cc = (f(1.0 / n) if n else f(0) for n in (a, b, c))
                norm = f(np.sqrt(f(aa * aa + bb * bb + cc * cc)))
                low, high = f(1e8), f(-1e8)
                for pts in (start, end):
                    d = ((aa * pts[:, 0] + bb * pts[:, 1] + cc * pts[:, 2]) / norm).astype(f)
                    low, high = min(low, (d - radius - lb).min()), max(high, (d + radius + lb).max())
                t = ((aa * x + bb * y + cc * z) / norm).astype(f)
                inside &= ~((t > high) | (t < low))
    return inside


def test_every_result_field_matches_an_independent_computation(tmp_path: Path) -> None:
    """Each field of the result is checked against numpy on an asymmetric case, and against the columns of the
    output files of the same run (so a permuted, shifted or scaled field fails)."""
    net, po2 = _odd_network()
    params = greens.SoluteParams(lowflowcrit=200.0)  # makes some segments low-flow
    case = _write_case(tmp_path, net, po2, params)
    (case / "ContourParams.dat").write_text("0. 0. 55. 1\n230. 0. 55. 2\n0. 170. 55. 2\n0. 2. 35\n")
    r = greens.run_main(case, echo=False)
    assert _same(r, greens.simulate(net, po2, params))
    nseg, flowing = len(net.segname), np.isin(net.segtyp, (4, 5))
    index = {int(n): i for i, n in enumerate(net.nodname)}
    start = net.cnode[[index[int(n)] for n in net.segnodname[:, 0]]].astype(np.float32)
    end = net.cnode[[index[int(n)] for n in net.segnodname[:, 1]]].astype(np.float32)
    length = np.linalg.norm(end - start, axis=1)
    quiet = flowing.sum() < nseg and r.lowflow[flowing].any() and not r.lowflow[flowing].all()
    assert quiet, "the case must hold low-flow and normal segments"

    # per segment: NaN exactly on the dead segments, lengths, resistances, low-flow flags, in file order
    for name in ("lseg", "gamma1", "pvseg", "pevseg", "qvseg", "lowflow"):
        assert np.array_equal(np.isnan(getattr(r, name)), ~flowing), name
    assert np.allclose(r.lseg[flowing], length[flowing], rtol=1e-6)
    table = greens.Resistance()
    assert np.allclose(r.gamma1[flowing], np.interp(net.diam[flowing], table.diameter, table.resistance), rtol=1e-5)
    f32 = np.float32
    rule = f32(np.abs(net.q)) * (f32(net.hd) + f32(0.01)) < f32(params.lowflowcrit) * f32(params.tissparam[0])
    assert np.array_equal(r.lowflow[flowing], rule[flowing].astype(float))

    # vessel points: segment by segment in file order, int(length / maxl) + 1 sub-segment midpoints from start to end
    count = (length / f32(net.maxl)).astype(int) + 1
    assert np.array_equal(r.mainseg, np.concatenate([[i] * count[i] for i in range(nseg) if flowing[i]]))
    midpoints = [
        start[i] + (end[i] - start[i]) * ((np.arange(count[i]) + 0.5) / count[i])[:, None]
        for i in range(nseg)
        if flowing[i]
    ]
    assert np.allclose(r.ax, np.concatenate(midpoints), atol=1e-3)
    for name, values in (("pvseg", r.pv), ("pevseg", r.pev)):
        per_point = [values[r.mainseg == i].mean() for i in np.flatnonzero(flowing)]
        assert np.allclose(per_point, getattr(r, name)[flowing], rtol=1e-5), name
    assert np.allclose(
        [r.qv[r.mainseg == i].sum() for i in np.flatnonzero(flowing)], r.qvseg[flowing], rtol=1e-4, atol=1e-3
    )
    assert not np.array_equal(r.pev, r.pv)
    hill = params.cs * net.hd[r.mainseg] * (1 - 1 / (1 + (r.pv / params.p50) ** params.fn)) + params.alphab * r.pv
    normal = r.lowflow[r.mainseg] == 0
    assert np.allclose(r.cv[normal], hill[normal], rtol=1e-3)

    # grid, domain and tissue points
    for k, name in enumerate(("axt", "ayt", "azt")):
        assert np.allclose(getattr(r, name), (np.arange(net.grid[k]) + 0.5) * net.box[k] / net.grid[k], rtol=1e-6), name
    assert r.po2.shape == r.nbou.shape == tuple(net.grid)
    inside = _domain_mask(net, flowing, start[flowing], end[flowing], (r.axt, r.ayt, r.azt))
    assert np.array_equal(inside, r.nbou >= 0) and np.array_equal(np.argwhere(inside), r.tisspoints)
    ix, iy, iz = r.tisspoints.T
    assert np.array_equal(r.po2[ix, iy, iz], r.pt) and np.array_equal(np.isnan(r.po2), r.nbou < 0)
    points = np.stack([r.axt[ix], r.ayt[iy], r.azt[iz]], axis=1)
    a, b = start[flowing].astype(float), end[flowing].astype(float)
    t = np.clip(((points[:, None] - a) * (b - a)).sum(-1) / length[flowing] ** 2, 0, 1)
    wall = np.linalg.norm(points[:, None] - (a + t[..., None] * (b - a)), axis=-1) - net.diam[flowing] / 2
    assert np.allclose(r.dtmin, np.maximum(wall.min(1), 0), atol=1e-3)

    # sources and means
    m0, km = params.tissparam[:2]
    assert r.vol == pytest.approx(np.prod(net.box) / np.prod(net.grid), rel=1e-6)
    assert np.allclose(r.qt, -m0 * r.pt / (r.pt + km) * r.vol, rtol=2e-3)
    assert r.qtsum == pytest.approx(r.qt.sum(), rel=1e-5) and r.qvsum == pytest.approx(r.qv.sum(), rel=1e-4)
    assert r.pmeant == pytest.approx(r.pt.mean(), rel=1e-5) and r.pmeanv == pytest.approx(r.pv.mean(), rel=1e-5)
    assert r.pmeanv != pytest.approx(r.pmeant, rel=1e-3)

    # the columns of GreensRes001.out (written by upstream) and g0
    res = (case / "Current" / "GreensRes001.out").read_text().splitlines()
    first = res.index("SegmentEfflux Pvessel Ptissue Cvessel") + 1
    rows = np.array([line.split() for line in res[first : first + len(r.pv)]], float)
    assert np.array_equal(rows[:, 1].astype(int), r.mainseg + 1)
    assert np.allclose(rows[:, 2:], np.stack([r.qv, r.pv, r.pev, r.cv], 1), atol=6e-5)
    first = next(i for i, line in enumerate(res) if "segment length pvseg" in line) + 1
    rows = np.array([line.split() for line in res[first : first + flowing.sum()]], float)
    assert np.array_equal(rows[:, 0].astype(int), net.segname[flowing])
    segments = np.stack([r.lseg, r.pvseg, r.pevseg, r.qvseg, r.gamma1], 1)[flowing]
    assert np.allclose(rows[:, 1:], segments, atol=6e-5)
    assert r.g0 == pytest.approx(float(res[2].split("=")[1]), abs=1e-6) and r.g0 != 0
    assert r.iterations == int((case / "Current" / "summary.out").read_text().splitlines()[1].split()[1])


def test_resistance_table_and_parameters_change_the_result() -> None:
    """The intravascular resistance table and the solute parameters given to simulate() reach the solver."""
    net, po2 = _odd_network()
    base = greens.simulate(net, po2)
    without = greens.simulate(net, po2, resistance=greens.Resistance((), ()))
    assert not np.array_equal(base.gamma1, without.gamma1, equal_nan=True) and not np.array_equal(base.pv, without.pv)
    assert not np.array_equal(base.pt, greens.simulate(net, po2, greens.SoluteParams(p50=30.0)).pt)


def test_params_file_keeps_every_field(tmp_path: Path) -> None:
    """Every field of SoluteParams survives a file round trip, g0fac included."""
    params = dataclasses.replace(greens.SoluteParams(), g0fac=0.7, g0=12.5, pref=90.0, errfac=2e-4, cs=0.5, fn=2.5)
    params.to_file(tmp_path / "SoluteParams.dat")
    assert greens.SoluteParams.from_file(tmp_path / "SoluteParams.dat") == _as_float32(params)


def test_upstream_error_lines_are_kept_in_run_main_and_raise_in_simulate(tmp_path: Path) -> None:
    """A zero-flow branch makes upstream print "*** Error in convect": simulate raises with the log attached,
    run_main returns the result with the line in `errors` and not in `warnings`."""
    net, po2 = _network()
    broken = dataclasses.replace(net, q=np.array([1.0, 0.0, 1.0, 0.0, 1.0, 1.0]))
    with pytest.raises(RuntimeError, match="Error in convect") as caught:
        greens.simulate(broken, po2)
    assert "Error in convect" in caught.value.log
    result = greens.run_main(_write_case(tmp_path, broken, po2), echo=False)
    assert any("Error in convect" in line for line in result.errors)
    assert not any("Error" in line for line in result.warnings)
    assert greens.simulate(net, po2).errors == []


# --- parity with the original program on more cases, including hand-written files -------------------

_VARY = (
    "VaryParams\nAllowable parameters\nline\n3 number of parameters\nq0fac - param1\nsolutefac[1] - param2\n"
    "tissparam[1][1] - param3\n3 number of runs\nrun p1 p2 p3\n1 1.0 1.0 0.00125\n2 1.5 1.0 0.0006\n3 0.8 2.0 0.002\n"
)
_VARY_OTHER = (
    "VaryParams\nAllowable parameters\nline\n4 number of parameters\ndiff[1] - param1\nintravascfac[1] - param2\n"
    "p50 - param3\ntissparam[2][1] - param4\n2 number of runs\nrun p1 p2 p3 p4\n"
    "1 9.0e-10 1.0 38.0 10.5\n2 1.2e-9 0.5 42.0 5.0\n"
)
_POST = "Parameters needed for postgreens\n2 number of output parameters\n1  number of input parameters\n3.5 a\n"


def _hand_written(case: Path) -> None:
    """Rewrite the input files of a case in a layout the package's writers never produce: CR LF line ends, extra
    blanks and tabs, exponent notation, lower case Network.dat."""
    for name in ("Network.dat", "ContourParams.dat", "SoluteParams.dat", "IntravascRes.dat"):
        out = []
        for line in (case / name).read_text().splitlines():
            tokens = line.split()
            if name in ("Network.dat", "ContourParams.dat") and all(re.fullmatch(r"-?[0-9.]+", t) for t in tokens):
                line = "  " + "\t ".join(f"{float(t):.6e}" if "." in t else t for t in tokens)
            out.append(line)
        (case / name).write_bytes(("\r\n".join(out) + "\r\n").encode("latin-1"))
    (case / "Network.dat").rename(case / "network.dat")


@pytest.mark.parametrize(
    "variant",
    [
        "vary",
        "vary_other_post",
        "two_dimensional",
        "gauss_jordan",
        "lu_and_g0method2",
        "hand_written",
        "odd_hand_written",
    ],
)
def test_run_main_matches_the_original_on_more_cases(reference_exe: Path, tmp_path: Path, variant: str) -> None:
    """Every output file is byte-identical to the original program's: several runs (VaryParams.dat), PostGreens,
    a 2D grid, the other linear solvers and g0 method, and files laid out by hand."""
    if variant.startswith("vary") and sys.platform != "win32":
        pytest.skip("upstream's Linux branch tests for 'Varyparams.dat' (sic), so it never copies VaryParams.dat")
    net, po2 = _odd_network() if variant == "odd_hand_written" else _network()
    params, extra = greens.SoluteParams(), {}
    if variant == "vary":
        extra = {"VaryParams.dat": _VARY}
    elif variant == "vary_other_post":
        extra = {"VaryParams.dat": _VARY_OTHER, "PostGreensParams.dat": _POST}
    elif variant == "two_dimensional":
        net, po2 = _network(grid=(11, 9, 1))
    elif variant == "gauss_jordan":
        params = greens.SoluteParams(linmethod=1)
    elif variant == "lu_and_g0method2":
        params = greens.SoluteParams(linmethod=2, g0method=2)
    cases = {}
    for side in ("ref", "py"):
        case = _write_case(tmp_path / side, net, po2, params)
        if variant == "odd_hand_written":
            (case / "ContourParams.dat").write_text("0. 0. 55. 1\n230. 0. 55. 2\n0. 170. 55. 2\n0. 2. 35\n")
        (case / "tissrate.cpp.dat").write_text((UPSTREAM / "tissrate.cpp.dat").read_text())
        for name, text in extra.items():
            (case / name).write_text(text)
        if variant.endswith("hand_written"):
            _hand_written(case)
        cases[side] = case
    ref = cases["ref"]
    if variant.endswith("hand_written"):
        (ref / "network.dat").rename(ref / "Network.dat")  # the original program reads only Network.dat
    printed = _run_original(reference_exe, ref)
    result = greens.run_main(cases["py"], echo=False)
    if variant == "lu_and_g0method2" and result.converged and "levels not converged" in printed:
        pytest.skip(
            "the original program does not converge with g0method 2 under this compiler: greens.cpp line 728 uses "
            "the FMIN macro twice in one expression, which is undefined (seen with GCC 14 on Linux; the package "
            "replaces the macros, see src/cpp/shim.h, and test_g0method_2_reaches_the_solution_of_g0method_1 "
            "checks its result)"
        )
    expected = {p.name for p in (ref / "Current").iterdir() if p.name != "GreensLog.txt"}
    assert {p.name for p in (cases["py"] / "Current").iterdir() if p.name != "GreensLog.txt"} == expected
    assert len(expected) > 10 and result.log
    for name in sorted(expected):
        ours, theirs = ((c / "Current" / name).read_bytes() for c in (cases["py"], ref))
        if name == "summary.out" and "PostGreensParams.dat" in extra:
            # the original leaves the postgreens outputs (the last 2 columns) uninitialized when its body is empty
            ours, theirs = (
                [" ".join(line.split()[:-2]) for line in text.splitlines()] for text in (ours.decode(), theirs.decode())
            )
        assert ours == theirs, name


def _interrupt_latency(net: netflow.Network, po2: np.ndarray, params: greens.SoluteParams, delay: float) -> float:
    """Run simulate() with echo off, deliver Ctrl-C after `delay` seconds and return the seconds until it stops."""
    fired: list[float] = []

    def fire() -> None:
        fired.append(time.time())
        _thread.interrupt_main()

    timer = threading.Timer(delay, fire)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            greens.simulate(net, po2, params)
    finally:
        timer.cancel()
    assert "Total vessel points" in caught.value.log
    return time.time() - fired[0]


@pytest.mark.parametrize("linmethod", [1, 2, 3])
@pytest.mark.parametrize("delay", [0.3, 1.1])
def test_ctrl_c_stops_a_silent_cpu_run_within_a_second(linmethod: int, delay: float) -> None:
    """Ctrl-C during the long loops that print nothing (interaction matrices, the three linear solvers, the tissue
    sweep) stops the run within a second (measured: below 0.1 s even at 240000 tissue points), with the log
    attached, and the next run is unaffected."""
    net, po2 = _dense(2500)
    net = dataclasses.replace(net, grid=(20, 20, 10), lb=200.0)
    assert _interrupt_latency(net, po2, greens.SoluteParams(linmethod=linmethod, nmax=200), delay) < 1.0
    assert greens.simulate(*_network()).converged


def test_ctrl_c_stops_the_tissue_sweep_within_a_second() -> None:
    """The successive-update sweep over all tissue points (nnt squared work between prints) polls too."""
    net, po2 = _network(grid=(40, 40, 30), lb=1000.0)
    assert _interrupt_latency(net, po2, greens.SoluteParams(nmax=200), 1.5) < 1.0
    assert greens.simulate(*_network()).converged


# --- GPU --------------------------------------------------------------------------------------------


@needs_gpu
def test_gpu_agrees_with_cpu_to_solver_tolerance() -> None:
    """The GPU path (different iteration scheme upstream) agrees with the CPU path to solver tolerance."""
    net, po2 = _network(grid=(12, 12, 6), lb=40.0)
    cpu = greens.simulate(net, po2, device="cpu")
    gpu = greens.simulate(net, po2, device="gpu")
    assert gpu.converged and np.array_equal(gpu.tisspoints, cpu.tisspoints)
    assert not np.array_equal(gpu.pt, cpu.pt)  # a different iteration scheme: identical bits would mean the CPU ran
    assert np.abs(gpu.pt - cpu.pt).max() < 0.2 and np.abs(gpu.pt - cpu.pt).mean() < 0.05
    assert np.abs(gpu.pv - cpu.pv).max() < 0.2
    assert gpu.qvsum == pytest.approx(-gpu.qtsum, rel=5e-3)
    assert gpu.pmeant == pytest.approx(cpu.pmeant, abs=0.05)


def test_g0method_2_reaches_the_solution_of_g0method_1() -> None:
    """The two ways of updating g0 solve the same equations, so on the CPU they converge to the same field (measured:
    g0 7.6e-5 mmHg apart, tissue 5.8e-4, blood 8.8e-5). Upstream's g0method 2 uses the FMIN macro twice in one
    expression (greens.cpp line 728), which is undefined: built with GCC it ended at g0 = 3.3 instead of 34.7 mmHg
    without converging, until src/cpp/shim.h replaced the macros by functions. This guards that replacement."""
    net, po2 = _network()
    one = greens.simulate(net, po2, greens.SoluteParams(g0method=1, linmethod=2, errfac=1e-6))
    two = greens.simulate(net, po2, greens.SoluteParams(g0method=2, linmethod=2, errfac=1e-6))
    assert one.converged and two.converged
    assert abs(two.g0 - one.g0) < 5e-3
    assert np.abs(two.pt - one.pt).max() < 5e-3 and np.abs(two.pv - one.pv).max() < 5e-3


@needs_gpu
def test_gpu_bicgstab_with_g0method_2_solves_the_system_lu_solves() -> None:
    """With g0method 2 upstream hands the GPU BiCGSTAB nnv + 1 unknowns for a system of nnv (greens.cpp lines 490
    and 500). Row and column nnv + 1 are inside the allocations and zero here (the runtime zero-fills them; upstream
    leaves them uninitialized), so the extra unknown stays 0 and the solution is that of the nnv system: the same as
    the LU solve of the same GPU run to float32 rounding (measured 7.6e-6 mmHg). This guards that zero filling."""
    net, po2 = _network()
    params = greens.SoluteParams(g0method=2, errfac=1e-6)
    lu = greens.simulate(net, po2, dataclasses.replace(params, linmethod=2), device="gpu")
    bicgstab = greens.simulate(net, po2, dataclasses.replace(params, linmethod=3), device="gpu")
    assert lu.converged and bicgstab.converged and bicgstab.iterations == lu.iterations
    assert not any("BICGSTB" in warning for warning in bicgstab.warnings)
    assert np.abs(bicgstab.pt - lu.pt).max() < 1e-4 and np.abs(bicgstab.pv - lu.pv).max() < 1e-4
    assert abs(bicgstab.g0 - lu.g0) < 1e-4


@needs_gpu
def test_gpu_runs_repeat_and_release_memory() -> None:
    """Repeated GPU runs give identical numbers and failures leave the device usable."""
    net, po2 = _network()
    first = greens.simulate(net, po2, device="gpu")
    far = dataclasses.replace(net, cnode=net.cnode + 5000.0)
    with pytest.raises(ValueError):
        greens.simulate(far, po2, device="gpu")
    assert _same(first, greens.simulate(net, po2, device="gpu"))


def _dense(vessel_points: int) -> tuple[netflow.Network, np.ndarray]:
    """Return the small test network with maxl chosen so that it has about the given number of vessel points."""
    net, po2 = _network(grid=(6, 6, 3))
    return dataclasses.replace(net, maxl=300.0 / vessel_points * 1.0001), po2


@needs_gpu
def test_gpu_handles_more_vessel_points_than_upstream_could() -> None:
    """17004 vessel points (upstream's GPU matrix size overflowed an int at 16000) converge to the values measured
    on the GPU (mean tissue PO2 20.359) and the CPU (20.347) when this was written."""
    net, po2 = _dense(17000)
    result = greens.simulate(net, po2, device="gpu")
    assert len(result.pv) == 17004 and result.converged
    assert result.pmeant == pytest.approx(20.359, abs=0.005)
    assert result.qvsum == pytest.approx(-result.qtsum, rel=5e-3)


@needs_gpu
def test_gpu_buffer_growth_is_repeatable() -> None:
    """A network beyond the initial 2000 GPU points (buffers are enlarged) gives identical numbers twice."""
    net, po2 = _dense(3000)
    first = greens.simulate(net, po2, device="gpu")
    assert _same(first, greens.simulate(net, po2, device="gpu"))
    assert "more memory allocated on GPU" in first.log  # only the GPU path enlarges its buffers
    assert not any("memory" in w for w in first.warnings)
    assert "more memory allocated on GPU" not in greens.simulate(net, po2, device="cpu").log


@needs_gpu
def test_run_main_honors_the_device(tmp_path: Path) -> None:
    """device overrides the useGPU number of SoluteParams.dat in both directions, and None follows the file."""
    net, po2 = _network(grid=(12, 12, 6), lb=40.0)
    on_cpu = _write_case(tmp_path / "cpu", net, po2, device="cpu")
    on_gpu = _write_case(tmp_path / "gpu", net, po2, device="gpu")
    cpu = greens.run_main(on_cpu, echo=False)
    gpu = greens.run_main(on_gpu, echo=False)
    assert not np.array_equal(cpu.pt, gpu.pt)
    assert _same(greens.run_main(on_cpu, device="gpu", echo=False), gpu)
    assert _same(greens.run_main(on_gpu, device="cpu", echo=False), cpu)
    assert _same(greens.run_main(on_gpu, device=None, echo=False), gpu)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_oversized_network_is_refused_with_the_numbers(device: str) -> None:
    """A network that needs more memory than is free raises ValueError stating the need and what is free."""
    net, po2 = _dense(250000)
    with pytest.raises(ValueError, match=r"needs an estimated [\d.]+ GiB of host RAM.*but only [\d.]+ GiB.* are free"):
        greens.simulate(net, po2, device=device)
    assert greens.simulate(*_network(), device=device).converged


# --- the shipped example ----------------------------------------------------------------------------


@pytest.mark.slow
@needs_gpu
def test_shipped_example_on_gpu_matches_cpu_reference_value(tmp_path: Path) -> None:
    """The shipped brain network (4880 vessel points) on the GPU gives the mean tissue PO2 of the CPU run."""
    for name in ("network.dat", "SoluteParams.dat", "IntravascRes.dat", "ContourParams.dat", "tissrate.cpp.dat"):
        shutil.copyfile(UPSTREAM / name, tmp_path / name)
    result = greens.run_main(tmp_path, device="gpu", echo=False)
    assert result.converged and result.pmeant == pytest.approx(27.24, abs=0.15)


# --- second review: latin-1 text, argument types, the extension's own checks, limits ---------------------


def _single_segment_network() -> tuple[netflow.Network, np.ndarray]:
    """Build a network of one segment between two boundary nodes, which has a single vessel point at maxl 1000."""
    net, _ = _network()
    return (
        dataclasses.replace(
            net,
            maxl=1000.0,
            segname=np.array([1]),
            segtyp=np.array([5]),
            segnodname=np.array([[1, 2]]),
            diam=np.array([8.0]),
            q=np.array([1.0]),
            hd=np.array([0.4]),
            nodname=np.array([1, 2]),
            bcnodname=np.array([1, 2]),
            cnode=np.array([[10, 100, 50], [190, 100, 50]], float),
        ),
        np.array([60.0, 0.0]),
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_latin_1_titles_run_end_to_end(tmp_path: Path, device: str) -> None:
    """A title with latin-1 characters beyond ASCII is accepted and the whole run, the log and the files work, in
    simulate() and in run_main() (the captured output used to be decoded as UTF-8 after the run, which failed)."""
    title = "retina 50 \xb5m caf\xe9"
    net, po2 = _network()
    net = dataclasses.replace(net, title=title)
    result = greens.simulate(net, po2, device=device)
    assert result.converged and title in result.log
    case = _write_case(tmp_path, net, po2, device=device)
    solute = (case / "SoluteParams.dat").read_text(encoding="latin-1").replace("Solute 1 - oxygen", "oxyg\xe8ne \xb5")
    (case / "SoluteParams.dat").write_bytes(solute.encode("latin-1"))
    result = greens.run_main(case, echo=False)
    assert title in result.log and "oxyg\xe8ne \xb5" in result.log
    assert title.encode("latin-1") in (case / "Current" / "Network.dat").read_bytes()


def test_echo_prints_latin_1_text(capsys: pytest.CaptureFixture) -> None:
    """The echoed console output carries the same latin-1 characters."""
    net, po2 = _network()
    greens.simulate(dataclasses.replace(net, title="50 \xb5m"), po2, echo=True)
    assert "50 \xb5m" in capsys.readouterr().out


@pytest.mark.parametrize(
    "call",
    [
        lambda net, po2: greens.simulate(None, po2),
        lambda net, po2: greens.simulate({"title": "x"}, po2),
        lambda net, po2: greens.simulate(net, po2, echo="no"),
        lambda net, po2: greens.simulate(net, [True, False]),
        lambda net, po2: greens.simulate(net, ["60", "0"]),
        lambda net, po2: greens.simulate(net, np.ma.masked_array([60.0, 0.0], mask=[False, True])),
        lambda net, po2: greens.simulate(dataclasses.replace(net, cnode=net.cnode.astype(str)), po2),
        lambda net, po2: greens.simulate(
            dataclasses.replace(net, q=np.ma.masked_array(net.q, mask=[1, 0, 0, 0, 0, 0])), po2
        ),
        lambda net, po2: greens.simulate(dataclasses.replace(net, title="t" * 99), po2),
        lambda net, po2: greens.simulate(dataclasses.replace(net, title="a\nb"), po2),
        lambda net, po2: greens.simulate(dataclasses.replace(net, title="x *** Error: y"), po2),
        lambda net, po2: greens.simulate(net, po2, greens.SoluteParams(nmax=10_001)),
        lambda net, po2: greens.simulate(net, po2, greens.SoluteParams(nmaxtissue=2**31 - 1)),
        lambda net, po2: greens.simulate(net, po2, greens.SoluteParams(nmaxvessel=None)),
        lambda net, po2: greens.simulate(net, po2, resistance=greens.Resistance((1e-50, 2e-50), (1.0, 2.0))),
        lambda net, po2: greens.simulate(net, po2, resistance=greens.Resistance((10.0, 10.0000000001), (1.0, 2.0))),
        lambda net, po2: greens.simulate(dataclasses.replace(net, grid=(1, 1, 1)), po2),
        lambda net, po2: greens.simulate(dataclasses.replace(net, grid=(1, 8, 4)), po2),
        lambda net, po2: greens.run_main(".", echo="no"),
    ],
)
def test_wrong_argument_types_and_degenerate_inputs_are_value_errors(call) -> None:
    """Wrong types, masked arrays, numeric strings, float32 underflow, '***' in text, runaway iteration limits and
    degenerate grids give a ValueError, never another exception type and never a computation."""
    with pytest.raises(ValueError):
        call(*_network())
    assert greens.simulate(*_network()).converged


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_a_network_with_one_vessel_point_is_refused(device: str) -> None:
    """One vessel point raised on the CPU and 'converged' on the GPU; it is refused before the solver runs."""
    with pytest.raises(ValueError, match="fewer than two vessel points"):
        greens.simulate(*_single_segment_network(), device=device)
    assert greens.simulate(*_network(), device=device).converged


def _expected_of_run_main(case: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run run_main on the case and return the `expected` dict it handed to the extension."""
    captured: dict = {}
    real = _greens.run

    def spy(*args):
        captured.update(args[4])
        return real(*args)

    monkeypatch.setattr(_greens, "run", spy)
    greens.run_main(case, echo=False)
    monkeypatch.undo()
    return captured


def test_extension_compares_every_value_upstream_read_with_the_validated_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_read is the deciding layer: each integer, each kind or index and each value of the variation table that
    differs from what upstream's input() read makes the extension raise before anything is sized from it."""
    case = _write_case(tmp_path, *_network())
    (case / "VaryParams.dat").write_text(_VARY)
    expected = _expected_of_run_main(case, monkeypatch)
    assert len(expected["vary_ints"]) == 3 * expected["nvaryparams"] and expected["nvaryparams"] >= 1
    run = _greens.run
    for key, value in expected.items():
        if key in ("vary_ints", "vary_values"):
            continue
        with pytest.raises(ValueError, match=f"upstream read {key} = "):
            run(str(case), False, -1, False, {**expected, key: value + 1}, [])
    ints = list(expected["vary_ints"])
    ints[0] += 1
    with pytest.raises(ValueError, match="kind or index 1 of varied parameter 1"):
        run(str(case), False, -1, False, {**expected, "vary_ints": ints}, [])
    values = list(expected["vary_values"])
    values[-1] *= 1.01
    with pytest.raises(ValueError, match="value of varied parameter"):
        run(str(case), False, -1, False, {**expected, "vary_values": values}, [])
    for short in ({}, {**expected, "vary_values": expected["vary_values"][:-1]}, {**expected, "vary_ints": []}):
        with pytest.raises(ValueError, match="do not match"):
            run(str(case), False, -1, False, short, [])
    assert greens.run_main(case, echo=False).converged


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: s.replace("2 Total number of boundary nodes", "0 Total number of boundary nodes"),
        lambda s: s.replace("6\ttotal number of segments", "0\ttotal number of segments"),
        lambda s: s.replace("6 number of nodes", "0 number of nodes"),
    ],
)
def test_allocators_refuse_a_zero_count_that_reaches_them(tmp_path: Path, edit) -> None:
    """With the Python readers bypassed, a count of zero in Network.dat stops the run with a clean RuntimeError
    from the allocator guard (upstream wrote out of bounds), and the next run works."""
    case = _write_case(tmp_path, *_network())
    (case / "Network.dat").write_text(edit((case / "Network.dat").read_text()))
    with pytest.raises(RuntimeError, match="bad range in ivector"):
        _greens.run(str(case), False, 0, False, {}, [])
    assert greens.simulate(*_network()).converged


def test_nested_call_from_the_echo_callback_is_refused_in_the_same_thread() -> None:
    """Calling Greens again from the echo callback (same thread) raises a clear error instead of deadlocking."""

    class Nested:
        """File-like object that starts a computation from write()."""

        def write(self, text: str) -> int:
            greens.simulate(*_network())
            return len(text)

        def flush(self) -> None:
            pass

    with contextlib.redirect_stdout(Nested()), pytest.raises(RuntimeError, match="already running in this thread"):
        greens.simulate(*_network(), echo=True)
    assert greens.simulate(*_network()).converged


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_memory_estimate_follows_the_documented_formula(device: str) -> None:
    """The numbers in the refusal are the estimate 16 n^2 + 200 nnv + 64 nnt + 8 grid bytes of host RAM (plus 44 per
    grid point on the GPU path) and 8 (nnv + 100)^2 + 72 nnv + 76 grid of GPU memory, n = nnv + 1."""
    net, po2 = _dense(250000)
    with pytest.raises(ValueError, match="needs an estimated") as caught:
        greens.simulate(net, po2, device=device)
    text = str(caught.value)
    nnv, nnt = (int(v) for v in re.search(r"\((\d+) vessel points, (\d+) tissue points\)", text).groups())
    grid = 6 * 6 * 3
    host = 16 * (nnv + 1) ** 2 + 200 * nnv + 64 * nnt + 8 * grid + (44 * grid if device == "gpu" else 0)
    assert float(re.search(r"estimated ([\d.]+) GiB of host", text).group(1)) == pytest.approx(host / 2**30, abs=0.06)
    if device == "gpu":
        gpu = 8 * (nnv + 100) ** 2 + 72 * nnv + 76 * grid
        assert float(re.search(r"and ([\d.]+) GiB of GPU", text).group(1)) == pytest.approx(gpu / 2**30, abs=0.06)


def test_the_captured_log_is_capped_for_a_run_that_cannot_converge() -> None:
    """A run that cannot converge (the largest iteration limits and a tolerance below float32 resolution) prints
    about 8 MB; the log keeps its first and last megabytes and says that output was left out."""
    net, po2 = _network(grid=(4, 4, 2), lb=100.0)
    params = greens.SoluteParams(errfac=1e-30, nmaxvessel=10, nmaxtissue=10_000, nmax=10_000)
    result = greens.simulate(net, po2, params)
    assert not result.converged and result.iterations == 10_000
    assert result.log.startswith("Solute parameters") and "output left out here" in result.log
    assert 4 * 2**20 < len(result.log) < 9 * 2**20


def test_repeated_cpu_runs_do_not_grow_the_process() -> None:
    """Allocations of a run (tracked by the runtime) are released: 12 runs after a warm-up add almost nothing."""
    psutil = pytest.importorskip("psutil")
    net, po2 = _network(grid=(14, 14, 7), lb=50.0)
    for _ in range(2):
        greens.simulate(net, po2)
    before = psutil.Process().memory_info().rss
    for _ in range(12):
        greens.simulate(net, po2)
    assert psutil.Process().memory_info().rss - before < 40 * 2**20


@needs_gpu
def test_repeated_gpu_runs_release_device_memory() -> None:
    """Device buffers are freed after every run (also after a failed one): the GPU's used memory does not grow."""
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi is not available to read the GPU memory")

    def used_mib() -> int:
        """GPU memory in use (MiB): this process's own where the driver lists it, else the whole device's."""
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,  # a driver without this query falls through to the device figure
        ).stdout
        for line in apps.splitlines():
            pid, _, used = line.partition(",")
            if pid.strip() == str(os.getpid()) and used.strip().isdigit():
                return int(used)
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if not out.split()[0].isdigit():
            pytest.skip("nvidia-smi does not report the memory of this device (MIG slice)")
        return int(out.split()[0])

    net, po2 = _dense(8000)
    greens.simulate(net, po2, device="gpu")
    before = used_mib()
    for _ in range(4):
        greens.simulate(net, po2, device="gpu")
        with pytest.raises(ValueError):
            greens.simulate(dataclasses.replace(net, cnode=net.cnode + 5000.0), po2, device="gpu")
    # a leaked run would add about 530 MiB (4 runs: 2 GiB). The device-wide figure (Windows does not report one per
    # process) includes other programs: a few hundred MiB of noise on a workstation, and gigabytes on a cluster card
    # shared with other jobs, which is why the process's own figure is used where it exists
    assert used_mib() - before < 1000


# --- GPU byte parity with a program built from upstream's own GPU files -----------------------------------


@pytest.fixture(scope="module")
def gpu_reference_exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build upstream's GPU program from its own files (nvcc and MSVC; skipped where they are missing).

    Args:
        tmp_path_factory: pytest factory for temporary directories.

    Returns:
        Path of the executable.
    """
    cuda = os.environ.get("CUDA_PATH")
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if sys.platform != "win32" or not greens.has_gpu() or not cuda or not vswhere.exists():
        pytest.skip("needs Windows, a CUDA device, CUDA_PATH and Visual Studio to build the GPU reference")
    install = subprocess.run(
        [str(vswhere), "-latest", "-property", "installationPath"], capture_output=True, text=True, check=True
    ).stdout.strip()
    root = tmp_path_factory.mktemp("greens_gpu_ref")
    (root / "pre.h").write_text("#include <cmath>\n")
    compat = STUBS.parent / "compat"
    gpu_cpp = [p for p in sorted(UPSTREAM.glob("*.cpp")) if p.stem.startswith(("tissueGPU", "bicgstabBLAS"))]
    other = [p for p in sorted(UPSTREAM.glob("*.cpp")) if p not in gpu_cpp and p.stem != "testconvect"]

    def quoted(paths: list[Path]) -> str:
        return " ".join(f'"{p}"' for p in paths)

    lines = [f'call "{Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"}" >nul', f'cd /d "{root}"']
    lines += [
        f'"{cuda}\\bin\\nvcc.exe" -c -O2 -arch=native -Xcompiler /MD -I"{UPSTREAM}" -I"{compat}" '
        f'-o {p.stem}.obj "{p}" || exit /b 1'
        for p in sorted(UPSTREAM.glob("tissueGPU*.cu"))
    ]
    lines.append(
        f'cl /nologo /O2 /Ob2 /DNDEBUG /EHsc /MD /std:c++17 /W0 /I"{UPSTREAM}" /I"{compat}" /I"{cuda}\\include" '
        f'/FI"{root / "pre.h"}" /c {quoted(gpu_cpp)} || exit /b 1'
    )
    lines.append(
        f'cl /nologo /O2 /Ob2 /DNDEBUG /EHsc /MD /std:c++17 /W0 /I"{UPSTREAM}" /c {quoted(other)} || exit /b 1'
    )
    lines.append(f'link /nologo /OUT:ref_gpu.exe *.obj /LIBPATH:"{cuda}\\lib\\x64" cublas.lib cudart.lib')
    (root / "build.bat").write_text("\r\n".join(lines) + "\r\n")
    done = subprocess.run(
        ["cmd", "/c", str(root / "build.bat")], check=False, capture_output=True, text=True, timeout=1500
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
    return root / "ref_gpu.exe"


@needs_gpu
@pytest.mark.parametrize("variant", ["small", "odd_vary", "two_dimensional"])
def test_run_main_on_the_gpu_matches_the_original_program_byte_for_byte(
    gpu_reference_exe: Path, tmp_path: Path, variant: str
) -> None:
    """Every output file of run_main(device='gpu') equals the one of the program built from upstream's own GPU
    files (so the replaced solver file, the allocator and the shim change nothing), apart from timings."""
    if variant == "odd_vary":
        net, po2 = _odd_network()
    else:
        net, po2 = _network(grid=(11, 9, 1) if variant == "two_dimensional" else (8, 8, 4))
    cases = {}
    for side in ("ref", "py"):
        case = _write_case(tmp_path / side, net, po2, device="gpu")
        (case / "tissrate.cpp.dat").write_text((UPSTREAM / "tissrate.cpp.dat").read_text())
        if variant == "odd_vary":
            (case / "VaryParams.dat").write_text(_VARY)
            (case / "ContourParams.dat").write_text("0. 0. 55. 1\n230. 0. 55. 2\n0. 170. 55. 2\n0. 2. 35\n")
        cases[side] = case
    cuda = os.environ["CUDA_PATH"]
    env = {**os.environ, "PATH": f"{cuda}\\bin\\x64;{cuda}\\bin;{os.environ['PATH']}"}
    _run_original(gpu_reference_exe, cases["ref"], timeout=900, env=env)
    greens.run_main(cases["py"], echo=False)
    names = {p.name for p in (cases["ref"] / "Current").iterdir() if p.name != "GreensLog.txt"}
    assert {p.name for p in (cases["py"] / "Current").iterdir() if p.name != "GreensLog.txt"} == names
    assert len(names) > 10
    for name in sorted(names):
        assert (cases["py"] / "Current" / name).read_bytes() == (cases["ref"] / "Current" / name).read_bytes(), name


@needs_gpu
def test_gpu_allocation_failure_is_a_clean_error_and_the_next_run_works() -> None:
    """A real CUDA out-of-memory error (another allocation leaves the free memory a few MiB above the run's estimate,
    so the up-front check passes and a later allocation fails) raises RuntimeError with the reason, and the next run
    on the same device works. Needs CuPy; written for the 24 GB MIG slice of the cluster, where it also runs; skipped
    where the driver lets allocations exceed the free memory."""
    cupy = pytest.importorskip("cupy")
    free, _ = cupy.cuda.runtime.memGetInfo()
    hold = extra = None
    try:  # only an out-of-memory error counts as an enforced limit; any other CUDA error fails the test
        hold = cupy.cuda.Memory(max(free - 64 * 2**20, 1))
        extra = cupy.cuda.Memory(2**30)
    except cupy.cuda.memory.OutOfMemoryError:
        pass
    except cupy.cuda.runtime.CUDARuntimeError as error:
        if "cudaErrorMemoryAllocation" not in str(error):
            raise
    enforced = extra is None
    del hold, extra
    if not enforced:
        pytest.skip(
            "this driver lets allocations exceed the free device memory (Windows shared memory fallback), "
            "so no real out-of-memory error can be provoked"
        )
    net, po2 = _dense(3000)
    nnv = len(greens.simulate(net, po2).pv)
    need = 8 * (nnv + 100) ** 2 + 72 * nnv + 76 * 6 * 6 * 3
    failures = 0
    for margin_mib in (2, 8, 32, 128):
        free, _ = cupy.cuda.runtime.memGetInfo()
        hold = cupy.cuda.Memory(max(free - need - margin_mib * 2**20, 1))
        try:
            greens.simulate(net, po2, device="gpu")
        except RuntimeError as err:
            failures += 1
            assert "out of memory" in str(err)
        finally:
            del hold
        assert greens.simulate(net, po2, device="gpu").converged
    assert failures >= 1


def _with_extra_log(monkeypatch: pytest.MonkeyPatch, extra: str) -> None:
    """Make every run of the extension report `extra` after its real console output."""
    real = _greens.run

    def run_with_extra(*args):
        result = real(*args)
        args[5][0] += extra
        return result

    monkeypatch.setattr(_greens, "run", run_with_extra)


def test_log_messages_are_split_classified_and_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream prints several '***' messages on one line and repeats some: each one is an entry of warnings or
    errors, once, whatever the spacing after the stars."""
    warnings = "*** Warning: a -3-5*** Warning: b\n***  Warning: spaced\n*** Warning: a -3-5\n"
    _with_extra_log(monkeypatch, warnings + "*** Error: e\n*** Error: e\n")
    with pytest.raises(RuntimeError, match="upstream reported errors:[\n]+[*]{3} Error: e$"):
        greens.simulate(*_network())
    monkeypatch.undo()
    _with_extra_log(monkeypatch, warnings)
    found = greens.simulate(*_network()).warnings
    assert found[-3:] == ["*** Warning: a -3-5", "*** Warning: b", "***  Warning: spaced"]
    assert len(set(found)) == len(found)
