"""Tests of greens_fft (FFT Green's function solver), milestone F1.

Running notes (verified so far):
- The CPU table dtt[|dx|,|dy|,|dz|] (greens.cpp 638-641) and the GPU flattened index |dx| + |dy|*mxx + |dz|*mxx*myy
  (tissueGPU1.cu 28, with tisspoints premultiplied in tissueGPUcopy.cpp) are the same function of the offset: max
  difference 0 on a random hull.
- The padded FFT equals the all-pairs sum with the same float64 table to 6e-16 relative; float32 FFT about 2e-7.
- Against upstream's own float32 table the difference is 4.6e-8, entirely the rounding of that table.
- Reconstruction of pt from greens.simulate (sample network and a box of the real tree, consumption 0.1 times the
  default, CPU and GPU): see the slow test below; differences are upstream's float32 accumulation and convergence lag.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from greens_fft import FAC, TissueConvolver, point_source_potential

try:
    import cupy

    GPU = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 - any import or driver failure means no GPU test
    GPU = False

SHAPE = (7, 5, 6)
REQ = 12.0


def lattice() -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Return a random hull on a small anisotropic lattice.

    Returns:
        The three plane coordinate arrays (um), the (n, 3) integer indices of the hull and its source strengths.
    """
    rng = np.random.default_rng(1)
    axes = tuple((np.arange(m) + 0.5) * h for m, h in zip(SHAPE, (87.0, 82.0, 55.0)))
    points = np.argwhere(rng.random(SHAPE) < 0.6)
    return axes, points, -rng.random(len(points))


def all_pairs(points: np.ndarray, q: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Sum table[|offset|] * q over all pairs of hull points, as upstream's CPU loop does.

    Args:
        points: (n, 3) lattice indices.
        q: (n,) strengths.
        table: Offset table indexed by absolute index differences.

    Returns:
        (n,) potentials.
    """
    out = np.empty(len(points))
    for a, p in enumerate(points):
        d = np.abs(points - p)
        out[a] = (table[d[:, 0], d[:, 1], d[:, 2]] * q).sum()
    return out


def exact_table(axes: tuple[np.ndarray, ...]) -> np.ndarray:
    """Build the upstream table (fac / distance, 1.2 fac / req at zero offset) in float64.

    Args:
        axes: Plane coordinates.

    Returns:
        The (mx, my, mz) table.
    """
    sq = [(a - a[0]) ** 2 for a in axes]
    dist = np.sqrt(sq[0][:, None, None] + sq[1][None, :, None] + sq[2][None, None, :])
    dist[0, 0, 0] = 1.0
    table = FAC / dist
    table[0, 0, 0] = 1.2 * FAC / REQ
    return table


def devices() -> list:
    """List the devices to test: the CPU, and the GPU when CuPy and a CUDA device exist."""
    return ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not GPU, reason="no CuPy or CUDA device"))]


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(("dtype", "tolerance"), [("float64", 1e-13), ("float32", 1e-5)])
def test_fft_equals_all_pairs_sum_with_the_same_table(device: str, dtype: str, tolerance: float) -> None:
    """The padded FFT convolution reproduces the all-pairs sum on a hull (zero strength outside it)."""
    axes, points, q = lattice()
    strength = np.zeros(SHAPE)
    strength[tuple(points.T)] = q
    expected = all_pairs(points, q, exact_table(axes))
    result = TissueConvolver(axes, REQ, dtype, device)(strength)[tuple(points.T)]
    assert np.abs(result - expected).max() / np.abs(expected).max() < tolerance


def test_cpu_table_and_gpu_flattened_index_agree() -> None:
    """Upstream's CPU table lookup and the GPU kernels' flattened |dx| + |dy|*mx + |dz|*mx*my are one function."""
    axes, points, q = lattice()
    table = exact_table(axes)
    mx, my, _ = SHAPE
    flat = np.empty(table.size)
    for jx, jy, jz in np.ndindex(*SHAPE):
        flat[jx + jy * mx + jz * mx * my] = table[jx, jy, jz]
    gpu = np.empty(len(points))
    for a, p in enumerate(points):
        d = np.abs(points - p)
        gpu[a] = (flat[d[:, 0] + d[:, 1] * mx + d[:, 2] * mx * my] * q).sum()
    assert np.abs(gpu - all_pairs(points, q, table)).max() == 0.0


def test_point_source_kernel_is_continuous_at_req_and_matches_direct_loop() -> None:
    """The vessel-tissue kernel joins fac/d at d = req and the chunked sum equals a plain loop."""
    rng = np.random.default_rng(2)
    sources, targets, q = rng.random((9, 3)) * 40, rng.random((13, 3)) * 40, rng.random(9)
    direct = np.zeros(13)
    for i, t in enumerate(targets):
        for s, w in zip(sources, q):
            d = np.linalg.norm(t - s)
            direct[i] += w * (FAC * (1.5 - 0.5 * (d / REQ) ** 2) / REQ if d <= REQ else FAC / d)
    assert np.allclose(point_source_potential(targets, sources, q, REQ, chunk=20), direct, rtol=1e-13)
    inner = FAC * (1.5 - 0.5) / REQ
    assert inner == pytest.approx(FAC / REQ)


@pytest.mark.skipif(not GPU, reason="no CuPy or CUDA device")
def test_point_source_potential_gpu_matches_the_cpu_sum_inside_and_outside_the_core() -> None:
    """The CUDA kernel (float32 arithmetic) equals the float64 sum to 2e-6 relative, with pairs closer than req."""
    rng = np.random.default_rng(4)
    sources, targets, q = rng.random((300, 3)) * 60, rng.random((200, 3)) * 60, rng.random(300)
    cpu = point_source_potential(targets, sources, q, REQ)
    gpu = point_source_potential(targets, sources, q, REQ, device="gpu")
    assert np.abs(gpu - cpu).max() < 2e-6 * np.abs(cpu).max()
    near = point_source_potential(sources[:5] + 1.0, sources[:5], q[:5], REQ)  # separations of 1.7 um, inside req
    inside = point_source_potential(sources[:5] + 1.0, sources[:5], q[:5], REQ, device="gpu")
    assert np.allclose(inside, near, rtol=2e-6)


def test_invalid_arguments_are_rejected() -> None:
    """Unknown dtype or device raises ValueError."""
    axes, _, _ = lattice()
    with pytest.raises(ValueError):
        TissueConvolver(axes, REQ, "float16")
    with pytest.raises(ValueError):
        TissueConvolver(axes, REQ, "float64", "tpu")


@pytest.mark.slow
def test_pt_of_greens_simulate_is_reproduced_from_its_source_strengths() -> None:
    """On a 1.5 mm box of the real tree (consumption 0.1 times the default) pt = g0 + (vessel + tissue sums) / diff.

    The vessel and tissue potentials are each near 200 mmHg and cancel to a field of 1 to 57 mmHg. The remaining
    difference to upstream's pt is its own float32 accumulation and convergence lag, a few 1e-3 mmHg; it is the same
    for the float64 and float32 FFT, so the FFT is not its source.
    """
    greens = pytest.importorskip("greens")
    netflow = pytest.importorskip("netflow")
    from scripts.netflow_to_greens import cut_box

    tree = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
    if not GPU or not greens.has_gpu() or not (tree / "Network.dat").exists():
        pytest.skip("needs the GPU and the real largest tree")
    full = netflow.Network.from_file(tree / "Network.dat")
    flow = netflow.simulate(full, netflow.RheolParams.from_file(tree / "RheolParams.dat"), solver="direct")
    low = np.array([4500.0, 6000.0, 1500.0])
    network, po2 = cut_box(full, flow, low, low + 1500.0, 50.0, 40.0)
    base = greens.SoluteParams()
    params = dataclasses.replace(base, errfac=1e-5, nmax=300, tissparam=(base.tissparam[0] * 0.1, *base.tissparam[1:]))
    r = greens.simulate(network, po2, params, device="gpu")
    assert r.converged
    req, diff, tp = float(np.float32((r.vol * 0.75 / np.pi) ** 0.333333)), params.diff * 1e8, r.tisspoints
    xyz = np.column_stack([r.axt[tp[:, 0]], r.ayt[tp[:, 1]], r.azt[tp[:, 2]]])
    vessel = point_source_potential(xyz, r.ax, r.qv, req, device="gpu") / diff
    strength = np.zeros(r.po2.shape)
    strength[tuple(tp.T)] = r.qt
    for dtype in ("float64", "float32"):
        tissue = TissueConvolver((r.axt, r.ayt, r.azt), req, dtype, "gpu")(strength)[tuple(tp.T)] / diff
        assert np.abs(r.g0 + vessel + tissue - r.pt).max() < 2e-2
    assert np.abs(vessel).max() > 100.0
