"""Tests of the nerve regions of the grid oxygen solver: `solve(consumption_scale=, territory_block=)`, `solve_grid`,
`region_labels` and `scripts/nerve_regions.py` (docs/nerve_regions_spec.md).

  - defaults: NaN everywhere in `consumption_scale` and an all-False block give the result of None bit for bit;
  - analytic: a resolved vessel with a sleeve consuming at a multiple of M0 (zero-order law) against the Krogh-Erlang
    closed form, uptake and the plateau beyond the sleeve; two rates: balance and per-cell consumption sums;
  - territories never claim blocked cells and keep their size;
  - resampling: exact shares against a fine point sampling, axis order and origin with an asymmetric volume, a
    tilted cylinder with a shell keeps its volumes, outside cells are 0, ties go to the lower label;
  - penetration: a thick sleeve with an anoxic front at a finite radius against the closed form, the rate and
    exact-equivalence checks, continuity of the vessel conductance as the scale goes to 0;
  - the depth profile of the core and the nerve inflow (face fluxes) of `scripts.oxygen_whole_tree.region_statistics`;
  - the label file writer; the real tree (skipped without its data): volumes, and no flowing vessel in gap or core.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from greens import Resistance, SoluteParams
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from oxygen_field import CapillaryParams, region_labels, solve, solve_grid
from oxygen_field.physics import wall_resistance
from scripts import nerve_regions
from scripts import oxygen_whole_tree as owt
from tests.test_oxygen_capillary import NERVE, branching_tree
from tests.test_oxygen_field import make_vessels

BOX = ((0.0,) * 3, (400.0,) * 3)
SCALES = np.array([np.nan, 0.1, 1.0, 1.0])  # surroundings, sheath, gap, core
UPTAKE_TOL, PLATEAU_TOL, FLAT_TOL = 0.02, 1.25, 0.03  # sleeve test: 1.5 x the worst measured (0.013, 0.82, 0.019)
REAL = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "nerve_regions.npz"


def write_labels(path: Path, labels: np.ndarray, voxel: tuple, origin: tuple = (0.0, 0.0, 0.0)) -> Path:
    """Write a label file in the format of scripts/nerve_regions.py.

    Args:
        path: File to write.
        labels: uint8 labels, axes (x, y, z).
        voxel: Voxel size (um) per axis.
        origin: Low corner of voxel (0, 0, 0) (um).

    Returns:
        The path.
    """
    np.savez_compressed(path, labels=labels, voxel_size=np.array(voxel), origin=np.array(origin), axis_order="xyz")
    return path


def test_none_nan_and_an_empty_block_give_the_default_result_bit_for_bit() -> None:
    """NaN everywhere (the band rule everywhere) and an all-False block reproduce the result without them exactly:
    field, uptake, consumption, territories; the sums of `cell_consumption` equal `consumption`."""
    net, fr = branching_tree(0)
    kw = {"spacing": 25.0, "box": BOX, "device": "cpu", "params": NERVE, "tissue_distance": 60.0}
    kw["capillary"] = CapillaryParams(perfusion=40.0)
    a = solve(net, fr, **kw)
    shape = a.po2.shape
    b = solve(net, fr, consumption_scale=np.full(shape, np.nan), territory_block=np.zeros(shape, bool), **kw)
    assert np.array_equal(a.po2, b.po2, equal_nan=True) and a.uptake == b.uptake and a.consumption == b.consumption
    assert np.array_equal(a.territory, b.territory) and np.array_equal(a.tissue, b.tissue)
    assert a.cell_consumption is None and b.cell_consumption.sum() == pytest.approx(b.consumption, rel=1e-12)


def test_solve_grid_is_the_grid_of_solve_and_bad_arguments_are_rejected() -> None:
    """`solve_grid` gives the origin and shape that `solve` reports; wrong shapes, a negative scale and a block
    without capillaries are refused."""
    net, fr = branching_tree(1)
    origin, shape = solve_grid(net, fr, 30.0, 50.0)
    r = solve(net, fr, spacing=30.0, margin=50.0, device="cpu", params=NERVE)
    assert shape == r.po2.shape and np.array_equal(origin, r.origin)
    kw = {"spacing": 30.0, "margin": 50.0, "device": "cpu"}
    with pytest.raises(ValueError, match="grid shape"):
        solve(net, fr, consumption_scale=np.zeros((2, 2, 2)), **kw)
    with pytest.raises(ValueError, match="at least 0"):
        solve(net, fr, consumption_scale=np.full(shape, -1.0), **kw)
    with pytest.raises(ValueError, match="needs capillary"):
        solve(net, fr, territory_block=np.zeros(shape, bool), **kw)


@pytest.mark.parametrize("factor", [0.25, 0.5])
def test_a_sleeve_at_a_multiple_of_the_rate_matches_the_krogh_erlang_closed_form(factor: float) -> None:
    """One resolved vessel (40 um), 10 um cells, quasi-2D closed box, zero-order law (Km 1e-4 mmHg). The annulus of
    cell centers between the wall and 60 um beyond it consumes at `factor` times M0, all other cells have scale 0
    (no consumption, so NaN and the band rule are not used). (1) `tissue` is that annulus; (2) the uptake is within
    UPTAKE_TOL of q = factor M0 pi (R^2 - a^2) per length; (3) beyond R + 2 cells the field is flat and within
    PLATEAU_TOL mmHg of the Krogh-Erlang tension at R for the rate factor M0 (the screening length of the vessel
    conductance uses the same rate); (4) the balance holds and `cell_consumption` sums to `consumption`. The
    tolerances are 1.5 times the worst values measured over these cases and seeds (the staircase wall and the
    quantized sleeve edge of 10 um cells set them)."""
    h, d, width, res = 10.0, 40.0, 60.0, Resistance()
    params = SoluteParams(tissparam=(SoluteParams().tissparam[0], 1.0e-4, 0.0))
    k_wall, d_alpha = float(wall_resistance(res, np.array([d]))[0]), params.diff * 1e8
    m0, a = params.tissparam[0] * factor, d / 2
    big_r = a + width
    q_exact = m0 * np.pi * (big_r**2 - a**2)
    p_edge = 80.0 - k_wall * q_exact + m0 * (big_r**2 - a**2) / (4 * d_alpha)
    p_edge -= m0 * big_r**2 * np.log(big_r / a) / (2 * d_alpha)
    assert p_edge > 10.0
    w = np.ceil((big_r + 60.0) / h) * h
    for seed in range(2):
        c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
        net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
        box = ((-w, -w, -2 * h), (w, w, 2 * h))
        origin, shape = solve_grid(net, fr, h, box=box)
        ix, iy, _ = np.indices(shape)
        radial = np.hypot(origin[0] + (ix + 0.5) * h - c[0], origin[1] + (iy + 0.5) * h - c[1])
        scale = np.where((radial <= big_r) & (radial > a), factor, 0.0)
        r = solve(net, fr, params, res, spacing=h, box=box, device="cpu", consumption_scale=scale, max_outer=400)
        assert r.converged and np.array_equal(r.tissue, scale > 0) and r.mass_balance_error < 1e-3
        assert r.cell_consumption.sum() == pytest.approx(r.consumption, rel=1e-12)
        assert abs(r.uptake * 1e12 / (4 * h) / q_exact - 1.0) < UPTAKE_TOL
        flat = r.po2[radial > big_r + 2 * h]
        assert abs(flat.mean() - p_edge) < PLATEAU_TOL and np.ptp(flat) < FLAT_TOL * (80.0 - p_edge)


def test_two_rates_keep_the_balance_and_the_region_consumptions_add_up() -> None:
    """A branching network with capillaries and three regions (scale 1, 0.1, NaN = band rule): the balance holds,
    the per-cell consumptions sum to the total, a region with 0.1 consumes about a tenth per cell of one with 1 at
    the same tension, and the field is nowhere negative."""
    net, fr = branching_tree(0)
    kw = {"spacing": 25.0, "box": BOX, "device": "cpu", "params": NERVE, "tissue_distance": 60.0, "tol": 1e-7}
    kw["capillary"] = CapillaryParams(perfusion=40.0)
    base = solve(net, fr, **kw)
    ix = np.indices(base.po2.shape)[0]
    scale = np.where(ix < 5, 1.0, np.where(ix < 10, 0.1, np.nan))
    r = solve(net, fr, consumption_scale=scale, **kw)
    assert r.converged and r.consumption == pytest.approx(r.uptake + r.capillary_uptake, rel=1e-6)
    cell = r.cell_consumption
    assert cell.sum() == pytest.approx(r.consumption, rel=1e-12)
    parts = [cell[(ix < 5)].sum(), cell[(ix >= 5) & (ix < 10)].sum(), cell[ix >= 10].sum()]
    assert sum(parts) == pytest.approx(r.consumption, rel=1e-12) and parts[1] < parts[0]
    full = r.po2[(ix < 5) & r.tissue]
    rate = lambda p, s: s * NERVE.tissparam[0] * p / (p + NERVE.tissparam[1])
    expected = rate(full, 1.0).sum() * 25.0**3 * 1e-12  # cell volume in um3 to cm3 is 1e-12
    assert cell[(ix < 5) & r.tissue].sum() <= expected * (1 + 1e-9)  # thin vessels take volume out of a cell
    assert np.nanmin(r.po2) >= 0.0


def test_territories_never_claim_blocked_cells_and_keep_their_size() -> None:
    """With a block over half the box every territory cell lies outside it, the tips inside the block are displaced
    to the nearest free cells and hold the same number of cells as without the block (the grid does not clip them
    here), and the oxygen balance holds."""
    net, fr = branching_tree(0)
    kw = {"spacing": 25.0, "box": BOX, "device": "cpu", "params": NERVE, "tol": 1e-7, "balance_tol": 1e-7}
    kw["capillary"] = CapillaryParams(perfusion=40.0)
    free = solve(net, fr, **kw)
    block = np.zeros(free.po2.shape, bool)
    block[:, :, :9] = True  # z below 225 um
    assert (free.territory[block] >= 0).any()  # the block matters
    r = solve(net, fr, territory_block=block, **kw)
    assert r.converged and (r.territory[block] == -1).all() and (r.territory >= 0).sum() > 0
    assert np.array_equal(r.tip_cells, free.tip_cells) and r.consumption == pytest.approx(
        r.uptake + r.capillary_uptake, rel=1e-6
    )


def anoxic_front(factor: float, d: float, params: SoluteParams, res: Resistance) -> tuple:
    """Closed form of one vessel in uniformly consuming tissue with an anoxic front (zero-order law).

    P(r) = P_w + M (r^2 - a^2) / (4 D alpha) - M R^2 ln(r / a) / (2 D alpha) with P(R) = P'(R) = 0, the wall tension
    P_w = 80 - K q and the uptake per length q = M pi (R^2 - a^2); R is the root of P(R) = 0.

    Args:
        factor: Consumption multiple of M0.
        d: Vessel diameter (um).
        params: Oxygen parameters.
        res: Resistance table.

    Returns:
        (front radius R, uptake per length q (U/um), P(r) as a function, wall radius a, M, D alpha).
    """
    k_wall, d_alpha = float(wall_resistance(res, np.array([d]))[0]), params.diff * 1e8
    m0, a = params.tissparam[0] * factor, d / 2

    def tension(r: float, big_r: float) -> float:
        """Tension at radius r of the profile with its front at big_r (the wall value from the uptake)."""
        q = m0 * np.pi * (big_r**2 - a**2)
        return 80.0 - k_wall * q + m0 * (r**2 - a**2) / (4 * d_alpha) - m0 * big_r**2 * np.log(r / a) / (2 * d_alpha)

    front = brentq(lambda big_r: tension(big_r, big_r), a * 1.01, 5000.0)
    return front, m0 * np.pi * (front**2 - a**2), (lambda r: tension(r, front)), a, m0, d_alpha


@pytest.mark.parametrize("factor", [0.5, 1.0])
def test_a_thick_sleeve_with_an_anoxic_front_matches_the_closed_form(factor: float) -> None:
    """One resolved vessel (40 um), 10 um cells, quasi-2D box, zero-order law, every cell consuming at `factor` times
    M0 (`consumption_scale` constant) so that the oxygen runs out at a finite radius R (118 um for 0.5, 91 um for 1)
    well inside the box. Against `anoxic_front` for three offsets of the vessel on the grid: the uptake within 1.5%
    (measured 0.9% at worst), the tension profile between 1.5 cells from the wall and R within 2.5 mmHg (measured
    1.6; it is limited by the staircase wall and the 10 um cells), and the radius where the tension crosses
    0.5 mmHg within 0.5 cell of the closed form (measured below 0.05 cells; it is only read at cell centers)."""
    h, d, res = 10.0, 40.0, Resistance()
    params = SoluteParams(tissparam=(SoluteParams().tissparam[0], 1.0e-4, 0.0))
    front, q_exact, profile, a, _, _ = anoxic_front(factor, d, params, res)
    r_half = brentq(lambda r: profile(r) - 0.5, a, front)
    w = np.ceil((front + 80.0) / h) * h
    for seed in range(3):
        c = np.random.default_rng(seed).uniform(-0.5, 0.5, 2) * h
        net, fr = make_vessels([[c[0], c[1], -2 * h], [c[0], c[1], 2 * h]], [[0, 1]], d, 1.0e9)
        box = ((-w, -w, -2 * h), (w, w, 2 * h))
        origin, shape = solve_grid(net, fr, h, box=box)
        r = solve(
            net,
            fr,
            params,
            res,
            spacing=h,
            box=box,
            device="cpu",
            consumption_scale=np.full(shape, factor),
            max_outer=400,
            tol=1e-7,
        )
        ix, iy, _ = np.indices(shape)
        radial = np.hypot(origin[0] + (ix + 0.5) * h - c[0], origin[1] + (iy + 0.5) * h - c[1])
        mid, rad = r.po2[:, :, 2], radial[:, :, 2]
        assert r.converged and abs(r.uptake * 1e12 / (4 * h) / q_exact - 1.0) < 0.015
        sel = (rad > a + 1.5 * h) & (rad < front - 0.5 * h)
        assert np.abs(mid[sel] - profile(rad[sel])).max() < 2.5
        assert abs(rad[(mid > 0.5) & (rad > a)].max() - r_half) < 0.5 * h
        assert r.po2[radial > front + 2 * h].max() < 1e-6


def test_a_scale_everywhere_equals_the_rate_times_the_scale() -> None:
    """A scale of 0.4 on every cell gives the result of M0 * 0.4 with no scale, to 1e-9 relative (the two paths differ
    only by the rounding of the group weights, measured 1e-13), with capillaries and a band that the scale overrides."""
    net, fr = branching_tree(0)
    low = dataclasses.replace(NERVE, tissparam=(NERVE.tissparam[0] * 0.4, *NERVE.tissparam[1:]))
    kw = {"spacing": 25.0, "box": BOX, "device": "cpu", "tol": 1e-8, "balance_tol": 1e-8}
    kw["capillary"] = CapillaryParams(perfusion=40.0)
    ref = solve(net, fr, low, tissue_distance=None, **kw)
    got = solve(net, fr, NERVE, tissue_distance=60.0, consumption_scale=np.full(ref.po2.shape, 0.4), **kw)
    assert np.allclose(got.po2, ref.po2, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert got.uptake == pytest.approx(ref.uptake, rel=1e-9)
    assert got.consumption == pytest.approx(ref.consumption, rel=1e-9)


def test_a_scale_of_one_on_the_default_consuming_cells_reproduces_the_default() -> None:
    """Scale 1 on exactly the cells that consume by default and NaN elsewhere gives the default result to 1e-9."""
    net, fr = branching_tree(1)
    kw = {"spacing": 25.0, "box": BOX, "device": "cpu", "params": NERVE, "tissue_distance": 60.0, "tol": 1e-8}
    kw["capillary"] = CapillaryParams(perfusion=40.0)
    ref = solve(net, fr, **kw)
    got = solve(net, fr, consumption_scale=np.where(ref.tissue, 1.0, np.nan), **kw)
    assert np.allclose(got.po2, ref.po2, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert np.array_equal(got.tissue, ref.tissue)
    assert got.consumption == pytest.approx(ref.consumption, rel=1e-9)


def test_the_vessel_conductance_is_continuous_as_the_scale_goes_to_zero() -> None:
    """A thin and a resolved vessel run through the whole box, half of it (x < 0) with scale 0 and half with 1. The
    conductance of a vessel has a finite limit for a vanishing tissue rate, so scale 0 must behave as the limit of
    small scales: the uptake and the field with 1e-9 in place of 0 agree to 1e-6 relative (before the fix the groups in
    the zero-scale half were screened as at the full rate, a 4 to 8 percent jump)."""
    net, fr = make_vessels([[-150, 0, -100], [-150, 0, 100], [150, 40, 100]], [[0, 1], [1, 2]], [40.0, 8.0], 1.0e6)
    kw = {"spacing": 10.0, "device": "cpu", "margin": 50.0, "tol": 1e-8, "balance_tol": 1e-6}
    origin, shape = solve_grid(net, fr, 10.0, 50.0)
    x = origin[0] + (np.arange(shape[0]) + 0.5) * 10.0
    half = lambda low: np.broadcast_to(np.where(x < 0, low, 1.0)[:, None, None], shape).copy()
    a, b = solve(net, fr, consumption_scale=half(0.0), **kw), solve(net, fr, consumption_scale=half(1e-9), **kw)
    assert a.converged and b.converged
    assert not any("ring table" in w for w in a.warnings + b.warnings)  # a long decay length is a limit
    assert a.uptake == pytest.approx(b.uptake, rel=1e-6)
    assert np.allclose(a.po2, b.po2, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert a.cell_consumption[x < 0].sum() == 0.0


def synthetic_core(shape: tuple, radius: float) -> np.ndarray:
    """Labels of a core cylinder along x (through both x faces of the grid) inside a gap shell.

    Args:
        shape: Grid shape.
        radius: Core radius in cells; the gap reaches 2.5 cells further.

    Returns:
        uint8 labels 3 (core), 2 (gap), 0.
    """
    _, iy, iz = np.indices(shape)
    rho = np.hypot(iy + 0.5 - shape[1] / 2, iz + 0.5 - shape[2] / 2)
    return np.where(rho < radius, 3, np.where(rho < radius + 2.5, 2, 0)).astype(np.uint8)


def fake_result(labels: np.ndarray, po2: np.ndarray, h: float = 50.0) -> SimpleNamespace:
    """The fields of a FieldResult that `region_statistics` reads, for a synthetic labelled grid.

    Args:
        labels: Region labels.
        po2: Tension (mmHg), shape of labels.
        h: Cell size (um).

    Returns:
        The namespace; consumption 1e-12 cm3/s per nerve cell, no vessel pieces, no capillary source.
    """
    return SimpleNamespace(
        po2=po2, lumen=np.zeros(labels.shape, bool), tissue=labels == 0, spacing=h, origin=np.zeros(3),
        cell_consumption=np.where(labels > 0, 1e-12, 0.0), capillary_source=None,
        piece_position=np.zeros((0, 3)), piece_flux=np.zeros(0),
    )  # fmt: skip


def test_the_core_depth_profile_bins_by_distance_to_the_nearest_non_core_cell() -> None:
    """A core cylinder through both x faces of a (12, 30, 30) grid with PO2 set to 10 - bin, bin being the distance to
    the nearest non-core cell of the grid from a brute-force KD-tree (independent of the distance transform):
    the mean of every bin equals the set value and the counts equal the brute-force counts, so the two x faces of the
    grid do not count as a core surface; with PO2 = 3 - bin `depth_below_1` is the centre of the bin whose mean is 1,
    and 0.0 for a core that is below 1 mmHg in its first bin."""
    shape, h = (12, 30, 30), 50.0
    labels = synthetic_core(shape, 9.0)
    grid = np.indices(shape).reshape(3, -1).T
    core = labels.ravel() == 3
    distance, _ = cKDTree(grid[~core]).query(grid[core])
    bins = np.zeros(labels.size, int)
    bins[core] = np.floor(distance - 0.5).astype(int)
    bins = bins.reshape(shape)
    out = owt.region_statistics(fake_result(labels, (10.0 - bins).astype(float)), labels, SCALES, 3.75e-4, 60.0)
    depth = out["core"]["depth"]
    expected = np.bincount(bins[labels == 3])
    assert [b["count"] for b in depth] == expected.tolist() and len(depth) >= 5
    assert np.allclose([b["mean"] for b in depth], 10.0 - np.arange(len(expected)), atol=1e-5)
    assert [b["depth_um"] for b in depth] == [(k + 0.5) * h for k in range(len(expected))]
    assert out["core"]["depth_below_1"] is None
    out = owt.region_statistics(fake_result(labels, (3.0 - bins).astype(float)), labels, SCALES, 3.75e-4, 60.0)
    assert out["core"]["depth_below_1"] == pytest.approx(2.5 * h, abs=1e-3)
    out = owt.region_statistics(fake_result(labels, np.full(shape, 0.5)), labels, SCALES, 3.75e-4, 60.0)
    assert out["core"]["depth_below_1"] == 0.0


def test_nerve_inflow_sums_the_face_fluxes_across_the_union_boundary() -> None:
    """On a (12, 6, 5) grid with P = x^2 (cell index x, h = 50 um, D alpha 60 U/(um mmHg)) and the union (gap and core)
    the slab x = 3..6: the face at x = 2 | 3 carries P(2) - P(3) = -5 into the union and the face at 6 | 7 carries
    P(7) - P(6) = +13, so the inflow is 8 * (6 * 5 faces) * D alpha h, converted with 1e-12; lumen cells cut a face out;
    the sheath (label 1) slab x = 7..8 adds the faces 8 | 9 (+17) and 6 | 7 (now inside the union: 0) for the
    sheath + gap + core union. The consumption entry is the sum of `cell_consumption` over the union."""
    shape, h, d_alpha = (12, 6, 5), 50.0, 60.0
    labels = np.zeros(shape, np.uint8)
    labels[3:7] = 3
    labels[7:9] = 1
    x = np.indices(shape)[0].astype(float)
    result = fake_result(labels, x**2, h)
    unit = d_alpha * h * 1e-12 * 30
    out = owt.region_statistics(result, labels, SCALES, 3.75e-4, d_alpha)["nerve_inflow"]
    assert out["gap_core"]["inflow"] == pytest.approx(8 * unit, rel=1e-12)
    assert out["sheath_gap_core"]["inflow"] == pytest.approx((-5 + 17) * unit, rel=1e-12)
    assert out["gap_core"]["consumption"] == pytest.approx(4 * 30 * 1e-12)
    gap_core = out["gap_core"]
    assert gap_core["supplied_inside"] == pytest.approx(gap_core["consumption"] - gap_core["inflow"])
    result.lumen[2, 0, 0] = True  # a lumen cell across the boundary removes one face of 30
    out = owt.region_statistics(result, labels, SCALES, 3.75e-4, d_alpha)["nerve_inflow"]
    assert out["gap_core"]["inflow"] == pytest.approx(8 * unit - (-5) * d_alpha * h * 1e-12, rel=1e-12)


def test_the_face_flux_inflow_balances_the_consumption_of_a_union_without_vessels() -> None:
    """A resolved vessel (40 um) in a closed quasi-2D box with every cell consuming (scale 0.25, zero-order law): the
    union of the cells beyond 55 um from the axis holds no vessel, so the diffusive inflow through its inner boundary
    (the face fluxes, computed with D alpha h independently of the solver's matrix) equals its own consumption to
    1e-4 relative (the solver's linear and outer tolerances), and the capillary entry is 0."""
    h, d, res = 10.0, 40.0, Resistance()
    params = SoluteParams(tissparam=(SoluteParams().tissparam[0], 1.0e-4, 0.0))
    box = ((-100.0, -100.0, -20.0), (100.0, 100.0, 20.0))
    net, fr = make_vessels([[0, 0, -20], [0, 0, 20]], [[0, 1]], d, 1.0e9)
    origin, shape = solve_grid(net, fr, h, box=box)
    r = solve(
        net,
        fr,
        params,
        res,
        spacing=h,
        box=box,
        device="cpu",
        consumption_scale=np.full(shape, 0.25),
        tol=1e-6,
        balance_tol=1e-5,
        max_outer=400,
    )
    ix, iy, _ = np.indices(shape)
    radial = np.hypot(origin[0] + (ix + 0.5) * h, origin[1] + (iy + 0.5) * h)
    labels = np.where(radial > 55.0, 3, 0).astype(np.uint8)
    stats = owt.region_statistics(r, labels, SCALES, params.tissparam[0], params.diff * 1e8)
    out = stats["nerve_inflow"]["gap_core"]
    assert r.converged and out["consumption"] > 0 and out["capillary"] == 0.0
    assert out["inflow"] == pytest.approx(out["consumption"], rel=1e-4)


def test_the_face_flux_inflow_and_the_supplies_close_the_budget_when_the_boundary_cuts_vessel_rings() -> None:
    """A capillary solve of a branching tree (thin and resolved vessels, band 60 um, 25 um cells) with a slab union
    (cells x = 6..12) and its complement, both cutting vessel rings. Per union the supply that the solver itself
    reports for its cells is not available, so the budget is closed over the pair: the vessel supply of the union
    (consumption - face inflow - capillary source) plus that of the complement equals the solver's vessel uptake, the
    capillary parts equal the capillary source of each side and add up to `capillary_uptake`, and the two diffusive
    inflows are equal and opposite (all to 1e-6 relative)."""
    net, fr = branching_tree(0)
    r = solve(
        net,
        fr,
        NERVE,
        spacing=25.0,
        box=BOX,
        device="cpu",
        tissue_distance=60.0,
        tol=1e-8,
        balance_tol=1e-8,
        linear_rtol=1e-10,
        capillary=CapillaryParams(perfusion=40.0),
        consumption_scale=np.full((16, 16, 16), np.nan),
    )
    labels = np.zeros(r.po2.shape, np.uint8)
    labels[6:12] = 3
    d_alpha = NERVE.diff * 1e8
    a = owt.region_statistics(r, labels, SCALES, NERVE.tissparam[0], d_alpha)["nerve_inflow"]["gap_core"]
    labels = np.where(labels == 3, 0, 3).astype(np.uint8)
    b = owt.region_statistics(r, labels, SCALES, NERVE.tissparam[0], d_alpha)["nerve_inflow"]["gap_core"]
    assert r.converged and a["capillary"] > 0 and b["capillary"] > 0
    assert a["inflow"] + b["inflow"] == pytest.approx(0.0, abs=1e-6 * a["consumption"])
    assert a["capillary"] + b["capillary"] == pytest.approx(r.capillary_uptake, rel=1e-6)
    assert a["vessels"] + b["vessels"] == pytest.approx(r.uptake, rel=1e-6)
    assert a["consumption"] + b["consumption"] == pytest.approx(r.consumption, rel=1e-9)
    assert a["vessels"] > 0 and b["vessels"] > 0  # both sides hold wall exchange: the boundary cuts the vessels


def brute_shares(labels: np.ndarray, voxel: np.ndarray, origin: np.ndarray, shape: tuple, h: float) -> np.ndarray:
    """Volume share of every label in every solver cell by dense point sampling (independent of the code under test).

    Args:
        labels: Label volume (x, y, z).
        voxel: Voxel size (um) per axis.
        origin: Low corner of solver cell (0, 0, 0) (um).
        shape: Solver grid shape.
        h: Cell size (um).

    Returns:
        Array (4, *shape) of the fractions of each cell's volume holding label 0 (also outside the volume) to 3.
    """
    n = 40
    off = (np.arange(n) + 0.5) / n * h
    share = np.zeros((4, *shape))
    for i in np.ndindex(*shape):
        low = origin + np.array(i) * h
        pts = [low[a] + off for a in range(3)]
        idx = [np.floor(p / voxel[a]).astype(int) for a, p in enumerate(pts)]
        ok = [(ix >= 0) & (ix < labels.shape[a]) for a, ix in enumerate(idx)]
        grid = labels[
            np.clip(idx[0], 0, labels.shape[0] - 1)[:, None, None],
            np.clip(idx[1], 0, labels.shape[1] - 1)[None, :, None],
            np.clip(idx[2], 0, labels.shape[2] - 1)[None, None, :],
        ]
        grid = np.where(ok[0][:, None, None] & ok[1][None, :, None] & ok[2][None, None, :], grid, 0)
        share[:, *i] = np.bincount(grid.ravel(), minlength=4) / n**3
    return share


def test_resampling_agrees_with_dense_sampling_and_keeps_axis_order_and_origin(tmp_path: Path) -> None:
    """An asymmetric volume of voxels 4 x 3 x 5 um (shape 9 x 7 x 5) with random labels 0 to 3 and a solver grid of
    3.3 um cells at an offset origin, partly outside the volume. Each cell's label is the one with the largest share
    by 40^3 point sampling, except where the two largest shares are within 3 percent (sampling error); cells outside
    the volume are 0. Axis order and origin: with 1 um cells on integer corners each cell has the label of the voxel
    that contains it."""
    rng = np.random.default_rng(3)
    voxel = np.array([4.0, 3.0, 5.0])
    labels = rng.integers(0, 4, (9, 7, 5)).astype(np.uint8)
    path = write_labels(tmp_path / "r.npz", labels, tuple(voxel), (1.0, -2.0, 0.5))
    origin, shape, h = np.array([-3.0, -5.3, -2.0]), (14, 10, 9), 3.3
    got = region_labels(path, origin, shape, h)
    share = brute_shares(labels, voxel, origin - np.array([1.0, -2.0, 0.5]), shape, h)
    top = np.sort(share, axis=0)
    sure = (top[-1] - top[-2]) > 0.03
    assert got.dtype == np.uint8 and got.shape == shape and sure.sum() > 0.8 * sure.size
    assert (got[sure] == share.argmax(axis=0)[sure]).all()
    # cells wholly outside the volume
    far = region_labels(path, np.array([500.0, 500.0, 500.0]), (3, 3, 3), h)
    assert not far.any()
    # integer-aligned 1 um cells: the label of the containing voxel (volume origin at (1, -2, 0.5): shift by it)
    start = np.array([1.0, -2.0, 0.5])
    got = region_labels(path, start, (36, 21, 25), 1.0)
    ix = np.indices(got.shape)
    expected = labels[
        np.floor((ix[0] + 0.5) / 4).astype(int), np.floor((ix[1] + 0.5) / 3).astype(int),
        np.floor((ix[2] + 0.5) / 5).astype(int),
    ]  # fmt: skip
    assert np.array_equal(got, expected)


def test_a_tie_between_a_label_and_the_outside_goes_to_the_lower_label(tmp_path: Path) -> None:
    """Voxels 10 um, a label-3 slab filling x in [10, 20): a cell [15, 25) holds 5 um of it and 5 um outside the slab,
    an exact tie, which goes to 0; a cell [14, 24) holds 6 um and gets 3; two non-zero labels tie: the lower wins."""
    labels = np.zeros((3, 1, 1), np.uint8)
    labels[1] = 3
    path = write_labels(tmp_path / "t.npz", labels, (10.0, 10.0, 10.0))
    one = lambda x: region_labels(path, np.array([x, 0.0, 0.0]), (1, 1, 1), 10.0)[0, 0, 0]
    assert (one(5.0), one(15.0), one(14.0), one(10.0)) == (0, 0, 3, 3)
    labels = np.zeros((2, 1, 1), np.uint8)
    labels[0], labels[1] = 2, 3
    path = write_labels(tmp_path / "u.npz", labels, (10.0, 10.0, 10.0))
    assert region_labels(path, np.array([5.0, 0.0, 0.0]), (1, 1, 1), 10.0)[0, 0, 0] == 2


@pytest.mark.parametrize("h", [50.0, 25.0])
def test_a_tilted_cylinder_with_a_shell_keeps_its_volumes(tmp_path: Path, h: float) -> None:
    """Core (label 3) and shell (label 1) around a tilted axis in a 40 x 30 x 24 voxel volume of 41 x 20.6 x 24 um
    voxels, resampled to 50 and 25 um cells at an offset origin: each region's volume is within 3 percent of the
    voxel volume (boundary cells split by majority; measured below 1)."""
    voxel = np.array([41.2, 20.6, 24.0])
    n = np.array([40, 30, 24])
    pts = (np.indices(tuple(n)).T.reshape(-1, 3) + 0.5) * voxel
    axis = np.array([1.0, 0.25, 0.1])
    axis /= np.linalg.norm(axis)
    c0 = n * voxel / 2
    rel = pts - c0
    radial = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    labels = np.where(radial < 150.0, 3, np.where(radial < 220.0, 1, 0)).astype(np.uint8)
    labels = labels.reshape(tuple(n[::-1])).transpose(2, 1, 0)
    path = write_labels(tmp_path / "c.npz", labels, tuple(voxel))
    origin = np.array([-13.0, -9.0, -4.0])
    shape = tuple(int(np.ceil((n[a] * voxel[a] - origin[a]) / h)) + 1 for a in range(3))
    got = region_labels(path, origin, shape, h)
    for label in (1, 3):
        v_ref, v_got = (labels == label).sum() * voxel.prod(), (got == label).sum() * h**3
        assert abs(v_got / v_ref - 1.0) < 0.03
    assert not (got[:, :, :] == 2).any()


def test_the_label_file_writer_reads_the_geometry_from_the_info_files_and_checks_the_masks(tmp_path: Path) -> None:
    """Three small masks become labels 1, 2, 3 in axes (x, y, z) with the voxel sizes and origin of the info files, axis
    order and the SHA-256 of each input; an overlap, disagreeing info files, a missing info file and another axis
    order are refused."""
    shape = (4, 3, 5)  # the masks' axes (x, z, y)
    info = {"axis_order": ["x", "z", "y"], "shape": list(shape), "pixel_um": {"x": 41.5, "z": 24.0, "y": 20.5},
            "origin_um": [1.0, 2.0, 3.0]}  # fmt: skip
    for name in ("core", "sheath"):
        (tmp_path / f"{name}_mask_info.json").write_text(json.dumps(info), encoding="utf-8")
    masks = {name: np.zeros(shape, bool) for name in ("core", "gap", "sheath")}
    masks["core"][0, 0, 0] = masks["gap"][1, 1, 2] = masks["sheath"][3, 2, 4] = True
    for name, mask in masks.items():
        np.save(tmp_path / f"{name}_mask.npy", mask)
    out = tmp_path / "out.npz"
    nerve_regions.main(["--masks", str(tmp_path), "--out", str(out)])
    with np.load(out) as f:
        assert f["labels"].shape == (4, 5, 3) and str(f["axis_order"]) == "xyz"
        assert f["labels"][0, 0, 0] == 3 and f["labels"][1, 2, 1] == 2 and f["labels"][3, 4, 2] == 1
        assert f["labels"].sum() == 6 and np.allclose(f["voxel_size"], [41.5, 20.5, 24.0])
        assert np.allclose(f["origin"], [1.0, 3.0, 2.0])
        assert str(f["sha256_core"]) == hashlib.sha256((tmp_path / "core_mask.npy").read_bytes()).hexdigest()
    for change, message in (({"pixel_um": {"x": 40.0, "z": 24.0, "y": 20.5}}, "disagree"),
                            ({"axis_order": ["x", "y", "z"]}, "axis order")):  # fmt: skip
        (tmp_path / "sheath_mask_info.json").write_text(json.dumps(info | change), encoding="utf-8")
        if "axis_order" in change:
            (tmp_path / "core_mask_info.json").write_text(json.dumps(info | change), encoding="utf-8")
        with pytest.raises(SystemExit, match=message):
            nerve_regions.main(["--masks", str(tmp_path), "--out", str(out)])
    (tmp_path / "sheath_mask_info.json").unlink()
    with pytest.raises(SystemExit, match="missing"):
        nerve_regions.main(["--masks", str(tmp_path), "--out", str(out)])
    (tmp_path / "sheath_mask_info.json").write_text(json.dumps(info), encoding="utf-8")
    (tmp_path / "core_mask_info.json").write_text(json.dumps(info), encoding="utf-8")
    masks["gap"][0, 0, 0] = True
    np.save(tmp_path / "gap_mask.npy", masks["gap"])
    with pytest.raises(SystemExit, match="overlaps"):
        nerve_regions.main(["--masks", str(tmp_path), "--out", str(out)])


@pytest.mark.skipif(not REAL.is_file(), reason="the real label file is not built (scripts/nerve_regions.py)")
@pytest.mark.parametrize("h", [50.0, 25.0])
def test_the_real_labels_keep_the_volumes_of_the_label_file(h: float) -> None:
    """At 50 and 25 um the volume of each label on the solver grid is within 1 percent of its volume in the label file
    (voxel count times voxel volume; measured 0.1 to 0.3 percent at 50 um), over a grid that covers the whole file."""
    with np.load(REAL) as f:
        voxel, labels = f["voxel_size"], f["labels"]
    expected = {k: float((labels == k).sum() * voxel.prod() * 1e-9) for k in (1, 2, 3)}
    shape = tuple(int(np.ceil(e / h)) for e in np.array(labels.shape) * voxel)
    got = region_labels(REAL, np.array([-10.0, -7.0, -3.0]), shape, h)
    for label, volume in expected.items():
        assert abs((got == label).sum() * (h * 1e-3) ** 3 / volume - 1.0) < 0.01


@pytest.mark.skipif(
    not (REAL.is_file() and (owt.TREE / "Network.dat").is_file()), reason="the real tree or label file is absent"
)
def test_no_flowing_vessel_of_the_real_tree_lies_in_the_gap_or_the_core() -> None:
    """Points every 10 um along every flowing segment of the real tree, looked up in the label file at its own
    voxel size (no resampling): none lies in a core voxel (the spec's check), and at most 0.01 percent lie in a gap
    voxel. The outline is automatic and a vessel on the inside of the sheath can cross a step of its inner edge
    (sheath version five: 3 of 87,040 points of one 64 um vessel at x = 15.3 mm, about 120 um inside the gap); a
    registration error such as swapped y and z puts hundreds of vessel pieces into the gap and the core."""
    import netflow

    net = netflow.Network.from_file(owt.TREE / "Network.dat")
    flow = netflow.simulate(net, netflow.RheolParams.from_file(owt.TREE / "RheolParams.dat"), solver="direct")
    ids = np.flatnonzero(flow.flowing & np.isfinite(flow.network.q) & (flow.network.q != 0.0))
    with np.load(REAL) as f:
        labels, voxel, origin = f["labels"], f["voxel_size"], f["origin"]
    start, end = net.cnode[flow.ista[ids]], net.cnode[flow.iend[ids]]
    steps = np.maximum(np.ceil(np.linalg.norm(end - start, axis=1) / 10.0).astype(int), 1)
    t = np.concatenate([np.arange(n + 1) / n for n in steps])
    owner = np.repeat(np.arange(len(ids)), steps + 1)
    points = start[owner] + t[:, None] * (end - start)[owner]
    index = np.floor((points - origin) / voxel).astype(int)
    inside = ((index >= 0) & (index < np.array(labels.shape))).all(axis=1)
    found = labels[tuple(index[inside].T)]
    assert inside.sum() > 0 and not (found == 3).any()
    assert (found == 2).sum() <= 1.0e-4 * len(found)


def write_small_masks(folder: Path, shape: tuple) -> None:
    """Write tiny core, gap and sheath masks and their info files (voxels 10 um, axes x, z, y) into a folder.

    Args:
        folder: Folder to fill.
        shape: Mask shape (x, z, y).
    """
    info = {"axis_order": ["x", "z", "y"], "shape": list(shape), "pixel_um": {"x": 10.0, "z": 10.0, "y": 10.0},
            "origin_um": [0.0, 0.0, 0.0]}  # fmt: skip
    for name in ("core", "sheath"):
        (folder / f"{name}_mask_info.json").write_text(json.dumps(info), encoding="utf-8")
    for name in ("core", "gap", "sheath"):
        mask = np.zeros(shape, bool)
        mask[1, 2, 2] = name == "core"
        mask[0, 0, 0] = name == "gap"
        mask[2, 5, 5] = name == "sheath"
        np.save(folder / f"{name}_mask.npy", mask)


def test_the_rim_exclusion_volume_follows_the_angle_convention_and_resamples(tmp_path: Path) -> None:
    """Masks of 3 frames x 6 z x 6 y voxels of 10 um, the centre of every frame at (z, y) = (25, 25) um (the centre of
    voxel k = 2, j = 2), and in frame 1 the degrees 80 to 100 excluded. Degree 0 is +y and 90 is +z, so in frame 1 the
    voxel one step in +z from the centre (angle 90) is excluded, the voxel one step in +y (angle 0), the voxel in -z
    (angle 270) and the same voxel in frames 0 and 2 are not. The file records the hashes of both inputs, `rim_excluded`
    has the axes (x, y, z) of `labels`, and `region_labels(key="rim_excluded")` returns the flags at the file's own cell
    size and, at half the cell size, each flag twice."""
    shape = (3, 6, 6)
    write_small_masks(tmp_path, shape)
    flags = np.zeros((3, 360), bool)
    flags[1, 80:101] = True
    np.save(tmp_path / "flags.npy", flags)
    np.save(tmp_path / "centre.npy", np.tile([25.0, 25.0], (3, 1)))
    out = tmp_path / "out.npz"
    nerve_regions.main(
        ["--masks", str(tmp_path), "--out", str(out), "--rim-exclusion", str(tmp_path / "flags.npy"),
         "--centre-line", str(tmp_path / "centre.npy")]
    )  # fmt: skip
    with np.load(out) as f:
        rim = f["rim_excluded"]
        assert rim.shape == f["labels"].shape == (3, 6, 6) and rim.dtype == np.uint8
        assert str(f["sha256_rim_exclusion"]) == hashlib.sha256((tmp_path / "flags.npy").read_bytes()).hexdigest()
        assert str(f["sha256_centre_line"]) == hashlib.sha256((tmp_path / "centre.npy").read_bytes()).hexdigest()
    # rim axes (x, y, z): index [frame, y, z]; the voxel at z index 3, y index 2 is one step in +z from the centre
    assert rim[1, 2, 3] == 1 and rim[1, 3, 2] == 0 and rim[1, 2, 1] == 0 and rim[0, 2, 3] == 0 and rim[2, 2, 3] == 0
    assert rim[1, 3, 3] == 0 and rim[1, 2, 2] == 0  # 45 degrees and the centre voxel (angle 0) are not excluded
    assert rim[0].sum() == rim[2].sum() == 0 and 0 < rim[1].sum() < rim[1].size  # a wedge of frame 1 only
    assert np.array_equal(region_labels(out, np.zeros(3), (3, 6, 6), 10.0, "rim_excluded"), rim)
    fine = region_labels(out, np.zeros(3), (6, 12, 12), 5.0, "rim_excluded")
    assert np.array_equal(fine, np.repeat(np.repeat(np.repeat(rim, 2, 0), 2, 1), 2, 2))
    np.save(tmp_path / "bad.npy", np.zeros((2, 360), bool))
    with pytest.raises(SystemExit, match="rim-exclusion"):
        nerve_regions.main(
            ["--masks", str(tmp_path), "--out", str(out), "--rim-exclusion", str(tmp_path / "bad.npy"),
             "--centre-line", str(tmp_path / "centre.npy")]
        )  # fmt: skip


def test_the_core_depth_profile_is_also_reported_without_the_excluded_surface() -> None:
    """The synthetic core cylinder of the depth test with the rim flagged for x < 4 (the nearest surface of a core cell
    lies in its own x plane, so the flag is unambiguous): `depth_reliable` equals the brute-force profile of the core
    cells with x >= 4 only, the excluded fraction of the surface layer matches, and `depth_below_1_reliable` follows
    the same rule as `depth_below_1`. Without `rim` the entries are absent."""
    shape, h = (12, 30, 30), 50.0
    labels = synthetic_core(shape, 9.0)
    grid = np.indices(shape).reshape(3, -1).T
    core = labels.ravel() == 3
    distance, _ = cKDTree(grid[~core]).query(grid[core])
    bins = np.zeros(labels.size, int)
    bins[core] = np.floor(distance - 0.5).astype(int)
    bins = bins.reshape(shape)
    po2 = (3.0 - bins).astype(float)
    rim = np.zeros(shape, bool)
    rim[:4] = True
    out = owt.region_statistics(fake_result(labels, po2), labels, SCALES, 3.75e-4, 60.0, rim)["core"]
    keep = (labels == 3) & ~rim
    expected = np.bincount(bins[keep], minlength=bins.max() + 1)
    assert [b["count"] for b in out["depth_reliable"]] == expected.tolist()
    assert np.allclose([b["mean"] for b in out["depth_reliable"]], 3.0 - np.arange(len(expected)), atol=1e-5)
    surface = (labels == 3) & (bins == 0)
    assert out["surface_excluded_fraction"] == pytest.approx(float((surface & rim).sum() / surface.sum()))
    assert out["depth_below_1_reliable"] == pytest.approx(2.5 * h, abs=1e-3) == out["depth_below_1"]
    plain = owt.region_statistics(fake_result(labels, po2), labels, SCALES, 3.75e-4, 60.0)["core"]
    assert "depth_reliable" not in plain
