"""Whole-field oxygen solver: `solve` computes steady oxygen tension in the tissue around a flowing vessel network
on a uniform cell-centered grid, and in the blood along the network, with the physics of GreensV4_GPU.

Equations (units and conversions in physics.py, vessel coupling in coupling.py, blood pass in blood.py):
  tissue:  D alpha laplacian(P) = M0 P / (P + Km)   in every tissue cell, zero flux on the box faces,
  blood:   convective flux Q C(P, Hd) along the flow graph, wall exchange (P_blood - P_cell) * g with the cells.
Outer (Picard) iteration: the consumption is linearized as k(P_old) P with the secant slope k = M0 / (P_old + Km),
the same k sets the screening length of the vessel coupling (`Coupling.conductance`); the tissue system is solved by
multigrid-preconditioned CG (multigrid.py) with the blood tensions of the last blood pass in the Robin terms, then the
blood pass is repeated with the new cell values. The linear system is symmetric positive definite but not an M-matrix
(the ring coupling of line sources has positive off-diagonal entries), so the solution can undershoot zero by a small
amount (and, at thin vessels next to wide ones, exceed the highest blood tension by a little:
`FieldResult.overshoot`); it is clamped at zero and the size of the clamp is reported (`FieldResult.clamped`) and
counts as a change. It stops when the change of the tissue and of the blood tension AND the clamp are below
`tol * pref`, the linear solves reached their tolerance, and the oxygen balance (uptake from the blood against
consumption in the tissue) is below `balance_tol`; otherwise `converged` is False.

Deliberate differences from the Green's function method (GreensV4_GPU):
  1. The domain is the bounding box of the network plus a margin (or an explicit box), all of it tissue, with no flux
     across the box faces (Green's: infinite domain, tissue inside a hull around the vessels).
  2. Wide vessels (diameter >= switch_factor * spacing) are resolved: cells inside the lumen are blood, not tissue.
  3. There is no capillary supply term. It can be added as a term k_cap (P_cap - P) per cell: k_cap h^3 / (D alpha h)
     goes into `lumped` (the diagonal) and k_cap P_cap h^3 / (D alpha h) into the right-hand side `rhs` below.
  4. Thin vessels are ring-kernel line sources on the grid (coupling.py) instead of Green's self-interaction kernels.
  5. Blood pieces: upstream cuts segments into pieces of at most maxl; here `max_length` (default = spacing); the
     exchange of a thin piece is spread from rings sampled every spacing or less along it, so any piece length works.
  6. With `tissue_distance` only the cells within that distance of a vessel wall consume oxygen (`tissue_mask`, the
     point set that the FFT Green's solver `greens_fft` uses as its tissue); the other cells of the box stay active,
     diffusing cells without consumption, so the result differs from a domain cut at the distance (measurements in
     the docstring of `solve`).
  7. With `capillary` every outflow tip of the flow graph gets a lumped capillary compartment coupled to a territory
     of cells (capillary.py): the territory cells consume oxygen like the near-vessel band, the compartment takes
     oxygen from the blood arriving at the tip and gives it to its cells, and the oxygen balance becomes vessel
     uptake + capillary uptake = consumption. Every cell of a territory has its own capillary blood balance with its
     own tissue tension (`capillary.exchange`); the cell uptake U_c is linearized at the last outer iteration,
     U_c = U0_c - A_c (P_c - P0_c), which puts A_c on the diagonal and U0_c + A_c P0_c into the right-hand side (no
     coupling between cells, the matrix stays symmetric positive definite). The fixed point is the model of
     capillary.py; the change of the venous tension of the tips that hold cells counts as a blood change.
     With `reference_territories` the territories (cells and conductances) are those of a reference run instead of
     being built from this run's flows (capillary.py, spec: "Territories from a reference run").
     With `CapillaryParams.advected` the capillary blood instead flows from cell to cell on a fixed Darcy flow, built
     once after the territories, and `advect` (advection.py) replaces `exchange` in every outer iteration; the change
     of the blood tension in the cells also counts as a blood change, and `FieldResult.capillary_po2` is filled.
Segments with q = 0 or that are not flowing carry no oxygen and exchange none.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from greens import Resistance, SoluteParams
from netflow import FlowResult, Network

from .advection import FLOW_RTOL, advect, fixed_flow
from .blood import BloodPass
from .capillary import (
    MIN_TERRITORY_CELLS,
    CapillaryParams,
    ReferenceTerritories,
    exchange,
    given_territories,
    territories,
)
from .coupling import LAMBDA_OVER_H, build_exchange, tissue_mask
from .multigrid import Multigrid
from .physics import (
    DIFF_TO_UNIT,
    FLOW_TO_UM3_PER_S,
    UNIT_TO_CM3_PER_S,
    Blood,
    wall_resistance,
)

# Relative hematocrit mismatch at a junction above which the flow result is rejected (upstream's threshold); smaller
# mismatches only produce a warning and are reported in FieldResult.junction_source.
MAX_HD_MISMATCH = 0.01
# A warning is issued when the hypoxic decay length sqrt(D alpha Km / M0) is below this many cells (Michaelis-Menten
# consumption): there the one-rate wall conductance of resolved and thin vessels reads a few percent high (message).
MIN_HYPOXIC_DECAY_CELLS = 0.5
# Smallest M0 multiple that the exchange groups see (consumption_scale): the conductance of a vessel group has a finite
# limit for a vanishing tissue rate (screening length to infinity); at this floor it differs from the limit by about
# 1e-9 to 5e-9 relative (face and line groups of the test vessels), and the floor keeps the rate away from 0.
MIN_GROUP_RATE = 1.0e-12
# A warning is issued when a tissue cell lies more than this many mmHg above the highest blood tension.
MAX_OVERSHOOT = 1.0
# A warning is issued when more than this fraction of the resolved wall area belongs to chains whose true wall area
# exceeds EXTREME_WALL_FACTOR times the area of their voxel faces (the real tree at 50 um: 3 percent above 3).
EXTREME_WALL_FACTOR = 3.0
MAX_EXTREME_WALL_AREA = 0.10


@dataclass
class FieldResult:
    """Result of the whole-field solver. Segment arrays have one entry per segment of the input network (NaN for
    segments that carry no flow); piece arrays have one entry per blood piece (a vessel point).

    Attributes:
        po2: Tissue oxygen tension, shape (nx, ny, nz), NaN in lumen cells (mmHg). Axes x, y, z of the network. Where
            `tissue` is False (cells outside `tissue_distance`) it is the value of a conductor that does not
            consume oxygen: keep it out of tissue statistics.
        origin: Coordinates of the low corner of cell (0, 0, 0) (um); cell (i, j, k) is centered at
            origin + (i + 0.5, j + 0.5, k + 0.5) * spacing.
        spacing: Cell size (um).
        lumen: True for lumen cells of resolved vessels, same shape as po2.
        tissue: True for the cells that consume oxygen: every cell outside the lumen, or with `tissue_distance` those
            within that distance of a vessel wall (and outside the lumen cells); same shape as po2.
        piece_segment: Segment (index into the input network) of each piece.
        piece_position: Midpoint of each piece, shape (npiece, 3) (um).
        piece_length: Length of each piece (um).
        piece_po2: Blood oxygen tension at the midpoint of each piece (mmHg).
        piece_wall_po2: Mean oxygen tension just outside the vessel wall at each piece (mmHg): the mean blood tension
            minus K times the flux per wall length (NaN for pieces that exchange nothing).
        piece_flux: Oxygen leaving the blood in each piece (cm3 O2 / s).
        segment_po2: Length-weighted mean blood oxygen tension of each segment (mmHg).
        segment_flux: Oxygen leaving the blood in each segment (cm3 O2 / s).
        uptake: Total oxygen leaving the blood (cm3 O2 / s).
        consumption: Total oxygen consumed in the tissue (cm3 O2 / s).
        mass_balance_error: |uptake - consumption| / consumption.
        inflow, outflow: Oxygen entering at the inflow nodes and leaving at the outflow nodes of the network
            (cm3 O2 / s); inflow - outflow equals uptake up to the oxygen created at junctions.
        junction_source: Oxygen created at junctions by a hematocrit that is not conserved there (cm3 O2 / s,
            = uptake - (inflow - outflow)); zero for a consistent flow solution.
        overshoot: Largest tissue tension above the highest blood tension (inlet value or any piece), mmHg, >= 0. The
            exact solution has none (maximum principle); the ring coupling of thin vessels (positive off-diagonal
            entries) produces a little next to wide vessels. Measured on the real tree at 50 um (17.9 million cells):
            default parameters (inlet 80 mmHg): 1.18 mmHg in 1 cell, which is 4.2 mmHg above the nearest blood piece;
            human parameters of `scripts/oxygen_defaults.py` (inlet 75 mmHg): 6.33 mmHg, 6 cells above the blood (4
            of them by more than 1 mmHg), the worst 9.4 mmHg above the nearest blood piece.
            A warning names the number of cells more than 1 mmHg above the blood.
        clamped: Magnitude of the most negative tissue tension before the clamp at zero in the last iteration (mmHg),
            0 when no cell was negative.
        converged: True if the outer iteration met all four stopping criteria: the change of tissue and blood tension
            and the clamp below `tol * pref`, the linear residual at its tolerance, and the balance error below
            `balance_tol`.
        iterations: Outer iterations performed.
        linear_iterations: CG iterations of every outer iteration.
        linear_residuals: Final relative residual of the CG solve of every outer iteration.
        history: Per outer iteration: max tissue change, max blood change (mmHg) and mass balance error.
        timings: Seconds spent in setup, tissue solves, blood passes and in total; with `capillary.advected` also in
            the capillary sweeps ("capillary").
        gpu_memory: Bytes held by the CuPy memory pool at the end (0 on the CPU).
        wall_factor: For each resolved chain (wide segments joined at nodes of degree two), its true wall area divided
            by the area of its voxel wall faces under the face rule (the staircase correction applied to the face
            areas; 1 for a perfect cylinder, above 1 where faces are lost to end caps and bends).
        wall_area: True wall area of those chains (um2), the weights of `wall_factor`.
        warnings: Messages: junction hematocrit, pieces outside the box, regimes outside the validated range
            (hypoxic decay length, ring table), extreme wall factors, a stalled or unconverged iteration, clipped or
            tiny territories and venous tensions below 1 mmHg.
        capillary_uptake: Oxygen taken from the blood by the capillary compartments (cm3 O2 / s); 0 without
            `capillary`. `uptake` stays the uptake of the resolved vessels, and `uptake + capillary_uptake` equals
            `consumption` (`mass_balance_error` is the relative difference).
        venous_outflow: Oxygen leaving the compartments with the venous blood (cm3 O2 / s), `outflow` minus
            `capillary_uptake`; equal to `outflow` without `capillary`.
        tip_node: Node index of every outflow tip with a compartment, shape (ntip,); the tip arrays below follow it.
        tip_flow: Blood flow into the tip (nl/min).
        tip_capillaries: Number of capillaries N_i = flow / capillary flow.
        tip_volume: Territory volume V_i (um3).
        tip_position: Coordinates of every tip (um), shape (ntip, 3); `reference_territories` of a later run compare
            them to check that the nodes mean the same tips.
        tip_conductance: Exchange conductance G_i of the compartment (U/mmHg), 0 where it holds no cell; a run with
            `reference_territories` takes it from the reference.
        tip_cells: Number of cells the territory holds (fewer than round(V_i / h^3) where the grid clips it).
        tip_po2_in: Blood tension entering the compartment (mmHg).
        tip_po2_venous: Venous tension of the compartment, the tension of the content mix of its cells' outflows
            (mmHg).
        tip_uptake: Oxygen uptake of the compartment, the sum over its cells (cm3 O2 / s).
        territory: Index of the tip whose territory holds each cell, -1 outside every territory, shape of po2 (the
            lowest index where balls overlap; display only); None without `capillary`.
        capillary_source: Oxygen the capillary blood gives to every cell (cm3 O2 / s per cell, summed over the
            territories of a cell where balls overlap; negative where the cell loads its blood, 0 outside the
            territories), shape of po2; None without `capillary`. Its sum is `capillary_uptake`.
        capillary_po2: Tension of the capillary blood leaving every territory cell (mmHg, float64, shape of po2), NaN
            outside the territories and in cells that get no blood; None unless `capillary.advected`.
        capillary_flow: Quality of the capillary (Darcy) flow solve: "residual" (relative residual), "deviation"
            (largest |effective - balanced sink| / balanced sink), "unfed" (territory cells without blood) and
            "levels" (length of the sweep order); None unless `capillary.advected`.
        cell_consumption: Oxygen consumed in every cell (cm3 O2 / s, float64, shape of po2); None without
            `consumption_scale`. Its sum is `consumption`.
    """

    po2: np.ndarray
    origin: np.ndarray
    spacing: float
    lumen: np.ndarray
    tissue: np.ndarray
    piece_segment: np.ndarray
    piece_position: np.ndarray
    piece_length: np.ndarray
    piece_po2: np.ndarray
    piece_wall_po2: np.ndarray
    piece_flux: np.ndarray
    segment_po2: np.ndarray
    segment_flux: np.ndarray
    uptake: float
    consumption: float
    mass_balance_error: float
    inflow: float
    outflow: float
    junction_source: float
    clamped: float
    overshoot: float
    converged: bool
    iterations: int
    linear_iterations: list[int]
    linear_residuals: list[float]
    history: list[tuple[float, float, float]]
    timings: dict[str, float]
    gpu_memory: int
    wall_factor: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wall_area: np.ndarray = field(default_factory=lambda: np.zeros(0))
    warnings: list[str] = field(default_factory=list)
    venous_outflow: float = 0.0
    capillary_uptake: float = 0.0
    tip_node: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    tip_flow: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tip_capillaries: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tip_volume: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tip_conductance: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tip_position: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    tip_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    tip_po2_in: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tip_po2_venous: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tip_uptake: np.ndarray = field(default_factory=lambda: np.zeros(0))
    territory: np.ndarray | None = None
    capillary_source: np.ndarray | None = None
    cell_consumption: np.ndarray | None = None
    capillary_po2: np.ndarray | None = None
    capillary_flow: dict[str, float] | None = None


def solve_grid(
    network: Network,
    flow_result: FlowResult,
    spacing: float = 50.0,
    margin: float | tuple[float, float, float] = 100.0,
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Origin and shape of the grid that `solve` builds, so that per-cell inputs (`consumption_scale`,
    `territory_block`) can be prepared before the solve.

    Args:
        network: Network with node coordinates (um) and segment diameters (um).
        flow_result: Flow solution of the network (the flowing segments set the bounding box).
        spacing: Cell size (um).
        margin: Tissue added around the vessels on every side (um); one value or one per axis.
        box: Low and high corner of the tissue box (um), used instead of the bounding box plus margin when given.

    Returns:
        (origin, shape): low corner of cell (0, 0, 0) (um) and the number of cells per axis (x, y, z).

    Raises:
        ValueError: If the network has no flowing segment.
    """
    q_all = flow_result.network.q
    ids = np.flatnonzero(flow_result.flowing & np.isfinite(q_all) & (q_all != 0.0))
    if len(ids) == 0:
        raise ValueError("the network has no flowing segment")
    forward = q_all[ids] > 0.0
    start = network.cnode[np.where(forward, flow_result.ista[ids], flow_result.iend[ids])]
    end = network.cnode[np.where(forward, flow_result.iend[ids], flow_result.ista[ids])]
    radius = network.diam[ids].astype(float).max() / 2.0
    if box is None:
        lo = np.minimum(start, end).min(0) - radius - np.asarray(margin, float)
        hi = np.maximum(start, end).max(0) + radius + np.asarray(margin, float)
    else:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    h = float(spacing)
    shape = tuple(int(n) for n in np.ceil((hi - lo) / h - 1.0e-9))
    return lo - (np.array(shape) * h - (hi - lo)) / 2.0, shape


def solve(
    network: Network,
    flow_result: FlowResult,
    params: SoluteParams | None = None,
    resistance: Resistance | None = None,
    spacing: float = 50.0,
    inlet_po2: float = 80.0,
    margin: float | tuple[float, float, float] = 100.0,
    box: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    tissue_distance: float | None = None,
    device: str = "gpu",
    switch_factor: float = 2.0,
    max_length: float | None = None,
    tol: float = 1.0e-4,
    balance_tol: float = 1.0e-3,
    max_outer: int = 200,
    linear_rtol: float = 1.0e-8,
    linear_maxit: int = 200,
    relax: float = 1.0,
    multigrid: dict | None = None,
    capillary: CapillaryParams | None = None,
    consumption_scale: np.ndarray | None = None,
    territory_block: np.ndarray | None = None,
    reference_territories: ReferenceTerritories | None = None,
) -> FieldResult:
    """Solve for the oxygen field of a flowing vessel network (see the module docstring).

    Args:
        network: Network with node coordinates (um) and segment diameters (um); geometry only.
        flow_result: Flow solution of the same network: which segments flow, their node indices, and (in
            flow_result.network) the flow q in nl/min (positive from the start to the end node) and Hd.
        params: Oxygen parameters, defaults to SoluteParams().
        resistance: Wall resistance table, defaults to Resistance(); it must not be empty.
        spacing: Cell size (um).
        inlet_po2: Oxygen tension of blood at every inflow node (mmHg).
        margin: Tissue added around the vessels on every side (um); one value or one per axis.
        box: Low and high corner of the tissue box (um), used instead of the bounding box plus margin when given; the
            grid covers it with whole cells centered on it (so it can be up to one cell larger per axis). Vessel
            pieces outside the grid exchange nothing with it (their blood still flows and keeps its oxygen); the
            result warns how many pieces are partly or fully outside.
        tissue_distance: None (default): every cell outside the lumen consumes oxygen. A number (um): only the cells
            whose center lies within that distance of the wall of a flowing segment (`tissue_mask`) and outside the
            lumen cells of resolved vessels consume (a thin vessel only lowers the tissue volume of its cells, as
            without a distance); the other cells of the box stay active diffusing cells with zero consumption (not
            removed from the domain). The same array sets the diagonal of the tissue system and the
            reported consumption, so the oxygen balance holds. A large distance gives exactly the default result.
            Measured on the real tree at 50 um with the human parameters (inlet 75 mmHg), for 100, 150, 250 um and
            no distance: 0.36, 0.60, 1.13 and 17.9 million consuming cells (45, 75, 142 and 2236 mm3); uptake 9.57,
            10.38, 10.44 and 10.44e-6 cm3 O2/s (8.4 and 0.7 percent below the whole-box value at 100 and 150 um, 0.004
            at 250); 511, 432, 326 and 108 CG iterations in total (cells without consumption make the system stiffer),
            12 to 13 outer iterations and 29 to 37 s on the GPU (22 s without distance); the blood minimum 25.2,
            23.6, 23.5 and 23.5 mmHg.
        device: "gpu" (CuPy) or "cpu" (NumPy).
        switch_factor: Vessels with diameter >= switch_factor * spacing are resolved as lumen cells.
        max_length: Longest blood piece (um); defaults to the spacing.
        tol: Stopping tolerance on the change of the tissue and blood tension, relative to params.pref.
        balance_tol: Stopping tolerance on the relative oxygen balance error.
        max_outer: Outer iteration limit.
        linear_rtol: Relative residual tolerance of the tissue linear solves.
        linear_maxit: CG iteration limit of every tissue linear solve; a solve that stops there without reaching
            the tolerance blocks `converged`.
        relax: Under-relaxation factor on the blood tension that goes into the tissue equation (1 = none).
        multigrid: Extra keyword arguments for Multigrid (dtype, omega, sweeps, scale, coarsest).
        capillary: None (default): no capillary compartments, the result is exactly the one without this argument.
            Parameters: a lumped capillary compartment at every outflow tip of the flow graph with a territory of
            cells that consumes oxygen as well (module docstring and capillary.py); the consuming tissue is then the
            union of the near-vessel band (`tissue_distance`) and the territories. With `capillary.advected` the
            capillary blood flows from cell to cell (advection.py) instead of every cell having its own balance;
            `FieldResult.capillary_po2` is then filled.
        consumption_scale: None (default): one rate M0 for every consuming cell, the result is exactly the one without
            this argument. Otherwise an array of the grid shape (see `solve_grid`) of multiples of M0: a number
            >= 0 gives the cell (if it is not lumen) that rate regardless of the band and the territories (0: it does
            not consume, even inside a territory), NaN leaves it to the band and territory rule at the rate M0 (NaN
            everywhere reproduces the result of None bit for bit). The array multiplies `tissue` (the diagonal, the
            reported consumption and the balance use that one array) and sets the consumption rate that the exchange
            groups see: the screening length of the conductance of a vessel group uses M0 times the mean over the
            cells the group exchanges with (weights of the group) of the scale (1 for NaN cells), so it is continuous
            in the scale: the conductance has a finite limit for a vanishing rate (scale 0 behaves as the limit of
            small scales; the group multiple is floored at MIN_GROUP_RATE).
            `FieldResult.cell_consumption` is filled.
        territory_block: None (default): no restriction. Otherwise a boolean array of the grid shape: True cells
            are never claimed by a capillary territory (treated like lumen cells by `territories`, so a tip whose
            surroundings are blocked takes its full number of nearest free cells instead and is displaced, not
            shrunk; only the grid edge clips a territory). Needs `capillary`.
        reference_territories: None (default): the territories are built from the tip flows. Otherwise the ready
            territories of a reference run (`capillary.given_territories`): every tip keeps the cells and the
            conductance of the same node in the reference and only its flow and hematocrit are this run's, so runs
            with different flows share their territories; the building step is skipped, `tip_volume` and
            `tip_cells` describe the territories used. Needs `capillary` and the grid of the reference.

    Returns:
        The FieldResult.

    Raises:
        ValueError: If the network has no flowing segment, the resistance table is empty, the device is unknown,
            `tissue_distance` is negative, `consumption_scale` or `territory_block` does not have the grid shape or
            the scale is negative, `territory_block` or `reference_territories` is given without `capillary`, or the
            reference territories do not fit (another grid, tips that do not match).
        ImportError: If device is "gpu" and CuPy is not installed.
    """
    t_start = time.perf_counter()
    params, resistance = params or SoluteParams(), resistance or Resistance()
    if len(resistance.diameter) == 0:
        raise ValueError("the resistance table must not be empty")
    if tissue_distance is not None and tissue_distance < 0.0:
        raise ValueError(f"tissue_distance must not be negative, not {tissue_distance!r}")
    if device == "gpu":
        import cupy as xp
        from cupyx.scipy import sparse
    elif device == "cpu":
        from scipy import sparse

        xp = np
    else:
        raise ValueError(f"device must be 'cpu' or 'gpu', not {device!r}")
    h = float(spacing)
    max_length = h if max_length is None else float(max_length)

    # flow graph of the flowing segments, oriented along the flow
    q_all, hd_all = flow_result.network.q, flow_result.network.hd
    seg_ids = np.flatnonzero(flow_result.flowing & np.isfinite(q_all) & (q_all != 0.0))
    if len(seg_ids) == 0:
        raise ValueError("the network has no flowing segment")
    forward = q_all[seg_ids] > 0.0
    node_from = np.where(forward, flow_result.ista[seg_ids], flow_result.iend[seg_ids])
    node_to = np.where(forward, flow_result.iend[seg_ids], flow_result.ista[seg_ids])
    start, end = network.cnode[node_from], network.cnode[node_to]
    diam, hd = network.diam[seg_ids].astype(float), hd_all[seg_ids].astype(float)
    flow = np.abs(q_all[seg_ids]) * FLOW_TO_UM3_PER_S

    # grid: bounding box of the vessels (with their radius) plus the margin, centered in whole cells
    origin, shape = solve_grid(network, flow_result, h, margin, box)
    ncell = int(np.prod(shape))
    for name, array in (("consumption_scale", consumption_scale), ("territory_block", territory_block)):
        if array is not None and np.shape(array) != shape:
            raise ValueError(f"{name} must have the grid shape {shape}, not {np.shape(array)}")
    given_scale = None if consumption_scale is None else np.asarray(consumption_scale, dtype=float)
    if given_scale is not None and not ((given_scale >= 0.0) | np.isnan(given_scale)).all():
        raise ValueError("consumption_scale must be at least 0 or NaN everywhere")
    if territory_block is not None and capillary is None:
        raise ValueError("territory_block needs capillary")
    if reference_territories is not None and capillary is None:
        raise ValueError("reference_territories needs capillary")

    d_alpha = params.diff * DIFF_TO_UNIT  # U / (um mmHg)
    cp = wall_resistance(resistance, diam)
    cpl = build_exchange(
        start, end, diam, cp, node_from, node_to, origin, shape, h, switch_factor, max_length, d_alpha
    )
    npiece = len(cpl.piece_segment)
    blood = Blood(params)
    bp = BloodPass(blood, node_from, node_to, flow, hd, cpl.segment_pieces, inlet_po2)
    if bp.hd_mismatch.max() > MAX_HD_MISMATCH:
        raise ValueError(
            f"hematocrit is not conserved at {int((bp.hd_mismatch > MAX_HD_MISMATCH).sum())} junction(s): worst "
            f"relative mismatch {bp.hd_mismatch.max():.3g} exceeds {MAX_HD_MISMATCH:g} "
            "(the flow result is inconsistent)"
        )

    lumen = xp.asarray(cpl.owner >= 0)
    active = ~lumen
    consuming = cpl.owner < 0
    if tissue_distance is not None:
        consuming &= tissue_mask(start, end, diam, origin, shape, h, tissue_distance, exclude_lumen=False)
    terr = adv = None
    if capillary is not None:
        lumen_flat = (cpl.owner >= 0).ravel()
        if territory_block is not None:
            lumen_flat = lumen_flat | np.asarray(territory_block, dtype=bool).ravel()  # blocked cells are never claimed
        given_messages = []
        if reference_territories is None:
            terr = territories(capillary, bp, network.cnode, resistance, d_alpha, lumen_flat, origin, shape, h)
        else:
            terr, idle, given_messages = given_territories(
                reference_territories, capillary, bp, network.cnode, lumen_flat, origin, shape, h
            )
            consuming[np.unravel_index(idle, shape)] = True  # cells of closed reference tips still consume
        consuming |= terr.owner >= 0
        if capillary.advected:
            adv = fixed_flow(terr, shape, xp, multigrid)
    tissue = xp.asarray(cpl.volume) / h**3 * xp.asarray(consuming)  # fraction of each cell that consumes oxygen
    rate = None  # multiple of M0 that the exchange groups see per cell (the scale where given, else 1)
    if given_scale is not None:
        given = ~np.isnan(given_scale)  # own rate (0: none); NaN: band and territory rule
        tissue = xp.asarray(cpl.volume) / h**3 * xp.asarray(np.where(given, given_scale, consuming))
        consuming = np.where(given, (given_scale > 0.0) & (cpl.owner < 0), consuming)
        if given.any():
            rate = xp.asarray(np.where(given, given_scale, 1.0))
    p_e = xp.asarray(cpl.group_piece)
    w_mat = sparse.csr_matrix(
        (xp.asarray(cpl.w_value), (xp.asarray(cpl.w_group), xp.asarray(cpl.w_cell))),
        shape=(len(cpl.group_piece), ncell),
    )
    w_mat_t = w_mat.T.tocsr()
    scale = 1.0 / (d_alpha * h)  # divides every conductance: the operator has unit face weights
    # coupling operator W^T G W (scaled); its row sums (lumped diagonal) go into the diagonal seen by multigrid;
    # G is set at the start of every outer iteration (it depends on the screening length of the tissue)
    g_e, lumped = None, None
    cap_uptake = 0.0
    if terr is not None:
        # capillary source of the cell of every (tip, cell) pair: U_c(P_c) from `exchange`, linearized at the last
        # iteration, U_c = U0_c - A_c (P_c - P0_c) with A_c = -dU_c/dP_c in [0, g_c]: A_c on the diagonal and
        # U0_c + A_c P0_c on the right-hand side, both diagonal. Start: the cells pulled to the inlet tension.
        ntip, c_cell = len(terr.node), xp.asarray(terr.cell)
        p0_c = np.full(len(terr.cell), float(inlet_po2))
        u0_c, slope_c = np.zeros(len(terr.cell)), terr.conductance[terr.tip] / terr.held[terr.tip]
        tip_out_old = np.full(ntip, float(inlet_po2))
        p_blood_old, t_capillary = np.full(len(terr.cell), float(inlet_po2)), 0.0

    def extra(v: xp.ndarray) -> xp.ndarray:
        """Coupling operator minus its lumped diagonal, applied to a grid array v.

        Args:
            v: Tissue tension field, grid shape.

        Returns:
            The operator applied to v (scaled, U/mmHg over D alpha h), grid shape.
        """
        return (w_mat_t @ (g_e * (w_mat @ v.reshape(-1))) * scale).reshape(shape) - lumped * v

    m0, km = params.tissparam[0], params.tissparam[1]
    mg = Multigrid(xp, active, **(multigrid or {}))
    cell_volume = h**3
    t_setup = time.perf_counter() - t_start

    # M0 multiple of every exchange group (weights sum to 1), at least MIN_GROUP_RATE
    mult = None if rate is None else xp.maximum(w_mat @ rate.reshape(-1), MIN_GROUP_RATE)
    p = xp.where(active, inlet_po2, 0.0)
    pe = np.full(npiece, float(inlet_po2))
    history, linear_its, linear_res = [], [], []
    clamped = 0.0
    t_tissue = t_blood = 0.0
    converged = stalled = False
    for it in range(1, max_outer + 1):
        t0 = time.perf_counter()
        seen = w_mat @ p.reshape(-1)  # tissue tension seen by every exchange group
        k_group = m0 / (xp.maximum(seen, 0.0) + km)
        if mult is not None:
            k_group = k_group * mult
        g_host = cpl.conductance(k_group.get() if device == "gpu" else k_group)
        g_e = xp.asarray(g_host)
        g_piece = np.bincount(cpl.group_piece, weights=g_host, minlength=npiece)
        lumped = (w_mat_t @ g_e * scale).reshape(shape)
        diag = tissue * (m0 / (xp.maximum(p, 0.0) + km) * h * h / d_alpha) + lumped
        rhs = (w_mat_t @ (g_e * xp.asarray(pe)[p_e]) * scale).reshape(shape)
        if terr is not None:
            diag = diag + (xp.bincount(c_cell, weights=xp.asarray(slope_c), minlength=ncell) * scale).reshape(shape)
            source = xp.bincount(c_cell, weights=xp.asarray(u0_c + slope_c * p0_c), minlength=ncell)
            rhs = rhs + (source * scale).reshape(shape)
        mg.set_diag(diag)
        p_new, n_lin, res_lin = mg.solve(rhs, p, linear_rtol, linear_maxit, extra)
        clamped = float(xp.where(active, xp.maximum(-p_new, 0.0), 0.0).max())
        p_new = xp.where(active, xp.maximum(p_new, 0.0), 0.0)
        weighted = xp.bincount(p_e, weights=g_e * (w_mat @ p_new.reshape(-1)), minlength=npiece)
        p_cell = np.asarray(weighted.get() if device == "gpu" else weighted) / np.where(g_piece > 0, g_piece, 1.0)
        t1 = time.perf_counter()
        p_ex, p_mid, f_in, f_out = bp.run(g_piece, p_cell)
        t2 = time.perf_counter()
        t_tissue, t_blood = t_tissue + (t1 - t0), t_blood + (t2 - t1)

        d_tissue = float(xp.abs(p_new - p).max())
        d_blood = float(np.abs(p_ex - pe).max())
        if terr is not None:
            p_c = p_new.reshape(-1)[c_cell]
            p_host = np.asarray(p_c.get() if device == "gpu" else p_c)
            t3 = time.perf_counter()
            if adv is None:
                tip_in, tip_out, tip_u, u_c, slope_new = exchange(terr, bp, f_out, p_host)
            else:
                tip_in, tip_out, tip_u, u_c, slope_new, p_blood = advect(adv, terr, bp, f_out, p_host)
                if adv.fed.any():  # the blood tension of the cells that get blood counts as a blood change
                    d_blood = max(d_blood, float(np.abs(p_blood - p_blood_old)[adv.fed].max()))
                p_blood_old = p_blood
            t_capillary += time.perf_counter() - t3
            cap_uptake = float(tip_u.sum())
            has_cells = terr.held > 0  # a compartment without cells exchanges nothing and does not enter the test
            if has_cells.any():
                d_blood = max(d_blood, float(np.abs(tip_out - tip_out_old)[has_cells].max()))
            tip_out_old = tip_out
        consumption = float((tissue * m0 * p_new / (p_new + km)).sum()) * cell_volume
        uptake = float((f_in - f_out).sum())
        balance = abs(uptake + cap_uptake - consumption) / max(consumption, 1.0e-300)
        history.append((d_tissue, d_blood, balance))
        linear_its.append(n_lin)
        linear_res.append(res_lin)
        p = p_new
        pe = pe + relax * (p_ex - pe)
        if terr is not None:
            p0_c, u0_c, slope_c = p0_c + relax * (p_host - p0_c), u0_c + relax * (u_c - u0_c), slope_new
        if (
            max(d_tissue, d_blood, clamped) < tol * params.pref
            and res_lin <= 2.0 * linear_rtol
            and balance < balance_tol
        ):
            converged = True
            break
        if max(d_tissue, d_blood, clamped) < 1.0e-3 * tol * params.pref:
            stalled = True
            break

    # results
    flux = (f_in - f_out) * UNIT_TO_CM3_PER_S
    po2 = xp.where(lumen, xp.nan, p)
    po2 = po2.get() if device == "gpu" else po2
    ps = cpl.piece_segment
    seg_of = seg_ids[ps]
    wall_length = np.bincount(cpl.group_piece, weights=cpl.group_length * (g_host > 0.0), minlength=npiece)
    with np.errstate(invalid="ignore", divide="ignore"):
        wall = np.where(wall_length > 0.0, p_ex - cp[ps] * (f_in - f_out) / wall_length, np.nan)
    nseg_all = len(network.diam)
    seg_po2 = np.full(nseg_all, np.nan)
    seg_flux = np.full(nseg_all, np.nan)
    seg_po2[seg_ids] = np.bincount(ps, weights=p_mid * cpl.piece_length, minlength=len(seg_ids)) / np.bincount(
        ps, weights=cpl.piece_length, minlength=len(seg_ids)
    )
    seg_flux[seg_ids] = np.bincount(ps, weights=flux, minlength=len(seg_ids))
    pieces_last = bp.first + bp.pieces - 1
    inflow = float(f_in[bp.first][bp.q_in[node_from] == 0.0].sum())
    outflow = float(f_out[pieces_last][np.bincount(node_from, minlength=bp.nnode)[node_to] == 0].sum())
    source = uptake - (inflow - outflow)
    messages = []
    if bp.hd_mismatch.max() > 1.0e-3:
        messages.append(
            f"hematocrit is not conserved at {int((bp.hd_mismatch > 1.0e-3).sum())} junction(s) (worst relative "
            f"mismatch {bp.hd_mismatch.max():.3g}): oxygen created at junctions {source * UNIT_TO_CM3_PER_S:.3g} cm3/s"
        )
    if len(cpl.unresolved):
        messages.append(
            f"{len(cpl.unresolved)} wide segment(s) hold no lumen cell wall and are treated as line sources"
        )
    heavy = cpl.wall_area[cpl.wall_factor > EXTREME_WALL_FACTOR].sum() / max(cpl.wall_area.sum(), 1.0e-300)
    if heavy > MAX_EXTREME_WALL_AREA:
        messages.append(
            f"{heavy:.0%} of the resolved wall area belongs to chains whose true wall area is more than "
            f"{EXTREME_WALL_FACTOR:g} times the area of their voxel wall faces (largest factor "
            f"{cpl.wall_factor.max():.3g}): the voxelized lumen is a poor model of those vessels, use a finer spacing"
        )
    if cpl.outside:
        messages.append(
            f"{cpl.outside} of {npiece} blood pieces lie partly or fully outside the box and exchange only through the "
            "part inside (their blood keeps flowing)"
        )
    lam_hypoxic = np.sqrt(d_alpha * km / (m0 * (1.0 if rate is None else max(1.0, float(rate.max())))))
    if km < inlet_po2 and lam_hypoxic < MIN_HYPOXIC_DECAY_CELLS * h:
        messages.append(
            f"the hypoxic decay length sqrt(D alpha Km / M0) = {lam_hypoxic:.3g} um is below "
            f"{MIN_HYPOXIC_DECAY_CELLS} cells ({h:g} um): the wall conductance uses one consumption rate for the "
            "saturated tissue at the wall and the hypoxic tissue in the cell, so vessels read too much uptake "
            "(measured on straight vessels: with Km 1.6 mmHg, M0 2.5e-4, 0.39 cells, at 50 um thin vessels up to "
            "2.5 percent and resolved vessels 1.5 percent on average, up to 4.5; with Km 10.5, M0 3.75e-4, 0.41 "
            "cells, at 100 um thin vessels 6 to 8 percent and resolved vessels 3 to 6 percent on average, up to "
            "11); use a spacing below "
            f"{lam_hypoxic / MIN_HYPOXIC_DECAY_CELLS:.3g} um for accurate vessels"
        )
    decay_cells = np.sqrt(d_alpha / np.maximum(k_group.get() if device == "gpu" else k_group, 1.0e-300)) / h
    too_long = (decay_cells > LAMBDA_OVER_H[-1]) & (rate is None)  # with a scale a long decay length is a limit
    outside_table = ~cpl.group_face & cpl.group_valid & ((decay_cells < LAMBDA_OVER_H[0]) | too_long)
    if outside_table.any():
        messages.append(
            f"{int(outside_table.sum())} line-source group(s) see a tissue decay length outside the ring table range "
            f"({LAMBDA_OVER_H[0]:g} to {LAMBDA_OVER_H[-1]:g} cells; smallest {decay_cells[outside_table].min():.3g}, "
            f"largest {decay_cells[outside_table].max():.3g}): thin vessels can read 2 to 10 percent low (measured at "
            "0.1 to 0.2 cells)"
        )
    if stalled:
        messages.append(
            "the outer iteration stopped because it no longer changes the solution (below 1e-3 of the tolerance) "
            f"while the linear residual ({res_lin:.3g}) or the balance error ({balance:.3g}) stays above its "
            "tolerance: if the linear residual is the one above its tolerance, lower `linear_rtol`; if it is the "
            "balance error, the uptake is vanishing (tissue tensions as small as the absolute tolerance "
            "`tol * pref`, e.g. a single vessel with q = 1e-5 nl/min) and `tol` has to be lowered"
        )
    if not converged:
        messages.append(
            f"the outer iteration did not converge (last change {max(d_tissue, d_blood):.3g} mmHg, clamp "
            f"{clamped:.3g} mmHg, linear residual {res_lin:.3g}, balance error {balance:.3g})"
        )
    highest_blood = max(float(inlet_po2), float(p_mid.max()))
    overshoot = max(float(np.nanmax(po2)) - highest_blood, 0.0)
    too_high = int((po2 > highest_blood + MAX_OVERSHOOT).sum())
    if too_high:
        messages.append(
            f"{too_high} of {int((cpl.owner < 0).sum())} cells outside the lumen lie more than {MAX_OVERSHOOT:g} mmHg "
            f"above the highest blood tension (largest excess {overshoot:.3g} mmHg): the ring coupling of thin "
            "vessels puts a little too much oxygen into a few cells next to wide vessels (`FieldResult.overshoot` "
            "gives the size on the real tree); the exact solution has none"
        )
    if terr is not None:
        messages += given_messages
        lost, small = terr.wanted - terr.held, (terr.held < MIN_TERRITORY_CELLS) & terr.inside
        if lost.any():
            messages.append(
                f"{int((lost > 0).sum())} of {ntip} territories are clipped by the grid and hold fewer cells than "
                f"they need ({int((terr.held == 0).sum())} hold none, {int((~terr.inside).sum())} of them because "
                f"the tip lies outside the grid): {lost.sum()} of {terr.wanted.sum()} cells "
                f"({lost.sum() * h**3 * 1.0e-9:.3g} of {terr.wanted.sum() * h**3 * 1.0e-9:.3g} mm3) lost; their "
                "compartments keep the full conductance on the cells they hold"
            )
        if small.any():
            messages.append(
                f"{int(small.sum())} territories hold fewer than {MIN_TERRITORY_CELLS} cells at {h:g} um: they are "
                "not resolved by the grid"
            )
        if (tip_out < 1.0).any():
            messages.append(
                f"{int((tip_out < 1.0).sum())} venous tensions are below 1 mmHg: the blood reaching those tips has "
                "almost no oxygen left, or the territories use up what it brings"
            )
        if adv is not None:
            if adv.unfed:
                messages.append(
                    f"{adv.unfed} of {len(terr.cell)} territory cells get no capillary blood (parts of a territory cut "
                    "off from every source cell of the tips, e.g. by lumen or blocked cells, or cells left without "
                    "inflow by the flow solve): no capillary exchange there, they still consume oxygen"
                )
            if adv.residual > FLOW_RTOL:
                messages.append(
                    f"the capillary flow (Darcy) solve stopped at the relative residual {adv.residual:.3g}; the "
                    f"effective sinks differ from the balanced ones by up to {adv.deviation:.3g} (relative)"
                )
    advected = {}  # the FieldResult fields of the advected field only
    if adv is not None:
        cap_po2 = np.full(ncell, np.nan)
        cap_po2[terr.cell] = p_blood
        advected = {
            "capillary_po2": cap_po2.reshape(shape),
            "capillary_flow": {
                "residual": adv.residual, "deviation": adv.deviation, "unfed": adv.unfed,
                "levels": len(adv.cell_cuts) - 1,
            },
        }  # fmt: skip
    cell_consumption = None
    if consumption_scale is not None:
        per_cell = tissue * m0 * p / (p + km) * cell_volume * UNIT_TO_CM3_PER_S
        cell_consumption = np.asarray(per_cell.get() if device == "gpu" else per_cell, dtype=float)
    mempool = xp.get_default_memory_pool() if device == "gpu" else None
    return FieldResult(
        po2=po2,
        origin=origin,
        spacing=h,
        lumen=cpl.owner >= 0,
        tissue=consuming,
        piece_segment=seg_of,
        piece_position=start[ps] + cpl.piece_t[:, None] * (end - start)[ps],
        piece_length=cpl.piece_length,
        piece_po2=p_mid,
        piece_wall_po2=wall,
        piece_flux=flux,
        segment_po2=seg_po2,
        segment_flux=seg_flux,
        uptake=uptake * UNIT_TO_CM3_PER_S,
        consumption=consumption * UNIT_TO_CM3_PER_S,
        mass_balance_error=balance,
        inflow=inflow * UNIT_TO_CM3_PER_S,
        outflow=outflow * UNIT_TO_CM3_PER_S,
        junction_source=source * UNIT_TO_CM3_PER_S,
        clamped=clamped,
        overshoot=overshoot,
        converged=converged,
        iterations=it,
        linear_iterations=linear_its,
        linear_residuals=linear_res,
        history=history,
        timings={
            "setup": t_setup,
            "tissue": t_tissue,
            "blood": t_blood,
            "total": time.perf_counter() - t_start,
        }
        | ({} if adv is None else {"capillary": t_capillary}),
        gpu_memory=int(mempool.total_bytes()) if mempool else 0,
        wall_factor=cpl.wall_factor,
        wall_area=cpl.wall_area,
        warnings=messages,
        venous_outflow=(outflow - cap_uptake) * UNIT_TO_CM3_PER_S,
        cell_consumption=cell_consumption,
        **(
            {}
            if terr is None
            else {
                "capillary_uptake": cap_uptake * UNIT_TO_CM3_PER_S,
                "tip_node": terr.node,
                "tip_flow": terr.flow / FLOW_TO_UM3_PER_S,
                "tip_capillaries": terr.count,
                "tip_volume": terr.volume,
                "tip_conductance": terr.conductance,
                "tip_position": network.cnode[terr.node],
                "tip_cells": terr.held,
                "tip_po2_in": tip_in,
                "tip_po2_venous": tip_out,
                "tip_uptake": tip_u * UNIT_TO_CM3_PER_S,
                "territory": terr.owner,
                "capillary_source": (np.bincount(terr.cell, weights=u_c, minlength=ncell) * UNIT_TO_CM3_PER_S).reshape(
                    shape
                ),
            }
        ),
        **advected,
    )
