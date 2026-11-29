"""The equations of the Green's function oxygen method of GreensV4_GPU, as residuals on numpy arrays (milestone F2a).

GreensProblem rebuilds from a flowing vessel network (netflow.Network) what upstream builds in analyzenet.cpp,
putrank.cpp, convect.cpp and greens.cpp: vessel points, the convective march that turns vessel source strengths
qv into blood content cv (with its exact tangent), the vessel-vessel matrix gvv with the upstream self and near
form, the wall resistance, low-flow vessels, and the hull of the tissue lattice (outboun.cpp method 1). residual()
evaluates the equations the upstream iteration solves, at a given (qv, qt, g0):

  vessel point i (not low flow):  P(cv_i) = g0 + pvt_i + sum_j gvv_ij qv_j / diff + gamma_i qv_i / ds_i
  low-flow vessel point i:        qv_i = q (C(p_start) - C(p_end)) with p the extravascular PO2 at the segment ends
  tissue point k:                 qt_k = vol * M(pt_k),  pt_k = g0 + ptv_k + ptt_k / diff,  M = -m0 p / (p + pcr)
  mass balance (g0 row):          sum qv + sum qt = 0

Units are those of GreensV4_GPU (um, mmHg, flux unit cm3 O2/cm3 * um3/s); blood curve and wall resistance come from
oxygen_field.physics (one implementation). The potentials of the point-source sums use greens_fft.convolution.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import scipy.linalg
from greens import Resistance, SoluteParams
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres

from greens_fft.convolution import (
    FAC,
    TissueConvolver,
    point_source_potential,
)
from oxygen_field.physics import FLOW_TO_UM3_PER_S, Blood, wall_resistance


class GreensProblem:
    """Vessel network, tissue lattice and parameters of one Green's function problem, with its residual.

    Attributes (vessel points are numbered as upstream: segments in file order, each from its start node to its
    end node):
        ax: (nnv, 3) vessel point positions (um).
        seg: (nnv,) index of the flowing segment of each point (position in `flowing`).
        flowing: (nseg_flowing,) indices of the flowing segments in the network arrays; names: their segment names.
        ds: (nseg_flowing,) subsegment length; hd, qq, diam, gamma: per flowing segment (q and qq = |q| are the
            network's flows times params.q0fac, nl/min).
        lowflow: (nseg_flowing,) bool, low-flow segments.
        axes: lattice plane coordinates (axt, ayt, azt) as upstream; req, vol: tissue cell constants.
        tisspoints: (nnt, 3) lattice indices of the tissue domain (hull of outboun.cpp method 1 unless given).
    """

    def __init__(
        self,
        network,
        boundary_po2: np.ndarray,
        params: SoluteParams,
        resistance: Resistance,
        tisspoints: np.ndarray | None = None,
    ) -> None:
        """Build the problem.

        Args:
            network: netflow.Network with q (nl/min) and hd set, as given to greens.simulate.
            boundary_po2: (nbc,) PO2 per boundary node in network.bcnodname order (mmHg).
            params: Oxygen parameters.
            resistance: Intravascular resistance table.
            tisspoints: (nnt, 3) zero-based lattice indices of the tissue domain; None for the upstream hull
                (outboun.cpp method 1).

        Raises:
            ValueError: If the grid has one point along z (upstream's two-dimensional case, whose logarithmic
                kernels are not implemented here), a flowing segment has a flow that is zero or not finite after
                scaling by params.q0fac (the convective march divides by it), the tissue domain is empty or outside
                the lattice, or the flow network has a closed loop or a segment that no inflow reaches.
        """
        if int(network.grid[2]) == 1:
            raise ValueError(
                "greens_fft solves three-dimensional problems only: the grid needs at least 2 points along z "
                "(1 is upstream's two-dimensional case; use greens.simulate for it)"
            )
        f32 = np.float32
        self.params, self.target_params, self.blood = params, params, Blood(params)
        self.flowing = np.flatnonzero(np.isin(network.segtyp, (4, 5)))
        if not params.q0fac > 0:
            raise ValueError(f"q0fac must be positive (upstream's reader requires it), got {params.q0fac}")
        # Flows scaled by q0fac as upstream does (greens.cpp: q = qdata * q0fac) before anything uses them.
        q = np.asarray(network.q, dtype=np.float64)[self.flowing] * float(params.q0fac)
        stagnant = ~(np.isfinite(q) & (q != 0.0))
        if stagnant.any():
            raise ValueError(
                "every flowing segment (segtyp 4 or 5) needs a finite nonzero flow q * q0fac; the segments named "
                f"{np.asarray(network.segname)[self.flowing][stagnant][:10].tolist()} do not have one "
                f"({int(stagnant.sum())} in all)"
            )
        names = np.asarray(network.nodname)
        order = np.argsort(names)

        def node(x: np.ndarray) -> np.ndarray:
            """Look up node indices.

            Args:
                x: Node names (array).

            Returns:
                Int array of the indices of those nodes in the network's node arrays.
            """
            return order[np.searchsorted(names[order], x)]

        ista, iend = (node(network.segnodname[self.flowing, k]) for k in (0, 1))
        cnode = np.asarray(network.cnode, dtype=np.float64)
        start, end = cnode[ista], cnode[iend]
        length = np.sqrt(((end - start) ** 2).sum(1))
        scos = (end - start) / length[:, None]
        self.scos = scos
        npoint = (f32(length) / f32(network.maxl) + f32(1.0)).astype(int)
        self.ds = length / npoint
        first = np.concatenate([[0], np.cumsum(npoint)])
        self.seg = np.repeat(np.arange(len(npoint)), npoint)
        k = np.arange(first[-1]) - first[self.seg]
        self.ax = (
            start[self.seg] + scos[self.seg] * (self.ds[self.seg] * (k + 0.5))[:, None]
        )
        self.first = first
        self.by_segment = sparse.csr_matrix(
            (np.ones(len(self.seg)), (self.seg, np.arange(len(self.seg))))
        )
        self.q, self.qq = q, np.abs(q)
        self.hd, self.diam = (
            np.asarray(network.hd, dtype=np.float64)[self.flowing],
            network.diam[self.flowing],
        )
        self.gamma = wall_resistance(resistance, self.diam)
        self.names = np.asarray(network.segname)[self.flowing]
        qhdcrit = params.lowflowcrit * params.tissparam[0]
        self.lowflow = self.qq * (self.hd + 0.01) < qhdcrit
        # Point indices in flow order per segment, and the node table for the convective march.
        forward = q >= 0
        within = np.where(forward[self.seg], k, npoint[self.seg] - 1 - k)
        flow_order = first[self.seg] + within  # point -> flow-order slot; its inverse is point_of_slot
        self.point_of_slot = np.empty_like(flow_order)
        self.point_of_slot[flow_order] = np.arange(len(k))
        self._build_levels(
            len(names),
            np.where(forward, ista, iend),
            np.where(forward, iend, ista),
            network,
            boundary_po2,
            node,
        )
        # Tissue lattice.
        box, grid = network.box, network.grid
        self.axes = tuple(
            (np.arange(1, m + 1) - 0.5) * (a / m) for a, m in zip(box, grid)
        )
        self.axes = tuple(
            np.asarray(a, dtype=np.float32).astype(np.float64) for a in self.axes
        )
        self.vol = float(np.prod(box)) / float(np.prod(grid))
        self.req = float(
            f32(np.power(f32(self.vol) * f32(0.75) / f32(np.pi), f32(0.333333)))
        )
        self.shape = tuple(grid)
        self._convolvers: dict[tuple[str, str], TissueConvolver] = {}
        self.tisspoints = (
            self._hull(network, start, end)
            if tisspoints is None
            else np.asarray(tisspoints)
        )
        if self.tisspoints.ndim != 2 or len(self.tisspoints) == 0 or self.tisspoints.shape[1] != 3:
            raise ValueError("the tissue domain is empty (tisspoints must be an (n, 3) index array with n >= 1)")
        if (self.tisspoints < 0).any() or (self.tisspoints >= self.shape).any():
            raise ValueError("tisspoints has an index outside the lattice")
        flat = np.ravel_multi_index(self.tisspoints.T, self.shape)
        self.full_box = len(flat) == int(np.prod(self.shape)) and bool(
            (flat == np.arange(len(flat))).all()
        )
        self.tissue_xyz = np.column_stack(
            [self.axes[a][self.tisspoints[:, a]] for a in range(3)]
        )
        # Vessel-vessel matrix (dense, upstream form).
        r = self.diam / 2.0
        ds_i, r_i = self.ds[self.seg], r[self.seg]
        nnv = len(self.ax)
        self.gvv = np.empty((nnv, nnv))
        for lo in range(0, nnv, 1024):  # row blocks keep the temporaries small
            rows = slice(lo, lo + 1024)
            d = np.sqrt(((self.ax[rows, None, :] - self.ax[None, :, :]) ** 2).sum(2))
            near = d < np.maximum(
                np.sqrt(ds_i[rows] * r_i[rows])[:, None], np.sqrt(ds_i * r_i)[None, :]
            )
            dsmax = np.maximum(ds_i[rows, None], ds_i[None, :])
            rmax = np.maximum(r_i[rows, None], r_i[None, :])
            dd = np.where(self.seg[rows, None] != self.seg[None, :], rmax, d)
            gvar = 0.6 * np.exp(-0.45 * dsmax / rmax)
            near_value = (
                (
                    1.298 / (1.0 + 0.297 * dsmax**0.838 / rmax**0.838)
                    - gvar * (dd / rmax) ** 2
                )
                * FAC
                / rmax
            )
            d[d == 0.0] = 1.0
            self.gvv[rows] = np.where(near, near_value, FAC / d)

    def _build_levels(
        self,
        nnod: int,
        up: np.ndarray,
        down: np.ndarray,
        network,
        boundary_po2: np.ndarray,
        node,
    ) -> None:
        """Order the nodes downstream (upstream putrank.cpp) in levels for the vectorized convective march.

        Level 0 holds the inflow boundary nodes; a node is on level L + 1 when all its inflow segments start on
        levels up to L. Per level the outflow segments, the inflow segments of its junction nodes and the sparse
        matrix summing inflows per node are stored in `self.levels`.

        Args:
            nnod: Number of nodes. up, down: (nflowing,) upstream and downstream node of each flowing segment.
            network: The netflow.Network (boundary node names). boundary_po2: (nbc,) boundary PO2 (mmHg).
            node: Function mapping node names to indices in the network's node arrays.

        Raises:
            ValueError: If the flow network has a closed loop or a segment that no inflow reaches.
        """
        outdeg = np.bincount(up, minlength=nnod)
        self.up = up
        bcnod = node(np.asarray(network.bcnodname))
        is_inflow = outdeg[bcnod] == 1
        self.inflow_node = bcnod[is_inflow]
        self.node_po2 = np.zeros(nnod)
        self.node_po2[self.inflow_node] = np.asarray(boundary_po2, dtype=np.float64)[
            is_inflow
        ]
        remaining = np.bincount(down, minlength=nnod)
        frontier, levels = self.inflow_node, []
        while len(frontier):
            outs = np.flatnonzero(np.isin(up, frontier))
            nodes = np.unique(up[outs])
            ins = np.flatnonzero(np.isin(down, nodes)) if levels else np.empty(0, int)
            rows = np.searchsorted(nodes, down[ins])
            gather = sparse.csr_matrix(
                (np.ones(len(ins)), (rows, np.arange(len(ins)))),
                shape=(len(nodes), len(ins)),
            )
            levels.append((outs, ins, gather, np.searchsorted(nodes, up[outs])))
            np.subtract.at(remaining, down[outs], 1)
            nxt = np.unique(down[outs])
            frontier = nxt[remaining[nxt] == 0]
        if sum(len(lv[0]) for lv in levels) != len(up):
            raise ValueError(
                "the flow network has a closed loop or a segment that no inflow reaches"
            )
        self.levels = levels

    def _hull(self, network, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Tissue domain of upstream outboun.cpp method 1: lattice points between the extreme slabs of the vessels.

        Returns:
            (nnt, 3) zero-based lattice indices in upstream order (x slowest).
        """
        r = self.diam / 2.0
        gx, gy, gz = np.meshgrid(*self.axes, indexing="ij")
        keep = np.ones(self.shape, dtype=bool)
        am = 6
        for a in range(am + 1):
            for b in range(-am, am + 1):
                for c in range(-am, am + 1):
                    if a == b == c == 0:
                        continue
                    w = np.array(
                        [
                            1.0 / a if a else 0.0,
                            1.0 / b if b else 0.0,
                            1.0 / c if c else 0.0,
                        ]
                    )
                    w /= np.linalg.norm(w)
                    lo = min(
                        ((start @ w) - r - network.lb).min(),
                        ((end @ w) - r - network.lb).min(),
                    )
                    hi = max(
                        ((start @ w) + r + network.lb).max(),
                        ((end @ w) + r + network.lb).max(),
                    )
                    t = w[0] * gx + w[1] * gy + w[2] * gz
                    keep &= (t <= hi) & (t >= lo)
        return np.argwhere(keep)

    def march(self, qv: np.ndarray, dqv: np.ndarray | None = None):
        """Blood content at the vessel points from the source strengths, by the upstream convective march.

        Args:
            qv: (nnv,) vessel source strengths (flux unit).
            dqv: optional (nnv,) or (nnv, m) directions; the exact derivative of the content along them is
                returned too (m directions at once).

        Returns:
            cv (nnv,) blood content cm3 O2/cm3 at each vessel point (upstream cv); with dqv also dcv, its
            derivative along dqv (same shape as dqv).
        """
        blood, flow = self.blood, FLOW_TO_UM3_PER_S
        flux = self.qq * flow

        def wide(a: np.ndarray, v: np.ndarray) -> np.ndarray:
            """Reshape a per-segment array for broadcasting against a march input.

            Args:
                a: (nseg,) array. v: (nnv,) or (nnv, m) input whose trailing axes a must broadcast against.

            Returns:
                a with one trailing axis of length 1 per trailing axis of v.
            """
            return a.reshape(-1, *[1] * (v.ndim - 1))

        vectors = [qv] if dqv is None else [qv, dqv]
        slots = [
            v[self.point_of_slot] for v in vectors
        ]  # source strengths in flow order, contiguous per segment
        segsum = [self.by_segment @ v for v in slots]
        c_in = [np.zeros((len(flux), *v.shape[1:])) for v in vectors]
        c_out = [np.zeros_like(c) for c in c_in]
        for depth, (outs, ins, gather, up_row) in enumerate(self.levels):
            if depth == 0:
                p_up = self.node_po2[self.up[outs]]
            else:
                n_in, h_in = gather @ flux[ins], gather @ (flux[ins] * self.hd[ins])
                mixed = [gather @ c[ins] for c in c_out]
                pb = blood.po2(mixed[0] / n_in, h_in / n_in)
                p_up = pb[up_row]
                if dqv is not None:
                    dpb = (
                        mixed[1] / wide(n_in * blood.slope(pb, h_in / n_in), vectors[1])
                    )[up_row]
            c_in[0][outs] = blood.content(p_up, self.hd[outs]) * flux[outs]
            if dqv is not None and depth:
                c_in[1][outs] = dpb * wide(
                    blood.slope(p_up, self.hd[outs]) * flux[outs], vectors[1]
                )
            for c, o, sm in zip(c_in, c_out, segsum):
                o[outs] = c[outs] - sm[outs]
        result = []
        for k, v in enumerate(slots):
            running = np.cumsum(v, axis=0) - v
            before = running - running[self.first[:-1]][self.seg]
            along = (c_in[k][self.seg] - before - v / 2.0) / wide(flux[self.seg], v)
            out = np.empty_like(along)
            out[self.point_of_slot] = along
            result.append(out)
        return result[0] if dqv is None else tuple(result)

    def scale_consumption(self, fraction: float) -> None:
        """Set the maximum consumption to a fraction of the one the problem was built with (continuation).

        Args:
            fraction: Factor on the target maximum consumption; 1.0 restores the target.
        """
        m0, *rest = self.target_params.tissparam
        self.params = dataclasses.replace(
            self.target_params, tissparam=(m0 * fraction, *rest)
        )

    def slopes(self, pt: np.ndarray) -> np.ndarray:
        """Reaction slope vol * |dM/dp| per tissue point (flux unit per mmHg), zero where p < 0.

        Args:
            pt: Tissue PO2 (mmHg).

        Returns:
            Slopes, same shape as pt.
        """
        m0, pcr = self.params.tissparam[0], self.params.tissparam[1]
        return np.where(
            pt >= 0.0, self.vol * m0 * pcr / (np.maximum(pt, 0.0) + pcr) ** 2, 0.0
        )

    def consumption(self, p: np.ndarray) -> np.ndarray:
        """Tissue source strength vol * M(p) with upstream's Michaelis-Menten rate (zero for p < 0).

        Args:
            p: Tissue PO2 (mmHg).

        Returns:
            Source strengths (flux unit), negative for consumption, same shape as p.
        """
        m0, pcr = self.params.tissparam[0], self.params.tissparam[1]
        return np.where(p >= 0.0, -m0 * self.vol * p / (np.maximum(p, 0.0) + pcr), 0.0)

    def tissue_potential(
        self, qt: np.ndarray, dtype: str = "float64", device: str = "cpu"
    ) -> np.ndarray:
        """Tissue-tissue sum (before division by diff) at the tissue points, by the padded FFT.

        Args:
            qt: (nnt,) tissue source strengths.
            dtype: FFT precision, "float64" or "float32".
            device: "cpu" or "gpu"; the convolver of each (dtype, device) is built once and kept.

        Returns:
            (nnt,) sum over tissue points of upstream's table times qt.
        """
        key = (dtype, device)
        if key not in self._convolvers:
            self._convolvers[key] = TissueConvolver(self.axes, self.req, dtype, device)
        return self._convolve(self._convolvers[key], qt)

    def _convolve(self, convolver: TissueConvolver, qt: np.ndarray) -> np.ndarray:
        """Apply a TissueConvolver to values at the tissue points (zero elsewhere on the lattice).

        Args:
            convolver: The TissueConvolver (plain or screened). qt: (nnt,) values at the tissue points.

        Returns:
            (nnt,) convolution at the tissue points.
        """
        if self.full_box:
            return convolver(qt.reshape(self.shape)).reshape(-1)
        grid = np.zeros(self.shape)
        grid[tuple(self.tisspoints.T)] = qt
        return convolver(grid)[tuple(self.tisspoints.T)]

    def _ends(self, qt: np.ndarray, qv: np.ndarray, device: str) -> list[np.ndarray]:
        """Linear part of the extravascular potential (divided by diff) at both ends of the low-flow segments.

        Args:
            qt: (nnt,) tissue source strengths (or a direction). qv: (nnv,) vessel source strengths (or a direction).
            device: "cpu" or "gpu" for the point-source sums.

        Returns:
            Two (n_low,) arrays, at the start and the end of each low-flow vessel point's subsegment: the sum over
            tissue sources qt and vessel point sources qv of upstream's eval kernel, over diff.
        """
        low = self.lowflow[self.seg]
        half = (0.5 * self.scos[self.seg] * self.ds[self.seg][:, None])[low]
        diff = self.params.diff * 1e8
        return [
            (
                point_source_potential(x, self.tissue_xyz, qt, self.req, device)
                + point_source_potential(x, self.ax, qv, self.req, device)
            )
            / diff
            for x in (self.ax[low] - half, self.ax[low] + half)
        ]

    def residual(
        self, qv: np.ndarray, qt: np.ndarray, g0: float, device: str = "cpu"
    ) -> dict[str, np.ndarray]:
        """Residual of upstream's equations at (qv, qt, g0).

        Args:
            qv: (nnv,) vessel source strengths. qt: (nnt,) tissue source strengths. g0: reference level (mmHg).
            device: where the point-source sums run.

        Returns:
            Dict with "vessel" (mmHg for ordinary vessel points, flux unit for low-flow points), "tissue" (flux
            unit: qt - vol M(pt)), "mass" (flux unit: sum qv + sum qt), "pt" (the tissue PO2 implied by qv, qt, g0),
            "pv" (blood PO2 at the vessel points; at low-flow points, as upstream reports it, the mean of the
            extravascular PO2 at the two ends of the subsegment, clipped at zero) and "ends" (extravascular PO2 at
            both ends of low-flow points).
        """
        diff, blood, seg = self.params.diff * 1e8, self.blood, self.seg
        pvt = (
            point_source_potential(self.ax, self.tissue_xyz, qt, self.req, device)
            / diff
        )
        pv = blood.po2(self.march(qv), self.hd[seg])
        vessel = (
            pv - g0 - pvt - self.gvv @ qv / diff - self.gamma[seg] / self.ds[seg] * qv
        )
        low = self.lowflow[seg]
        ends = [g0 + f for f in self._ends(qt, qv, device)]
        if low.any():
            hd, q = self.hd[seg][low], self.q[seg][low]
            c = [blood.content(np.maximum(e, 0.0), hd) for e in ends]
            vessel[low] = qv[low] - q * FLOW_TO_UM3_PER_S * (c[0] - c[1])
            pv[low] = 0.5 * (np.maximum(ends[0], 0.0) + np.maximum(ends[1], 0.0))
        ptv = point_source_potential(self.tissue_xyz, self.ax, qv, self.req, device)
        pt = g0 + (ptv + self.tissue_potential(qt, "float64", device)) / diff
        return {
            "vessel": vessel,
            "tissue": qt - self.consumption(pt),
            "mass": np.array(qv.sum() + qt.sum()),
            "pt": pt,
            "pv": pv,
            "ends": ends,
        }

    def factorize(self, qv: np.ndarray, dcdp: np.ndarray):
        """LU factorization of the vessel block of the Jacobian bordered by the g0 row and column.

        Args:
            qv: (nnv,) vessel source strengths. dcdp: (nnv,) slope of the blood content curve at the vessel PO2.

        Returns:
            The scipy lu_factor result; low-flow rows are identity rows as in upstream.
        """
        diff, seg = self.params.diff * 1e8, self.seg
        nnv = len(qv)
        jvv = np.empty((nnv + 1, nnv + 1))
        for lo in range(0, nnv, 256):
            block = np.zeros((nnv, min(256, nnv - lo)))
            block[np.arange(lo, lo + block.shape[1]), np.arange(block.shape[1])] = 1.0
            jvv[:nnv, lo : lo + block.shape[1]] = self.march(qv, block)[1]
        jvv[:nnv, :nnv] = jvv[:nnv, :nnv] / dcdp[:, None] - self.gvv / diff
        jvv[np.arange(nnv), np.arange(nnv)] -= self.gamma[seg] / self.ds[seg]
        low = np.flatnonzero(self.lowflow[seg])
        jvv[low, :nnv] = 0.0
        jvv[low, low] = 1.0
        jvv[:nnv, nnv] = -1.0
        jvv[low, nnv] = 0.0
        jvv[nnv, :] = 1.0
        jvv[nnv, nnv] = 0.0
        return scipy.linalg.lu_factor(jvv)

    def linearize(
        self, qv: np.ndarray, qt: np.ndarray, g0: float, device: str = "cpu", lu=None
    ) -> dict:
        """State, exact Jacobian ingredients and block preconditioner at (qv, qt, g0).

        The preconditioner pieces are the dense LU of the vessel block bordered by the g0 row and column (low-flow
        rows replaced by identity rows as upstream does), and a screened (Yukawa) tissue convolver for
        (I + K G / diff)^-1 = I - K Y with the mean reaction slope.

        Args:
            qv: (nnv,) vessel source strengths. qt: (nnt,) tissue source strengths. g0: reference level (mmHg).
                Together the point of linearization.
            device: where sums and FFTs run.
            lu: a vessel-block factorization (scipy lu_factor result) of an earlier point to reuse (it only
                preconditions), or None to factorize here.

        Returns:
            Dict with the residual (key "res"), the slopes and the factorizations used by jacobian() and
            precondition().
        """
        res = self.residual(qv, qt, g0, device)
        pt, seg = res["pt"], self.seg
        kt = self.slopes(pt)
        dcdp = self.blood.slope(res["pv"], self.hd[seg])
        # Screening length of the mean reaction slope over the tissue points that consume (cm -> um):
        # lambda^2 = D alpha / |M'|.
        slope = (kt[kt > 0].mean() / self.vol) if (kt > 0).any() else 0.0
        decay = np.sqrt(self.params.diff / slope) * 1e4 if slope > 0 else None
        screen = (
            None
            if decay is None
            else TissueConvolver(self.axes, self.req, "float64", device, decay)
        )
        return {
            "res": res,
            "kt": kt,
            "dcdp": dcdp,
            "lu": lu if lu is not None else self.factorize(qv, dcdp),
            "qv": qv,
            "screen": screen,
        }

    def jacobian(
        self,
        lin: dict,
        dqv: np.ndarray,
        dqt: np.ndarray,
        dg0: float,
        device: str = "cpu",
    ):
        """Exact Jacobian of residual() applied to a direction.

        Args:
            lin: linearize() output.
            dqv: (nnv,) vessel direction. dqt: (nnt,) tissue direction. dg0: g0 direction.
            device: where the point-source sums and FFTs run.

        Returns:
            (vessel, tissue, mass) derivative rows in the layout of residual(): arrays (nnv,), (nnt,) and a 0-d array.
        """
        diff, seg, blood = self.params.diff * 1e8, self.seg, self.blood
        dpv = self.march(lin["qv"], dqv)[1] / lin["dcdp"]
        vessel = (
            dpv
            - dg0
            - point_source_potential(self.ax, self.tissue_xyz, dqt, self.req, device)
            / diff
            - self.gvv @ dqv / diff
            - self.gamma[seg] / self.ds[seg] * dqv
        )
        low = self.lowflow[seg]
        if low.any():
            hd, q = self.hd[seg][low], self.q[seg][low]
            dc = [
                blood.slope(e, hd) * (e > 0.0) * (dg0 + f)
                for e, f in zip(lin["res"]["ends"], self._ends(dqt, dqv, device))
            ]
            vessel[low] = dqv[low] - q * FLOW_TO_UM3_PER_S * (dc[0] - dc[1])
        dptv = point_source_potential(self.tissue_xyz, self.ax, dqv, self.req, device)
        dpt = dg0 + (dptv + self.tissue_potential(dqt, "float64", device)) / diff
        return vessel, dqt + lin["kt"] * dpt, np.array(dqv.sum() + dqt.sum())

    def precondition(
        self, lin: dict, rv: np.ndarray, rt: np.ndarray, rg: float, device: str = "cpu"
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Block Gauss-Seidel approximation of the inverse Jacobian: vessel block, screened tissue, vessel again.

        Args:
            lin: linearize() output.
            rv: (nnv,) vessel right-hand side. rt: (nnt,) tissue right-hand side. rg: mass-balance right-hand side.
            device: where the point-source sums and FFTs run.

        Returns:
            (dqv, dqt, dg0) approximately solving J d = r, shapes (nnv,), (nnt,) and a float.
        """
        diff, nnv = self.params.diff * 1e8, len(rv)

        def vessel_solve(a: np.ndarray, b: float) -> np.ndarray:
            """Solve the bordered vessel block.

            Args:
                a: (nnv,) vessel right-hand side. b: mass-balance right-hand side.

            Returns:
                (nnv + 1,) solution: the vessel part, then g0.
            """
            # No finiteness check: a singular block must reach GMRES as NaN, which solve() reports as a linear failure.
            return scipy.linalg.lu_solve(lin["lu"], np.append(a, b), check_finite=False)

        sol = vessel_solve(rv, rg)
        dqv, dg0 = sol[:nnv], sol[nnv]
        dptv = (
            point_source_potential(self.tissue_xyz, self.ax, dqv, self.req, device)
            / diff
        )
        rest = rt - lin["kt"] * (dg0 + dptv)
        kt, screen = lin["kt"], lin["screen"]
        size = len(rest)

        def tissue_apply(x: np.ndarray) -> np.ndarray:
            """Tissue block of the Jacobian, I + K G / diff.

            Args:
                x: (nnt,) tissue vector.

            Returns:
                (nnt,) the block applied to x.
            """
            return x + kt * self.tissue_potential(x, "float64", device) / diff

        def screened_apply(x: np.ndarray) -> np.ndarray:
            """Inverse of the tissue block for the mean reaction slope, I - K Y / diff.

            Args:
                x: (nnt,) tissue vector.

            Returns:
                (nnt,) the screened inverse applied to x.
            """
            return x - kt * self._convolve(screen, x) / diff

        dqt, _ = gmres(
            LinearOperator((size, size), matvec=tissue_apply),
            rest,
            M=None if screen is None else LinearOperator((size, size), matvec=screened_apply),
            rtol=1e-3,
            restart=20,
            maxiter=1,
        )
        back = (
            point_source_potential(self.ax, self.tissue_xyz, dqt, self.req, device)
            / diff
        )
        low = self.lowflow[self.seg]
        sol = vessel_solve(rv + np.where(low, 0.0, back), rg - dqt.sum())
        return sol[:nnv], dqt, sol[nnv]
