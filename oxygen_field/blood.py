"""Blood pass of the whole-field solver: oxygen transport along a directed flow graph with wall losses.

`BloodPass` follows `convect.cpp`: blood leaves a junction with the oxygen tension of the flow-weighted mix of the
incoming oxygen fluxes (the content of the mix is  sum(F_in) / sum(Q_in)  at the hematocrit  sum(Q Hd) / sum(Q),
turned into a tension by the inverse curve, and every outgoing segment then carries  Q_out * C(P, Hd_out)).

Along a segment the oxygen flux F [U] falls by the exchange with the tissue,  dF/ds = -(P_blood - P_cell) / R
per unit length, where each piece of the segment has a lumped conductance G [U/mmHg] and tissue value P_cell
(the conductances of the exchange elements of the piece, see coupling.py). With F = Q C(P) and C replaced by its
exact secant slope S = (C(P_in) - C(P_out)) / (P_in - P_out) over the piece (a Simpson slope only when the
difference is below 1e-3 mmHg, where the two agree to rounding), the tension relaxes exponentially towards the
tissue value,
    P(s) - P_cell = (P_in - P_cell) exp(-z s / L),   z = G / (Q S),
which is exact for a linear content curve, never overshoots P_cell (also for a very stiff piece, z large, where
midpoint or trapezoidal steps oscillate) and keeps P between P_in and P_cell. With the exact secant the flux of the
piece, G times the mean of P - P_cell, equals Q (C(P_in) - C(P_out)): the pass conserves oxygen to rounding and the
outflow flux Q C(P_out) is never negative (it is clipped at zero against rounding). Within a piece the curve is
approximated by its secant, so a piece much shorter than the relaxation length is needed for accuracy where the
content curve is strongly curved (see the tests for the error against an accurate ODE). S depends on P_out, so
P_out is found by regula falsi on a bracket that always exists.

Pieces are processed in "steps": the step of piece k of a segment is the time of its start node plus k + 1, where
the time of a node is the longest path (in pieces) from an inflow node, so all pieces of one step are independent
and are solved together with numpy; the number of steps is the longest path in pieces, not the number of pieces.
"""

from __future__ import annotations

import numpy as np

from .physics import Blood


class BloodPass:
    """The blood pass over a fixed flow graph and piece layout; `run` can be called repeatedly."""

    def __init__(
        self,
        blood: Blood,
        node_from: np.ndarray,
        node_to: np.ndarray,
        flow: np.ndarray,
        hd: np.ndarray,
        segment_pieces: np.ndarray,
        inlet_po2: float,
    ) -> None:
        """Precompute the schedule.

        Args:
            blood: The blood content curve.
            node_from: Node index at the flow start of each segment, shape (nseg,).
            node_to: Node index at the flow end of each segment, shape (nseg,).
            flow: Volume flow of each segment (um3/s, positive), shape (nseg,).
            hd: Discharge hematocrit of each segment, shape (nseg,).
            segment_pieces: Number of pieces of each segment, shape (nseg,).
            inlet_po2: Oxygen tension of blood entering at an inflow node, i.e. a node without incoming segments
                (mmHg).

        Raises:
            ValueError: If the flow graph has a cycle.
        """
        nseg = len(node_from)
        nnode = int(max(node_from.max(), node_to.max())) + 1
        self.blood, self.inlet = blood, inlet_po2
        self.node_from, self.node_to, self.flow, self.hd = node_from, node_to, flow, hd
        self.pieces = segment_pieces
        self.first = np.cumsum(segment_pieces) - segment_pieces
        # node time = longest path in pieces from an inflow node (Kahn order over the segments)
        indeg = np.bincount(node_to, minlength=nnode)
        outs = [[] for _ in range(nnode)]
        for s in range(nseg):
            outs[node_from[s]].append(s)
        time = np.zeros(nnode, dtype=np.int64)
        ready = [n for n in range(nnode) if indeg[n] == 0]
        while ready:
            n = ready.pop()
            for s in outs[n]:
                m = node_to[s]
                time[m] = max(time[m], time[n] + segment_pieces[s])
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
        if indeg.any():
            raise ValueError("the flow graph has a cycle")
        self.seg_step0 = time[node_from]  # step of piece k is seg_step0 + k + 1
        nstep = int((self.seg_step0 + segment_pieces).max())
        piece_seg = np.repeat(np.arange(nseg), segment_pieces)
        piece_k = np.arange(len(piece_seg)) - self.first[piece_seg]
        step = self.seg_step0[piece_seg] + piece_k + 1
        order = np.argsort(step, kind="stable")
        self.order, self.cuts = order, np.searchsorted(step[order], np.arange(1, nstep + 2))
        self.piece_seg, self.piece_k = piece_seg, piece_k
        seg_by_time = np.argsort(self.seg_step0, kind="stable")
        self.seg_order = seg_by_time
        self.seg_cuts = np.searchsorted(self.seg_step0[seg_by_time], np.arange(0, nstep + 2))
        last_step = self.seg_step0 + segment_pieces
        by_end = np.argsort(last_step, kind="stable")
        self.end_order, self.end_cuts = by_end, np.searchsorted(last_step[by_end], np.arange(1, nstep + 2))
        self.nnode, self.nstep = nnode, nstep
        self.q_in = np.bincount(node_to, weights=flow, minlength=nnode)
        self.qhd_in = np.bincount(node_to, weights=flow * hd, minlength=nnode)
        # hematocrit conservation at junctions: relative mismatch of  sum(Q Hd)  in against out, per node
        qhd_out = np.bincount(node_from, weights=flow * hd, minlength=nnode)
        both = (self.q_in > 0) & (np.bincount(node_from, minlength=nnode) > 0)
        scale = np.maximum(np.maximum(self.qhd_in, qhd_out), 1.0e-300)
        self.hd_mismatch = np.where(both, np.abs(self.qhd_in - qhd_out) / scale, 0.0)

    def _relax(
        self, q: np.ndarray, hd: np.ndarray, p_in: np.ndarray, g: np.ndarray, p_cell: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tension leaving a piece and the relaxation number z = G / (Q S) of the piece.

        P_out is the root of  phi(P_out) = P_out - P_cell - (P_in - P_cell) exp(-z)  with S the exact secant slope
        of the content over [P_out, P_in] (a difference of contents per mmHg, not multiplied by Q, so no wall flux
        is lost when Q is large; Simpson's rule on the slope when the difference is below 1e-3 mmHg). phi changes
        sign on the bracket between P_in and P_cell (from <= 0 at the end nearer to P_cell to >= 0 at the other), so
        the Illinois variant of regula falsi on it always converges.

        Args:
            q: Volume flow of the segments (um3/s), shape (n,).
            hd: Hematocrit, shape (n,).
            p_in: Tension entering the piece (mmHg), shape (n,).
            g: Lumped conductance of the piece (U/mmHg), shape (n,).
            p_cell: Mean tissue tension seen by the piece (mmHg), shape (n,).

        Returns:
            (P_out (mmHg), z), each of shape (n,).
        """
        blood, d = self.blood, p_in - p_cell
        slope_in, content_in = blood.slope(p_in, hd), blood.content(p_in, hd)  # constant over the iteration

        def relaxation(x: np.ndarray) -> np.ndarray:
            """z at the trial tension x.

            Args:
                x: Trial tension leaving the piece (mmHg), shape (n,).

            Returns:
                G / (Q S) with the secant slope S over [x, P_in], shape (n,).
            """
            dp = p_in - x
            small = np.abs(dp) < 1.0e-3
            s = (content_in - blood.content(x, hd)) / np.where(small, 1.0, dp)
            if small.any():  # Simpson only where it is used (the same operations on the same values)
                s_in, p0, x0, h0 = (np.broadcast_to(a, s.shape)[small] for a in (slope_in, p_in, x, hd))
                s[small] = (s_in + 4.0 * blood.slope(0.5 * (p0 + x0), h0) + blood.slope(x0, h0)) / 6.0
            return g / (q * s)

        def phi(x: np.ndarray) -> np.ndarray:
            """Residual of the relaxation equation at the trial tension x.

            Args:
                x: Trial tension leaving the piece (mmHg), shape (n,).

            Returns:
                x - P_cell - (P_in - P_cell) exp(-z(x)), shape (n,).
            """
            return x - p_cell - d * np.exp(-relaxation(x))

        a, b = np.minimum(p_in, p_cell), np.maximum(p_in, p_cell)
        fa, fb = phi(a), phi(b)
        last = np.zeros(len(a), bool)
        x = 0.5 * (a + b)
        for _ in range(100):
            span = fb - fa
            with np.errstate(invalid="ignore", divide="ignore"):
                x = np.where(span > 0.0, (a * fb - b * fa) / np.where(span > 0.0, span, 1.0), 0.5 * (a + b))
            fx = phi(x)
            if np.abs(fx).max() < 1.0e-10:
                break
            upper = fx > 0.0
            b, fb = np.where(upper, x, b), np.where(upper, fx, fb)
            a, fa = np.where(upper, a, x), np.where(upper, fa, fx)
            fa = np.where(upper & last, 0.5 * fa, fa)
            fb = np.where(~upper & ~last, 0.5 * fb, fb)
            last = upper
        return x, relaxation(x)

    def relax_pieces(
        self, q: np.ndarray, hd: np.ndarray, p_in: np.ndarray, g: np.ndarray, p_cell: np.ndarray, pieces: int
    ) -> np.ndarray:
        """Tension leaving a vessel of total conductance g that exchanges with a fixed tissue tension, integrated in
        `pieces` equal pieces of conductance g / pieces (the exact exponential step of `_relax` in each). Oxygen is
        conserved exactly: the uptake Q (C(P_in) - C(P_out)) is the sum of the piece fluxes. The error against the
        differential equation falls like 1 / pieces.

        Args:
            q: Volume flow (um3/s), shape (n,).
            hd: Hematocrit, shape (n,).
            p_in: Tension entering (mmHg), shape (n,).
            g: Total conductance (U/mmHg), shape (n,).
            p_cell: Tissue tension (mmHg), shape (n,).
            pieces: Number of equal pieces, at least 1.

        Returns:
            Tension leaving the last piece (mmHg), shape (n,).
        """
        p = p_in
        for _ in range(pieces):
            p, _ = self._relax(q, hd, p, g / pieces, p_cell)
        return p

    def run(self, g: np.ndarray, p_cell: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pass the blood through the network once.

        Args:
            g: Lumped exchange conductance of every piece (U/mmHg), shape (npiece,).
            p_cell: Conductance-weighted tissue tension seen by every piece (mmHg), shape (npiece,); where g is
                zero it is not used.

        Returns:
            (p_exchange, p_mid, f_in, f_out): per piece, the mean blood tension that produces the exchange flux
            (P_cell + (F_in - F_out) / G), the blood tension at the piece midpoint, and the oxygen flux entering
            and leaving the piece (U).
        """
        npiece = len(self.piece_seg)
        f_in, f_out = np.zeros(npiece), np.zeros(npiece)
        p_ex, p_mid, p_out = np.zeros(npiece), np.zeros(npiece), np.zeros(npiece)
        seg_p_in = np.zeros(len(self.node_from))
        node_f = np.zeros(self.nnode)
        for t in range(1, self.nstep + 1):
            # junction mixing for the segments that start at nodes of time t - 1: the tension of the mixed flux
            # (its content leaves at the hematocrit of the segment, which keeps that tension)
            segs = self.seg_order[self.seg_cuts[t - 1] : self.seg_cuts[t]]
            if len(segs):
                nodes = self.node_from[segs]
                qin = self.q_in[nodes]
                hmix = np.where(qin > 0, self.qhd_in[nodes] / np.where(qin > 0, qin, 1.0), 0.0)
                seg_p_in[segs] = np.where(
                    qin > 0, self.blood.po2(node_f[nodes] / np.where(qin > 0, qin, 1.0), hmix), self.inlet
                )
            idx = self.order[self.cuts[t - 1] : self.cuts[t]]
            seg = self.piece_seg[idx]
            q, hd, gg, pc = self.flow[seg], self.hd[seg], g[idx], p_cell[idx]
            first = self.piece_k[idx] == 0
            p_in = np.where(first, seg_p_in[seg], p_out[np.maximum(idx - 1, 0)])
            f_in_piece = np.where(first, q * self.blood.content(p_in, hd), f_out[np.maximum(idx - 1, 0)])
            po, z = self._relax(q, hd, p_in, gg, pc)
            mean = (p_in - pc) * np.where(z > 1.0e-9, -np.expm1(-z) / np.where(z > 1.0e-9, z, 1.0), 1.0)
            flux = gg * mean  # G times the mean of P - P_cell along the piece = Q (C_in - C_out) for the exact secant
            fi, fo = f_in_piece, np.maximum(f_in_piece - flux, 0.0)
            f_in[idx], f_out[idx], p_out[idx] = fi, fo, po
            p_mid[idx] = pc + (p_in - pc) * np.exp(-0.5 * z)
            p_ex[idx] = pc + mean
            # segments whose last piece was just solved feed their end node
            ended = self.end_order[self.end_cuts[t - 1] : self.end_cuts[t]]
            if len(ended):
                np.add.at(node_f, self.node_to[ended], f_out[self.first[ended] + self.pieces[ended] - 1])
        return p_ex, p_mid, f_in, f_out
