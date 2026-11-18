"""Matrix-free conjugate gradients preconditioned by geometric (aggregation) multigrid for the tissue equation.

The operator (every tissue cell i, scaled by 1 / (D alpha h)) is a weighted graph Laplacian plus a diagonal:

    (A x)_i = sum over the 6 neighbors n of  w_in (x_i - x_n)  +  diag_i x_i

where the weight w_in is 1 when both cells are tissue and 0 when n is outside the box or a lumen cell (homogeneous
Neumann condition on the box faces and at the walls of resolved vessels), and diag_i >= 0 collects consumption and
the Robin exchange with the vessels. Lumen cells are kept in the arrays as inactive cells (all weights and the
diagonal zero, value kept at zero).

Coarse levels are Galerkin coarse operators of 2 x 2 x 2 aggregation (piecewise constant prolongation, restriction by
summation): coarse weights are the sums of the fine face weights that cross a coarse face and the coarse diagonal
is the sum of the fine diagonals, so every level has the same form. Odd sizes are padded with inactive cells.
A V-cycle uses damped Jacobi smoothing (the same number of sweeps before and after, so the cycle is a symmetric
positive definite preconditioner for CG), a dense inverse on the coarsest level, and a scalar `scale` on the
coarse-grid correction (aggregation multigrid under-corrects). The code runs on numpy or cupy arrays alike.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

Array = Any  # numpy or cupy array


def _pool(x: Array, axes: Any) -> Array:
    """Sum pairs of neighboring entries along the given axes (every such axis must have even length).

    Args:
        x: Array.
        axes: Axes to pool.

    Returns:
        Array whose length along each pooled axis is halved.
    """
    shape, pairs, pos = [], [], 0
    for b, s in enumerate(x.shape):
        if b in axes:
            shape += [s // 2, 2]
            pairs.append(pos + 1)
            pos += 2
        else:
            shape.append(s)
            pos += 1
    return x.reshape(shape).sum(axis=tuple(pairs))


class Multigrid:
    """Hierarchy of weighted Laplacians for one tissue geometry; `set_diag` sets the diagonal, `solve` runs PCG."""

    def __init__(
        self,
        xp: Any,
        active: Array,
        dtype: Any = np.float64,
        coarsest: int = 512,
        omega: float = 0.8,
        sweeps: int = 2,
        scale: float = 1.0,
    ) -> None:
        """Build the face weights of all levels.

        Args:
            xp: numpy or cupy.
            active: Boolean array of the grid shape, True for tissue cells.
            dtype: Floating point type of the preconditioner levels (the operator of the CG iteration is always
                float64).
            coarsest: Levels with at most this many cells are solved directly.
            omega: Jacobi damping factor.
            sweeps: Jacobi sweeps before and after the coarse-grid correction.
            scale: Factor on the coarse-grid correction.
        """
        self.xp, self.dtype, self.omega, self.sweeps, self.scale = xp, np.dtype(dtype), omega, sweeps, scale
        w = []
        for ax in range(3):
            wa = xp.zeros(active.shape, dtype=np.float64)
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            wa[tuple(lo)] = (active[tuple(lo)] & active[tuple(hi)]).astype(np.float64)
            w.append(wa)
        self.mask = active.astype(np.float64)
        self.w = [w]
        while self.w[-1][0].size > coarsest:
            fine = self.w[-1]
            even = [s + s % 2 for s in fine[0].shape]
            coarse = []
            for ax in range(3):
                wp = xp.pad(fine[ax], [(0, e - s) for s, e in zip(fine[ax].shape, even)])
                sel = [slice(None)] * 3
                sel[ax] = slice(1, None, 2)
                coarse.append(_pool(wp[tuple(sel)], [b for b in range(3) if b != ax]))
            self.w.append(coarse)
        self.shapes = [lv[0].shape for lv in self.w]
        self.wc = [[a.astype(self.dtype, copy=False) for a in lv] for lv in self.w]

    def _tot(self, w: list[Array], diag: Array) -> Array:
        """Diagonal of the operator on one level.

        Args:
            w: Face weights of the level, one array per axis.
            diag: Diagonal term (consumption and exchange) of the level.

        Returns:
            diag plus the weights of all faces of each cell, same shape as diag.
        """
        tot = diag.copy()
        for ax in range(3):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            tot[tuple(lo)] += w[ax][tuple(lo)]
            tot[tuple(hi)] += w[ax][tuple(lo)]
        return tot

    def _apply(self, w: list[Array], tot: Array, x: Array) -> Array:
        """Apply the operator of one level.

        Args:
            w: Face weights of the level, one array per axis.
            tot: Diagonal of the operator on the level (`_tot`).
            x: Vector (grid shaped array of the level).

        Returns:
            The operator applied to x, same shape.
        """
        y = tot * x
        for ax in range(3):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            wl = w[ax][tuple(lo)]
            y[tuple(lo)] -= wl * x[tuple(hi)]
            y[tuple(hi)] -= wl * x[tuple(lo)]
        return y

    def set_diag(self, diag: Array) -> None:
        """Set the diagonal term of the operator (consumption and exchange) on all levels.

        Args:
            diag: Array of the grid shape, float64, zero in lumen cells.
        """
        xp = self.xp
        self.tot0 = self._tot(self.w[0], diag)
        d = diag.astype(self.dtype, copy=False)
        self.tot, self.invd = [], []
        for lv, wl in enumerate(self.wc):
            if lv:
                even = [s + s % 2 for s in self.shapes[lv - 1]]
                d = _pool(xp.pad(d, [(0, e - s) for s, e in zip(d.shape, even)]), (0, 1, 2))
            tot = self._tot(wl, d)
            self.tot.append(tot)
            self.invd.append(xp.where(tot > 0, self.omega / xp.where(tot > 0, tot, 1.0), 0.0).astype(self.dtype))
        n = self.tot[-1].size
        mat = xp.zeros((n, n))
        ids = xp.arange(n).reshape(self.shapes[-1])
        for ax in range(3):
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[ax], hi[ax] = slice(None, -1), slice(1, None)
            i, j, wv = ids[tuple(lo)].ravel(), ids[tuple(hi)].ravel(), self.w[-1][ax][tuple(lo)].ravel()
            mat[i, j] -= wv
            mat[j, i] -= wv
        t = self.tot[-1].ravel().astype(np.float64)
        mat[xp.arange(n), xp.arange(n)] = xp.where(t > 0, t, 1.0)
        self.coarse_inv = xp.linalg.inv(mat)

    def _cycle(self, lv: int, b: Array) -> Array:
        """One V-cycle on a level.

        Args:
            lv: Level index (0 = finest).
            b: Right-hand side on that level (zero initial guess), in the preconditioner dtype.

        Returns:
            The approximate solution on that level, same shape and dtype as b.
        """
        xp = self.xp
        if lv == len(self.wc) - 1:
            return (self.coarse_inv @ b.ravel().astype(np.float64)).reshape(b.shape).astype(self.dtype)
        w, tot, invd = self.wc[lv], self.tot[lv], self.invd[lv]
        x = invd * b
        for _ in range(self.sweeps - 1):
            x += invd * (b - self._apply(w, tot, x))
        r = b - self._apply(w, tot, x)
        even = [s + s % 2 for s in r.shape]
        r = _pool(xp.pad(r, [(0, e - s) for s, e in zip(r.shape, even)]), (0, 1, 2))
        xc = self._cycle(lv + 1, r)
        for ax in range(3):
            xc = xp.repeat(xc, 2, axis=ax)
        x += self.scale * xc[tuple(slice(0, s) for s in b.shape)]
        for _ in range(self.sweeps):
            x += invd * (b - self._apply(w, tot, x))
        return x

    def solve(
        self, b: Array, x0: Array, rtol: float, maxit: int, extra: Callable[[Array], Array] | None = None
    ) -> tuple[Array, int, float]:
        """Solve A x = b by preconditioned conjugate gradients, stopping when |b - A x| <= rtol |b|.

        The operator is the weighted Laplacian plus the diagonal set by `set_diag`, plus `extra` if given (a symmetric
        positive semi-definite operator; its diagonal should be part of the set diagonal, so that the preconditioner
        sees it).

        Args:
            b: Right-hand side, float64, zero in lumen cells.
            x0: Initial guess, float64, zero in lumen cells.
            rtol: Relative residual tolerance.
            maxit: Iteration limit.
            extra: Optional function x -> (extra operator minus its diagonal part already in the set diagonal) x.

        Returns:
            (x, iterations, relative residual) with x float64.
        """
        xp = self.xp

        def op(v: Array) -> Array:
            """Full operator (weighted Laplacian, diagonal and `extra`) applied to v."""
            y = self._apply(self.w[0], self.tot0, v)
            return y if extra is None else y + extra(v)

        x = x0.copy()
        r = b - op(x)
        bnorm = float(xp.sqrt(xp.vdot(b, b)))
        if bnorm == 0.0:
            return xp.zeros_like(b), 0, 0.0
        z = self.mask * self._cycle(0, r.astype(self.dtype)).astype(np.float64)
        p, rz = z.copy(), float(xp.vdot(r, z))
        res = float(xp.sqrt(xp.vdot(r, r))) / bnorm
        it = 0
        while res > rtol and it < maxit:
            ap = op(p)
            alpha = rz / float(xp.vdot(p, ap))
            x += alpha * p
            r -= alpha * ap
            it += 1
            res = float(xp.sqrt(xp.vdot(r, r))) / bnorm
            if res <= rtol:
                break
            z = self.mask * self._cycle(0, r.astype(self.dtype)).astype(np.float64)
            rz_new = float(xp.vdot(r, z))
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x, it, res
