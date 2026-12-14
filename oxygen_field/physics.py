"""Oxygen physics shared by the whole-field solver: the blood oxygen content curve with its inverse and slope
(`Blood`, identical to GreensV4_GPU blood.cpp / input.cpp including the linear extensions of the Hill curve),
the wall resistance table lookup (`wall_resistance`) and the unit conversions.

Unit system of the whole package (the one of GreensV4_GPU): lengths in um, oxygen tension in mmHg, and oxygen
amounts per second in the flux unit  U = (cm3 O2 / cm3) * um3 / s  (so 1 U = 1e-12 cm3 O2 / s).
  - Blood flow q [nl/min] times FLOW_TO_UM3_PER_S gives um3/s (1 nl = 1e6 um3, 1 min = 60 s); times a blood oxygen
    content C [cm3 O2 / cm3] it is an oxygen flux in U (greens.cpp `flowfac = 1e6/60`).
  - Tissue D*alpha [cm3 O2 / cm / s / mmHg] times DIFF_TO_UNIT gives U / (um * mmHg): a face of area A [um2] and
    distance d [um] conducts D*alpha*A/d in U/mmHg (greens.cpp `diff = diff * 1e8`; derivation: 1 cm3 O2/s
    = 1e12 U and 1 cm = 1e4 um, so cm3 O2 / (cm s mmHg) * um = 1e-4 cm3/s/mmHg = 1e8 U/mmHg).
  - Tissue consumption M [cm3 O2 / cm3 / s] in a volume V [um3] is M*V in U (greens.cpp `qt = mtiss * vol`).
  - The wall resistance table K [mmHg um s / um3 O2] gives the oxygen leaving a vessel per unit length as
    (P_blood - P_wall) / K in U / um (greens.cpp: pv - pev = gamma1 / ds * qv with qv the efflux of a piece of
    length ds in U).
"""

from __future__ import annotations

import numpy as np
from greens import Resistance, SoluteParams

FLOW_TO_UM3_PER_S = 1.0e6 / 60.0
DIFF_TO_UNIT = 1.0e8
UNIT_TO_CM3_PER_S = 1.0e-12


class Blood:
    """Blood oxygen content C(P, Hd) [cm3 O2 / cm3 blood], its slope and inverse, as in upstream blood.cpp.

    Between P = 0.1*P50 and 5*P50 the content is the Hill curve Hd*cs*S(P) + alphab*P; below and above, upstream
    continues linearly; for P < 0 it is alphab*P. The value is continuous at both junctions; the slope only at
    5*P50 (at 0.1*P50 it jumps by a factor of 2.3 to 2.4 for the default and the human P50, as upstream). All
    methods take numpy arrays (or scalars) and are vectorized.
    """

    def __init__(self, params: SoluteParams) -> None:
        """Set the curve constants.

        Args:
            params: Oxygen parameters (p50, fn, cs, alphab are used).
        """
        self.p50, self.n, self.cs, self.alphab = params.p50, params.fn, params.cs, params.alphab
        self.plow, self.phigh = 0.1 * self.p50, 5.0 * self.p50
        self.clowfac = self.cs * (1.0 - 1.0 / (1.0 + (self.plow / self.p50) ** self.n))
        self.chighfac = self.cs * (1.0 - 1.0 / (1.0 + (self.phigh / self.p50) ** self.n))
        x = self.phigh / self.p50
        self.pphighfac = self.cs * self.n / self.p50 * x ** (self.n - 1) / (1.0 + x**self.n) ** 2

    def content(self, p: np.ndarray, hd: np.ndarray) -> np.ndarray:
        """Oxygen content of blood (upstream bloodconc).

        Args:
            p: Oxygen tension (mmHg).
            hd: Discharge hematocrit (dimensionless).

        Returns:
            Content in cm3 O2 / cm3 blood, same shape as the broadcast inputs.
        """
        p, hd = np.broadcast_arrays(np.asarray(p, float), np.asarray(hd, float))
        xn = (np.maximum(p, 0.0) / self.p50) ** self.n
        bound = np.where(
            p < self.plow,
            self.clowfac * hd * p / self.plow,
            np.where(
                p < self.phigh,
                self.cs * hd * xn / (1.0 + xn),
                (self.chighfac + (p - self.phigh) * self.pphighfac) * hd,
            ),
        )
        return np.where(p < 0.0, 0.0, bound) + self.alphab * p

    def slope(self, p: np.ndarray, hd: np.ndarray) -> np.ndarray:
        """Derivative of the content with respect to P (upstream bloodconcp).

        Args:
            p: Oxygen tension (mmHg).
            hd: Discharge hematocrit (dimensionless).

        Returns:
            dC/dP in cm3 O2 / cm3 / mmHg.
        """
        p, hd = np.broadcast_arrays(np.asarray(p, float), np.asarray(hd, float))
        x = np.maximum(p, 0.0) / self.p50
        hill = self.cs * hd * self.n / self.p50 * x ** (self.n - 1.0) / (1.0 + x**self.n) ** 2
        bound = np.where(
            p < self.plow,
            self.clowfac * hd / self.plow,
            np.where(p < self.phigh, hill, self.pphighfac * hd),
        )
        return np.where(p < 0.0, 0.0, bound) + self.alphab

    def po2(self, c: np.ndarray, hd: np.ndarray) -> np.ndarray:
        """Oxygen tension of blood with a given content (upstream blood, to machine precision).

        The content is strictly increasing in P, so the inverse is closed-form on the two linear extensions and
        a bracketed Newton iteration (bisection when Newton leaves the bracket) on the Hill part.

        Args:
            c: Oxygen content (cm3 O2 / cm3 blood); negative values give negative P as upstream does.
            hd: Discharge hematocrit (dimensionless).

        Returns:
            Oxygen tension in mmHg, same shape as the broadcast inputs.
        """
        c, hd = (a.copy() for a in np.broadcast_arrays(np.asarray(c, float), np.asarray(hd, float)))
        clow = self.clowfac * hd + self.alphab * self.plow
        chigh = self.chighfac * hd + self.alphab * self.phigh
        p = np.where(
            (hd < 1.0e-6) | (c < 0.0),
            c / self.alphab,
            np.where(
                c < clow,
                c * self.plow / np.maximum(clow, 1e-300),
                self.phigh + (c - chigh) / (self.pphighfac * hd + self.alphab),
            ),
        )
        mid = (hd >= 1.0e-6) & (c >= clow) & (c < chigh)
        if mid.any():
            cm, hm = c[mid], hd[mid]
            lo, hi = np.full(cm.shape, self.plow), np.full(cm.shape, self.phigh)
            r = np.clip((cm - self.alphab * self.plow) / (hm * self.cs), 1e-9, 1.0 - 1e-9)
            x = np.clip(self.p50 * (r / (1.0 - r)) ** (1.0 / self.n), self.plow, self.phigh)
            for _ in range(200):
                f = self.content(x, hm) - cm
                lo, hi = np.where(f < 0.0, x, lo), np.where(f >= 0.0, x, hi)
                step = x - f / self.slope(x, hm)
                new = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
                done = np.abs(new - x).max() < 1e-12
                x = new
                if done:
                    break
            p[mid] = x
        return p


def wall_resistance(resistance: Resistance, diameter: np.ndarray) -> np.ndarray:
    """Intravascular resistance K of each vessel (upstream gamma1): linear interpolation in diameter, held at the
    first and last table values outside the table. An empty table means no wall resistance, as upstream's
    nresis = 0 does (greens.cpp: gamma1 stays 0).

    Args:
        resistance: The table (diameters in um, K in mmHg um s / um3 O2), possibly empty.
        diameter: Vessel diameters (um).

    Returns:
        K per vessel in mmHg um s / um3 O2 (U per um per mmHg is 1/K); zeros for an empty table.
    """
    if len(resistance.diameter) == 0:
        return np.zeros(np.shape(diameter))
    return np.interp(diameter, resistance.diameter, resistance.resistance)
