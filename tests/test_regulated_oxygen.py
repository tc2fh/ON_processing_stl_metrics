"""Tests of the loop driver between flow regulation and the oxygen solver (scripts/regulated_oxygen.py)."""

from __future__ import annotations

import numpy as np
import pytest

from flow_regulation import network
from scripts import regulated_oxygen


def estimate(seed: int) -> network.Feedback:
    """A blood data estimate with random values on 5 segments and 3 outlets (no network: `blend` does not use it)."""
    rng = np.random.default_rng(seed)
    sat_in = rng.uniform(0.6, 0.95, 3)
    return network.Feedback(
        net=None, s_loc=rng.uniform(0.1, 0.5, 5), sat_in=sat_in, sat_venous=sat_in - rng.uniform(0.1, 0.4, 3),
        q_ref=rng.uniform(1.0, 9.0, 3), capillary_length_um=500.0, p50=38.0, hill=2.7,
    )  # fmt: skip


def test_blend_limits():
    """Share 1 gives the new estimate, equal data give it back, and the reference flows are always the new ones."""
    old, new = estimate(1), estimate(2)
    full = regulated_oxygen.blend(old, new, 1.0)
    same = regulated_oxygen.blend(new, new, 0.3)
    for name in ("s_loc", "sat_in", "sat_venous", "q_ref"):
        np.testing.assert_allclose(getattr(full, name), getattr(new, name), rtol=0, atol=1e-15)
        np.testing.assert_allclose(getattr(same, name), getattr(new, name), rtol=0, atol=1e-15)
    assert regulated_oxygen.blend(old, new, 0.5).q_ref is new.q_ref


@pytest.mark.parametrize("share", [0.25, 0.5])
def test_blend_mixes_oxygen_given_up(share: float):
    """Local signal, entering saturation and the oxygen given up per outlet (saturation drop times flow) are mixed
    linearly; the venous saturation follows from the new reference flows."""
    old, new = estimate(3), estimate(4)
    mixed = regulated_oxygen.blend(old, new, share)
    given_up = lambda f: (f.sat_in - f.sat_venous) * f.q_ref
    np.testing.assert_allclose(mixed.s_loc, share * new.s_loc + (1 - share) * old.s_loc, rtol=1e-14)
    np.testing.assert_allclose(mixed.sat_in, share * new.sat_in + (1 - share) * old.sat_in, rtol=1e-14)
    np.testing.assert_allclose(given_up(mixed), share * given_up(new) + (1 - share) * given_up(old), rtol=1e-12)


def test_blend_outlet_without_flow():
    """An outlet whose reference flow is zero gives up nothing: its venous saturation is the entering one; a
    saturation that would leave [0, 1] is clipped."""
    old, new = estimate(5), estimate(6)
    q_ref = new.q_ref.copy()
    q_ref[0], q_ref[1] = 0.0, 1e-9
    mixed = regulated_oxygen.blend(old, network.Feedback(**{**vars(new), "q_ref": q_ref}), 0.5)
    assert mixed.sat_venous[0] == mixed.sat_in[0]
    assert mixed.sat_venous[1] == 0.0
