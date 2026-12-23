"""
Unit tests for Heston model Greeks.
"""

import numpy as np
import pytest

from pyheston.blackscholes.pricing import bs_vol
from tests.common_heston import hsurf, p


@pytest.mark.parametrize("flag_call", [True, False])
def test_greeks_implied_vol_matches_price(hsurf, p, flag_call):
    """The implied vol returned by greeks is consistent with the option price."""
    price, sigma, _, _ = hsurf.greeks(p.t, p.k, p.x0, p.r, flag_call)

    # implied vol is computed from the call price (put-call parity)
    price_call = price + p.disc * (p.fwd - p.k) if not flag_call else price
    vol_check = bs_vol(p.k, p.fwd, p.log_fwdk, p.disc, p.t, price_call)
    assert sigma == pytest.approx(vol_check, rel=1e-6)


def test_delta_bounds(hsurf, p):
    """Call deltas lie in (0, 1), put deltas in (-1, 0), and dDelta/dK is negative."""

    _, _, delta_call, dk_call = hsurf.greeks(p.t, p.k, p.x0, p.r, flag_call=True)
    _, _, delta_put, dk_put = hsurf.greeks(p.t, p.k, p.x0, p.r, flag_call=False)

    assert delta_call > 0 and delta_call < 1
    assert delta_put < 0 and delta_put > -1
    assert dk_call < 0 and dk_put < 0


def test_greeks_vectorized_matches_scalar(hsurf, p):
    """Greeks on a strike array match the scalar computation at each strike."""
    k = np.array([0.9, 1.0, 1.1])

    price_v, sigma_v, delta_v, dk_v = hsurf.greeks(p.t, k, p.x0, p.r)
    for i, ki in enumerate(k):
        price_s, sigma_s, delta_s, dk_s = hsurf.greeks(p.t, ki, p.x0, p.r)
        assert price_v[i] == pytest.approx(price_s, rel=1e-10)
        assert sigma_v[i] == pytest.approx(sigma_s, rel=1e-10)
        assert delta_v[i] == pytest.approx(delta_s, rel=1e-10)
        assert dk_v[i] == pytest.approx(dk_s, rel=1e-10)
