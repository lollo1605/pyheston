"""
Unit tests for Heston option pricing
"""

import pytest

from pyheston import HestonChebyshev
from pyheston.blackscholes import bs_price
from pyheston.heston.pricing import _bs_price
from tests.common import *
from tests.common_heston import hsurf, p


def test_price(p, hsurf):
    """Test Heston option pricing against expected benchmark value."""
    expected_price = 0.11423967655220299
    actual_price = hsurf.price(t=p.t, k=p.k, x0=p.x0, r=p.r)
    assert actual_price == pytest.approx(expected_price)


@pytest.mark.parametrize("flag_call", [True, False])
@pytest.mark.parametrize("delta", [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
def test_price_from_delta_typical(p, hsurf, flag_call, delta):

    if not flag_call:
        delta = -delta

    k, price = hsurf.price_from_delta(p.t, delta, p.x0, p.r, flag_call)
    # Check that returned strike is positive and price is positive
    assert k > 0
    assert price > 0

    # Check that the delta at the returned strike is close to the input delta
    _, _, delta_check, _ = hsurf.greeks(p.t, k, p.x0, p.r, flag_call)

    assert delta_check == pytest.approx(delta, rel=1e-6, abs=5e-8)


def test_legacy(p, hsurf):
    """Test backwards compatibility with legacy pricing implementation."""
    legacy_price = carr_madan_heston_call_option(
        p.fwd,
        p.v0,
        1.0,
        p.kappa,
        p.theta,
        p.sigma,
        p.rho,
        p.t,
        p.k,
        p.r,
        0.75,
    )
    price = hsurf.price(t=p.t, k=p.k, x0=p.x0, r=p.r)

    assert legacy_price == pytest.approx(price)


def test_blackscholes(p):
    """Test that Heston pricing reduces to Black-Scholes when volatility parameters are zero."""
    bs_price_result, _, _ = bs_price(
        p.k, p.fwd, p.log_fwdk, p.disc, p.t, math.sqrt(p.v0), True
    )

    hsurf0 = HestonChebyshev(0.0, 0.0, 0.0, 0.0, p.v0)
    heston_price_result = hsurf0.price(t=p.t, k=p.k, x0=p.x0, r=p.r)

    assert bs_price_result == pytest.approx(heston_price_result)


def test_small_volatility_limit(p):
    """Test Heston pricing with very small volatility parameters approaches Black-Scholes."""
    bs_price_result = _bs_price(p.k, p.fwd, p.log_fwdk, p.disc, p.t, p.v0, True)

    hsurfeps = HestonChebyshev(p.eps, p.eps, p.eps, p.rho, p.v0)
    heston_price_result = hsurfeps.price(t=p.t, k=p.k, x0=p.x0, r=p.r)

    assert heston_price_result == pytest.approx(bs_price_result)


def test_put_call_parity(hsurf, p):
    """Call minus put price equals the discounted forward-strike difference."""
    call = hsurf.price(p.t, p.k, p.x0, p.r, flag_call=True)
    put = hsurf.price(p.t, p.k, p.x0, p.r, flag_call=False)

    expected = p.disc * (p.fwd - p.k)
    assert call - put == pytest.approx(expected, rel=1e-8, abs=1e-10)
