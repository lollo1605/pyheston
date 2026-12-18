"""Test Black-Scholes pricing, implied volatility, and deltas."""

from dataclasses import dataclass

import numpy as np
import pytest

from pyheston.blackscholes.pricing import bs_delta, bs_price, bs_price_ufunc, bs_vol


@dataclass
class BSParams:
    k: float = 100.0
    fwd: float = 100.0
    disc: float = 1.0
    t: float = 1.0
    sigma: float = 0.2

    @property
    def log_fwdk(self):
        return np.log(self.fwd / self.k)


@pytest.fixture
def p():
    return BSParams()


def test_bs_price_call_put(p):
    # Call
    price, vega, volga = bs_price(p.k, p.fwd, p.log_fwdk, p.disc, p.t, p.sigma, True)
    assert price > 0
    assert vega > 0

    # Put
    price_put, vega_put, volga_put = bs_price(
        p.k, p.fwd, p.log_fwdk, p.disc, p.t, p.sigma, False
    )
    assert price_put > 0
    assert vega_put > 0

    # Put-call parity
    assert np.isclose(price - price_put, p.fwd - p.k, atol=1e-6)


@pytest.mark.parametrize("flag_call", [True, False])
def test_bs_price_ufunc_vectorized(flag_call, p):
    k = np.array([90.0, 100.0, 110.0])
    bs, vega, volga = bs_price_ufunc(
        k, p.fwd, np.log(p.fwd / k), p.disc, p.t, p.sigma, flag_call
    )
    assert np.all(bs > 0)
    assert np.all(vega > 0)


def test_bs_vol_typical(p):
    price, _, _ = bs_price(p.k, p.fwd, p.log_fwdk, p.disc, p.t, p.sigma, True)
    implied = bs_vol(p.k, p.fwd, p.log_fwdk, p.disc, p.t, price)
    assert np.isclose(implied, p.sigma, atol=1e-6)


def test_bs_vol_invalid(p):
    sigma = bs_vol(p.k, p.fwd, p.log_fwdk, p.disc, p.t, -1.0)
    assert np.isnan(sigma)
    # NaN strike
    sigma = bs_vol(np.nan, p.fwd, p.log_fwdk, p.disc, p.t, 10.0)
    assert np.isnan(sigma)


@pytest.mark.parametrize("flag_call", [True, False])
def test_bs_delta_call_put(flag_call, p):
    delta, delta_k = bs_delta(p.k, p.fwd, p.log_fwdk, p.disc, p.t, p.sigma, flag_call)
    if flag_call:
        assert 0 < delta < 1
    else:
        assert -1 < delta < 0
    assert delta_k < 0


@pytest.mark.parametrize("flag_call", [True, False])
def test_bs_delta_vectorized(flag_call, p):
    k = np.array([90.0, 100.0, 110.0])
    delta, delta_k = bs_delta(
        k, p.fwd, np.log(p.fwd / k), p.disc, p.t, p.sigma, flag_call
    )
    if flag_call:
        assert np.all((0 < delta) & (delta < 1))
    else:
        assert np.all((-1 < delta) & (delta < 0))
    assert np.all(delta_k < 0)


@pytest.mark.parametrize("flag_call", [True, False])
def test_bs_delta_k_derivative_numerical(flag_call, p):
    eps = 1e-5
    _, delta_k = bs_delta(p.k, p.fwd, p.log_fwdk, p.disc, p.t, p.sigma, flag_call)
    k_up = p.k + eps
    k_down = p.k - eps
    log_fwdk_up = np.log(p.fwd / k_up)
    log_fwdk_down = np.log(p.fwd / k_down)
    delta_up, _ = bs_delta(k_up, p.fwd, log_fwdk_up, p.disc, p.t, p.sigma, flag_call)
    delta_down, _ = bs_delta(
        k_down, p.fwd, log_fwdk_down, p.disc, p.t, p.sigma, flag_call
    )
    num_deriv = (delta_up - delta_down) / (2 * eps)
    assert np.isclose(delta_k, num_deriv, rtol=1e-4, atol=1e-6)
