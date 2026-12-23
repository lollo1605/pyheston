"""
Tests for HestonCOS.price_fft: FFT-grid prices must match HestonCOS.price evaluated at the same strikes.
"""

import numpy as np
import pytest

from pyheston import HestonCOS
from tests.common_heston import p


@pytest.fixture
def hsurf(request, p):
    return HestonCOS(
        kappa=p.kappa,
        theta=p.theta,
        sigma=p.sigma,
        rho=p.rho,
        v0=p.v0,
        n=256,
        L=12.0,
        alpha=request.param,
    )


@pytest.mark.parametrize("hsurf", [0.0, -1.0], indirect=True)
@pytest.mark.parametrize("flag_call", [True, False])
def test_price_fft_matches_price(hsurf, flag_call, p):
    """price_fft prices equal HestonCOS.price at the FFT strikes."""

    strikes, prices_fft = hsurf.price_fft(t=p.t, x0=p.x0, r=p.r, flag_call=flag_call)

    # sanity checks on the returned grid
    assert strikes.shape == prices_fft.shape
    assert strikes.size == hsurf.n
    assert np.all(np.diff(strikes) < 0), "strikes should be decreasing"

    prices = hsurf.price(t=p.t, k=strikes, x0=p.x0, r=p.r, flag_call=flag_call)

    np.testing.assert_allclose(prices_fft, prices, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("hsurf", [0.0, -1.0], indirect=True)
def test_price_fft_grid_spacing(hsurf, p):
    """FFT strikes correspond to the uniform log-strike grid of the truncation."""
    strikes, _ = hsurf.price_fft(t=p.t, x0=p.x0, r=p.r)

    a, b = hsurf.ab(p.t)
    expected = np.exp(
        np.log(p.x0 * np.exp(p.r * p.t)) - np.linspace(a, 2 * b - a, hsurf.n + 1)[:-1]
    )
    np.testing.assert_allclose(strikes, expected)
