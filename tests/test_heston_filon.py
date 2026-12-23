"""
Unit tests for Heston Filon pricing methods.
"""

import numpy as np
import pytest

from pyheston import HestonChebyshev, HestonFilonAdaptive, HestonFilonUniform
from tests.common_heston import p


@pytest.fixture(params=["adaptive", "uniform"])
def hsurf(request, p):
    cls = HestonFilonAdaptive if request.param == "adaptive" else HestonFilonUniform
    return cls(p.kappa, p.theta, p.sigma, p.rho, p.v0)


@pytest.mark.parametrize("flag_call", [True, False])
def test_price_against_chebyshev(hsurf, p, flag_call):
    """Filon prices match the Chebyshev method at several maturities and strikes."""
    cheb = HestonChebyshev(p.kappa, p.theta, p.sigma, p.rho, p.v0, n=2**10)
    strikes = np.array([0.9, 1.0, 1.1, 1.3])

    expected = cheb.price(p.t, strikes, p.x0, p.r, flag_call)
    actual = hsurf.price(p.t, strikes, p.x0, p.r, flag_call)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-9)
