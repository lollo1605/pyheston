"""Compare CPU and GPU quadrature distributions and prices with Chebyshev."""

import numpy as np
import pytest

from pyheston import HestonChebyshev, HestonQuadrature
from pyheston_gpu import HestonChebyshevGPU, HestonQuadratureGPU

PARAMS = (0.7, 0.03, 0.4, -0.5, 0.01)
LOG_SPOTS = np.array([-0.65, -0.3, 0.0, 0.2, 0.5, 0.1])


@pytest.fixture(params=["cpu", "gpu32", "gpu64"])
def models(request):
    if request.param == "cpu":
        return HestonQuadrature, HestonChebyshev, {}

    if HestonChebyshevGPU is HestonChebyshev:
        pytest.skip("CuPy is not installed")

    dtype = np.float32 if request.param == "gpu32" else np.float64
    return HestonQuadratureGPU, HestonChebyshevGPU, {"dtype": dtype}


@pytest.mark.parametrize(
    "method,n,t",
    [("legendre", 513, 0.25), ("chebyshev", 513, 0.25), ("laguerre", 150, 4.0)],
)
@pytest.mark.parametrize("alpha", [0.0, -0.5])
@pytest.mark.parametrize("target", ["pdf", "cdf"])
def test_distribution_against_chebyshev(models, method, n, t, alpha, target):
    quad_cls, cheb_cls, dtype = models
    quad = quad_cls(*PARAMS, n=n, method=method, mu=0.5, alpha=alpha, **dtype)
    cheb = cheb_cls(*PARAMS, n=1024, mu=0.5, alpha=alpha, **dtype)

    expected = getattr(cheb, target)(t, LOG_SPOTS, 1.0, 0.03)
    actual = getattr(quad, target)(t, LOG_SPOTS, 1.0, 0.03)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=4e-5)


@pytest.mark.parametrize("alpha", [0.0, -0.5])
def test_price_against_chebyshev(models, alpha):
    quad_cls, cheb_cls, dtype = models
    quad = quad_cls(*PARAMS, n=513, method="legendre", mu=0.5, alpha=alpha, **dtype)
    cheb = cheb_cls(*PARAMS, n=1024, mu=0.5, alpha=alpha, **dtype)

    strikes = np.array([0.8, 1.0, 1.2])
    expected = cheb.price(4.0, strikes, 1.0, 0.03)
    actual = quad.price(4.0, strikes, 1.0, 0.03)

    np.testing.assert_allclose(actual, expected, atol=1e-6)
