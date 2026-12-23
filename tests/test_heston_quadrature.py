"""Validate CPU/GPU Heston quadrature against Chebyshev pricing and distributions."""

from itertools import product

import numpy as np
import pytest

from pyheston import HestonChebyshev, HestonQuadrature
from pyheston_gpu import HestonChebyshevGPU, HestonQuadratureGPU
from tests.common_heston import p

LOG_SPOTS = np.array([-0.65, -0.3, 0.0, 0.2, 0.5, 0.1])


@pytest.fixture(
    params=list(
        product(
            ["cpu", "gpu32", "gpu64"],
            [("legendre", 513, 0.25), ("chebyshev", 513, 0.25), ("laguerre", 150, 4.0)],
            [0.0, -0.5],
        )
    )
)
def hsurfs(request, p):
    """Instantiate matching surfaces for each backend, rule, and damping factor."""
    backend, (method, n, t), alpha = request.param
    params = (p.kappa, p.theta, p.sigma, p.rho, p.v0)

    if backend == "cpu":
        quad_cls, cheb_cls, kwargs = HestonQuadrature, HestonChebyshev, {}
    else:
        if HestonChebyshevGPU is HestonChebyshev:
            pytest.skip("CuPy is not installed")
        quad_cls, cheb_cls = HestonQuadratureGPU, HestonChebyshevGPU
        dtype = np.float32 if backend == "gpu32" else np.float64
        kwargs = {"dtype": dtype}

    hsurf_quad = quad_cls(*params, n=n, method=method, mu=0.5, alpha=alpha, **kwargs)
    hsurf_cheb = cheb_cls(*params, n=1024, mu=0.5, alpha=alpha, **kwargs)
    return hsurf_quad, hsurf_cheb, t


@pytest.mark.parametrize("target", ["pdf", "cdf"])
def test_distribution(hsurfs, p, target):
    quad, cheb, t = hsurfs
    expected = getattr(cheb, target)(t, LOG_SPOTS, p.x0, p.r)
    actual = getattr(quad, target)(t, LOG_SPOTS, p.x0, p.r)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=4e-5)


def test_price(hsurfs, p):
    quad, cheb, t = hsurfs
    strikes = np.array([0.8, 1.0, 1.2]) * p.x0
    expected = cheb.price(t, strikes, p.x0, p.r)
    actual = quad.price(t, strikes, p.x0, p.r)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
