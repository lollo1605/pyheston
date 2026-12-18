"""
Heston Direct quadrature pricing method
"""

import math
from functools import lru_cache

import numpy as np
from numba import guvectorize

from pyheston.heston.pricing import _integrand_price


@lru_cache(128)
def quadrature(n, method="legendre"):
    """Quadrature points and weights. Different methods are implemented"""

    if method == "legendre":
        # Gauss-Legendre quadrature. (Rescaled on [0, + inf])
        om_, w_ = np.polynomial.legendre.leggauss(n)

        omegas = -np.log1p((om_ - 1) / 2)
        ws = w_ / 2

    elif method == "laguerre":
        # Gauss-Laguerre quadrature
        omegas, ws = np.polynomial.laguerre.laggauss(n)

    elif method == "chebyshev":
        # Chebyshev quadrature. (Rescaled on [0, + inf])
        om_ = np.cos(math.pi * (np.arange(0, n) + 0.5) / n)
        w_ = math.pi / n * np.sqrt(1 - om_**2)

        omegas = -np.log1p((om_ - 1) / 2)
        ws = w_ / 2

    else:
        raise NotImplementedError(f"Quadrature method {method} not implemented")

    return omegas, ws


@guvectorize(
    "(f8, c16[:], f8[:], f8, f8[:])",
    "(),(n),(n),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def integral_price_quadrature(log_fwdk, integrand, x, c, out):
    # calculate phase

    omega_i = 1 / c * log_fwdk  # no minus sign since we are using log(fwd/k)

    quad_int = 0
    for i in range(len(x)):
        _om = omega_i * x[i]
        _int = integrand[i]
        _sin = math.sin(_om)
        _cos = math.cos(_om)
        quad_int += _int.real * _cos - _int.imag * _sin

    out[:] = quad_int


@guvectorize(
    "(f8, f8, f8, f8, f8, f8[::1], f8, f8, c16[:])",
    "(),(),(),(),(),(n),(),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_price_quadrature_nb(x, alpha, t, v0, v0b, params, c, w, out):
    """Integrand for quadrature method"""
    integrand = _integrand_price(x / c, alpha, t, v0, v0b, params, c) / c
    out[:] = w * integrand
