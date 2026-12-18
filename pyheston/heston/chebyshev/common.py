"""
Heston Chebyshev pricing method
"""

import cmath
import math
from functools import lru_cache

import numpy as np
from numba import guvectorize, njit, vectorize

from pyheston.special import loggamma_complex

LOG4 = math.log(4)


@guvectorize(
    "(i8, i8, f8[:], f8[:])",
    "(),()->(),()",
    cache=True,
    target="parallel",
    nopython=True,
)
def map_y_(k, n, vo, xo):
    """Map y to [-1,1] and to semiline"""

    if k <= (n - 1) // 2:
        y = math.pi * (k + 0.5) / n
        u = math.cos(y)
        v = math.sin(y)

        up1 = u + 1
        um1 = -(v**2) / up1
        x = -math.log1p(um1 / 2)

    else:
        y = math.pi * (n - k - 0.5) / n
        u = -math.cos(y)
        v = math.sin(y)

        um1 = u - 1
        up1 = -(v**2) / um1
        x = -math.log(up1 / 2)

    # write to output
    vo[:] = math.fabs(v)
    xo[:] = x


@lru_cache(128)
def map_y(n):
    return map_y_(np.arange(n), n)


@njit("c16(f8, f8)", cache=True)
def calc_i0(log_fwdk: float, c: float):
    """
    Calculate the first integral

    I0 = int_{-1}^{1} ((1 + x)/ 2)^(-i * log(fwd / k) / scale) /sqrt(1 - x^2) dx

    Parameters
    ----------
    log_fwdk: float
        Log(fwd/k).
    c: float
        Scale used for integration

    Returns
    -------
    i0: complex
        First integral.

    """

    # calculate omega
    l_ = log_fwdk / c
    omega = -1j * l_

    # initial value of integral
    return math.pi * cmath.exp(
        loggamma_complex(2 * omega + 1) - 2 * loggamma_complex(omega + 1) - omega * LOG4
    )


@guvectorize(
    "(f8, f8, c16[:], f8[:])",
    "(),(),(n)->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def heston_integral_chebyshev(log_fwdk, c, coef, out):
    """
    Calculate the Heston integral for Chebyshev method using DCT coefficients

    Parameters
    ----------
    log_fwdk: float
        log_fwdk
    c: float
        scale
    coef: np.ndarray
        Array of DCT coefficients
    out: np.ndarray
        Output array
    """
    l = log_fwdk / c
    l2 = l**2

    heston_int = coef[-1]

    # Use a modified Horner's rule
    for i in range(len(coef) - 1, 0, -1):
        tmp = (1 - 2 * i) / (i**2 + l2)
        heston_int = heston_int * complex(tmp * i + 1, tmp * l) + coef[i - 1]

    # calculate first integral
    i0 = calc_i0(log_fwdk, c)
    heston_int *= i0

    # calculate final integral
    out[:] = heston_int.real


@njit("Tuple((f8, f8[::1]))(f8, f8, c16[::1], c16[:, ::1])", cache=True)
def heston_integral_chebyshev_grad(log_fwdk, c, coef, grad_coef):
    """Evaluate the Chebyshev integral and its coefficient-derived gradients.

    coef has shape (n,) and grad_coef has shape (n, nparams).
    Scale c is held fixed; neither coefficient array is modified.
    """
    l = log_fwdk / c
    l2 = l**2

    heston_int = coef[-1]
    grad_heston_int = grad_coef[-1]

    for i in range(len(coef) - 1, 0, -1):
        tmp = (1 - 2 * i) / (i**2 + l2)
        zi = complex(tmp * i + 1, tmp * l)
        heston_int = heston_int * zi + coef[i - 1]
        grad_heston_int = grad_heston_int * zi + grad_coef[i - 1]

    i0 = calc_i0(log_fwdk, c)
    heston_int *= i0
    grad_heston_int = grad_heston_int * i0

    return heston_int.real, np.ascontiguousarray(grad_heston_int.real)
