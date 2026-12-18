"""
Cosine Method from Fang Fang - Oosterlee
"""

import cmath
import math

import numpy as np
from numba import guvectorize, njit, vectorize

from pyheston.heston.characteristic import log_heston_cf
from pyheston.heston.pricing import _bs_price
from pyheston.special import expm1


@vectorize(
    "f8(f8, f8, f8, f8, f8, f8, f8, f8, b1)",
    cache=True,
    target="parallel",
    nopython=True,
)
def heston_price_cosine(k, fwd, log_fwdk, disc, t, v0b, int_cosine, alpha, flag_call):
    """
    Cosine method for calculating Heston price. Calculate Put price and not call
    """

    if (k <= 0) or (k == +np.inf):
        raise ValueError("invalid value for k")

    # exact Black-Scholes limit price
    bs = _bs_price(k, fwd, log_fwdk, disc, t, v0b, flag_call)

    return bs + disc * fwd * math.exp(alpha * log_fwdk) * int_cosine


@guvectorize(
    "(f8, c16[:], f8, f8, f8[:])",
    "(),(n),(),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def integral_cosine(log_fwdk, phi_un, a, b, out):
    # calculate phase
    phase = math.pi * (log_fwdk - a) / (b - a)

    # Use Horner's method for fast calculation
    cosine_int = complex(0.0)
    z = complex(math.cos(phase), math.sin(phase))
    for c in phi_un[::-1]:
        cosine_int = cosine_int * z + c

    out[:] = cosine_int.real


@njit("c16(c16, f8, f8, f8, f8[::1])", cache=True)
def phi(omega, t, v0, v0b, params):

    _log_phi = log_heston_cf(t, omega, 0.0, v0, params)
    _log_phi_bs = -0.5 * v0b * t * (omega * (omega + 1j))

    # difference of (shifted) characteristic function. Shift is used for quadrature
    cf_diff = -cmath.exp(_log_phi) * expm1(_log_phi_bs - _log_phi)

    return cf_diff


@njit("Tuple((f8, f8))(f8, f8, f8, f8, f8, f8)", cache=True)
def cumulants_heston(t, v0, kappa, theta, sigma, rho):
    """Calculate first two cumulants of the Heston model"""

    kt = kappa * t
    e = math.exp(-kt)
    ee = math.expm1(-kt)

    # first cumulant
    tmp = 1 if kt == 0 else -math.expm1(-kt) / kt
    c1 = -0.5 * (theta * t + (v0 - theta) * tmp * t)

    # second cumulant. From LeFloch survey
    # TODO improve numerical stability
    foo = rho * sigma * t - 1
    kappa2 = kappa**2
    kappa3 = kappa**3
    sigma2 = sigma**2
    term1 = (
        4 * kappa2 * (1 + foo * e)
        + kappa * (4 * rho * sigma * ee - 2 * sigma2 * t * e)
        - sigma2 * math.expm1(-2 * kt)
    )
    term2 = (
        8 * kappa3 * t
        - 8 * kappa2 * (2 + foo + foo * e)
        + 2 * kappa * ((1 + 2 * e) * sigma2 * t - 8 * ee * rho * sigma)
        + sigma2 * (e**2 + 4 * e - 5)
    )
    c2 = (2 * v0 * term1 + theta * term2) / 8 / kappa3

    return c1, c2


@njit("Tuple((f8, f8))(f8, f8, f8, f8, f8, f8, f8)", cache=True)
def _ab(t, v0, kappa, theta, sigma, rho, L):
    """Calculate extremes of integration for cosine formula"""

    c1, c2 = cumulants_heston(t, v0, kappa, theta, sigma, rho)

    _sqrt_c2 = math.sqrt(math.fabs(c2))
    a = c1 - L * _sqrt_c2
    b = c1 + L * _sqrt_c2

    return a, b


@njit("f8[::1](i8, f8, f8)", cache=True)
def U_put(n, a, b):
    """
    U function for put options. Valid for alpha = -1.0. Use recursive relation to calculate sin and cos terms
    """
    assert b > a, "invalid extremes"

    u = np.empty(n, dtype=np.float64)

    # auxiliary variables
    ea = np.exp(a)
    x = np.pi / (b - a)
    z = 2 / (b - a)

    u[0] = 1 / (b - a) * (ea - 1 - a)

    # initialize exponential
    e1 = cmath.exp(-a * x * 1j)
    ek = e1

    for k in range(1, n):
        xk = k * x
        xi_k = 1 / (1 + xk**2) * (ek.real + xk * ek.imag - ea)
        psi_k = ek.imag / xk

        u[k] = z * (-xi_k + psi_k)

        # update exponential for next iteration
        ek *= e1

    return u


@njit("f8[::1](i8, f8, f8, b1)", cache=True)
def U(n, a, b, flag_call):
    """
    Calculate U function for call or put options. For call options assume alpha = 0.0, while for put options assume alpha = -1.0.

    The formula deviates from the original Fang-Oosterlee formula for call options, due to the use of the damping parameter.
    """
    assert b > a, "invalid extremes"

    if flag_call:

        u = U_put(
            n, -b, -a
        )  # U function for call options is the same as for put options with a change of sign in extremes

        # odd terms are changed sign
        u[1::2] *= -1.0

    else:
        # put options
        u = U_put(n, a, b)

    return u


@guvectorize(
    "(i8, f8, f8, f8, f8, f8, f8[::1], f8, c16[::1])",
    "(),(),(),(),(),(),(n),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _phi_un(n, om_real, om_imag, t, v0, v0b, params, u, out):
    if n == 0:
        # In this case the value of phi must be 0
        out[:] = complex(0.0)
    else:
        omega = complex(n * om_real, om_imag)
        out[:] = u * phi(omega, t, v0, v0b, params)


def phi_un(n, a, b, t, v0, v0b, params, flag_call):
    """Calculate phi times un"""
    u = U(n, a, b, flag_call)

    _range = np.arange(n)
    om_real = np.pi / (b - a)
    om_imag = -1.0 if flag_call else 0.0
    return _phi_un(_range, om_real, om_imag, t, v0, v0b, params, u)
