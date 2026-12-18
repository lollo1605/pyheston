"""
Characteristic function of the Heston model. With Gradient of Heston parameters

Derivatives of scale (c) and v0b are ignored, as those parameters can in theory be modified without impacting the Heston
price (as long as the number of points used to evaluate the Heston characteristic function is high)
"""

from numba import guvectorize, njit

from pyheston.heston.characteristic import log_heston_cf_grad
from pyheston.heston.pricing import _bs_price
from pyheston.special import *


@njit("Tuple((c16, c16[::1]))(f8, f8, f8, f8, f8, f8[::1], f8)", cache=True)
def _integrand_scaled_grad(u, alpha, t, v0, v0b, params, c):
    """
    Integrand

    (phi(omega) - phi_bs(omega)) / omega / (i + omega) * exp(c * u)

    with omega = u - (alpha + 1) * i.

    Scale is used to control asymptotic behavior of _log_phi as u-> +intfy.
    """

    # Characteristic function
    omega = complex(u, -(alpha + 1.0))
    _log_phi, _grad_log_phi = log_heston_cf_grad(t, omega, 0.0, v0, params)
    _log_phi_bs = -0.5 * v0b * t * (omega * (omega + 1j))

    # difference of (shifted) characteristic function. Shift is used for quadrature
    e = cmath.exp(_log_phi + c * u)
    cf_diff = -e * expm1(_log_phi_bs - _log_phi)
    grad_cf_diff = e * _grad_log_phi

    # integrand
    r = 1 / omega / (omega + 1j)
    integrand = cf_diff * r
    grad_integrand = grad_cf_diff * r

    return integrand, grad_integrand


@guvectorize(
    "(f8, f8, f8, f8, f8[::1], f8, c16[:], c16[::1])",
    "(),(),(),(),(n),()->(),(n)",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_scaled_grad_ufunc(u, alpha, t, v0b, params_v0, c, out, grad_out):
    out[:], grad_out[:] = _integrand_scaled_grad(
        u, alpha, t, params_v0[0], v0b, params_v0[1:], c
    )


@njit("Tuple((f8, f8[::1]))(f8, f8, f8, f8, f8, f8, f8, f8[::1], f8, b1)", cache=True)
def _heston_grad(
    k,
    fwd,
    log_fwdk,
    disc,
    t,
    v0b,
    int_heston,
    grad_int_heston,
    alpha,
    flag_call,
):
    """
    Heston price given integral. Calculate also BS implied volatility
    """

    if (k <= 0) or (k == +np.inf):
        raise ValueError("invalid value for k")

    # exact Black-Scholes limit price
    bs = _bs_price(k, fwd, log_fwdk, disc, t, v0b, flag_call)

    # Heston price
    d = disc * fwd * math.exp(alpha * log_fwdk) / math.pi
    hs = bs - d * int_heston
    grad_hs = -d * grad_int_heston
    return hs, grad_hs


@guvectorize(
    "void(f8, f8, f8, f8, f8, f8, f8, f8[::1], f8, b1, f8[:], f8[::1])",
    "(),(),(),(),(),(),(),(n),(),()->(),(n)",
    cache=True,
    target="parallel",
    nopython=True,
)
def _heston_grad_ufunc(
    k,
    fwd,
    log_fwdk,
    disc,
    t,
    v0b,
    int_heston,
    grad_int_heston,
    alpha,
    flag_call,
    hs,
    grad_hs,
):
    """
    Heston price given integral. Calculate also BS implied volatility
    """
    hs[:], grad_hs[:] = _heston_grad(
        k, fwd, log_fwdk, disc, t, v0b, int_heston, grad_int_heston, alpha, flag_call
    )
