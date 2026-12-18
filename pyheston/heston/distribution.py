"""Heston distribution functions. USed to estimate pdf and cdf of log-asset price in Heston model."""

import math

from numba import guvectorize, njit, vectorize

from pyheston.blackscholes import bs_cdf, bs_pdf
from pyheston.heston.characteristic import diff_heston_cf_scaled


@njit("c16(f8, f8, f8, f8, f8[::1], f8)", cache=True)
def _integrand_cdf(u, t, v0, v0b, params, c):
    """
    Integrand for Heston cdf calculation with Black-Scholes control variate:

    i * (phi(u) - phi_bs(u)) / (omega) * exp(c * u)

    Scale is used to control asymptotic behavior of _log_phi as u-> +intfy.

    Note that here we set alpha = -1.0 as using a different alpha has no advantage for cdf calculation. Make sure that
    v0b and c are calculated with alpha = -1.0.
    """

    # difference of (shifted) characteristic function. Shift is used for quadrature
    cf_diff = diff_heston_cf_scaled(u, -1.0, t, v0, v0b, params, c)

    # integrand
    return 1j * cf_diff / (u * math.pi)


@guvectorize(
    "(f8, f8, f8, f8, f8[::1], f8, c16[:])",
    "(),(),(),(),(n),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_pdf_ufunc(u, t, v0, v0b, params, c, out):
    out[:] = diff_heston_cf_scaled(u, -1.0, t, v0, v0b, params, c) / math.pi


@guvectorize(
    "(f8, f8, f8, f8, f8[::1], f8, c16[:])",
    "(),(),(),(),(n),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_cdf_ufunc(u, t, v0, v0b, params, c, out):
    out[:] = _integrand_cdf(u, t, v0, v0b, params, c)


@vectorize(
    "f8(f8, f8, f8, f8)",
    cache=True,
    target="parallel",
    nopython=True,
)
def _heston_pdf(log_fwds, t, v0b, pdf_diff):
    """
    Heston pdf given difference between Heston pdf and BS cdf calculated using characteritic function.
    """

    # exact Black-Scholes cdf
    _bs_pdf = bs_pdf(log_fwds, t, math.sqrt(v0b))

    return _bs_pdf + pdf_diff


@vectorize(
    "f8(f8, f8, f8, f8)",
    cache=True,
    target="parallel",
    nopython=True,
)
def _heston_cdf(log_fwds, t, v0b, cdf_diff):
    """
    Heston cdf given difference between Heston cdf and BS cdf calculated using characteritic function.
    """

    # exact Black-Scholes cdf
    _bs_cdf = bs_cdf(log_fwds, t, math.sqrt(v0b))

    return _bs_cdf + cdf_diff
