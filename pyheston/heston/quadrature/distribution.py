import math

from numba import guvectorize

from pyheston.heston.distribution import _integrand_cdf, diff_heston_cf_scaled


@guvectorize(
    "(f8, f8, f8, f8, f8[::1], f8, f8, c16[:])",
    "(),(),(),(),(n),(),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_pdf_quadrature_nb(x, t, v0, v0b, params, c, w, out):
    """Integrand for quadrature method"""
    i = diff_heston_cf_scaled(x / c, -1.0, t, v0, v0b, params, c) / math.pi / c
    out[:] = w * i


@guvectorize(
    "(f8, f8, f8, f8, f8[::1], f8, f8, c16[:])",
    "(),(),(),(),(n),(),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_cdf_quadrature_nb(x, t, v0, v0b, params, c, w, out):
    """Integrand for quadrature method"""
    i = _integrand_cdf(x / c, t, v0, v0b, params, c) / c
    out[:] = w * i
