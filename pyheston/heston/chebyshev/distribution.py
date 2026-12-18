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
def _h_pdf(x, t, v0, v0b, params, c, v, out):

    i = diff_heston_cf_scaled(x / c, -1.0, t, v0, v0b, params, c) / math.pi

    # note that we already divide by 2 * c
    out[:] = i * v / (2.0 * c)


@guvectorize(
    "(f8, f8, f8, f8, f8[::1], f8, f8, c16[:])",
    "(),(),(),(),(n),(),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _h_cdf(x, t, v0, v0b, params, c, v, out):

    i = _integrand_cdf(x / c, t, v0, v0b, params, c)

    # note that we already divide by 2 * c
    out[:] = i * v / (2.0 * c)
