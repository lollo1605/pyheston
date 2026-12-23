"""Heston pricing functions"""

from numba import guvectorize, njit, vectorize

from pyheston.heston.characteristic import diff_heston_cf_scaled
from pyheston.special import *


@njit("c16(f8, f8, f8, f8, f8, f8[::1], f8)", cache=True)
def _integrand_price(u, alpha, t, v0, v0b, params, c):
    """
    Integrand for Heston price calculation with Black-Scholes control variate:

    (phi(omega) - phi_bs(omega)) / omega / (i + omega) * exp(c * u)

    with omega = u - (alpha + 1) * i.

    Scale is used to control asymptotic behavior of _log_phi as u-> +intfy.
    """

    # difference of (shifted) characteristic function. Shift is used for quadrature
    cf_diff = diff_heston_cf_scaled(u, alpha, t, v0, v0b, params, c)

    # integrand
    return cf_diff / (u - (alpha + 1) * 1j) / (u - alpha * 1j)


@guvectorize(
    "(f8, f8, f8, f8, f8, f8[::1], f8, c16[:])",
    "(),(),(),(),(),(n),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _integrand_price_ufunc(u, alpha, t, v0, v0b, params, c, out):
    out[:] = _integrand_price(u, alpha, t, v0, v0b, params, c)


@njit(
    "f8(f8, f8, f8, f8, f8, f8, b1)",
    cache=True,
)
def _bs_price(k, fwd, log_fwdk, disc, t, v0, flag_call):
    """
    Black-Scholes price for variance v0 = sigma^2
    """
    phi = 1.0 if flag_call else -1.0
    sigma2t = v0 * t

    # zero volatility/zero time limit
    if sigma2t == 0:
        return disc * max(phi * (fwd - k), 0.0)

    # Black Scholes pricing
    sqrt_sigma2t = math.sqrt(sigma2t)
    dplus = log_fwdk / sqrt_sigma2t + sqrt_sigma2t / 2
    dminus = dplus - sqrt_sigma2t

    n1 = ndtr(phi * dplus)
    n2 = ndtr(phi * dminus)

    bs = phi * disc * (fwd * n1 - k * n2)

    return bs


@vectorize(
    "f8(f8, f8, f8, f8, f8, f8, f8, f8, b1)",
    cache=True,
    target="parallel",
    nopython=True,
)
def _heston_price(k, fwd, log_fwdk, disc, t, v0b, int_price, alpha, flag_call):
    """
    Heston price given integral.
    """

    if (k <= 0) or (k == +np.inf):
        raise ValueError("invalid value for k")

    # exact Black-Scholes limit price
    bs = _bs_price(k, fwd, log_fwdk, disc, t, v0b, flag_call)

    # Heston price
    d = disc * fwd * math.exp(alpha * log_fwdk) / math.pi
    return bs - d * int_price
