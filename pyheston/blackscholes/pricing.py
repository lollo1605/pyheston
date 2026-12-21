"""
Black Scholes pricing formulae. Deltas and implied volatilities are also provided.
"""

import math

import numpy as np
from numba import guvectorize, njit, vectorize

from pyheston.solvers import _halley
from pyheston.special import ndtr


@njit("Tuple((f8, f8, f8))(f8, f8, f8, f8, f8, f8, b1)", cache=True)
def bs_price(k, fwd, log_fwdk, disc, t, sigma, flag_call):
    """
    Black-Scholes formula for vanilla European option. Also calculates Vega and Volga.

    Parameters
    ----------
    k : float
        Strike.
    fwd : float
        Forward price.
    log_fwdk : float
        ``log(fwd / k)``.
    disc : float
        Discount factor to maturity.
    t : float
        Time to maturity, in years.
    sigma : float
        Black-Scholes volatility.
    flag_call : bool
        If True, calculate call values; otherwise, calculate put values.

    Returns
    -------
    bs : float
        Black-Scholes price.
    vega : float
        Vega. Derivative of price with respect to volatility.
    volga : float
        Volga. Second derivative of price with respect to volatility.
    """
    phi = 1.0 if flag_call else -1.0

    sigma2t = sigma**2 * t
    sqrt_sigma2t = math.sqrt(sigma2t)
    dplus = (log_fwdk + sigma2t / 2.0) / sqrt_sigma2t
    dminus = dplus - sqrt_sigma2t

    bs = phi * disc * (fwd * ndtr(phi * dplus) - k * ndtr(phi * dminus))

    # calculate vega
    vega = (
        disc
        * fwd
        * math.sqrt(t)
        * math.exp(-(dplus**2) / 2.0)
        / math.sqrt(2.0 * math.pi)
    )

    # calculate volga (derivative of vega wrt sigma)
    volga = vega * dplus * dminus / sigma

    return bs, vega, volga


@guvectorize(
    "(f8, f8, f8, f8, f8, f8, b1, f8[:], f8[:], f8[:])",
    "(),(),(),(),(),(),()->(),(),()",
    nopython=True,
    target="parallel",
    cache=True,
)
def bs_price_ufunc(k, fwd, log_fwdk, disc, t, sigma, flag_call, bs, vega, volga):
    """
    Vectorized Black-Scholes price, vega, and volga for European options.

    Parameters
    ----------
    k : float or ndarray
        Strike.
    fwd : float or ndarray
        Forward price.
    log_fwdk : float or ndarray
        ``log(fwd / k)``.
    disc : float or ndarray
        Discount factor to maturity.
    t : float or ndarray
        Time to maturity, in years.
    sigma : float or ndarray
        Black-Scholes volatility.
    flag_call : bool or ndarray
        If True, calculate call values; otherwise, calculate put values.

    Returns
    -------
    bs : float or ndarray
        Black-Scholes price.
    vega : float or ndarray
        Vega. Derivative of price with respect to volatility.
    volga : float or ndarray
        Volga. Second derivative of price with respect to volatility.
    """
    bs[:], vega[:], volga[:] = bs_price(k, fwd, log_fwdk, disc, t, sigma, flag_call)


@njit("Tuple((f8, f8, f8))(f8, f8, f8, f8, f8, f8)", cache=True)
def _bs_call_price(sigma, k, fwd, log_fwdk, disc_quoted, t):
    """Call option price with arguments rearranged"""
    return bs_price(k, fwd, log_fwdk, disc_quoted, t, sigma, flag_call=True)


@vectorize("f8(f8, f8, f8, f8, f8, f8)", nopython=True, cache=True)
def bs_vol(k, fwd, log_fwdk, disc, t, price):
    """
    Find Black-Scholes volatility of a European call option.

    Parameters
    ----------
    k : float or ndarray
        Strike.
    fwd : float or ndarray
        Forward price.
    log_fwdk : float or ndarray
        ``log(fwd / k)``.
    disc : float or ndarray
        Discount factor to maturity.
    t : float or ndarray
        Time to maturity, in years.
    price : float or ndarray
        Price of the option.

    Returns
    -------
    sigma : float or ndarray
        Black-Scholes implied volatility.
    """

    if np.isnan(k):
        return np.nan

    # search for invalid prices and set them to nan
    if price < disc * max(fwd - k, 0.0):
        return np.nan

    # Corrado - Miller approximation for initial value of sigma
    sigma0 = (
        math.sqrt(2 * math.pi)
        / (k + fwd)
        / disc
        * (
            price
            - disc * (fwd - k) / 2
            + math.sqrt(
                max(
                    (price - disc * (fwd - k) / 2) ** 2
                    - disc**2 * (fwd - k) ** 2 / math.pi,
                    0,
                )
            )
        )
        / math.sqrt(t)
    )

    # Halley method
    return _halley(_bs_call_price, price, sigma0, args=(k, fwd, log_fwdk, disc, t))


@guvectorize(
    "(f8, f8, f8, f8, f8, f8, b1, f8[:], f8[:])",
    "(),(),(),(),(),(),()->(),()",
    nopython=True,
    cache=True,
)
def bs_delta(k, fwd, log_fwdk, disc, t, sigma, flag_call, delta, delta_k):
    """
    Black-Scholes forward delta and its strike derivative.

    Parameters
    ----------
    k : float or ndarray
        Strike.
    fwd : float or ndarray
        Forward price.
    log_fwdk : float or ndarray
        ``log(fwd / k)``.
    disc : float or ndarray
        Discount factor to maturity.
    t : float or ndarray
        Time to maturity, in years.
    sigma : float or ndarray
        Black-Scholes volatility.
    flag_call : bool or ndarray
        If True, calculate call values; otherwise, calculate put values.

    Returns
    -------
    delta : float or ndarray
        (Undiscounted) forward delta.
    delta_k : float or ndarray
        Strike derivative of ``delta``.

    Notes
    -----
    The undiscounted forward delta is used, ensuring values in [0, 1]
    for calls and [-1, 0] for puts, independently of the discount factor.
    The standard forward delta is recovered by multiplying by ``disc``.
    """
    phi = 1.0 if flag_call else -1.0

    sigma2t = sigma**2 * t
    sqrt_sigma2t = np.sqrt(sigma2t)
    dplus = (log_fwdk + sigma2t / 2.0) / sqrt_sigma2t
    dplus_k = -1.0 / (k * sqrt_sigma2t)

    delta[:] = phi * ndtr(phi * dplus)
    delta_k[:] = math.exp(-(dplus**2) / 2.0) / math.sqrt(2.0 * math.pi) * dplus_k
