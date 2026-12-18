"""
Black Scholes pricing formulae. Deltas and implied volatilities are also provided.
"""

import math

import numpy as np
from numba import guvectorize, njit, vectorize

from pyheston.solvers import _halley
from pyheston.special import ndtr


@njit("Tuple((f8, f8, f8))(f8, f8, f8, f8, f8, f8, b1)", cache=True)
def bs_price(k, fwd, log_fwdk, disc_quoted, t, sigma, flag_call):
    """
    Black-Scholes formula for vanilla European option. Also calculates Vega and Volga.

    Parameters
    ----------
    k : float
        Strike.
    fwd : float
        Forward price.
    log_fwdk : float
        Logarithm of fwd/k.
    disc_quoted : float
        Discount factor at maturity.
    t : float
        Time to maturity.
    sigma : float
        Black-Scholes volatility.
    flag_call : bool
        True if call, False if put.

    Returns
    -------
    bs : float or ndarray
        Black-Scholes price.
    vega : float or ndarray
        Vega.
    volga : float or ndarray
        Volga.
    """
    phi = 1.0 if flag_call else -1.0

    sigma2t = sigma**2 * t
    sqrt_sigma2t = math.sqrt(sigma2t)
    dplus = (log_fwdk + sigma2t / 2.0) / sqrt_sigma2t
    dminus = dplus - sqrt_sigma2t

    bs = phi * disc_quoted * (fwd * ndtr(phi * dplus) - k * ndtr(phi * dminus))

    # calculate vega
    vega = (
        disc_quoted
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
def bs_price_ufunc(k, fwd, log_fwdk, disc_quoted, t, sigma, flag_call, bs, vega, volga):
    """
    Vectorized version of the Black-Scholes formula for vanilla european option.
    """
    bs[:], vega[:], volga[:] = bs_price(
        k, fwd, log_fwdk, disc_quoted, t, sigma, flag_call
    )


@njit("Tuple((f8, f8, f8))(f8, f8, f8, f8, f8, f8)", cache=True)
def _bs_call_price(sigma, k, fwd, log_fwdk, disc_quoted, t):
    """Call option price with arguments rearranged"""
    return bs_price(k, fwd, log_fwdk, disc_quoted, t, sigma, flag_call=True)


@vectorize("f8(f8, f8, f8, f8, f8, f8)", nopython=True, cache=True)
def bs_vol(k, fwd, log_fwdk, disc_quoted, t, price):
    """
    Find Black-Scholes volatility of a European call option.

    Parameters
    ----------
    k : float
        Strike.
    fwd : float
        Forward price.
    log_fwdk : float
        Logarithm of fwd/k.
    disc_quoted : float
        Discount factor at maturity.
    t : float
        Time to maturity.
    price : float
        Price of the option.

    Returns
    -------
    sigma : float
        Black-Scholes implied volatility.
    """

    if np.isnan(k):
        return np.nan

    # search for invalid prices and set them to nan
    if price < disc_quoted * max(fwd - k, 0.0):
        return np.nan

    # Corrado - Miller approximation for initial value of sigma
    sigma0 = (
        math.sqrt(2 * math.pi)
        / (k + fwd)
        / disc_quoted
        * (
            price
            - disc_quoted * (fwd - k) / 2
            + math.sqrt(
                max(
                    (price - disc_quoted * (fwd - k) / 2) ** 2
                    - disc_quoted**2 * (fwd - k) ** 2 / math.pi,
                    0,
                )
            )
        )
        / math.sqrt(t)
    )

    # Halley method
    return _halley(
        _bs_call_price, price, sigma0, args=(k, fwd, log_fwdk, disc_quoted, t)
    )


@guvectorize(
    "(f8, f8, f8, f8, f8, f8, b1, f8[:], f8[:])",
    "(),(),(),(),(),(),()->(),()",
    nopython=True,
    cache=True,
)
def bs_delta(k, fwd, log_fwdk, disc_quoted, t, sigma, flag_call, delta, delta_k):
    """
    Black-Scholes Forward Delta for vanilla European option.

    Parameters
    ----------
    k : float
        Strike.
    fwd : float
        Forward price.
    log_fwdk : float
        Logarithm of fwd/k.
    disc_quoted : float
        Discount factor at maturity.
    t : float
        Time to maturity.
    sigma : float
        Black-Scholes volatility.
    flag_call : bool
        True if call, False if put.

    Returns
    -------
    delta : float
        Forward Delta. i.e. sensitivity wrt forward price.
    delta_k : float
        Derivative of delta wrt k.
    """
    phi = 1.0 if flag_call else -1.0

    sigma2t = sigma**2 * t
    sqrt_sigma2t = np.sqrt(sigma2t)
    dplus = (log_fwdk + sigma2t / 2.0) / sqrt_sigma2t
    dplus_k = -1.0 / (k * sqrt_sigma2t)

    delta[:] = phi * ndtr(phi * dplus)
    delta_k[:] = math.exp(-(dplus**2) / 2.0) / math.sqrt(2.0 * math.pi) * dplus_k
