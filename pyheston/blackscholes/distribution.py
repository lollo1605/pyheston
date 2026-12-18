"""
Black-Scholes Distributions (pdf and cdf)

d- = (logfwdk - 0.5 * sigma^2 * t) / (sigma * sqrt(t))
pdf(log_fwdk) = exp(- (d-)^2) / (sigma * sqrt(2 * pi * t))

cdf(log_fwdk) = N(d-)

"""

import math

from numba import vectorize

from pyheston.special import ndtr


@vectorize("f8(f8, f8, f8)", nopython=True, cache=True)
def bs_pdf(log_fwds, t, sigma):
    """
    Black-Scholes probability density function (pdf). Note that the real variable here is log_s (Log spot at time t),
    but we work with log(fwd/s) for consistency with other functions.

    Parameters
    ----------
    log_fwds : float | np.ndarray
        Logarithm of fwd/s.
    t : float | np.ndarray
        Time to maturity.
    sigma : float | np.ndarray
        Black-Scholes volatility.

    Returns
    -------
    pdf : float | np.ndarray
        Probability density function value at x.
    """
    sigma2t = sigma**2 * t
    sqrt_sigma2t = math.sqrt(sigma2t)
    dminus = (log_fwds - sigma2t / 2.0) / sqrt_sigma2t

    pdf = math.exp(-0.5 * dminus**2) / (sqrt_sigma2t * math.sqrt(2.0 * math.pi))
    return pdf


@vectorize("f8(f8, f8, f8)", nopython=True, cache=True)
def bs_cdf(log_fwds, t, sigma):
    """
    Black-Scholes cumulative distribution function (cdf). Note that the real variable here is log_s (Log spot at time t),
    but we work with log(fwd/s) for consistency with other functions.

    Parameters
    ----------
    log_fwds : float | np.ndarray
        Logarithm of fwd/s.
    t : float | np.ndarray
        Time to maturity.
    sigma : float | np.ndarray
        Black-Scholes volatility.

    Returns
    -------
    cdf : float | np.ndarray
        Cumulative distribution function value at x.
    """
    sigma2t = sigma**2 * t
    sqrt_sigma2t = math.sqrt(sigma2t)
    dminus = (log_fwds - sigma2t / 2.0) / sqrt_sigma2t

    # we put a minus sign because the real random variable is log_s, not log_fwds
    cdf = ndtr(-dminus)
    return cdf
