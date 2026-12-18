"""Montecarlo approximation of Heston price"""

import numpy as np
from numba import njit, prange

rng = np.random.default_rng(0)


@njit(parallel=True, cache=True)
def heston_montecarlo(
    k, fwd0, disc_quoted, t, kappa, theta, sigma, rho, v0, n_mc=1000000, n_steps=1000
):
    """Estimate price of a call option using montecarlo approach.
    Inspired by https://www.degruyter.com/document/doi/10.1515/math-2017-0058/html"""

    # divide each interval in t by n_steps
    t_ = np.linspace(0, t, n_steps)
    dt = np.diff(t_)

    value = np.zeros(n_mc)

    # track values of fwd and volatility v
    for _iter in prange(n_mc):

        # correlated gaussian variables
        w1 = np.random.standard_normal(size=len(dt))
        w_tilde = np.random.standard_normal(size=len(dt))

        w2 = rho * w1 + np.sqrt(1 - rho**2) * w_tilde

        # consider the evolution given both w1, w2 and -w1, -w2
        fwd, v = _v_evolution(dt, fwd0, v0, kappa, theta, sigma, w1, w2)
        val1 = disc_quoted * max(fwd[-1] - k, 0)

        fwd, v = _v_evolution(dt, fwd0, v0, kappa, theta, sigma, -w1, -w2)
        val2 = disc_quoted * max(fwd[-1] - k, 0)

        value[_iter] = (val1 + val2) / 2

    return np.mean(value), value


@njit(cache=True)
def _v_evolution(dt, fwd0, v0, kappa, theta, sigma, w1, w2):
    """Fwd and Volatility evolution given the Brownian motion. Directly modifies v and fwd_"""

    fwd = np.full(len(dt), fwd0)
    v = np.full(len(dt), v0, dtype="float")

    # Milstein correction
    for i in range(len(dt)):

        # Milstein correction
        vi_p = v[i] if v[i] > 0 else 0
        tmp = np.sqrt(vi_p * dt[i])

        fwd[i + 1] = fwd[i] * (1 + w1[i] * tmp + vi_p * (w1[i] ** 2 - 1) * dt[i] / 2)

        v[i + 1] = (
            v[i]
            + kappa * (theta - vi_p) * dt[i]
            + sigma * w2[i] * tmp
            + sigma**2 * vi_p**2 * (w2[i] ** 2 - 1) * dt[i] / 4
        )

    return fwd, v


def black_scholes_montecarlo(k, fwd, disc_quoted, t, sigma, n_mc=100000):
    """Estimate Black Scholes price via Montecarlo"""

    w = rng.standard_normal(size=n_mc)
    variance = sigma**2 * t

    fwd_mc = fwd * np.exp(-variance / 2 + np.sqrt(variance) * w)
    option_value = disc_quoted * np.maximum(fwd_mc - k, 0)

    return np.mean(option_value)
