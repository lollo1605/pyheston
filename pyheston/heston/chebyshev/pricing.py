import numpy as np
from numba import guvectorize, njit, prange

from pyheston.heston.characteristic import scale, v0_bs
from pyheston.heston.chebyshev.common import heston_integral_chebyshev_grad
from pyheston.heston.chebyshev.dct import dct
from pyheston.heston.pricing import _integrand_price
from pyheston.heston.pricing_gradient import _heston_grad, _integrand_scaled_grad


@guvectorize(
    "(f8, f8, f8, f8, f8, f8[::1], f8, f8, c16[:])",
    "(),(),(),(),(),(n),(),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _h_price(x, alpha, t, v0, v0b, params, c, v, out):

    i = _integrand_price(x / c, alpha, t, v0, v0b, params, c)

    # note that we already divide by 2 * c
    out[:] = i * v / (2.0 * c)


@njit(
    "(f8[::1], f8, f8, f8, f8, f8[::1], f8[::1], f8, c16[::1], c16[:, ::1])",
    parallel=True,
    cache=True,
)
def _integrand_core(x, alpha, t, v0, v0b, params, v, c, value, gradient):
    """Parallellized core for computing integrand and gradient for each Chebyshev node."""
    for i in prange(x.size):
        integral, grad_integral = _integrand_scaled_grad(
            x[i] / c, alpha, t, v0, v0b, params, c
        )
        weight = v[i] / (2.0 * c)
        value[i] = integral * weight
        gradient[i, :] = grad_integral * weight


@guvectorize(
    "(f8[::1], f8[::1], f8, f8[::1], f8, f8[:], f8[:], c16[::1], c16[:,::1])",
    "(n),(n),(),(p),()->(),(),(n),(n,p)",
    cache=True,
    target="cpu",
    nopython=True,
)
def _chebyshev_integrand_grad(
    x, v, t, params_v0, alpha, controls, scales, value, gradient
):
    """
    Return control, scale, weighted samples and gradients for each maturity.
    """
    v0 = params_v0[0]
    params = params_v0[1:]

    v0b = v0_bs(t, v0, params, alpha)
    c = scale(t, v0, v0b, params, 1.0)

    controls[:] = v0b
    scales[:] = c
    _integrand_core(x, alpha, t, v0, v0b, params, v, c, value, gradient)


@guvectorize(
    "(f8, f8, f8, f8, f8, f8, f8, f8, b1, c16[::1], c16[:, ::1], f8[:], f8[::1])",
    "(),(),(),(),(),(),(),(),(),(n),(n,p)->(),(p)",
    cache=True,
    target="parallel",
    nopython=True,
)
def _chebyshev_price_grad(
    k,
    fwd,
    log_fwdk,
    disc,
    t,
    control,
    c,
    alpha,
    flag_call,
    coef,
    grad_coef,
    price,
    gradient,
):
    """Evaluate one strike from prepared coefficients; NaN strikes remain NaN."""
    if not np.isnan(k):
        integral, grad_integral = heston_integral_chebyshev_grad(
            log_fwdk, c, coef, grad_coef
        )
        price[:], gradient[:] = _heston_grad(
            k,
            fwd,
            log_fwdk,
            disc,
            t,
            control,
            integral,
            grad_integral,
            alpha,
            flag_call,
        )
    else:
        price[:] = np.nan
        gradient[:] = np.nan


def heston_multi(
    k,
    fwd,
    log_fwdk,
    disc,
    t,
    v0,
    params,
    x,
    v,
    alpha,
    flag_call,
):
    """Price a maturity/strike grid for one shared Heston model.

    Parameters
    ----------
    k : ndarray, shape (nt, nk)
        Strike grid, with one row per maturity. NaN entries represent
        missing strikes.
    fwd : ndarray, shape (nt,)
        Forward price for each maturity.
    log_fwdk : ndarray, shape (nt, nk)
        Log-forward moneyness, log(fwd[:, None] / k), for each option.
        This uses the opposite sign to log(K/F).
    disc : ndarray, shape (nt,)
        Discount factor for each maturity.
    t : ndarray, shape (nt,)
        Times to maturity, in the same time units as the model parameters.
    v0 : float
        Shared initial variance, not volatility.
    params : ndarray, shape (4,)
        Shared Heston parameters [kappa, theta, sigma, rho]: mean-reversion
        speed, long-run variance, volatility of volatility and correlation.
    x : ndarray, shape (n,)
        Unscaled transformed Chebyshev nodes, returned by map_y(n)[1].
        Must be nonempty.
    v : ndarray, shape (n,)
        Mapping weights corresponding to x, returned by map_y(n)[0].
    alpha : float
        Shared Fourier damping parameter, usually 0.0 for pricing.
    flag_call : bool
        True for calls, False for puts, shared across the grid.

    Returns
    -------
    prices : ndarray, shape (nt, nk)
        Discounted option prices. Missing strikes remain NaN.
    jacobian : ndarray, shape (nt, nk, 5)
        Price derivatives ordered [v0, kappa, theta, sigma, rho].
        Missing strikes have NaN derivatives.

    Notes
    -----
    Use float64 input arrays. Here nt is the number of maturities, nk the
    number of strikes per row and n the number of Chebyshev points.
    For one maturity, use length-one maturity arrays and a single strike row.
    Samples and coefficients are reused across strikes at each maturity.
    Analytic derivatives hold the integration scale and Black-Scholes
    control variance fixed; accuracy requires sufficiently converged integration.
    """

    controls, scales, samples, sample_grad = _chebyshev_integrand_grad(
        x, v, t, np.array([v0, *params]), alpha
    )

    # Keep SciPy's FFT single-threaded alongside Numba's OpenMP thread pool.
    coef = dct(samples, axis=-1, workers=1)
    grad_coef = dct(sample_grad, axis=1, workers=1)

    return _chebyshev_price_grad(
        k,
        fwd[:, None],
        log_fwdk,
        disc[:, None],
        t[:, None],
        controls[:, None],
        scales[:, None],
        alpha,
        flag_call,
        coef[:, None, :],
        grad_coef[:, None, :, :],
    )
