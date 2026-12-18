import numpy as np
from numba import guvectorize, njit, prange
from rocket_fft import dct

from pyheston.heston.characteristic import scale, v0_bs
from pyheston.heston.chebyshev.common import calc_i0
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
    "Tuple((c16[::1], c16[:, ::1]))(f8[::1], f8, f8, f8, f8, f8[::1], f8, f8[::1], i8)",
    cache=True,
    parallel=True,
)
def chebyshev_coef_multi(x, alpha, t, v0, v0b, params, c, v, nthreads):
    """
    Calculate the chebyshev coefficients of the integrand. Maximum degree of coefficients is provided.
    """

    # create array. All operations are done on these array
    n = len(x)
    y = np.empty(n, dtype=np.complex128)
    grad_y = np.empty((n, 5), dtype=np.complex128)

    # calculate function at Chebyshev points. To prevent creating new arrays, these are saved in coef and grad_coef
    foo = 1.0 / (2.0 * c)
    for i in prange(n):
        _int, _grad_int = _integrand_scaled_grad(x[i] / c, alpha, t, v0, v0b, params, c)

        boo = v[i] * foo
        y[i] = _int * boo
        grad_y[i] = _grad_int * boo

    # DCT setup
    ax = np.array([0], dtype=np.int64)
    typ = np.int64(2)
    fct = np.float64(1 / 2 / n)
    # Run DCT
    dct(y.real, y.real, ax, typ, fct, False, nthreads)
    dct(y.imag, y.imag, ax, typ, fct, False, nthreads)
    y[1:] *= 2.0

    # DCT of gradient
    dct(grad_y.real, grad_y.real, ax, typ, fct, False, nthreads)
    dct(grad_y.imag, grad_y.imag, ax, typ, fct, False, nthreads)
    grad_y[1:] *= 2.0

    return y, grad_y


@njit("Tuple((f8, f8[::1]))(f8, f8, c16[::1], c16[:, ::1], c16)", cache=True)
def heston_integral_multi(log_fwdk, c, coef, grad_coef, i0):
    """Calculate Heston integral"""

    l = log_fwdk / c
    l2 = l**2

    heston_int = coef[-1]
    grad_heston_int = grad_coef[-1]

    # Use a modified Horner's rule
    for i in np.arange(len(coef) - 1, 0, -1):
        c = (1 - 2 * i) / (i**2 + l2)
        zi = complex(c * i + 1, c * l)
        heston_int = heston_int * zi + coef[i - 1]
        grad_heston_int = grad_heston_int * zi + grad_coef[i - 1]

    heston_int *= i0
    grad_heston_int *= i0

    return heston_int.real, np.ascontiguousarray(grad_heston_int.real)


@njit(
    "Tuple((f8[::1], f8[:, ::1]))(f8[::1], f8, f8[::1], f8, f8, f8, f8[::1], f8[::1], f8[::1], f8, b1, i8)",
    cache=True,
    parallel=True,
)
def heston_multi(
    k, fwd, log_fwdk, disc, t, v0, params, x, v, alpha, flag_call, nthreads
):
    """
    The function implements a caching mechanism to reduce the number of calls to characteristic function.
    ind_t is used to map t to the parameters.

    Outputs are saved in place.
    """

    # initialize output arrays
    n = len(k)
    hs = np.full(n, np.nan, dtype=np.float64)
    hs_params = np.full((n, 5), np.nan, dtype=np.float64)

    # Black-Scholes control volatility
    v0b = v0_bs(t, v0, params, alpha)
    c = scale(t, v0, v0b, params, 1.0)

    # calculate coefficients and gradient
    coef, grad_coef = chebyshev_coef_multi(x, alpha, t, v0, v0b, params, c, v, nthreads)

    for i in prange(n):
        if not np.isnan(k[i]):

            i0 = calc_i0(log_fwdk[i], c)
            int_heston, grad_int_heston = heston_integral_multi(
                log_fwdk[i], c, coef, grad_coef, i0
            )

            hs[i], hs_params[i, :] = _heston_grad(
                k[i],
                fwd,
                log_fwdk[i],
                disc,
                t,
                v0b,
                int_heston,
                grad_int_heston,
                alpha,
                flag_call,
            )

    return hs, hs_params


@guvectorize(
    "(f8[::1], f8, f8[::1], f8, f8, f8, f8[::1], f8[::1], f8[::1], f8, b1, i8, f8[::1], f8[:, ::1])",
    "(n),(),(n),(),(),(),(m),(o),(o),(),(),(),(n),(n,q)",
    cache=True,
    nopython=True,
)
def heston_multi_ufunc(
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
    nthreads,
    hs,
    hs_params,
):
    """
    The function implements a caching mechanism to reduce the number of calls to characteristic function.
    ind_t is used to map t to the parameters.

    Outputs are saved in place.
    """
    hs[:], hs_params[:] = heston_multi(
        k, fwd, log_fwdk, disc, t, v0, params, x, v, alpha, flag_call, nthreads
    )
