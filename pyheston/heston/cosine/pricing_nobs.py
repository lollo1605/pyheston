"""COS method without Black-Scholes Control volatility"""

import cmath

import numpy as np
from numba import guvectorize, njit

from pyheston.heston.characteristic import log_heston_cf
from pyheston.heston.cosine.pricing import U


@njit("c16(c16, f8, f8, f8[::1])", cache=True)
def phi_nobs(omega, t, v0, params):
    _log_phi = log_heston_cf(t, omega, 0.0, v0, params)
    return cmath.exp(_log_phi)


@guvectorize(
    "(i8, f8, f8, f8, f8, f8[::1], f8, c16[::1])",
    "(),(),(),(),(),(n),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def _phi_un_nobs(n, om_real, om_imag, t, v0, params, u, out):
    omega = complex(n * om_real, om_imag)
    out[:] = phi_nobs(omega, t, v0, params) * u


def phi_un_nobs(n, a, b, t, v0, params, flag_call):
    """Calculate phi times un"""
    u = U(n, a, b, flag_call)

    _range = np.arange(n)
    om_real = np.pi / (b - a)
    om_imag = -1.0 if flag_call else 0.0
    return _phi_un_nobs(_range, om_real, om_imag, t, v0, params, u)
