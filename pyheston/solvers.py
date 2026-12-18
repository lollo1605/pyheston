"""
Root finding methods for

    f(x) = val

"""

import math

import numpy as np
from numba import njit


@njit(inline="always")
def _newton(fun, val, x, args, eps=1e-12, n_iter=10000):
    """Newton's method. fun returns value and derivative"""

    # check if initial value is ok
    if np.isnan(x):
        return np.nan

    for _ in range(n_iter):
        fx, fpx = fun(x, *args)
        y = fx - val

        # termination condition
        if math.fabs(y / max(1.0, val)) < eps:
            return x

        if fpx == 0:
            return np.nan

        x = x - y / fpx

    return np.nan


@njit(inline="always")
def _halley(fun, val, x, args, eps=1e-12, n_iter=10000):
    """Halley's method. fun returns value, derivative and second derivative"""

    # check if initial value is ok
    if np.isnan(x):
        return np.nan

    for _ in range(n_iter):
        fx, fpx, fppx = fun(x, *args)
        y = fx - val

        # termination condition
        if math.fabs(y / max(1.0, val)) < eps:
            return x

        d = 2 * fpx**2 - y * fppx
        if d == 0:
            return np.nan

        x = x - 2 * y * fpx / d

    return np.nan
