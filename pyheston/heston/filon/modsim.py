"""
Backup Python implementation of the modsim algorithm
"""

import math

import numpy as np
from numba import float64, njit, prange, typed

from pyheston.heston.filon.pricing import _integrand_price

EPS_NP = np.finfo(float).eps

# Nine points Newton-Cotes rule in the interval [-1,1]
p2 = np.linspace(-1, 1, 9)

# Newton-Cotes weights
w2 = np.array([989, 5888, -928, 10496, -4540, 10496, -928, 5888, 989]) / 14175

# 5 points Cotes rule in the interval [-1,1]
p1 = np.array([-1, -0.5, 0, 0.5, 1])

# Cotes weights
w1 = np.array([7, 32, 12, 32, 7]) / 45

# 4 nullrules of degrees 3, 2, 1 and 0 for the 5 point Cotes rule
nw1 = np.array(
    [
        [
            0.1271031188518578,
            -0.5084124754074312,
            0.7626187131111468,
            -0.5084124754074312,
            0.1271031188518578,
        ],
        [
            0.3362832433427012,
            -0.6725664866854024,
            0,
            0.6725664866854024,
            -0.3362832433427012,
        ],
        [
            0.5684224278099782,
            -0.2842112139049893,
            -0.5684224278099774,
            -0.2842112139049893,
            0.5684224278099782,
        ],
        [
            0.6725664866854023,
            0.3362832433427017,
            0,
            -0.3362832433427017,
            -0.6725664866854023,
        ],
    ]
)


@njit("f8[::1](f8, f8, f8, f8, f8, f8[::1])", cache=True)
def _integrand_modsim(u, alpha, t, v0, v0b, params):
    return np.array([u, *_integrand_price(u, alpha, t, v0, v0b, params)])


@njit("Tuple((f8, b1))(f8[::1], f8, f8, f8)", cache=True)
def termination_condition(y, h, is_, tol):
    """Termination condition for simpr"""
    i = h * np.dot(w1, y)
    iabs = h * np.dot(w1, np.abs(y))
    noise = 50.0 * iabs * EPS_NP
    E = np.abs(h * np.dot(nw1, y))
    Emin = np.min(E[1:])

    # Compute the local error estimate
    if Emin == 0.0:
        rmax = 2.0
    else:
        r = E[:3] / E[1:]
        rmax = np.max(r) if np.sum(np.isinf(r)) == 0.0 else 2.0

    if rmax > 1:
        err = np.max(E)
    elif 0.5 < rmax:
        err = rmax * E[1]
    else:
        err = (2 * rmax) ** 2 * rmax * E[1]
    err *= 32.0

    # If the highest degrees null-rules are on the noise level, then put the error to zero
    if E[0] < noise and E[1] < noise:
        err = 0.0

    terminate = err <= max(tol * math.fabs(is_), noise)

    return i, terminate


@njit(
    "(f8[::1], f8[::1], f8[::1], f8, f8, f8, f8, f8, f8, f8, f8, f8[::1], ListType(f8[::1]))",
    cache=True,
)
def simpr(
    da,
    dc,
    db,
    is_cos_,
    tol_cos,
    is_sin_,
    tol_sin,
    t,
    alpha,
    v0,
    v0b,
    params,
    data,
):
    """
    Recursive function used by modsim.
    """

    a = da[0]
    b = db[0]
    h = (b - a) / 2
    c = (a + b) / 2
    x = c + p1 * h

    # calculate new points
    dcl = _integrand_modsim(x[1], alpha, t, v0, v0b, params)
    dcr = _integrand_modsim(x[3], alpha, t, v0, v0b, params)

    # add intermediate points to list
    data.append(dcl)
    data.append(dcr)

    y_cos = np.array([da[1], dcl[1], dc[1], dcr[1], db[1]])
    y_sin = np.array([da[2], dcl[2], dc[2], dcr[2], db[2]])

    i_cos, terminate_cos = termination_condition(y_cos, h, is_cos_, tol_cos)
    i_sin, terminate_sin = termination_condition(y_sin, h, is_sin_, tol_sin)

    # Check if the error is small enough or the interval is too small
    if not (terminate_cos and terminate_sin) or x[1] <= a or b <= x[3]:
        # iterate
        simpr(
            da,
            dcl,
            dc,
            is_cos_,
            tol_cos,
            is_sin_,
            tol_sin,
            t,
            alpha,
            v0,
            v0b,
            params,
            data,
        )
        simpr(
            dc,
            dcr,
            db,
            is_cos_,
            tol_cos,
            is_sin_,
            tol_sin,
            t,
            alpha,
            v0,
            v0b,
            params,
            data,
        )


@njit("f8[:, ::1](f8, f8, f8, f8, f8, f8[::1], f8)", cache=True, parallel=True)
def modsim(trunc, t, alpha, v0, v0b, params, tol):
    """Run modsim model"""

    # Apply the nine point rule to compute an estimate of the integral to be used in the error estimator
    h = trunc / 2
    x = h * (1 + p2)
    data = typed.List.empty_list(float64[::1])
    for xi in x:
        data.append(_integrand_modsim(xi, alpha, t, v0, v0b, params))

    # cosine component
    y_cos = np.array([y[1] for y in data])
    is_cos_ = h * np.dot(w2, y_cos)
    isabs_cos = h * np.dot(np.abs(w2), np.abs(y_cos))
    noise_cos = 50 * isabs_cos * EPS_NP
    is_cos_ = trunc if math.fabs(is_cos_) <= noise_cos else is_cos_
    tol_cos = max(tol, noise_cos / math.fabs(is_cos_))

    # sin component
    y_sin = np.array([y[2] for y in data])
    is_sin_ = h * np.dot(w2, y_sin)
    isabs_sin = h * np.dot(np.abs(w2), np.abs(y_sin))
    noise_sin = 50 * isabs_sin * EPS_NP
    is_sin_ = trunc if math.fabs(is_sin_) <= noise_sin else is_sin_
    tol_sin = max(tol, noise_sin / math.fabs(is_sin_))

    data_extra = [typed.List.empty_list(float64[::1]) for _ in range(4)]
    for j in prange(4):
        i = j * 2
        simpr(
            data[i],
            data[i + 1],
            data[i + 2],
            is_cos_,
            tol_cos,
            is_sin_,
            tol_sin,
            t,
            alpha,
            v0,
            v0b,
            params,
            data_extra[j],
        )

    for j in range(4):
        data.extend(data_extra[j])

    # output data
    n = len(data)
    data_out = np.empty((n, 5))
    for i, d in enumerate(data):
        data_out[i] = d

    return data_out
