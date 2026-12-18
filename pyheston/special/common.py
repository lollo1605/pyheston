"""Variables and functions used for heston pricing"""

import math

from numba import njit


@njit("c16(c16)", cache=True)
def log1p(x: complex) -> complex:
    """Precise calculation of log(1 + x) in the complex case"""
    # |1 + x|**2 - 1
    norm2_min_1 = x.real * (2 + x.real) + x.imag**2

    # real part of log(1+x)
    res_x = math.log1p(norm2_min_1) / 2

    # imaginary part of log(1+x)
    res_y = math.atan2(x.imag, 1 + x.real)

    return res_x + 1j * res_y


@njit("c16(c16)", cache=True)
def logp1mx_x_series(x: complex) -> complex:
    """Series expansion of (log(1 + x) - x) / x"""

    x_ = 1
    c = 1
    y = complex(0.0)
    for i in range(2, 100):
        x_ *= x
        c *= -1
        y_ = y + c * x_ / i

        if y_ == y:
            break
        else:
            y = y_

    return y


@njit("c16(c16)", cache=True)
def logp1mx_x(x: complex) -> complex:
    """(log(1 + x) - x) / x"""

    if abs(x) >= 0.01:
        # standard calculation
        y = (log1p(x) - x) / x

    else:
        # series expansion
        y = logp1mx_x_series(x)

    return y


@njit("c16(c16)", cache=True)
def expm1(x: complex) -> complex:
    """exp(x) - 1"""

    expm1_x = math.expm1(x.real)
    cos_y = math.cos(x.imag)
    sin_y = math.sin(x.imag)

    # precise calculation of cos(y) - 1
    if cos_y >= 0:
        cosm1_y = -(sin_y**2) / (cos_y + 1)
    else:
        cosm1_y = cos_y - 1

    # output
    res_x = expm1_x * cos_y + cosm1_y
    res_y = (expm1_x + 1) * sin_y

    return res_x + 1j * res_y


@njit("c16(c16)", cache=True)
def expm1_x(x: complex) -> complex:
    """(exp(x) - 1) / x"""
    if x == 0:
        return 1
    else:
        return expm1(x) / x


@njit("c16(c16)", cache=True)
def expm1mx_x2_series(x: complex) -> complex:
    """Series expansion of (exp(x) - 1 - x) / x^2"""

    c = 1 / 2
    y = c
    for i in range(3, 100):
        c *= x / i
        y_ = y + c

        if y_ == y:
            break
        else:
            y = y_

    return y


@njit("c16(c16)", cache=True)
def expm1mx_x2(x: complex) -> complex:
    """(exp(x) - 1 - x) / x^2"""

    # when |x| > 0.01 simply return
    if abs(x) >= 0.01:
        # standard calculation
        y = (expm1(x) - x) / x**2

    else:
        # series expansion
        y = expm1mx_x2_series(x)

    return y
