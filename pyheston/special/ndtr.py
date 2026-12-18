"""Numba implementation of normal distribution functions"""

import math

import numpy as np
from numba import njit

SQRT1_2 = 1.0 / math.sqrt(2.0)
LOG2PI_2 = math.log(2 * math.pi) / 2

# The list of coefficients is taken from [1].
coeff_erfcx = np.array(
    [
        3e-21,
        9.7e-20,
        2.7e-20,
        -2.187e-18,
        -2.237e-18,
        5.0681e-17,
        7.4182e-17,
        -1.250795e-15,
        -1.864563e-15,
        3.33478119e-14,
        3.2525481e-14,
        -9.65469675e-13,
        1.94558685e-13,
        2.8687950109e-11,
        -6.3180883409e-11,
        -7.75440020883e-10,
        4.521959811218e-09,
        1.0764999465671e-08,
        -2.18864010492344e-07,
        7.74038306619849e-07,
        4.139027986073010e-06,
        -6.9169733025012064e-05,
        4.90775836525808632e-04,
        -2.413163540417608191e-03,
        9.074997670705265094e-03,
        -2.6658668435305752277e-02,
        5.9209939998191890498e-02,
        -8.4249133366517915584e-02,
        -4.590054580646477331e-03,
        1.177578934567401754080,
    ]
)


@njit("f8(f8)", cache=True)
def erfcx(x):
    """Compute erfcx using a Chebyshev expansion."""
    # The implementation is based on
    # [1] M. Shepherd and J. Laframboise,
    #     Chebyshev approximation of (1 + 2 * x) * exp(x**2) * erfc(x)
    #     https://www.ams.org/journals/mcom/1981-36-153/S0025-5718-1981-0595058-X/

    x_abs = math.fabs(x)

    # TODO(b/180390310): The approximation quality can be made better by sweeping the shift parameter '3.75'.
    y = (x_abs - 3.75) / (x_abs + 3.75)

    result = -4e-21
    previous_result = 0.0
    for i in range(len(coeff_erfcx) - 1):
        result, previous_result = (
            2 * y * result - previous_result + coeff_erfcx[i],
            result,
        )
    result = y * result - previous_result + coeff_erfcx[len(coeff_erfcx) - 1]
    result = result / (1.0 + 2.0 * x_abs)

    # The approximation is only valid for positive x, so flip the integral.
    # TODO(b/180390310): Improve this approximation for negative values.
    if x < 0.0:
        result = 2 * math.exp(x**2) - result

    return result


@njit("f8(f8)", cache=True)
def npdf(x):
    return math.exp(-(x**2) / 2 - LOG2PI_2)


@njit("f8(f8)", cache=True)
def ndtr(x: float) -> float:
    """Normal cdf"""
    t = x * SQRT1_2
    if x < -1.0:
        return np.exp(math.log(0.5 * erfcx(-t)) - t * t)
    else:
        return 1.0 - 0.5 * math.erfc(t)
