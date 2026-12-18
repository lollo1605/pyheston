"""
Numba implementation of loggamma function

An implementation of the principal branch of the logarithm of
Gamma. Also contains implementations of Gamma and 1/Gamma which are
easily computed from log-Gamma.

Author: Josh Wilson

Distributed under the same license as Scipy.

References
----------
[1] Hare, "Computing the Principal Branch of log-Gamma",
    Journal of Algorithms, 1997.

[2] Julia,
    https://github.com/JuliaLang/julia/blob/master/base/special/gamma.jl
"""

import cmath
import math

import numpy as np
from numba import njit, vectorize

from pyheston.special.common import log1p
from pyheston.special.polyeval import polyeval

# Constants
loggamma_SMALLX = 7.0
loggamma_SMALLY = 7.0
loggamma_HLOG2PI = 0.918938533204672742  # log(2*pi)/2
loggamma_LOGPI = 1.1447298858494001741434262  # log(pi)
loggamma_TAYLOR_RADIUS = 0.2

# Stirling series coefficients for log-Gamma. Reverse order
# The coefficients are B[2*n]/(2*n*(2*n - 1)) where B[2*n] is the (2*n)th Bernoulli number
stirling_coeffs = np.array(
    [
        -2.955065359477124183e-2,
        6.4102564102564102564e-3,
        -1.9175269175269175269e-3,
        8.4175084175084175084e-4,
        -5.952380952380952381e-4,
        7.9365079365079365079e-4,
        -2.7777777777777777778e-3,
        8.3333333333333333333e-2,
    ]
)

# Taylor series coefficients for log-Gamma around z = 1. Reverse order
taylor_coeffs = np.array(
    [
        -4.3478266053040259361e-2,
        4.5454556293204669442e-2,
        -4.7619070330142227991e-2,
        5.000004769810169364e-2,
        -5.2631679379616660734e-2,
        5.5555767627403611102e-2,
        -5.8823978658684582339e-2,
        6.2500955141213040742e-2,
        -6.6668705882420468033e-2,
        7.1432946295361336059e-2,
        -7.6932516411352191473e-2,
        8.3353840546109004025e-2,
        -9.0954017145829042233e-2,
        1.0009945751278180853e-1,
        -1.1133426586956469049e-1,
        1.2550966952474304242e-1,
        -1.4404989676884611812e-1,
        1.6955717699740818995e-1,
        -2.0738555102867398527e-1,
        2.7058080842778454788e-1,
        -4.0068563438653142847e-1,
        8.2246703342411321824e-1,
        -5.7721566490153286061e-1,
    ]
)


@njit("c16(c16)", cache=True)
def sinpi(z):
    """Compute sin(pi*z)"""
    return cmath.sin(math.pi * z)


@njit("c16(c16)", cache=True)
def loggamma_stirling(z):
    """
    Stirling series for log-Gamma

    The coefficients are B[2*n]/(2*n*(2*n - 1)) where B[2*n] is the
    (2*n)th Bernoulli number. See (1.1) in [1].
    """

    rz = 1.0 / z
    rzz = rz / z

    poly_result = polyeval(stirling_coeffs, rzz)
    return (z - 0.5) * cmath.log(z) - z + loggamma_HLOG2PI + rz * poly_result


@njit("c16(c16)", cache=True)
def loggamma_recurrence(z):
    """
    Backward recurrence relation.

    See Proposition 2.2 in [1] and the Julia implementation [2].
    """

    signflips = 0
    sb = False
    shiftprod = z

    z += 1.0
    while z.real <= loggamma_SMALLX:
        shiftprod *= z
        z += 1.0

        # count sign change
        nsb = shiftprod.imag < 0
        signflips += nsb and not sb
        sb = nsb

    return loggamma_stirling(z) - cmath.log(shiftprod) - signflips * 2j * math.pi


@njit("c16(c16)", cache=True)
def loggamma_taylor(z):
    """
    Taylor series for log-Gamma around z = 1.

    It is

    loggamma(z + 1) = -gamma*z + zeta(2)*z**2/2 - zeta(3)*z**3/3 ...

    where gamma is the Euler-Mascheroni constant.
    """

    z -= 1.0

    result = polyeval(taylor_coeffs, z)

    return z * result


@vectorize("f8(f8)", nopython=True, cache=True)
def loggamma_real(x):
    """Compute log-Gamma for real x"""
    if x < 0.0:
        return float("nan")
    return math.lgamma(x)


@njit("c16(c16)", cache=True)
def loggamma_complex(z):
    """Compute the principal branch of log-Gamma for complex z"""

    # Handle special cases
    if math.isnan(z.real) or math.isnan(z.imag):
        return complex(np.nan)

    elif z.real <= 0 and z.real == math.floor(z.real) and z.imag == 0:
        return complex(np.nan)

    elif z.real > loggamma_SMALLX or abs(z.imag) > loggamma_SMALLY:
        return loggamma_stirling(z)

    elif abs(z - 1.0) < loggamma_TAYLOR_RADIUS:
        return loggamma_taylor(z)

    elif abs(z - 2.0) < loggamma_TAYLOR_RADIUS:
        # Recurrence relation and the Taylor series around 1.
        return log1p(z - 2.0) + loggamma_taylor(z - 1.0)

    elif z.real < 0.1:
        # Reflection formula; see Proposition 3.1 in [1]
        tmp = math.copysign(2 * math.pi, z.imag) * math.floor(0.5 * z.real + 0.25)
        return (
            complex(loggamma_LOGPI, tmp)
            - cmath.log(sinpi(z))
            - loggamma_complex(1.0 - z)
        )

    elif z.imag >= 0:
        # z.imag() >= 0
        return loggamma_recurrence(z)

    else:
        return loggamma_recurrence(z.conjugate()).conjugate()


# Public API
@vectorize("c16(c16)", nopython=True, target="parallel", cache=True)
def loggamma(z):
    """
    Compute the logarithm of the gamma function.

    For real z > 0, this computes the logarithm of the gamma function.
    For complex z, this computes the principal branch of the logarithm of the gamma function.

    Parameters
    ----------
    z : array_like
        Real or complex argument

    Returns
    -------
    result : ndarray
        Values of the logarithm of the gamma function
    """
    if z.imag == 0:
        return complex(loggamma_real(z.real))
    else:
        return loggamma_complex(z)


if __name__ == "__main__":
    from scipy.special import loggamma as loggamma_sp
    import time

    n = 10000
    z = np.random.standard_normal(n) + 1j * np.random.standard_normal(n)

    y_sp = loggamma_sp(z)
    y = loggamma(z)

    tic = time.time()
    for _ in range(1000):
        y_sp = loggamma_sp(z)
    print(f"Time Scipy: {time.time() - tic}")

    tic = time.time()
    for _ in range(1000):
        y = loggamma(z)
    print(f"Time numba: {time.time() - tic}")

    assert np.allclose(y_sp, y)
