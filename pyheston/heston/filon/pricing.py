"""
Heston Filon pricing method
"""

import cmath
import math

import numpy as np
from numba import guvectorize, njit

from pyheston.heston.filon.characteristic import log_heston_cf


@njit("Tuple((f8, f8, f8, f8))(f8, f8, f8, f8, f8, f8[::1])", cache=True)
def _integrand_price(u, alpha, t, v0, v0b, params):
    """
    Filon integrands. Lewis adjustement
    """

    # shifted omega
    omega = complex(u, -(alpha + 1.0))
    x = omega * (omega + 1j)
    x_omega = 2 * omega + 1j

    # Characteristic function
    log_phi, log_phi_omega, xi_omega = log_heston_cf(t, omega, 0.0, v0, params)
    phi = cmath.exp(log_phi)
    phi_omega = phi * log_phi_omega

    # BS term
    foo = -0.5 * v0b * t
    phi_bs = cmath.exp(foo * x)
    phi_bs_omega = phi_bs * foo * x_omega

    # apply BS correction
    cf_diff = phi - phi_bs
    cf_diff_omega = phi_omega - phi_bs_omega

    # integrand
    if x == 0:
        # Needed to handle the cases alpha=0 and alpha=-1
        integrand = 0
        integrand_omega = xi_omega
    else:
        frac = 1.0 / x
        frac_omega = -x_omega * frac**2
        integrand = cf_diff * frac
        integrand_omega = cf_diff_omega * frac + cf_diff * frac_omega

    # return
    return integrand.real, integrand.imag, integrand_omega.real, integrand_omega.imag


@guvectorize(
    "(f8, f8, f8, f8, f8, f8[::1], f8[::1], f8[::1], f8[::1], f8[::1])",
    "(),(),(),(),(),(n)->(),(),(),()",
    cache=True,
    target="parallel",
    nopython=True,
)
def integrand_price(u, alpha, t, v0, v0b, params, c, s, c_d, s_d):
    """
    Filon integrands. guvectorize
    """
    c[:], s[:], c_d[:], s_d[:] = _integrand_price(u, alpha, t, v0, v0b, params)


@njit("Tuple((f8, f8, f8, f8, f8, f8))(f8)", cache=True)
def FlinnConstants(theta):
    theta2 = theta**2

    if math.fabs(theta) <= 0.8:
        M = theta * (
            -16.0 / 105.0
            + theta2
            * (
                8.0 / 945
                + theta2
                * (-2.0 / 10395 + theta2 * (1.0 / 405405.0 - theta2 / 48648600.0))
            )
        )
        N = 16.0 / 15.0 + theta2 * (
            -8.0 / 105
            + theta2 * (2.0 / 945 + theta2 * (-1 / 31185.0 + theta2 / 3243240.0))
        )
        P = -1.0 / 15.0 + theta2 * (
            2.0 / 105
            + theta2
            * (-1.0 / 315 + theta2 * (2.0 / 7425 + theta2 * (-62.0 / 4729725.0)))
        )
        Q = theta * (
            -8 / 105.0
            + theta2
            * (
                16.0 / 945
                + theta2
                * (
                    -104.0 / 51975
                    + theta2 * (256.0 / 2027025 - theta2 * 16.0 / 3274425)
                )
            )
        )
        R = 14.0 / 15.0 + theta2 * (
            -16.0 / 105.0
            + theta2
            * (22.0 / 945 + theta2 * (-304.0 / 155925 + theta2 * (268.0 / 2837835)))
        )
        S = theta * (
            19.0 / 105
            + theta2
            * (
                -2.0 / 63
                + theta2
                * (1.0 / 275 + theta2 * (-2.0 / 8775 + theta2 * 34.0 / 3869775))
            )
        )
    else:
        sint = math.sin(theta)
        cost = math.cos(theta)
        theta4 = theta2**2
        theta6 = theta2 * theta4
        M = (16 * theta * (15 - theta2) * cost + 48 * (2 * theta2 - 5) * sint) / theta6
        N = (16 * theta * (3 - theta2) * sint - 48 * theta2 * cost) / theta6
        P = (
            2 * theta * (theta2 - 24) * sint * cost
            + 15 * (theta2 - 4) * cost * cost
            + theta4
            - 27 * theta2
            + 60
        ) / theta6
        Q = (
            2
            * (
                theta * (12 - 5 * theta2)
                + 15 * (theta2 - 4) * sint * cost
                + 2 * theta * (24 - theta2) * cost**2
            )
        ) / theta6
        R = (
            2
            * (
                theta * (156 - 7 * theta2) * sint * cost
                + 3 * (60 - 17 * theta2) * cost * cost
                - 15 * (12 - 5 * theta2)
            )
        ) / theta6
        S = (
            theta * (theta4 + 8 * theta2 - 24)
            + theta * (7 * theta2 - 156) * cost * cost
            + 3 * (60 - 17 * theta2) * sint * cost
        ) / theta6

    return M, N, P, Q, R, S


@guvectorize(
    "(f8[:], f8[:], f8[:], f8[:], f8[:], f8[:], i8[:], f8, f8[:])",
    "(m),(m),(m),(m),(m),(n),(o),()->()",
    cache=True,
    target="parallel",
    nopython=True,
)
def processIntegral(
    x,
    fcos,
    fsin,
    fpcos,
    fpsin,
    h_unique,
    inv,
    k,
    integral,
):
    #  calculate Flinn constants
    M = np.empty(len(h_unique))
    N = np.empty(len(h_unique))
    P = np.empty(len(h_unique))
    Q = np.empty(len(h_unique))
    R = np.empty(len(h_unique))
    S = np.empty(len(h_unique))

    for i, hi in enumerate(h_unique):
        M[i], N[i], P[i], Q[i], R[i], S[i] = FlinnConstants(k * hi)

        # adjust constant to reduce number of multiplications later
        hi2 = hi**2
        M[i] *= hi2
        N[i] *= hi
        P[i] *= hi2
        Q[i] *= hi2 / 2
        R[i] *= hi / 2
        S[i] *= hi

    # initial values
    kx0 = k * x[0]
    st0 = math.sin(kx0)
    ct0 = math.cos(kx0)

    # calculate integral
    integral_ = 0.0
    for i in range(0, len(x) - 2, 2):
        kx1 = k * x[i + 1]
        kx2 = k * x[i + 2]

        # sin and cos terms
        st1 = math.sin(kx1)
        ct1 = math.cos(kx1)
        st2 = math.sin(kx2)
        ct2 = math.cos(kx2)

        ih = inv[i // 2]

        integral_ += (
            S[ih]
            * (fcos[i + 2] * st2 - fcos[i] * st0 - fsin[i + 2] * ct2 + fsin[i] * ct0)
            + P[ih]
            * (
                fpcos[i + 2] * ct2
                - fpcos[i] * ct0
                + fpsin[i + 2] * st2
                - fpsin[i] * st0
            )
            + R[ih]
            * (fcos[i + 2] * ct2 + fcos[i] * ct0 + fsin[i + 2] * st2 + fsin[i] * st0)
            + Q[ih]
            * (
                fpcos[i + 2] * st2
                + fpcos[i] * st0
                - fpsin[i + 2] * ct2
                - fpsin[i] * ct0
            )
            + N[ih] * (fcos[i + 1] * ct1 + fsin[i + 1] * st1)
            + M[ih] * (fpcos[i + 1] * st1 - fpsin[i + 1] * ct1)
        )

        # overwrite values for 0
        st0 = st2
        ct0 = ct2

    integral[:] = integral_


def integrateFlinn(x, fcos, fsin, fpcos, fpsin, k):
    """Flin Integration"""

    # Calculate Flinn Constants
    h = np.diff(x[0 : len(x) : 2]) / 2
    h_unique, inverse = np.unique(h, return_inverse=True)

    # calculate Filon integral
    integral = processIntegral(x, fcos, fsin, fpcos, fpsin, h_unique, inverse, k)

    return integral
