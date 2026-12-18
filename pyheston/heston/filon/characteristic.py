"""Characteristic function of the Heston model. Include derivative wrt omega"""

import cmath

import numpy as np
from numba import njit

from pyheston.special import expm1, expm1_x, expm1mx_x2, expm1mx_x2_series, logp1mx_x


@njit(
    "Tuple((c16, c16, c16, c16))(f8, c16, f8, f8, f8, f8)",
    cache=True,
)
def CD_heston(t, omega, kappa, theta, sigma, rho):
    """
    Calculate C and D so that

    log(phi) = omega (1j + omega) (C + D * v0)

    We take care of avoiding Numerical errors, so that when the parameters converge to 0 there are no issues.
    """

    if omega == -1.0j:
        # TODO improve this approach
        # for the sake of simplicity, we evaluate to a point close to -1.0j
        return CD_heston(t, -1.0j + 1e-8, kappa, theta, sigma, rho)

    c = kappa - 1j * rho * sigma * omega
    d2 = c**2 + omega * (1j + omega) * sigma**2
    d = cmath.sqrt(d2)

    z = -d * t

    # split between small value of z and larger values
    if abs(z) < 0.01:
        h = expm1_x(z) * t
        h2 = -expm1mx_x2_series(z) * t**2
    else:
        ee = -expm1(z)
        h = ee / d
        h2 = (ee + z) / d2

    foo = (c - d) * h / 2
    h3 = logp1mx_x(foo)

    # C and D
    tmp = h2 / 2 if sigma == 0 else (h3 * h + h2 * d) / (c + d)
    C = kappa * theta * tmp
    D = -h / (1 + foo) / 2

    # derivatives. Use that h3 * h + h2 * d = log(1 + foo) / foo * h - T
    if d == 0:
        # for d == 0 the derivatives are undefined
        C_omega = D_omega = np.nan

    elif sigma == 0:
        # in this case derivatives are 0
        C_omega = D_omega = 0

    else:
        c_omega = -1j * rho * sigma
        d_omega = 0.5 / d * (2 * c * c_omega + sigma**2 * (2 * omega + 1j))
        h_omega = (h2 * (z - 1) - t**2) * d_omega
        foo_omega = (c_omega - d_omega) * h / 2 + (c - d) * h_omega / 2

        tmp1 = -0.5 if foo == 0 else h3 / foo
        tmp2 = -(tmp1 + 1 / (1 + foo)) * h * foo_omega + (h3 + 1) * h_omega
        C_omega = (-C * (c_omega + d_omega) + kappa * theta * tmp2) / (c + d)
        D_omega = D * (h_omega / h - foo_omega / (1 + foo))

    return C, D, C_omega, D_omega


@njit(
    "Tuple((c16, c16, c16))(f8, c16, f8, f8, f8[::1])",
    cache=True,
)
def log_heston_cf(t, omega, x0, v0, params):
    """
    Logarithm of the (Joint) Characteristic function of the Heston model
    """

    C, D, C_omega, D_omega = CD_heston(
        t, omega, params[0], params[1], params[2], params[3]
    )

    x = omega * (1j + omega)
    xi = C + D * v0
    log_phi = x * xi + 1j * omega * x0

    # derivative
    xi_omega = C_omega + D_omega * v0
    log_phi_omega = (2 * omega + 1j) * xi + x * xi_omega + 1j * x0

    return log_phi, log_phi_omega, xi_omega
