"""Characteristic functions of the Heston model."""

import cmath
import math

import numpy as np
from numba import njit

from pyheston.special import expm1, expm1_x, expm1mx_x2, expm1mx_x2_series, logp1mx_x


@njit(
    "Tuple((c16, c16))(f8, c16, f8, f8, f8, f8)",
    cache=True,
)
def CD_heston(
    t: float, omega: complex, kappa: float, theta: float, sigma: float, rho: float
) -> tuple[complex, complex]:
    """
    Calculate C and D so that

    log(phi) = omega (1j + omega) (C + D * v0)

    We take care of avoiding Numerical errors, so that when the parameters converge to 0 there are no issues.
    """

    c = kappa - 1j * rho * sigma * omega

    # --- When omega = -1j We get a division by 0. We need to use limits ---
    if omega == -1.0j:
        c_real = c.real  # c purely real

        if c_real == 0.0:
            C = -(t**2) / 4.0 * kappa * theta
            D = -t / 2.0
            return C, D

        elif c_real < 0.0:
            d = -c_real
            C = -kappa * theta * expm1mx_x2(d * t) * t**2 / 2.0

            h = expm1_x(-d * t) * t
            D = -h / (2.0 - 2.0 * d * h)
            return C, D

    # --- Other cases ---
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

    foo = 0.5 * (c - d) * h
    h3 = logp1mx_x(foo)

    # C and D
    tmp = 0.5 * h2 if sigma == 0 else (h3 * h + h2 * d) / (c + d)
    C = kappa * theta * tmp
    D = -0.5 * h / (1.0 + foo)

    return C, D


@njit(
    "c16(f8, c16, f8, f8, f8[::1])",
    cache=True,
)
def log_heston_cf(
    t: float, omega: complex, x0: float, v0: float, params: np.ndarray
) -> complex:
    """
    Logarithm of the (Joint) Characteristic function of the Heston model
    """

    C, D = CD_heston(t, omega, params[0], params[1], params[2], params[3])

    boo = omega * (1j + omega)
    foo = C + D * v0
    log_phi = boo * foo + 1j * omega * x0

    return log_phi


@njit(
    "c16(f8, c16, f8, f8, f8[::1])",
    cache=True,
)
def heston_cf(
    t: float, omega: complex, x0: float, v0: float, params: np.ndarray
) -> complex:
    """(Joint)-Heston characteristic function"""

    log_phi = log_heston_cf(t, omega, x0, v0, params)
    phi = cmath.exp(log_phi)

    return phi


@njit(
    "c16(f8, c16, f8, f8, f8[::1])",
    cache=True,
)
def log_heston_cf_asympt(
    t: float, omega_infty: complex, x0: float, v0: float, params: np.ndarray
) -> complex:
    """
    Asymptotic Logarithm of the (Joint) Characteristic function of the Heston model
    We assume that omega = omega_infty * xi with xi -> infty
    """

    kappa, theta, sigma, rho = params

    tmp = math.sqrt(1 - rho**2) + 1j * rho

    # C and D
    C_infty = -kappa * theta * omega_infty * tmp * t / sigma
    D_infty = -omega_infty * tmp / sigma

    log_phi_infty = C_infty + D_infty * v0 + 1j * omega_infty * x0

    return log_phi_infty


@njit("f8(f8, f8, f8[::1], f8)", cache=True)
def v0_bs(t: float, v0: float, params: np.ndarray, alpha: float) -> float:
    """
    v0 parameter for Black-Scholes control variable.
    Obtained by evaluating the Heston characteristic function at omega = -(alpha + 1)i
    """

    # extract parameters
    kappa, theta, sigma, rho = params

    omega = complex(0, -(alpha + 1.0))
    C, D = CD_heston(t, omega, kappa, theta, sigma, rho)

    v0bs = -(C.real + D.real * v0) * 2.0 / t

    return v0bs


@njit("f8(f8, f8, f8, f8[::1], f8)", cache=True)
def scale(t: float, v0: float, v0b: float, params: np.ndarray, mu: float) -> float:
    """Calculate the scale parameter used for the log-transform"""

    sigma = params[2]
    if sigma == 0.0:
        c = np.inf

    else:
        log_cf_asympt = log_heston_cf_asympt(t, complex(1.0), 0.0, v0, params)
        c = -log_cf_asympt.real

    # Lord and Kahl Adjustement (Improved to be positive even though v0 = 0)
    # mu allows to reduce the asymptic scale if needed
    c = min(mu * c, math.sqrt(v0b * t / 2.0))

    return c


@njit("c16(f8, f8, f8, f8, f8, f8[::1], f8)", cache=True)
def diff_heston_cf_scaled(
    u: float,
    alpha: float,
    t: float,
    v0: float,
    v0bs: float,
    params: np.ndarray,
    c: float,
) -> complex:
    """
    Difference between Heston characteristic function and Black-Scholes characteristic function

    (phi(omega) - phi_bs(omega)) * exp(c * u)

    with omega = u - (alpha + 1) * i.

    Scale is used to control asymptotic behavior of _log_phi as u-> +intfy.
    """

    # Characteristic function
    omega = complex(u, -(alpha + 1.0))
    _log_phi = log_heston_cf(t, omega, 0.0, v0, params)
    _log_phi_bs = -0.5 * v0bs * t * (omega * (omega + 1j))

    # difference of (shifted) characteristic function. Shift is used for quadrature
    cf_diff = -cmath.exp(_log_phi + c * u) * expm1(_log_phi_bs - _log_phi)
    return cf_diff
