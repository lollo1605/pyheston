"""Gatheral's Heston characteristic function in its legacy formulation.

Unlike the numerically stabilized implementation, this formula is singular
when sigma is zero and can lose accuracy for small parameters.
"""

import cmath

import numpy as np


def CD_heston_legacy(
    t: float,
    omega: complex,
    mu: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    s: float = 1.0,
) -> tuple[complex, complex]:
    """Return the unscaled Gatheral C and D coefficients, including drift mu.

    The optional s preserves the scaling used by the legacy pricing reference.
    """
    if sigma == 0.0:
        raise ValueError("Gatheral's characteristic function requires nonzero sigma.")

    c = kappa - 1j * rho * sigma * omega * s
    d = cmath.sqrt(c * c + sigma**2 * s**2 * omega * (omega + 1j))
    g = (c - d) / (c + d)
    decay = cmath.exp(-d * t)

    C = 1j * mu * omega * t + kappa * theta / sigma**2 * (
        (c - d) * t - 2.0 * cmath.log((1.0 - g * decay) / (1.0 - g))
    )
    D = (c - d) / sigma**2 * (1.0 - decay) / (1.0 - g * decay)
    return C, D


def heston_cf_legacy(
    t: float,
    omega: complex,
    x0: float,
    v0: float,
    params: np.ndarray,
    s: float = 1.0,
) -> complex:
    """Return the Gatheral characteristic function for log initial value x0.

    Parameters are ordered as kappa, theta, sigma, rho.
    """
    kappa, theta, sigma, rho = params
    C, D = CD_heston_legacy(t, omega, 0.0, kappa, theta, sigma, rho, s)
    return cmath.exp(1j * omega * x0 + C + D * v0)
