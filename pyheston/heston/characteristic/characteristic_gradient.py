"""
Characteristic function of the Heston model with gradients of Heston parameters.

Derivatives of scale and v0_bs are ignored, as those parameters can in theory be modified without impacting the Heston
price (as long as the number of points used to evaluate the Heston characteristic function is high)
"""

import cmath

import numpy as np
from numba import njit

from pyheston.special import expm1, expm1_x, expm1mx_x2_series, logp1mx_x


@njit(
    "Tuple((c16, c16, c16[::1], c16[::1]))(f8, c16, f8, f8, f8, f8)",
    cache=True,
)
def CD_heston_grad(t, omega, kappa, theta, sigma, rho):
    """
    Calculate C and D so that

    log(phi) = omega (1j + omega) (C + D * v0)

    We take care of avoiding Numerical errors, so that when the parameters converge to 0 there are no issues.
    """

    c = kappa - 1j * rho * sigma * omega
    d2 = c**2 + omega * (1j + omega) * sigma**2
    d = cmath.sqrt(d2)

    # c - d and c + d
    cmd = c - d
    cpd = c + d

    # variable of holomorphic functions H1, H2 and H3
    z = -d * t

    # split between small value of z and larger values
    if abs(z) < 0.01:
        h = expm1_x(z) * t
        h2 = -expm1mx_x2_series(z) * t**2
    else:
        ee = -expm1(z)
        h = ee / d
        h2 = (ee + z) / d2

    foo = 0.5 * cmd * h
    h3 = logp1mx_x(foo)

    # C and D
    boo = h3 * h + h2 * d
    tmp = 0.5 * h2 if sigma == 0 else boo / cpd
    kt = kappa * theta
    C = kt * tmp

    inv_1pfoo = 1.0 / (1.0 + foo)
    D = -0.5 * h * inv_1pfoo

    ####################################################################################################################
    # Gradient of Heston parameters (kappa, theta, sigma, rho). Note that only elementary operations are used

    if d == 0:
        # If d = 0 some of the partial derivatives are not well defined. In this case gradients are set to nan.
        grad_D = np.full(4, complex(np.nan))
        grad_C = np.full(4, complex(np.nan))

    else:
        # Gradient of Theta is added only at the end

        # gradient of c
        grad_c = np.array(
            [
                1.0,  # kappa
                -1j * rho * omega,  # sigma
                -1j * sigma * omega,  # rho
            ]
        )

        # gradient of d
        grad_d = c / d * grad_c
        grad_d[1] += omega * (1j + omega) * sigma / d

        # gradient of h
        h_d = h2 * (z - 1) - t**2
        grad_h = h_d * grad_d

        # gradient of foo
        grad_foo = 0.5 * ((grad_c - grad_d) * h + grad_h * cmd)

        # gradient of boo. Note that boo = h * log(1 + foo) / foo - T.
        log1pfoo = foo * (1 + h3)
        grad_boo = (
            grad_h * log1pfoo - h * (h3 + log1pfoo) * inv_1pfoo * grad_foo
        ) / foo

        # gradient of tmp
        grad_tmp = (grad_boo - boo / cpd * (grad_c + grad_d)) / cpd

        # gradient of C. Add theta
        grad_C = np.array(
            [
                kt * grad_tmp[0] + theta * tmp,  # kappa
                kappa * tmp,  # theta
                kt * grad_tmp[1],  # sigma
                kt * grad_tmp[2],  # rho
            ]
        )

        # Gradient of D. Add theta
        grad_D = -0.5 * inv_1pfoo * (grad_h - h * inv_1pfoo * grad_foo)
        grad_D = np.array([grad_D[0], 0.0, grad_D[1], grad_D[2]])

    return C, D, grad_C, grad_D


@njit(
    "Tuple((c16, c16[::1]))(f8, c16, f8, f8, f8[::1])",
    cache=True,
)
def log_heston_cf_grad(t, omega, x0, v0, params):
    """
    Logarithm of the (Joint) Characteristic function of the Heston model
    """

    C, D, grad_C, grad_D = CD_heston_grad(
        t, omega, params[0], params[1], params[2], params[3]
    )

    boo = omega * (1j + omega)
    foo = C + D * v0
    log_phi = boo * foo + 1j * omega * x0

    # add gradient of v0 in front
    grad_log_phi = boo * np.array([D, *(grad_C + grad_D * v0)])

    return log_phi, grad_log_phi


if __name__ == "__main__":

    from scipy.optimize import approx_fprime

    # test accuracy of calculations

    params = np.array([0.1, 0.01, 2.0, 0.5])
    v0 = 0.0225
    t = 1.0

    omega = np.linspace(0.01, 10, 100) - 1j
    g = lambda x: np.array(
        [log_heston_cf_grad(t, om, 0.0, x[0], x[1:])[0] for om in omega]
    )
    g_prime = lambda x: np.array(
        [log_heston_cf_grad(t, om, 0.0, x[0], x[1:])[1] for om in omega]
    )

    x = np.array([v0, *params])

    dapprox_real = approx_fprime(x, lambda p: g(p).real)
    dapprox_imag = approx_fprime(x, lambda p: g(p).imag)

    d_approx = dapprox_real + 1j * dapprox_imag
    d = g_prime(x)

    for i in range(5):
        p = np.corrcoef(d_approx[:, i], d[:, i])
        print(p[0, 1])
