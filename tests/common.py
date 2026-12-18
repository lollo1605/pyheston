import cmath
import math

import numpy as np
import scipy.integrate as integrate

from pyheston.heston.characteristic import heston_cf_legacy

########################################################################################################################
# Old implementation


def carr_madan_heston_call_option(
    forward,  # forward
    vol_0,  # the variance
    s,  # extra s parameter
    kappa,  # mean reversion rate
    theta,  # mean reversion level
    sigma,  # vol of variance
    rho,  # correlation between the variance and the underlying
    t,  # time to maturity
    k,  #  strike
    r,  # discount rate
    alpha,  # damping factor
):
    logk = math.log(k)
    log_forward = math.log(forward)
    params = np.array([kappa, theta, sigma, rho])
    cf = lambda u: heston_cf_legacy(t, u, log_forward, vol_0, params, s)
    integrand = lambda u: carr_madan_integrand(cf, logk, u, alpha, r, t)

    # lower limit is 0.0, upper limit is infinity
    numerical_integration_result, error = integrate.quad(integrand, 0.0, np.inf)
    temp = math.exp(-alpha * logk) / math.pi
    result = temp * numerical_integration_result

    return result


def carr_madan_integrand(
    cf,  # characteristic function of the model
    logk,  # log strike
    u,  # dummy variable
    alpha,  # damping factor
    r,  # discount rate
    t,  # time to maturity
):
    temp = complex(u, -(alpha + 1.0))
    top = cmath.exp(-r * t + complex(0.0, -u * logk)) * cf(temp)
    bottom = complex(alpha * alpha + alpha - u * u, (2.0 * alpha + 1.0) * u)
    result = top / bottom
    return result.real
