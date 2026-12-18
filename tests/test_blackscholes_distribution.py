"""Test Black-Scholes PDF integrals against CDF differences."""

import numpy as np
import pytest
from scipy.integrate import quad

from pyheston.blackscholes.distribution import bs_cdf, bs_pdf


@pytest.mark.parametrize(
    "t,sigma,log_s0,log_s1",
    [
        (1.0, 0.2, -0.1, 0.2),
        (0.5, 0.5, -0.2, 0.1),
        (2.0, 0.1, -0.5, 0.5),
        (1.0, 1.0, -1.0, 1.0),
    ],
)
def test_pdf_integral_parametrized(t, sigma, log_s0, log_s1):
    log_fwd = 0.0  # assuming fwd/s = 1 for simplicity
    log_fwds0 = log_fwd - log_s0
    log_fwds1 = log_fwd - log_s1
    integral = quad(lambda x: bs_pdf(log_fwd - x, t, sigma), log_s0, log_s1)[0]
    cdf_diff = bs_cdf(log_fwds1, t, sigma) - bs_cdf(log_fwds0, t, sigma)
    assert np.isclose(integral, cdf_diff, atol=1e-6)
