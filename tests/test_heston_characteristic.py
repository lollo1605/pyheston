"""
Unit tests for Heston characteristic functions
"""

import math

import numpy as np
import pytest

from pyheston.heston.characteristic import (
    CD_heston,
    CD_heston_legacy,
    heston_cf,
    heston_cf_legacy,
    log_heston_cf,
    log_heston_cf_asympt,
)
from tests.common_heston import p


def test_legacy(p):
    """Test compatibility between current and legacy characteristic function implementations."""
    C, D = CD_heston(p.t, p.omega, p.kappa, p.theta, p.sigma, p.rho)
    C_scaled = C * p.omega * (1j + p.omega)
    D_scaled = D * p.omega * (1j + p.omega)

    C_legacy, D_legacy = CD_heston_legacy(
        p.t, p.omega, 0, p.kappa, p.theta, p.sigma, p.rho
    )

    assert C_scaled == pytest.approx(C_legacy)
    assert D_scaled == pytest.approx(D_legacy)


@pytest.mark.parametrize("omega", [0j, 0.5 + 0j, 2.0 + 0j, 1.0 - 1.75j])
@pytest.mark.parametrize("t", [0.0, 0.25, 4.0, 10.0])
def test_gatheral_matches_stabilized(p, omega, t):
    x0 = math.log(p.fwd)
    actual = heston_cf_legacy(t, omega, x0, p.v0, p.params)
    expected = heston_cf(t, omega, x0, p.v0, p.params)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "s, omega, expected",
    [
        (0.5, 2.0 + 0j, 0.8954367347144672 + 0.3277548209445895j),
        (0.5, 1.0 - 1.75j, 1.3527154489703805 + 0.2844720581481864j),
        (1.0, 2.0 + 0j, 0.7925775995229539 + 0.28162287300797917j),
        (1.0, 1.0 - 1.75j, 1.3511000645990694 + 0.37404740193856545j),
        (1.7, 2.0 + 0j, 0.6210035545048076 + 0.23429927304801473j),
        (1.7, 1.0 - 1.75j, 1.328491744958008 + 0.5633383632850458j),
    ],
)
def test_gatheral_legacy_scaling(s, omega, expected):
    params = np.array([0.7, 0.03, 0.4, -0.5])
    actual = heston_cf_legacy(4.0, omega, math.log(1.2), 0.01, params, s)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_gatheral_coefficients_include_drift(p):
    mu = 0.03
    c, d = CD_heston_legacy(p.t, p.omega, 0.0, *p.params)
    c_drift, d_drift = CD_heston_legacy(p.t, p.omega, mu, *p.params)
    assert c_drift == pytest.approx(c + 1j * mu * p.omega * p.t)
    assert d_drift == pytest.approx(d)


def test_gatheral_rejects_zero_sigma(p):
    params = np.array([p.kappa, p.theta, 0.0, p.rho])
    with pytest.raises(ValueError, match="nonzero sigma"):
        heston_cf_legacy(p.t, p.omega, 0.0, p.v0, params)


def test_blackscholes(p):
    """Test characteristic function for Black-Scholes model."""
    actual_C, actual_D = CD_heston(p.t, p.omega, 0.0, 0.0, 0.0, 0.0)

    expected_C = complex(0.0)
    expected_D = -p.t / 2

    assert actual_C == pytest.approx(expected_C)
    assert actual_D == pytest.approx(expected_D)


def test_blackscholes_limit(p):
    """Test that Heston characteristic function converges to Black-Scholes in the limit."""
    heston_C, heston_D = CD_heston(p.t, p.omega, p.kappa, p.theta, p.eps, p.rho)
    bs_C, bs_D = CD_heston(p.t, p.omega, p.kappa, p.theta, 0.0, 0.0)

    assert heston_C == pytest.approx(bs_C)
    assert heston_D == pytest.approx(bs_D)


def test_asymptotic_approximation(p):
    """Test asymptotic approximation of characteristic function."""
    omega = 1 / p.eps

    exact_log_cf = log_heston_cf(p.t, complex(omega), 1.0, p.v0, p.params)
    asymptotic_approx = exact_log_cf / omega
    asymptotic_exact = log_heston_cf_asympt(p.t, complex(1), 1.0, p.v0, p.params)

    assert asymptotic_exact == pytest.approx(asymptotic_approx)
