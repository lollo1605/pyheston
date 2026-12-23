"""
Unit tests for Heston model calibration.
"""

import numpy as np
import pytest

from pyheston import HestonChebyshev
from pyheston.blackscholes.pricing import bs_vol
from pyheston.heston.chebyshev.calibration import CalibrationHeston
from tests.common_heston import p


@pytest.fixture
def market(p):
    """Synthetic market vols generated from a known Heston surface."""
    hsurf = HestonChebyshev(
        kappa=p.kappa, theta=p.theta, sigma=p.sigma, rho=p.rho, v0=p.v0, n=2**10
    )

    t = np.array([0.25, 0.5, 1.0, 2.0])
    disc = np.exp(-p.r * t)
    fwd = p.x0 / disc

    k = np.outer(fwd, [0.8, 0.9, 1.0, 1.1, 1.25])

    prices = np.array([hsurf.price(t[i], k[i], p.x0, p.r) for i in range(len(t))])

    log_fwdk = np.log(fwd[:, None] / k)
    vol_mkt = bs_vol(k, fwd[:, None], log_fwdk, disc[:, None], t[:, None], prices)

    return t, k, vol_mkt


def test_calibrate_recovers_params(market, p):
    """Calibration on synthetic market data recovers the true Heston parameters."""
    t, k, vol_mkt = market

    hsurf, ls = HestonChebyshev.fit(t, k, p.x0, vol_mkt, p.r)

    # check parameters match and low cost
    assert hsurf.kappa == pytest.approx(p.kappa, rel=1e-3)
    assert hsurf.theta == pytest.approx(p.theta, rel=1e-3)
    assert hsurf.sigma == pytest.approx(p.sigma, rel=1e-3)
    assert hsurf.rho == pytest.approx(p.rho, rel=1e-3)
    assert hsurf.v0 == pytest.approx(p.v0, rel=1e-3)
    assert ls < 1e-6
