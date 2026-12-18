"""Test batched Heston prices and parameter gradients."""

from dataclasses import dataclass

import pytest
from numba import get_num_threads

from pyheston import HestonChebyshev
from pyheston.heston.chebyshev.common import map_y
from pyheston.heston.chebyshev.pricing import heston_multi_ufunc
from tests.common import *
from tests.common_heston import p


@dataclass
class HestonMulti:
    t: np.ndarray
    x0: float
    d: np.ndarray
    kappa: float
    theta: float
    sigma: float
    rho: float
    r: float
    v0: float
    n_cheb: int
    alpha: float

    @property
    def n(self):
        return len(self.t)

    @property
    def m(self):
        return len(self.d)

    @property
    def params(self):
        return np.array([self.kappa, self.theta, self.sigma, self.rho])

    @property
    def disc(self):
        return np.exp(-self.r * self.t)

    @property
    def fwd(self):
        return self.x0 / self.disc

    @property
    def k(self):
        return np.multiply(*np.meshgrid(self.d, self.fwd))

    @property
    def log_fwdk(self):
        return np.log(self.fwd[:, None] / self.k)

    @property
    def _v(self):
        return map_y(self.n_cheb)[0]

    @property
    def _x(self):
        return map_y(self.n_cheb)[1]


@pytest.fixture
def q(p):
    return HestonMulti(
        t=np.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]),
        x0=p.x0,
        d=np.array([0.5, 0.8, 1.0, 1.25, 2.0]),
        kappa=p.kappa,
        theta=p.theta,
        sigma=p.sigma,
        rho=p.rho,
        r=p.r,
        v0=p.v0,
        alpha=0.0,
        n_cheb=2**10,
    )


def approx_fprime(x0, f, eps=1e-6):
    """Approximate calculation of derivative"""
    n = len(x0)
    f0 = f(x0)
    e = np.eye(n)

    fprime = np.empty(shape=(*f0.shape, n))
    for i in range(n):
        fp = f(x0 + eps * e[i])
        fm = f(x0 - eps * e[i])
        fprime[:, :, i] = (fp - fm) / (2 * eps)

    return fprime


def test_price_multi(q):
    """Test Heston option pricing against expected benchmark value."""

    def price(x):
        hsurf = HestonChebyshev(
            v0=x[0],
            kappa=x[1],
            theta=x[2],
            sigma=x[3],
            rho=x[4],
            alpha=q.alpha,
            n=q.n_cheb,
        )
        return np.vectorize(hsurf.price)(q.t[:, None], q.k, q.x0, q.r)

    # calculate expected prices
    x0 = np.array([q.v0, *q.params])
    price_expected = price(x0)
    grad_price_multi_expected = approx_fprime(x0, price)

    # Direct calculation
    price_multi = np.empty((q.n, q.m), dtype=np.float64)
    grad_price_multi = np.empty((q.n, q.m, 5), dtype=np.float64)
    heston_multi_ufunc(
        q.k,
        q.fwd,
        q.log_fwdk,
        q.disc,
        q.t,
        q.v0,
        q.params,
        q._x,
        q._v,
        q.alpha,
        True,
        get_num_threads(),
        price_multi,
        grad_price_multi,
    )

    assert price_multi == pytest.approx(price_expected)
    assert grad_price_multi == pytest.approx(grad_price_multi_expected, abs=1e-4)
