"""
Common test utilities and fixtures for Heston model tests.
"""

import math
from dataclasses import dataclass

import numpy as np
import pytest

from pyheston import HestonChebyshev
from pyheston_gpu import HestonChebyshevGPU


@dataclass
class HestonParams:
    t: float
    x0: float
    k: float
    omega: complex
    kappa: float
    theta: float
    sigma: float
    rho: float
    r: float
    v0: float
    eps: float

    @property
    def params(self):
        return np.array([self.kappa, self.theta, self.sigma, self.rho])

    @property
    def disc(self):
        return math.exp(-self.r * self.t)

    @property
    def fwd(self):
        return self.x0 / self.disc

    @property
    def log_fwdk(self):
        return math.log(self.fwd / self.k)


@pytest.fixture
def p():
    return HestonParams(
        t=4.0,
        x0=1.0,
        k=1.1,
        omega=complex(2.0),
        kappa=0.7,
        theta=0.03,
        sigma=0.4,
        rho=-0.5,
        r=0.03,
        v0=0.01,
        eps=1e-8,
    )


@pytest.fixture(params=["cpu", "gpu32", "gpu64"])
def hsurf(request, p):
    backend = request.param
    if backend == "cpu":
        return HestonChebyshev(p.kappa, p.theta, p.sigma, p.rho, p.v0, n=2**10)
    else:
        if HestonChebyshevGPU is HestonChebyshev:
            pytest.skip("CuPy is not installed")
        dtype = np.float32 if backend == "gpu32" else np.float64
        return HestonChebyshevGPU(
            p.kappa, p.theta, p.sigma, p.rho, p.v0, n=2**16, dtype=dtype
        )
