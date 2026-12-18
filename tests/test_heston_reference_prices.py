"""
Unit tests for Heston option pricing against the exact reference prices from:
https://financepress.com/2019/02/15/heston-model-reference-prices/
"""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pytest

from pyheston import HestonChebyshev
from pyheston_gpu import HestonChebyshevGPU

# Parameters from https://financepress.com/2019/02/15/heston-model-reference-prices/
# Article uses: omega=1, theta=4, xi=1, rho=-0.5
# Our notation: kappa=4, theta=0.25, sigma=1, rho=-0.5
KAPPA = 4.0
THETA = 0.25
SIGMA = 1.0
RHO = -0.5

SPOT = 100.0
R = 0.01
Q = 0.02


# -----------------------------------------------------------------------------
# Test Cases
# -----------------------------------------------------------------------------


@dataclass
class TestCase:
    t: float
    v0: float
    strikes: list[float]
    prices_call: list[float]
    prices_put: list[float]

    @cached_property
    def hsurf_cpu(self):
        return HestonChebyshev(KAPPA, THETA, SIGMA, RHO, self.v0, n=2**12)

    @cached_property
    def hsurf_gpu(self):
        return HestonChebyshevGPU(KAPPA, THETA, SIGMA, RHO, self.v0, n=2**12)


CASE_1 = TestCase(
    t=1.0,
    v0=0.04,
    strikes=[80, 90, 100, 110, 120],
    prices_call=[
        26.774758743998854221382195325726949201687074848341,
        20.933349000596710388139445766564068085476194042256,
        16.070154917028834278213466703938231827658768230714,
        12.132211516709844867860534767549426052805766831181,
        9.024913483457835636553375454092357136489051667150,
    ],
    prices_put=[
        7.958878113256768285213263077598987193482161301733,
        12.017966707346304987709573290236471654992071308187,
        17.055270961270109413522653999411000974895436309183,
        23.017825898442800538908781834822560777763225722188,
        29.811026202682471843340682293165857439167301370697,
    ],
)


CASE_2 = TestCase(
    t=0.01,
    v0=0.01,
    strikes=[90, 95, 100, 105, 110],
    prices_call=[
        9.989001595065276544935948045293485530832966049263,
        4.989963479738160122154264702582719627807098780529,
        0.467782671512844263098248405184095087949465507760,
        2.527447823194706060519991248106500619490942e-6,
        1.29932760052624920704881258510264466e-13,
    ],
    prices_put=[
        4.5183603586861772614990106188215872180542e-8,
        0.000461954855653851579672612557018857858641926937,
        0.477781171629504680023239655436072890669645669297,
        5.009501052563650299130635110520904481889436667608,
        10.008998550115123724684210555728039829315964456261,
    ],
)


def adjusted_spot(spot: float, q: float, t: float) -> float:
    """Adjust spot price for dividend yield."""
    return spot * math.exp(-q * t)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("case", [CASE_1, CASE_2])
@pytest.mark.parametrize("processor", ["cpu", "gpu"])
@pytest.mark.parametrize("flag_call", [True, False])
def test_exact_prices(case, processor, flag_call):
    hsurf = case.hsurf_cpu if processor == "cpu" else case.hsurf_gpu

    expected = case.prices_call if flag_call else case.prices_put
    expected = np.array(expected)

    actual = hsurf.price(
        t=case.t,
        k=np.array(case.strikes),
        x0=adjusted_spot(SPOT, Q, case.t),
        r=R,
        flag_call=flag_call,
    )

    assert actual == pytest.approx(expected, abs=1e-17, rel=1e-11)
