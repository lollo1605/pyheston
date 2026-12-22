"""Unit tests for pyheston.special modules.

Note: ndtr, ndtri, erfcx and npdf are covered in test_norm.py.
"""

import numpy as np
import pytest
from scipy.special import gammaln, loggamma as scipy_loggamma

from pyheston.special.common import (
    expm1,
    expm1_x,
    expm1mx_x2,
    log1p,
    logp1mx_x,
)
from pyheston.special.loggamma import loggamma
from pyheston.special.polyeval import polyeval

COMPLEX_POINTS = [
    0j,
    1e-8 + 0j,
    1e-8 - 1e-8j,
    0.01 + 0j,
    -0.5 + 0.3j,
    1.0 - 1.0j,
    -2.0 + 2.5j,
    0.5 + 5.0j,
]


def logp1mx_x_ref(x):
    if abs(x) < 1e-4:
        return -x / 2 + x**2 / 3 - x**3 / 4 + x**4 / 5
    return (np.log1p(x) - x) / x


def expm1mx_x2_ref(x):
    if abs(x) < 1e-4:
        return 0.5 + x / 6 + x**2 / 24 + x**3 / 120
    return (np.expm1(x) - x) / x**2


@pytest.mark.parametrize("x", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0])
def test_loggamma_real(x):
    assert loggamma(x) == pytest.approx(gammaln(x))


@pytest.mark.parametrize("x", COMPLEX_POINTS[1:])
def test_loggamma_complex(x):
    assert loggamma(x) == pytest.approx(scipy_loggamma(x))


@pytest.mark.parametrize("x", COMPLEX_POINTS)
def test_log1p(x):
    assert log1p(x) == pytest.approx(np.log1p(x))


@pytest.mark.parametrize("x", COMPLEX_POINTS)
def test_expm1(x):
    assert expm1(x) == pytest.approx(np.expm1(x))


@pytest.mark.parametrize("x", COMPLEX_POINTS)
def test_logp1mx_x(x):
    expected = logp1mx_x_ref(x)
    assert logp1mx_x(x) == pytest.approx(expected)


@pytest.mark.parametrize("x", COMPLEX_POINTS)
def test_expm1_x(x):
    expected = np.expm1(x) / x if x != 0 else 1.0
    assert expm1_x(x) == pytest.approx(expected)


@pytest.mark.parametrize("x", COMPLEX_POINTS)
def test_expm1mx_x2(x):
    expected = expm1mx_x2_ref(x)
    assert expm1mx_x2(x) == pytest.approx(expected)


@pytest.mark.parametrize(
    "coeff",
    [
        np.array([1.0, -2.0, 3.0]),
        np.array([0.5, 1.0, -1.0, 2.0, -0.3]),
    ],
)
@pytest.mark.parametrize("x", [0.0, 0.5, -1.0, 2.0])
def test_polyeval_real(coeff, x):
    assert polyeval(coeff, x) == pytest.approx(np.polyval(coeff, x))


@pytest.mark.parametrize("x", COMPLEX_POINTS)
def test_polyeval_complex(x):
    coeff = np.array([1.0, -2.0, 3.0, 0.5], dtype=complex)
    assert polyeval(coeff, x) == pytest.approx(np.polyval(coeff, x))
