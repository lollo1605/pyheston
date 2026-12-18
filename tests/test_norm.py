"""Unit tests for pyheston.special.norm module"""

import pytest
from scipy.special import erfcx as scipy_erfcx
from scipy.special import ndtr as scipy_ndtr
from scipy.special import ndtri as scipy_ndtri
from scipy.stats import norm

from pyheston.special.ndtr import erfcx, ndtr, npdf
from pyheston.special.ndtri import ndtri


@pytest.mark.parametrize(
    "x", [-10.0, -5.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0, 10.0]
)
def test_erfcx_vs_scipy(x):
    """Test erfcx against scipy implementation"""
    result = erfcx(x)
    expected = scipy_erfcx(x)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("x", [-5.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0])
def test_npdf_vs_scipy(x):
    """Test npdf against scipy implementation"""
    result = npdf(x)
    expected = norm.pdf(x)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("x", [-5.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0])
def test_ndtr_vs_scipy(x):
    """Test ndtr against scipy implementation"""
    result = ndtr(x)
    expected = scipy_ndtr(x)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("p", [0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999])
def test_ndtri_vs_scipy(p):
    """Test ndtri against scipy implementation"""
    result = ndtri(p)
    expected = scipy_ndtri(p)
    assert result == pytest.approx(expected)
    assert ndtr(result) == pytest.approx(p)


def test_benchmark_erfcx(x=0.5, repeat=100000):
    """Benchmark functions for performance testing."""
    import timeit

    t = timeit.Timer(lambda: erfcx(x)).timeit(number=repeat)
    print(f"Average time erfcx: {t / repeat}")

    t = timeit.Timer(lambda: ndtr(x)).timeit(number=repeat)
    print(f"Average time ndtr: {t / repeat}")

    t = timeit.Timer(lambda: ndtri(x)).timeit(number=repeat)
    print(f"Average time ndtri: {t / repeat}")
