"""
Unit tests for CPU and GPU Chebyshev coefficients.
"""

import importlib

import numpy as np
import pytest
from numpy.testing import assert_almost_equal
from scipy.fft import dct as scipy_dct

cpu_dct = importlib.import_module("pyheston.heston.chebyshev.dct")


def _assert_dct_matches_scipy(actual, x, axis):
    expected = scipy_dct(x, type=2, axis=axis, norm="forward")
    # Match cpu_dct's normalization: double all non-DC coefficients.
    expected.swapaxes(axis, -1)[..., 1:] *= 2

    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
    assert actual.flags.c_contiguous


@pytest.mark.parametrize("shape", [(1,), (3,), (6,), (2, 6), (2, 3, 7)])
def test_postprocess_dct(shape):
    """Test postprocessing of FFT to obtain DCT-II coefficients against SciPy's implementation."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    n = shape[-1]
    c_fft = np.fft.fft(x[..., cpu_dct._shuffle_index(n)], axis=-1)

    tw = cpu_dct._tweak(n // 2 + 1, n)
    actual = c_fft.copy()
    cpu_dct._postprocess_dct(actual, tw)

    _assert_dct_matches_scipy(actual, x, axis=-1)


@pytest.mark.parametrize(
    "shape, axis",
    [
        ((1,), 0),
        ((3,), 0),
        ((6,), -1),
        ((150,), 0),
        ((3, 5), 0),
        ((150, 5), 0),
        ((2, 150), -1),
        ((2, 3, 5), 1),
        ((2, 6, 5), 1),
        ((2, 150, 5), 1),
        ((2, 3, 6), -1),
        ((3, 2, 5), 0),
        ((2, 3, 6, 5), 2),
    ],
)
@pytest.mark.parametrize("complex_input", [False, True], ids=["real", "complex"])
def test_cpu_dct(shape, axis, complex_input):
    """Test CPU DCT-II implementation against SciPy's implementation."""

    rng = np.random.default_rng(42)
    x = rng.normal(size=shape)
    if complex_input:
        x = x + 1j * rng.normal(size=shape)

    actual = cpu_dct.dct(x, axis=axis, workers=1)

    _assert_dct_matches_scipy(actual, x, axis)


@pytest.mark.parametrize("n, axis", [(1, 0), (3, -1), (6, 0), (150, -1)])
def test_cpu_dct_1d_fft_path(n, axis, monkeypatch):
    # Exercise the FFT branch without requiring MKL.
    monkeypatch.setattr(cpu_dct, "HAS_MKL", True)
    monkeypatch.setattr(cpu_dct, "fft", np.fft.fft, raising=False)

    x = ((1 + 1j) * np.arange(2 * n) / (2 * n))[::2]
    x.flags.writeable = False

    _assert_dct_matches_scipy(cpu_dct.dct(x, axis=axis), x, axis)


@pytest.mark.parametrize(
    "n,dtype", [(i, dtype) for i in range(3, 7) for dtype in [np.float32, np.float64]]
)
def test_gpu_dct(n, dtype):
    """Test GPU calcualtion"""

    cp = pytest.importorskip("cupy")
    from cupyx.scipy.fft import dct

    from pyheston_gpu.dct import dct2

    x = cp.linspace(0, 1, n, dtype=dtype)
    dtype_complex = np.complex64 if dtype == np.float32 else np.complex128
    x = x.astype(dtype_complex)

    # Cupy DCT
    coef_cp = dct(x, type=2, norm="forward")
    coef_cp[1:] *= 2

    # my version of dct
    coef_real, coef_imag = dct2(x, flag_shuffle=True)
    coef = coef_real + 1j * coef_imag

    assert_almost_equal(coef.get(), coef_cp.get())
