"""
Unit tests for DCT GPU calculations
"""

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.fft import dct
from numpy.testing import assert_almost_equal

from pyheston_gpu.dct import dct2


@pytest.mark.parametrize(
    "n,dtype", [(i, dtype) for i in range(3, 7) for dtype in [np.float32, np.float64]]
)
def test_price(n, dtype):
    """Test accuracy of Heston price against precalculated value. The value was confirmed via a comparison with
    a Montecarlo approximation"""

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
