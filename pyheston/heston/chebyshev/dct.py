from functools import lru_cache

import numpy as np
from numba import guvectorize, njit
from scipy.fft import dct as scipy_dct

try:
    from mkl_fft import fft
except ImportError:
    HAS_MKL = False
else:
    HAS_MKL = True


@lru_cache(128)
def _shuffle_index(n):
    """Shuffle entries for FFT"""
    x = np.arange(n, dtype=np.intp)
    sl_even = slice(0, None, 2)
    if n % 2:  # odd number
        sl_odd = slice(-2, None, -2)
    else:  # even number
        sl_odd = slice(None, None, -2)

    x = np.concatenate((x[sl_even], x[sl_odd]), dtype=np.intp)
    return x


@lru_cache(128)
def _tweak(n, N):
    """Tweak factors for computation of DCT/DST-II via FFT."""
    _range = np.arange(n)
    tw = np.exp(-1j * np.pi * _range / (2.0 * N)) / N
    return tw


@njit("(c16[:], c16[:])", cache=True)
def _postprocess_dct_1d(c_dct, tw):
    n = c_dct.size
    n_max = n // 2 + 1

    c_dct[0] = c_dct[0] * tw[0]

    for i in range(1, n_max):
        _twi = tw[i]
        amb = c_dct[i] - c_dct[n - i]
        apb = c_dct[i] + c_dct[n - i]

        c_dct[i] = complex(
            _twi.real * apb.real - _twi.imag * amb.imag,
            _twi.real * apb.imag + _twi.imag * amb.real,
        )
        c_dct[n - i] = complex(
            -_twi.real * amb.imag - _twi.imag * apb.real,
            _twi.real * amb.real - _twi.imag * apb.imag,
        )


@guvectorize(
    "(c16[:], c16[:])",
    "(n),(m)",
    nopython=True,
    cache=True,
)
def _postprocess_dct(c_dct, tw):
    """Postprocess FFT vectors along the last axis; output may alias the input."""
    _postprocess_dct_1d(c_dct, tw)


def dct(x, workers=None, axis=0):
    """
    Chebyshev coefficients along axis (default 0), using MKL when available.
    """
    assert x.ndim >= 1, "dct expects at least one dimension"
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[axis]

    if not HAS_MKL:
        # use scipy DCT-II
        coef = scipy_dct(x, type=2, axis=axis, norm="forward", workers=workers)
        coef.swapaxes(axis, -1)[..., 1:] *= 2.0
        return np.ascontiguousarray(coef)

    # Batched complex DCT-II via an N-point FFT (Makhoul).
    elif x.ndim == 1:
        # fast path for 1D input
        c_dct = fft(x[_shuffle_index(n)])
        _postprocess_dct_1d(c_dct, _tweak(n // 2 + 1, n))
        return c_dct

    else:
        # more general path for multi-dimensional input
        x = x.swapaxes(axis, -1)
        x_shuffl = np.take(x, _shuffle_index(n), axis=-1)
        c_dct = fft(x_shuffl, axis=-1)

        tw = _tweak(n // 2 + 1, n)
        _postprocess_dct(c_dct, tw)

        return np.ascontiguousarray(c_dct.swapaxes(-1, axis))
