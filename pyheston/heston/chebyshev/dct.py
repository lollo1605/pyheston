from functools import lru_cache

import numpy as np
from mkl_fft import fft
from numba import njit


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


@njit("void(c16[::1], c16[::1])", cache=True)
def _postprocess_dct(c_dct, tw):
    """Post-process the FFT result to get DCT-II. Postprocessing is done in-place."""

    n = c_dct.size
    n_max = n // 2 + 1

    c_dct[0] *= tw[0]

    for i in range(1, n_max):
        # input data
        _twi = tw[i]
        amb = c_dct[i] - c_dct[n - i]
        apb = c_dct[i] + c_dct[n - i]

        # process data in place
        c_dct[i] = complex(
            _twi.real * apb.real - _twi.imag * amb.imag,
            _twi.real * apb.imag + _twi.imag * amb.real,
        )
        c_dct[n - i] = complex(
            -_twi.real * amb.imag - _twi.imag * apb.real,
            _twi.real * amb.real - _twi.imag * apb.imag,
        )


def dct(x):
    """DCT implementation based on mkl_fft. Input is assumed complex"""
    n = x.size

    # Type 2 DCT is calculated using N FFT (Makhoul)
    x_shuffl = x[_shuffle_index(n)]

    # R2C FFT
    c_dct = fft(x_shuffl)

    # postprocessing
    tw = _tweak(n // 2 + 1, n)
    _postprocess_dct(c_dct, tw)

    return c_dct


if __name__ == "__main__":

    import scipy.fft
    import time

    # DCT sizes to test
    sizes = [2**3, 2**6, 2**8, 2**10, 2**12, 2**14, 2**16, 2**18, 2**20]

    # Number of repetitions for timing
    repeats = 1000

    # Print summary table
    print("\nSummary:")
    print(f"{'Size':>8} {'MKL DCT-II':>12} {'SciPy DCT-II':>14}")

    for N in sizes:
        x = np.random.randn(N) + 1j * np.random.randn(N)

        # Warmup MKL
        dct(x)
        t0 = time.time()
        for _ in range(repeats):
            c_dct_mkl = dct(x)
        dct_time = (time.time() - t0) / repeats

        # Warmup SciPy
        scipy.fft.dct(x, type=2, norm="forward")
        t0 = time.time()
        for _ in range(repeats):
            c_dct_sp = scipy.fft.dct(x, type=2, norm="forward")
            c_dct_sp[1:] *= 2.0
        scipy_dct_time = (time.time() - t0) / repeats

        print(f"{N:>8} {dct_time:>12.6f} {scipy_dct_time:>14.6f}")
