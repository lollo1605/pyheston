from functools import lru_cache

import cupy as cp
import numpy as np
from cupy.cuda import cufft

from pyheston_gpu.kernels import postprocessing


@lru_cache(128)
def _shuffle_index(n):
    """Shuffle entries for FFT"""
    x = np.arange(n)
    sl_even = slice(0, None, 2)
    if n % 2:  # odd number
        sl_odd = slice(-2, None, -2)
    else:  # even number
        sl_odd = slice(None, None, -2)

    x = np.concatenate((x[sl_even], x[sl_odd]))
    return x


@lru_cache(128)
def cufftplan(n, fft_type, batch):
    """Create a plan for FFT"""
    return cufft.Plan1d(n, fft_type, batch)


def _convert_fft_type(dtype, value_type):
    if value_type == "C2C" and dtype == np.complex64:
        return cufft.CUFFT_C2C
    elif value_type == "R2C" and dtype == np.float32:
        return cufft.CUFFT_R2C
    elif value_type == "C2C" and dtype == np.complex128:
        return cufft.CUFFT_Z2Z
    elif value_type == "R2C" and dtype == np.float64:
        return cufft.CUFFT_D2Z
    else:
        raise ValueError


def _fft(a, direction, value_type):
    """Simplified version of cupy.fft._fft"""
    n = a.size

    fft_type = _convert_fft_type(a.dtype, value_type)

    # Create plan for FFT. Or use a cached one
    plan = cufftplan(n, fft_type, 1)

    # run FFT
    out = plan.get_output_array(a)
    plan.fft(a, out, direction)
    return out


def dct2(x, flag_shuffle=False):
    """DCT. If flag_shuffle is False, the code assumes that inputs have been rearranged for FFT calculation"""
    n = len(x)
    dtype = x.dtype
    if dtype == np.complex64:
        dtype_real = np.float32
    elif dtype == np.complex128:
        dtype_real = np.float64
    else:
        raise ValueError("dtype must be complex64 or complex128")

    if flag_shuffle:
        # Rearrange entries for FFT calculation
        x = x[_shuffle_index(n)]

    # calculate FFT
    c_dct = _fft(a=x, direction=cufft.CUFFT_FORWARD, value_type="C2C")

    # postprocessing
    c_dct_real = cp.empty(n, dtype=dtype_real)
    c_dct_imag = cp.empty(n, dtype=dtype_real)
    block_size = 256
    postprocessing(
        ((n + block_size - 1) // block_size,),
        (block_size,),
        (c_dct, n // 2 + 1, n, c_dct_real, c_dct_imag),
        dtype=dtype_real,
    )

    return c_dct_real, c_dct_imag
