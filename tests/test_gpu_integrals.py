"""Check GPU integral reductions with unpadded input arrays."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from pyheston_gpu.kernels import calc_in, integral_chebyshev, integral_quadrature


def device_array(values):
    memory = cp.cuda.Memory(values.nbytes)
    array = cp.ndarray(
        values.shape, dtype=values.dtype, memptr=cp.cuda.MemoryPointer(memory, 0)
    )
    array.set(values)
    return array


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [3, 150, 513])
@pytest.mark.parametrize("method", ["chebyshev", "quadrature"])
def test_integral_unpadded_inputs(dtype, n, method):
    levels = np.array([-0.7, 0.0, 0.2], dtype=dtype)
    real = np.exp(-0.01 * np.arange(n)).astype(dtype)
    imag = (0.2 * real).astype(dtype)
    nodes = np.linspace(0.001, 4.0, n, dtype=dtype)
    inputs = [device_array(values) for values in (levels, real, imag, nodes)]
    output = device_array(np.zeros(len(levels), dtype=dtype))
    blocks = (n + 511) // 512

    if method == "quadrature":
        integral_quadrature(
            (len(levels), blocks),
            (1, 128),
            (*inputs, len(levels), n, output),
            dtype=dtype,
        )
        phase = levels.astype(np.float64)[:, None] * nodes.astype(np.float64)
        expected = (np.cos(phase) * real - np.sin(phase) * imag).sum(axis=1)
    else:
        moments = cp.empty(
            (len(levels), blocks),
            dtype=np.complex64 if dtype == np.float32 else np.complex128,
        )
        calc_in(
            (1, (blocks + 3) // 4),
            (128, 4),
            (inputs[0], len(levels), 512, blocks, moments),
            dtype=dtype,
        )
        integral_chebyshev(
            (len(levels), blocks),
            (1, 128),
            (*inputs[:3], len(levels), n, moments, output),
            dtype=dtype,
        )
        moments_cpu = moments.get()
        expected = np.zeros(len(levels))
        for idx, level in enumerate(levels.astype(np.float64)):
            for block in range(blocks):
                start, end = block * 512, min((block + 1) * 512, n)
                degrees = np.arange(start + 1, end, dtype=np.float64)
                c = (1.0 - 2.0 * degrees) / (degrees * degrees + level * level)
                factors = np.concatenate(([1.0 + 0j], 1.0 + c * (degrees + 1j * level)))
                coefficients = real[start:end] + 1j * imag[start:end]
                expected[idx] += (
                    np.sum(np.cumprod(factors) * coefficients) * moments_cpu[idx, block]
                ).real

    tolerance = 3e-5 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(output.get(), expected, rtol=tolerance, atol=tolerance)
