from numba import njit


@njit(
    # specialize for all combinations of float64 and complex128 inputs
    ["f8(f8[::1], f8)", "c16(c16[::1], c16)", "c16(f8[::1], c16)", "c16(c16[::1], f8)"],
    inline="always",
)
def polyeval(coeff, x):
    """Evaluate a polynomial via Horner's method optimized for Numba."""
    res = coeff[0]
    for i in range(1, len(coeff)):
        res = res * x + coeff[i]
    return res
