from functools import lru_cache

import cupy as cp
import numpy as np

from pyheston import HestonChebyshev
from pyheston_gpu.dct import dct2
from pyheston_gpu.kernels import (
    calc_in,
    h_cdf,
    h_dct_cdf,
    h_dct_pdf,
    h_dct_price,
    h_pdf,
    h_price,
    integral_chebyshev,
    map_y,
)


@lru_cache(128)
def map_y_cached(n, dtype=np.float64):
    """precalculate v and x. This only depends on n and dtype"""

    v = cp.empty(n, dtype=dtype)
    x = cp.empty(n, dtype=dtype)

    block_size = 256
    grid_size = (n + block_size - 1) // block_size

    # run kernel
    map_y(
        (grid_size,),
        (block_size,),
        (n, v, x),
        dtype=dtype,
    )

    return v, x


class HestonChebyshevGPU(HestonChebyshev):
    """GPU-accelerated Chebyshev Heston surface.

    Notes
    -----

    Computation uses CuPy/CUDA and requires a compatible GPU.
    Returned pricing and distribution values are copied back to NumPy arrays on the host.
    """

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
        n: int = 150,
        alpha: float = 0.0,
        mu: float = 0.5,
        dtype: type[np.float32] | type[np.float64] = np.float64,
    ):
        """
        Initialize a GPU-accelerated Chebyshev Heston surface.

        Parameters
        ----------
        kappa : float
            Mean-reversion speed of variance.
        theta : float
            Long-run variance.
        sigma : float
            Volatility of variance.
        rho : float
            Correlation between asset and variance Brownian motions.
        v0 : float
            Initial variance.
        n : int, default=150
            Number of Chebyshev points.
        alpha : float, default=0.0
            Damping parameter.
        mu : float, default=0.5
            Multiplier used to calculate scale.
        dtype : {numpy.float32, numpy.float64}, default=numpy.float64
            Floating-point precision used for GPU calculations.

        """
        self.dtype = dtype
        self.dtype_complex = np.complex64 if dtype == np.float32 else np.complex128
        super().__init__(kappa, theta, sigma, rho, v0, n, alpha, mu)

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, value):
        self._n = value
        self._v, self._x = map_y_cached(value, dtype=self.dtype)

    def _dct_coef(self, t, target, alpha):
        """DCT coefficients"""
        h_ = self.h(t, target, alpha, flag="dct")

        # dct transform
        c_real, c_imag = dct2(h_)

        return c_real, c_imag

    def _h(self, t, target, alpha, flag="dct"):
        """h function. Return numpy array and should be only used for comparison"""
        v0b = self.v0_bs(t, alpha)
        c = self.c(t, alpha)

        block_size = 256
        grid_size = (self.n + block_size - 1) // block_size

        # initialize output
        h_ = cp.empty(self.n, dtype=self.dtype_complex)

        # select kernel based on target
        if flag == "dct":
            h_kern = eval(f"h_dct_{target}")
        else:
            h_kern = eval(f"h_{target}")

        # run kernel
        h_kern(
            (grid_size,),
            (block_size,),
            (
                self.n,
                self._v,
                self._x,
                self.dtype(alpha),
                self.dtype(t),
                self.dtype(self.v0),
                self.dtype(v0b),
                self.dtype(self.kappa),
                self.dtype(self.theta),
                self.dtype(self.sigma),
                self.dtype(self.rho),
                self.dtype(c),
                h_,
            ),
            dtype=self.dtype,
        )

        return h_

    def _integral(self, t, log_fwdk, target="price"):
        """Common function for integration"""

        # alpha is -1.0 for cdf and pdf
        alpha = self.alpha if target == "price" else -1.0

        # scale log_fwdk
        log_fwdk_c = log_fwdk / self.c(t, alpha)

        # transfer to GPU. Make 1D vector if scalar
        flag_scalar = np.isscalar(log_fwdk_c)
        if flag_scalar:
            log_fwdk_c = cp.array([log_fwdk_c], dtype=self.dtype)
        else:
            log_fwdk_c = cp.array(log_fwdk_c, dtype=self.dtype)

        # get Chebyshev coefficients and I0
        cheb_coef_real, cheb_coef_imag = self.dct_coef(t, target, alpha)

        ################################################################################################################
        # setup gpu kernels
        block_size = 128
        items_per_thread = 4
        items_per_block = items_per_thread * block_size

        nk = len(log_fwdk_c)
        ndegree = (self.n + items_per_block - 1) // items_per_block

        ################################################################################################################
        # calc_in
        block_size_x = block_size
        block_size_y = 4
        grid_size_x = (nk + block_size_x - 1) // block_size_x
        grid_size_y = (ndegree + block_size_y - 1) // block_size_y

        in_ = cp.empty((nk, ndegree), dtype=self.dtype_complex)
        calc_in(
            (grid_size_x, grid_size_y),
            (block_size_x, block_size_y),
            (log_fwdk_c, nk, items_per_block, ndegree, in_),
            dtype=self.dtype,
        )

        ################################################################################################################
        # integral_chebyshev_compact
        block_size_x = 1
        block_size_y = block_size
        grid_size_x = nk
        grid_size_y = ndegree

        cheb_int = cp.zeros(nk, dtype=self.dtype)
        integral_chebyshev(
            (grid_size_x, grid_size_y),
            (block_size_x, block_size_y),
            (log_fwdk_c, cheb_coef_real, cheb_coef_imag, nk, self.n, in_, cheb_int),
            dtype=self.dtype,
        )

        ################################################################################################################
        # pass to CPU
        cheb_int = cheb_int.get()

        if flag_scalar:
            return cheb_int[0]
        else:
            return cheb_int
