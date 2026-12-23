from functools import lru_cache

import cupy as cp
import numpy as np

from pyheston import HestonQuadrature
from pyheston.heston.quadrature.pricing import quadrature
from pyheston_gpu.kernels import (
    integral_quadrature,
    integrand_pdf_quadrature,
    integrand_cdf_quadrature,
    integrand_price_quadrature,
)


@lru_cache(128)
def quadrature_gpu(n, method, dtype):
    """Quadrature points and weights. Saved on GPU memory"""

    x_cpu, w_cpu = quadrature(n, method)
    x_gpu = cp.array(x_cpu, dtype=dtype)
    w_cpu = cp.array(w_cpu, dtype=dtype)
    return x_gpu, w_cpu


class HestonQuadratureGPU(HestonQuadrature):
    """GPU-accelerated quadrature Heston surface.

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
        method: str = "chebyshev",
        dtype: type[np.float32] | type[np.float64] = np.float64,
    ):
        """
        Initialize a GPU-accelerated quadrature Heston surface.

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
            Number of quadrature points.
        alpha : float, default=0.0
            Damping parameter.
        mu : float, default=0.5
            Multiplier used to calculate scale.
        method : {"legendre", "laguerre", "chebyshev"}, default="chebyshev"
            Quadrature rule used to approximate the integral.
        dtype : {numpy.float32, numpy.float64}, default=numpy.float64
            Floating-point precision used for GPU calculations.
        """
        self.dtype = dtype
        self.dtype_complex = np.complex64 if dtype == np.float32 else np.complex128
        super().__init__(kappa, theta, sigma, rho, v0, n, alpha, mu, method)

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, value):
        self._n = value
        self._x, self._w = quadrature_gpu(value, self.method, self.dtype)

    def _integrand(self, t, target, alpha):
        """Quadrature integrand. Weights are already applied"""

        v0b = self.v0_bs(t, alpha)
        c = self.c(t, alpha)

        block_size = 256
        grid_size = (self.n + block_size - 1) // block_size

        # initialize output
        out_real = cp.zeros(self.n, dtype=self.dtype)
        out_imag = cp.zeros(self.n, dtype=self.dtype)

        integrand_kern = eval(f"integrand_{target}_quadrature")

        # run kernel
        integrand_kern(
            (grid_size,),
            (block_size,),
            (
                self._x,
                self._w,
                self.n,
                self.dtype(alpha),
                self.dtype(t),
                self.dtype(self.v0),
                self.dtype(v0b),
                self.dtype(self.kappa),
                self.dtype(self.theta),
                self.dtype(self.sigma),
                self.dtype(self.rho),
                self.dtype(c),
                out_real,
                out_imag,
            ),
            dtype=self.dtype,
        )
        return out_real, out_imag

    def _integral(self, t, log_fwdk, target):
        """Calculate Heston integral."""
        alpha = self.alpha if target == "price" else -1.0
        # scale log_fwdk
        log_fwdk_c = log_fwdk / self.c(t, alpha)

        # transfer to GPU. Make 1D vector if scalar
        flag_scalar = np.isscalar(log_fwdk_c)
        if flag_scalar:
            log_fwdk_c = cp.array([log_fwdk_c], dtype=self.dtype)
        else:
            log_fwdk_c = cp.array(log_fwdk_c, dtype=self.dtype)

        # Each thread handles 4 items
        items_per_thread = 4
        block_size_y = 128
        items_per_block = items_per_thread * block_size_y
        grid_size_y = (self.n + items_per_block - 1) // items_per_block
        nk = len(log_fwdk_c)

        # initialize output. Make sure that all entries are 0
        quad_int = cp.zeros(nk, dtype=self.dtype)

        # calculate integral
        integrand_real, integrand_imag = self.integrand(t, target, alpha)
        integral_quadrature(
            (nk, grid_size_y),
            (1, block_size_y),
            (
                log_fwdk_c,
                integrand_real,
                integrand_imag,
                self._x,
                nk,
                self.n,
                quad_int,
            ),
            dtype=self.dtype,
        )

        # transfer to CPU
        quad_int = quad_int.get()

        if flag_scalar:
            return quad_int[0]
        else:
            return quad_int
