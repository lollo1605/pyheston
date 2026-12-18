"""
Simple script to profile GPU functions in pyheston_gpu/chebyshev.py with ncu
"""

import os
import sys

import numpy as np

from pyheston_gpu import HestonChebyshevGPU, HestonQuadratureGPU

# Add repository root to Python path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

dtype = np.float32


def main():
    """
    Run the GPU functions we want to profile
    """
    print("Running GPU functions for profiling with ncu")

    # Parameters from the benchmark in chebyshev.py
    kappa = 0.254
    theta = 0.320
    sigma = 0.344
    rho = -0.557
    v0 = 0.826
    t = 0.0182
    x0 = 1.0
    k = np.exp(np.linspace(0, 2, 10000))
    n = 15000

    # Chebyshev GPU
    hs_cheb_gpu = HestonChebyshevGPU(kappa, theta, sigma, rho, v0, n=n, dtype=dtype)
    result_cheb = hs_cheb_gpu.price(t, k, x0, 0.0)
    print(result_cheb[:10])

    # Quadrature GPU
    hs_quad_gpu = HestonQuadratureGPU(kappa, theta, sigma, rho, v0, n=n, dtype=dtype)
    result_quad = hs_quad_gpu.price(t, k, x0, 0.0)
    print(result_quad[:10])

    print("GPU functions executed successfully")


if __name__ == "__main__":
    main()
