"""
=====================================================
:mod:`pyheston_gpu`
=====================================================

.. currentmodule:: pyheston_gpu

GPU-accelerated API for Heston option pricing.

.. autosummary::
   :toctree: _autosummary
   :recursive:

    HestonChebyshevGPU
    HestonQuadratureGPU

"""

import warnings

try:
    import cupy
except ModuleNotFoundError as exc:
    if exc.name != "cupy":
        raise
    from pyheston import HestonChebyshev as HestonChebyshevGPU
    from pyheston import HestonQuadrature as HestonQuadratureGPU

    warnings.warn(
        "CuPy is not installed; GPU classes use their CPU counterparts. "
        "GPU-specific options such as dtype are unavailable.",
        RuntimeWarning,
        stacklevel=2,
    )
else:
    from pyheston_gpu.chebyshev import HestonChebyshevGPU
    from pyheston_gpu.quadrature import HestonQuadratureGPU
