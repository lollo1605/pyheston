Project overview
================

PyHeston provides Python implementations of numerical methods for pricing European options under the Heston stochastic-volatility model. The main focus is the **Chebyshev method**, alongside COS, quadrature, and Filon implementations for comparison.

The Chebyshev method approximates a half-range Fourier transform using a cosine/Chebyshev expansion. Its coefficients can be computed from uniformly spaced samples using a DCT-II, then reused across strikes.

.. toctree::
   :maxdepth: 1

   installation
   chebyshev-method

For class signatures and available pricing, distribution, and calibration methods, see the :doc:`API reference <api>`.
