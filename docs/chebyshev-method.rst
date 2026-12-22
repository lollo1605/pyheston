Chebyshev method: theory and results
====================================

This page summarizes the analysis in `The Chebyshev method for stochastic volatility models <https://arxiv.org/pdf/2612.29167>`_. It is an overview, not a substitute for the assumptions and proofs in the paper.

From Heston pricing to a Fourier transform
------------------------------------------

The method evaluates the half-range Fourier transform of a complex-valued, exponentially decaying function arising in Heston option pricing, after applying a Black-Scholes control variate. For a suitable function :math:`f`,

.. math::

   F(\omega)=\int_0^\infty e^{-i\omega x}f(x)\,dx.

A change of variables maps the positive half-line to :math:`[-1,1]`. Expanding the transformed function in Chebyshev polynomials, equivalently a cosine series, yields

.. math::

   F_N(\omega)=\sum_{n=0}^N a_n I_n(i\omega/c),

where :math:`c>0` is a scaling parameter, :math:`a_n` are cosine/Chebyshev coefficients, and :math:`I_n` are the transform weights defined in Section 3 of the paper. The coefficients are obtained from regularly spaced angular nodes using a DCT-II; the weights can be evaluated recursively.

Error control
-------------

Theorem 3.3 bounds the transform error by the :math:`L^1` approximation error of the transformed periodic function :math:`h`:

.. math::

   |F(\omega)-F_N(\omega)|\leq \pi\|h-h_N\|_{L^1(\mathbb T)},\qquad \omega\in\mathbb R.

This bound is **uniform in the Fourier frequency**. Under the stronger Wiener-algebra assumption :math:`h\in A(\mathbb T)`, Theorem 3.6 provides a refined bound involving :math:`|I_0(i\omega/c)|` and :math:`\|h-h_N\|_{A(\mathbb T)}`.

For the Heston pricing application, the paper establishes the required regularity and, **with damping parameter** :math:`\alpha=0`, derives a uniform **absolute** pricing-error bound across strikes (Section 3.2). This does not imply a uniform relative error, nor does it remove finite-precision effects.

Numerical evidence
------------------

The paper compares Chebyshev with COS, quadrature, and Filon methods. Its experiments illustrate the strike dependence of absolute error, convergence with the number of characteristic-function evaluations :math:`N`, and runtime trade-offs. 
Below we report representative plots from the paper using
the following parameters:


.. list-table:: Model parameters
   :header-rows: 1
   :align: center

   * - :math:`\kappa`
     - :math:`\theta`
     - :math:`\sigma`
     - :math:`\rho`
     - :math:`v_0`
     - :math:`T`
     - :math:`S_0`
     - :math:`r`
   * - 0.5
     - 0.04
     - 1.0
     - -0.9
     - 0.04
     - 10.0
     - 1.0
     - 0.0


.. figure:: _static/images/plot_error_t2_N1024.png
   :width: 90%
   :align: center
   :alt: Absolute pricing errors across strikes

   Absolute errors for an extremely wide strike range (N = 1024)

.. figure:: _static/images/plot_n_error_t2.png
   :width: 90%
   :align: center
   :alt: Absolute pricing errors vs number of evaluation points N

   Maximum absolute error versus number of evaluation points N. Maximum error is evaluated on the strike range corresponding to the 1% ( :math:`K_{min}=0.0057`) and 99% ( :math:`K_{max}=1.5017`) quantiles of the log-spot distribution.

Practical interpretation
------------------------

- **Reusable setup:** Chebyshev coefficients can be cached when pricing multiple strikes for fixed model parameters and maturity.
- **Accuracy:** Increase ``n`` and compare successive resolutions; the theoretical bound is not a guarantee of machine precision for every implementation or parameter set.
- **Scope:** The stated uniform strike-wise bound applies under the paper's assumptions and the specified :math:`\alpha=0` formulation.

For full derivations, algorithm details, and benchmark configurations, consult Sections 2-4 of the `paper <https://arxiv.org/pdf/2612.29167>`_.
