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

The paper compares Chebyshev with COS, quadrature, and Filon methods. Its experiments illustrate the strike dependence of absolute error, convergence with the number of characteristic-function evaluations :math:`N`, and runtime trade-offs. The results depend on the parameter configuration: no method dominates in every case.

.. admonition:: Figure placeholder: paper Figure 2

   Absolute pricing errors over an extremely wide strike range (test ID 2, N = 1,024). Insert the figure here. Source: Figure 2 of the accompanying paper.

.. admonition:: Figure placeholder: paper Figure 3

   Maximum absolute pricing error versus number of evaluation points N (test ID 2). Insert the figure here. Source: Figure 3 of the accompanying paper.

Practical interpretation
------------------------

- **Reusable setup:** Chebyshev coefficients can be cached when pricing multiple strikes for fixed model parameters and maturity.
- **Accuracy:** Increase ``n`` and compare successive resolutions; the theoretical bound is not a guarantee of machine precision for every implementation or parameter set.
- **Scope:** The stated uniform strike-wise bound applies under the paper's assumptions and the specified :math:`\alpha=0` formulation.

For full derivations, algorithm details, and benchmark configurations, consult Sections 2-4 of the `paper <https://arxiv.org/pdf/2612.29167>`_.
