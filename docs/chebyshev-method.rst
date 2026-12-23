Chebyshev method: theory and results
====================================

The Chebyshev method is a new numerical method for pricing European options under the Heston model.
Its main advantage  is that it provides a uniform absoulte error bound across the entire strike range.
The method is highly efficient, both in terms of accuracy and computational cost.

More details can be found in the paper
`The Chebyshev method for stochastic volatility models
<https://arxiv.org/pdf/2612.29167>`_.


Numerical results
-----------------

The numerical experiments contained in the paper investigate two important properties:

- **Accuracy across strikes:** How pricing errors behave over a wide range of strikes, including extreme values.
- **Convergence and efficiency:** How the maximum absolute pricing error decreases with the number of characteristic-function evaluations, compared with alternative numerical methods.

The following figures reproduce representative results for the following Heston model paramters and pricing options.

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


Accuracy across strikes
~~~~~~~~~~~~~~~~~~~~~~~

Pricing errors on a wide range of strikes are computed for the Chebushev methods and alternative numerical methods.
Reference prices are computed using a highly accurate quadrature method.

The analysis shows that the Chebyshev method maintains a uniform absolute error across strikes.
Alternative methods exhibit larger errors at extreme strikes.


.. figure:: _static/images/plot_error_t2_N1024.png
   :width: 90%
   :align: center
   :alt: Absolute pricing errors across strikes

   Absolute pricing errors across strikes for :math:`N=1024`.


Convergence and efficiency
~~~~~~~~~~~~~~~~~~~~~~~~~~

The second experiment estimates the maximum pricing error as a function of the number of characteristic-function evaluations.

The maximum is computed over the strike interval corresponding to the 1% and 99% quantiles of the underlying spot distribution, with :math:`K_{\min}=0.0057` and :math:`K_{\max}=1.5017`.

.. figure:: _static/images/plot_n_error_t2.png
   :width: 90%
   :align: center
   :alt: Maximum absolute pricing error versus N

   Maximum absolute pricing error versus the number of characteristic-function evaluations :math:`N`.


How the method works
--------------------

The method evaluates the half-range Fourier transform of a complex-valued and exponentially decaying function arising in Heston option pricing:

.. math::

   F(\omega)=\int_0^\infty e^{-i\omega x}f(x)\,dx.

A change of variables maps the positive half-line to  :math:`[-1,1]`. 
The transformed function is then approximated via the formula:

.. math::

   F_N(\omega)=\sum_{n=0}^N a_n I_n(i\omega/c).

Here :math:`c>0` is a scaling parameter, :math:`a_n` are Chebyshev coefficients, and :math:`I_n` are transform weights.

The coefficients are computed efficiently using a DCT-II, while the transform weights can be evaluated recursively.
The DCT-II coefficients can be reused to price options at multiple strikes.


Theoretical error bounds
------------------------

A central theoretical result is that the Fourier-transform approximation admits an error bound independent of the Fourier frequency.
Theorem 3.3 in the paper establishes that

.. math::

   |F(\omega)-F_N(\omega)|
   \leq \pi\|h-h_N\|_{L^1(\mathbb T)},
   \qquad \omega\in\mathbb R.

Under the stronger assumption :math:`h\in A(\mathbb T)`, Theorem 3.6 provides a refined bound.

For option pricing under the Heston model, the paper establishes the required regularity and derives a uniform absolute pricing-error bound across strikes when the damping parameter is :math:`\alpha=0`.


Further reading
---------------

For complete derivations, theoretical assumptions, and detailed
numerical comparisons, see Sections 2–4 of the
`paper <https://arxiv.org/pdf/2612.29167>`_.
