Installation and quick start
============================

Installation
------------

Python **3.12 or newer**. Install PyHeston directly from PyPI:

.. code-block:: bash

   python -m pip install pyheston

For optional acceleration, install PyHeston with one or both extras:

- **MKL:** ``python -m pip install "pyheston[mkl]"`` for DCT-II acceleration
  on Intel CPUs.
- **GPU:** ``python -m pip install "pyheston[gpu]"`` for GPU acceleration
  with CuPy. Requires a compatible NVIDIA GPU and a CUDA 12 environment.
  GPU acceleration is most useful when many characteristic-function
  evaluations are needed. For smaller workloads, the CPU may be faster.

To install both, use ``python -m pip install "pyheston[mkl,gpu]"``.

.. note::

   | **Without MKL:** PyHeston uses SciPy's DCT-II implementation.
   | **Without CuPy:** ``pyheston_gpu`` falls back to CPU classes with a
     warning. GPU-only options such as ``dtype`` are unavailable.


Price a European call
---------------------

.. code-block:: python

   from pyheston import HestonChebyshev

   surface = HestonChebyshev(
       kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
   )
   call = surface.price(t=1.0, k=100.0, x0=100.0, r=0.03, flag_call=True)
   print(call)

Here ``t`` is maturity, ``k`` is strike, ``x0`` is the initial underlying price, and ``r`` is the risk-free rate. The Heston parameters are mean-reversion speed ``kappa``, long-run variance ``theta``, volatility of variance ``sigma``, correlation ``rho``, and initial variance ``v0``.

Increase ``n`` to check numerical convergence. Create a new surface when changing model parameters or resolution, since instances cache intermediate results.

See the :doc:`API reference <api>` for additional pricing methods and interfaces.

Development setup
-----------------

To modify the source or contribute, clone the repository and install it in
editable mode with the development dependencies:

.. code-block:: bash

   git clone https://github.com/lollo1605/pyheston.git
   cd pyheston
   python -m pip install -e ".[dev]"
   python -m pytest tests  # Run tests to verify the installation

Use ``python -m pip install -e ".[docs]"`` to build the documentation or
``python -m pip install -e ".[tools]"`` for research utilities.

The ``mkl`` and ``gpu`` extras also work with editable installs. Combine
extras as needed, for example with
``python -m pip install -e ".[dev,tools,mkl,gpu]"``.

For a Conda setup, run ``conda env create -f environment.yml`` and
``conda activate pyheston`` from the repository root. The repository also
provides ``environment118.yml`` for older CUDA/GCC configurations.
