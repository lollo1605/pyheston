Installation and quick start
============================

Requirements
------------

Python **3.12 or newer**. For a minimal CPU installation from the source repository:

.. code-block:: bash

   git clone https://github.com/lollo1605/pyheston.git
   cd pyheston
   pip install -e .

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

Optional dependencies
---------------------

Install from the repository checkout:

- Tests and development: ``pip install -e ".[dev]"``. Run ``python -m pytest tests``.
- Documentation: ``pip install -e ".[docs]"``.
- MKL DCT acceleration: ``pip install -e ".[mkl]"``. Requires an Intel CPU.
- CUDA GPU: ``pip install -e ".[gpu]"``. Requires CUDA 12 CuPy, CUDA toolkit, ``nvcc``, a compatible compiler and GPU.
- Research utilities: ``pip install -e ".[tools]"``.

Extras can be combined, e.g. ``pip install -e ".[gpu,mkl]"``. GPU acceleration is primarily useful for larger characteristic-function evaluation counts; CPU execution may be faster for smaller workloads.

Alternatively, use ``conda env create -f environment.yml`` and ``conda activate pyheston``. The repository also provides ``environment118.yml`` for older CUDA/GCC configurations.

Without CuPy, ``pyheston_gpu`` falls back to CPU classes with a warning; GPU-only options such as ``dtype`` are not supported in that case.

See the :doc:`API reference <api>` for additional pricing methods and interfaces.
