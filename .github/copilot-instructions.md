# Copilot Instructions

## Project Overview

PyHeston provides Python tools for pricing European options under the Heston stochastic volatility model.
PyHeston main goal is to develop the Chebyshev method (see <https://arxiv.org/pdf/2612.29167>).
The library also implements COS, quadrature, and Filon methods for comparison.

The package requires Python >= 3.12.

## Commands

```bash
# Install (editable) with dev tools (black, pytest)
pip install -e ".[dev]"

# Run all tests
python -m pytest tests

# Run a single test file / single test
python -m pytest tests/test_dct.py
python -m pytest tests/test_dct.py::test_name

# Format code
black .

# Build docs (Sphinx)
python -m sphinx -b html -d docs/_build/doctrees docs docs/_build/html
```

Optional extras:

- `[mkl]` (Intel CPU only, faster DCT-II via mkl_fft)
- `[gpu]` (cupy-cuda12x)
- `[tools]` (matplotlib/pandas/tqdm).

Example: `pip install -e ".[gpu,mkl]"`.
A conda alternative exists via `environment.yml` / `environment118.yml`.

## Architecture

Two parallel packages with mirrored class names:

- `pyheston/` — CPU implementation built on NumPy/SciPy/Numba.
  - `pyheston/heston/` — one subpackage per numerical method: `chebyshev/`, `cosine/`, `filon/`, `quadrature/`. `characteristic/` holds the Heston characteristic function variants (`characteristic.py`, `characteristic_legacy.py`, and gradient versions), which the method subpackages consume. `pricing.py`, `distribution.py`, `pricing_gradient.py` build on these.
  - `pyheston/special/` — special functions implemented with NumPy.
- `pyheston_gpu/` — CuPy port exposing the same API as `HestonChebyshevGPU` and `HestonQuadratureGPU`, with CUDA kernels in `pyheston_gpu/cuda/*.cu|cuh` (precompiled cubin cached in `gpu_cache/`). If CuPy is not installed, `pyheston_gpu` emits a RuntimeWarning and aliases the GPU classes to their CPU counterparts (so GPU-specific options like `dtype` are unavailable). The first GPU import compiles the kernels. GPU acceleration only pays off for large `N`.

Key design points to understand before changing code:

- `pyheston/heston/objects.py` defines the abstract `HestonBase` (Heston parameters plus shared behavior) and the common `price`/`price_from_delta` API; each method subpackage subclasses it and supplies the integration method. Subclasses cache intermediate results (e.g. `lru_cache` on bound helpers), so create a fresh surface instance after changing model parameters.
- The model works in forward/log-price space: use forward prices and set the Heston drift `mu=0`.
- `tools/` holds research scripts (benchmarks, calibration, profiling) that import from both packages and use `tools/data/test_cases.csv`. They are not part of the library API.

## Conventions

- Test helpers: `tests/common_heston.py` provides a `HestonParams` dataclass and the `p` pytest fixture; `tests/common.py` holds the legacy reference implementation. New tests should reuse these.
- GPU tests must guard on CuPy availability, e.g. `cp = pytest.importorskip("cupy")` (see `tests/test_gpu_integrals.py`).
- Tests typically parametrize over both CPU and GPU classes with matching kwargs, so keep CPU/GPU signatures in sync when changing either package.
- Docstrings follow NumPy style (Sphinx autosummary/napoleon in `docs/`); document public classes and methods accordingly.
- Formatting is enforced with `black` only; there are no other linters configured.

