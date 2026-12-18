# PyHeston

<!--toc:start-->

- [PyHeston](#pyheston)
  - [Main result](#main-result)
  - [Implemented methods](#implemented-methods)
  - [Installation](#installation)
    - [Conda environments](#conda-environments)
  - [Running](#running)
  - [Collaboration](#collaboration)

<!--toc:end-->

Python tools for European option pricing under the **Heston stochastic volatility
model**, featuring the **Chebyshev method**, alongside COS, quadrature, and Filon
methods.

Paper: [The Chebyshev method for stochastic volatility models](https://arxiv.org/pdf/2612.29167).

## Main result

The Chebyshev method evaluates the half-range Fourier integral used in Heston
pricing. Under the paper's regularity assumptions and with `alpha=0`, **absolute
pricing errors are uniformly bounded across strikes**, including extreme in- and
out-of-the-money options.

The paper also derives a Heston characteristic-function formulation that remains
stable as volatility of variance tends to zero.

## Implemented methods

- `pyheston/heston/`: Heston pricing via Chebyshev (`HestonChebyshev`), COS
  (`HestonCosine`), quadrature (`HestonQuadrature`), and Filon (`HestonFilon`).
  Chebyshev also supports PDF/CDF evaluation and calibration with analytic
  parameter gradients.
- `pyheston/blackscholes/`: Black-Scholes pricing, implied volatility, and
  distribution utilities.
- `pyheston_gpu/`: CuPy/CUDA implementations of Chebyshev and quadrature pricing.
- `tests/` and `tools/`: tests, benchmarks, calibration examples, and plotting
  scripts.

## Installation

Python 3.12 or newer is required. For a minimal CPU installation:

```bash
git clone https://github.com/lollo1605/pyheston.git
cd pyheston
pip install -e .
```

Optional dependencies can be installed from the checkout:

- Development and tests: `pip install -e ".[dev]"`.
- MKL acceleration: `pip install -e ".[mkl]"` (SciPy supplies the DCT by default).
- GPU support: `pip install -e ".[gpu]"` (CuPy for CUDA 12). This option requires
  a working CUDA installation and a compatible GPU. The option is only useful for
  very large option batches or for large values of `N` (number of
  characteristic-function evaluation).
  For smaller problems, the CPU implementation is faster.
- Research tools: `pip install -e ".[tools]"`.

Combine options by separating them with commas, for example:

```bash
pip install -e ".[gpu,mkl]"
```

### Conda environments

Alternatively, create a Conda environment from `environment.yml` or
`environment118.yml` (for older CUDA/GCC setups).
This includes all optional dependencies and development tools:

```bash
conda env create -f environment.yml
conda activate pyheston
```

## Running

The following example calculates a Heston call price:

```python
from pyheston import HestonChebyshev

surface = HestonChebyshev(
    kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
)
call = surface.price(t=1.0, k=100.0, x0=100.0, r=0.03, flag_call=True)
print(call)
```

Increase `n` to check numerical convergence.
Create a fresh surface after changing parameters or resolution, since instances
cache intermediate results.

When running on GPU, the first import compiles the kernels.
Without CuPy, importing `pyheston_gpu` warns and aliases its classes to the CPU
versions (GPU-only arguments such as `dtype` are not supported).

Run tests with `python -m pytest tests`.

## Collaboration

Suggestions, contributions, and research collaborations are welcome through
[issues](https://github.com/lollo1605/pyheston/issues) and pull requests.
