# PyHeston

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
  (`HestonCosine` and variants), quadrature (`HestonQuadrature`), and uniform or
  adaptive Filon methods. Chebyshev also supports PDF/CDF evaluation and
  calibration with analytic parameter gradients.
- `pyheston/blackscholes/`: Black-Scholes pricing, implied volatility, and
  distribution utilities.
- `pyheston_gpu/`: CuPy/CUDA implementations of Chebyshev and quadrature pricing.
- `tests/` and `tools/`: tests, benchmarks, calibration examples, and plotting
  scripts.

## Installation and example

Python 3.12 or newer is required. The supplied Conda environment uses Python 3.13
and includes CPU and GPU dependencies:

```bash
git clone https://github.com/lollo1605/pyheston.git
cd pyheston
conda env create -f environment.yml
conda activate pyheston
```

The environment installs the package in editable mode. GPU execution requires a
compatible NVIDIA GPU and CUDA setup; the first GPU import compiles the kernels
with `nvcc`. The following example uses the CPU:

```python
from pyheston import HestonChebyshev

surface = HestonChebyshev(
    kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
)
call = surface.price(t=1.0, k=100.0, x0=100.0, r=0.03, flag_call=True)
print(call)
```

Here `x0` is spot, `k` is strike, `t` is maturity in years, and `v0` and `theta`
are variances. Increase `n` to check numerical convergence. Create a fresh surface
after changing parameters or resolution, since instances cache intermediate
results.

Run tests with `python -m pytest tests`. The full suite requires working CUDA.

## Collaboration

Suggestions, contributions, and research collaborations are welcome through
[issues](https://github.com/lollo1605/pyheston/issues) and pull requests.

