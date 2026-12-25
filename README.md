# PyHeston

Python implementations of European option-pricing methods under the Heston stochastic-volatility model: **Chebyshev**, COS, quadrature, and Filon.

The Chebyshev method is described in the paper [_The Chebyshev method for stochastic volatility models_](https://arxiv.org/pdf/2612.29167).

## Documentation

Documentation is available at [https://lollo1605.github.io/pyheston](https://lollo1605.github.io/pyheston).
Direct links to the main sections:

- [Installation and quick start](https://lollo1605.github.io/pyheston/installation.html)
- [Chebyshev method: theory and results](https://lollo1605.github.io/pyheston/chebyshev-method.html)
- [API reference](https://lollo1605.github.io/pyheston/api.html)

## Installation

Python 3.12 or newer is required. Install PyHeston directly from PyPI:

```bash
python -m pip install pyheston
```

You can install optional dependencies as follows

```bash
python -m pip install "pyheston[mkl]"      # Install mkl_fft for faster DCT-II on Intel CPUs
python -m pip install "pyheston[gpu]"      # Install cupy for GPU acceleration. Requires CUDA 12 and a compatible GPU.
python - m pip install "pyheston[mkl,gpu]" # Install both mkl_fft and cupy
```

To modify the source or contribute, clone the repository and install it in
editable mode with the development dependencies:

```bash
git clone https://github.com/lollo1605/pyheston.git
cd pyheston
python -m pip install -e .[dev]
python -m pytest tests  # Run tests to verify installation
```

## Quick start

The following example calculates a Heston call price:

```python
from pyheston import HestonChebyshev

surface = HestonChebyshev(
    kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
)
call = surface.price(t=1.0, k=100.0, x0=100.0, r=0.03, flag_call=True)
print(call)
```

## Contribution

Contributions and questions are welcome via [GitHub issues](https://github.com/lollo1605/pyheston/issues).
