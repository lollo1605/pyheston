from pathlib import Path
from functools import cache

import cupy as cp
import numpy as np

# load the module
script_dir = Path(__file__).parent


@cache
def _get_module():
    cuda_dir = script_dir / "cuda"
    source = (cuda_dir / "kernels.cu").read_text()

    return cp.RawModule(
        code=source,
        backend="nvcc",
        options=(
            "--std=c++17",
            f"-I{cuda_dir}",
        ),
    )


########################################################################################################################
# Load CUDA kernels


def _load_kernel(name):
    """Load a kernel from the CUDA module."""

    def kernel(*args, dtype=np.float64, **kwargs):
        name_ = f"{name}_32" if dtype == np.float32 else f"{name}_64"
        return _get_module().get_function(name_)(*args, **kwargs)

    return kernel


# load kernels
h_pdf = _load_kernel("h_PDF")
h_dct_pdf = _load_kernel("h_dct_PDF")
h_cdf = _load_kernel("h_CDF")
h_dct_cdf = _load_kernel("h_dct_CDF")
h_price = _load_kernel("h_PRICE")
h_dct_price = _load_kernel("h_dct_PRICE")
map_y = _load_kernel("map_y")
postprocessing = _load_kernel("postprocessing")
loggamma_kernel = _load_kernel("loggamma_kernel")
calc_in = _load_kernel("calc_in")
integral_chebyshev = _load_kernel("integral_chebyshev")
integrand_pdf_quadrature = _load_kernel("integrand_quadrature_PDF")
integrand_cdf_quadrature = _load_kernel("integrand_quadrature_CDF")
integrand_price_quadrature = _load_kernel("integrand_quadrature_PRICE")
integral_quadrature = _load_kernel("integral_quadrature")
