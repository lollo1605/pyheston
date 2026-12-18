import cProfile
import pstats
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pyheston import *
from pyheston_gpu import *

file = Path(__file__)
tools_dir = file.parents[1]

sys.path.append(tools_dir.as_posix())

from data import TestCase

# specify models to run and test number
cases = range(7)
test_n = 2

########################################################################################################################

# number of iterations
n_iter = 5000

# model  setting
alpha = 0.0
n = 10  # 2**16
tol = 1e-8
method_quadrature = "chebyshev"
L = 12.0
dtype_gpu = np.float32

# extract testing set
test = TestCase.get_test(test_n)

kwargs_surf = test.dict_surf
kwargs_price = test.dict_price
kwargs_price["k"] = test.x0 * np.exp(np.linspace(0, 1, 10))


def _get_model(case):
    """Build model"""
    match case:
        case 0:
            return HestonChebyshev(**kwargs_surf, alpha=alpha, n=n)
        case 1:
            return HestonQuadrature(
                **kwargs_surf, alpha=alpha, n=n, method=method_quadrature
            )
        case 2:
            return HestonFilonAdaptive(**kwargs_surf, alpha=alpha, tol=tol)
        case 3:
            return HestonFilonUniform(**kwargs_surf, alpha=alpha, n=n)
        case 4:
            return HestonCosine(**kwargs_surf, n=n, L=L, alpha=alpha)
        case 5:
            return HestonChebyshevGPU(**kwargs_surf, alpha=alpha, n=n, dtype=dtype_gpu)
        case 6:
            return HestonQuadratureGPU(
                **kwargs_surf,
                alpha=alpha,
                n=n,
                method=method_quadrature,
                dtype=dtype_gpu,
            )
    return None


def _price(case):

    hsurf = _get_model(case)
    hsurf.price(**kwargs_price)


def _test(case, name):
    for _ in tqdm(range(n_iter), desc=f"Running {name}"):
        _price(case)


if __name__ == "__main__":
    for case in cases:

        name = {
            0: "Chebyshev",
            1: "Quadrature",
            2: "FilonAdaptive",
            3: "FilonUniform",
            4: "Cosine",
            5: "ChebyshevGPU",
            6: "QuadratureGPU",
        }[case]

        # run 1 time as preparation
        _price(case)

        pr = cProfile.Profile()
        pr.enable()
        _test(case, name)
        pr.disable()

        file_out = Path(__file__).parent.parent / f"output/profile_{name}.pstat"
        pr.dump_stats(str(file_out))

        pstats.Stats(pr).strip_dirs().sort_stats("time").print_stats(10)
