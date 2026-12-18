"""
Create a comparison of different COS method implementations for Heston model pricing.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyheston.heston import HestonChebyshev, HestonCosine, HestonCosineNOBS

file = Path(__file__)
tools_dir = file.parents[1]
output_dir = file.parents[3] / "paper" / "figures"

sys.path.append(tools_dir.as_posix())

from data import TestCase

# common setting
test_n = 2
n = 150
n_large = 1000000
L = 12.0
flag_call = True
output_file = output_dir / "cosine_method_comparison.png"

# extract testing set
test = TestCase.get_test(test_n)

kwargs_surf = test.dict_surf
kwargs_price = test.dict_price
kwargs_price["flag_call"] = flag_call


########################################################################################################################
# create objects

hsurf_exact = HestonChebyshev(**kwargs_surf, alpha=0.0, n=n_large)
hsurf_cos_bs_parity = HestonCosine(**kwargs_surf, n=n, L=L, alpha=-1.0)
hsurf_cos_parity = HestonCosineNOBS(**kwargs_surf, n=n, L=L, alpha=-1.0)
hsurf_cos_bs = HestonCosine(**kwargs_surf, n=n, L=L, alpha=0.0)
hsurf_cos = HestonCosineNOBS(**kwargs_surf, n=n, L=L, alpha=0.0)

print(
    f"Exact                           : {hsurf_exact.price(**kwargs_price)}\n"
    f"Cosine (BS control, C/P Parity) : {hsurf_cos_bs_parity.price(**kwargs_price)}\n"
    f"Cosine (C/P Parity)             : {hsurf_cos_parity.price(**kwargs_price)}\n"
    f"Cosine (BS control, Direct)     : {hsurf_cos_bs.price(**kwargs_price)}\n"
    f"Cosine (Direct)                 : {hsurf_cos.price(**kwargs_price)}\n"
)

########################################################################################################################
# plot absolute error or integration methods

# range of strikes
kk = test.x0 * np.exp(np.linspace(-50, 50, 1000))
log_kk = np.log(kk)
kwargs_price["k"] = kk

# Prices
price_exact = hsurf_exact.price(**kwargs_price)
price_cos_bs_parity = hsurf_cos_bs_parity.price(**kwargs_price)
price_cos_parity = hsurf_cos_parity.price(**kwargs_price)
price_cos_bs = hsurf_cos_bs.price(**kwargs_price)
price_cos = hsurf_cos.price(**kwargs_price)

fig, ax = plt.subplots(layout="tight", figsize=(16, 9))
ax.loglog(
    kk,
    np.abs(price_cos_bs_parity - price_exact),
    label=f"Cosine (BS control, C/P Parity, {n} points)",
)
ax.loglog(
    kk, np.abs(price_cos_parity - price_exact), label=f"Cosine (C/P Parity, {n} points)"
)
ax.loglog(
    kk,
    np.abs(price_cos_bs - price_exact),
    label=f"Cosine (BS control, Direct, {n} points)",
)
ax.loglog(kk, np.abs(price_cos - price_exact), label=f"Cosine (Direct, {n} points)")
ax.grid(axis="y")
ax.legend()
plt.xlabel("strike")
plt.ylabel("Absolute Error")
plt.tight_layout()
fig.savefig(output_file)
plt.show()

pass
