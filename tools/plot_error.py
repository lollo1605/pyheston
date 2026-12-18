import matplotlib.pyplot as plt
import numpy as np
from data import TestCase

from pyheston import (
    HestonChebyshev,
    HestonCosine,
    HestonFilonAdaptive,
    HestonQuadrature,
)
from pyheston_gpu import HestonQuadratureGPU

# common setting

# extract testing set. If test number is changed the tol in filon_tol must be set accordingly
test = TestCase.get_test(2)

# store equivalent tol. Only works for test_n = 2
filon_tol = {
    32: 3162.2776601683804,
    64: 12.409377607517198,
    128: 0.06264335366568856,
    256: 0.0021918978592707374,
    512: 1.732884157299932e-05,
    1024: 2.1925140385560793e-07,
    2048: 1.6244014159246476e-09,
    4096: 1.4225782744103069e-11,
}
n = 1024
n_large = 1_000_000
tol = filon_tol[n]
cos_styles = {6: "-", 12: "--", 24: ":"}
cos_colors = {-1.0: "tab:red", 0.0: "tab:purple"}
flag_call = True

kwargs_surf = test.dict_surf
kwargs_price = test.dict_price
kwargs_price["flag_call"] = flag_call

########################################################################################################################
# create objects

# Reference prices calculated using Quadrature with n_large points
hsurf_exact = HestonQuadratureGPU(
    **kwargs_surf, alpha=0.0, n=n_large, method="chebyshev", mu=0.5
)

# Heston pricing methods
hsurf_filon = HestonFilonAdaptive(**kwargs_surf, alpha=0.0, tol=tol)
methods = {
    "Quadrature": (
        HestonQuadrature(**kwargs_surf, alpha=0.0, n=n, method="chebyshev", mu=0.5),
        "tab:green",
    ),
    "Filon": (hsurf_filon, "tab:brown"),
    "Chebyshev (μ=1)": (
        HestonChebyshev(**kwargs_surf, alpha=0.0, n=n, mu=1.0),
        "tab:blue",
    ),
    "Chebyshev (μ=0.5)": (
        HestonChebyshev(**kwargs_surf, alpha=0.0, n=n, mu=0.5),
        "tab:orange",
    ),
}
hsurf_cos = {
    (L, alpha): HestonCosine(**kwargs_surf, n=n, L=L, alpha=alpha)
    for L in cos_styles
    for alpha in cos_colors
}

# range of strikes
kk = test.x0 * np.exp(np.linspace(-30, 30, 700))
# kk = test.x0 * np.exp(np.linspace(0, 5, 700))
kwargs_price["k"] = kk

# Prices
price_exact = hsurf_exact.price(**kwargs_price)
prices = {
    label: (surface.price(**kwargs_price), color)
    for label, (surface, color) in methods.items()
}

# calculate COS prices
price_cos = {key: surface.price(**kwargs_price) for key, surface in hsurf_cos.items()}

# number of filon points
n_filon = len(hsurf_filon.integrand_price(kwargs_price["t"])[0])
print(f"Number of Filon points: {n_filon}")


def plot_methods(ax, series, reference=0):
    for label, (price, color) in series.items():
        ax.loglog(kk, np.abs(price - reference), label=label, color=color)


def plot_cos(ax, series, reference=0):
    for (L, alpha), price in series.items():
        ax.loglog(
            kk,
            np.abs(price - reference),
            label=f"COS (L={L}, α={alpha:g})",
            color=cos_colors[alpha],
            linestyle=cos_styles[L],
        )


########################################################################################################################
# plot absolute error or integration methods

_, (ax, ax_cos) = plt.subplots(2, 1, sharex=True, figsize=(16, 11))

plot_cos(ax_cos, price_cos, price_exact)
plot_methods(ax_cos, {"Chebyshev (μ=0.5)": prices["Chebyshev (μ=0.5)"]}, price_exact)
ax_cos.set_title("COS methods + Chebyshev (μ=0.5)")
ax_cos.set_ylabel("Absolute Error")
ax_cos.set_xlabel("k")

plot_methods(ax, prices, price_exact)
ax.set_title("Non-COS methods")
ax.set_ylabel("Absolute Error")
for axis in (ax_cos, ax):
    axis.grid(axis="y")
    axis.legend(loc="upper right")

plt.tight_layout()
plt.show()

########################################################################################################################
# plot prices

_, ax = plt.subplots(figsize=(16, 11))

plot_methods(
    ax, {label: item for label, item in prices.items() if label != "Chebyshev (μ=1)"}
)
plot_cos(ax, price_cos)
ax.loglog(kk, np.abs(price_exact), label="Reference", color="black")
ax.grid(axis="y")
ax.legend(loc="upper right")

plt.ylabel("Prices")
plt.xlabel("k")
plt.tight_layout()
plt.show()
