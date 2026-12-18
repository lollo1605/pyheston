import matplotlib.pyplot as plt
import numpy as np
from data import TestCase

from pyheston import HestonCosine, HestonCosineNOBS

# common setting
n = 817
L = 12.0
alpha = 0.0
flag_call = True

# extract testing set
test_n = 2
test = TestCase.get_test(test_n)

kwargs_surf = test.dict_surf
kwargs_price = test.dict_price
kwargs_price["flag_call"] = flag_call

########################################################################################################################
# create objects
hsurf_cos = HestonCosine(**kwargs_surf, n=n, L=L, alpha=alpha)
hsurf_cos_nobs = HestonCosineNOBS(**kwargs_surf, n=n, L=L, alpha=alpha)

print(
    f"Cosine                : {hsurf_cos.price(**kwargs_price)}\n"
    f"CosineNOBS            : {hsurf_cos_nobs.price(**kwargs_price)}\n"
)

# compute prices for fft grid
kwargs_price_fft = {k: kwargs_price[k] for k in ["t", "x0", "r", "flag_call"]}
k_fft, price_fft = hsurf_cos.price_fft(**kwargs_price_fft)
_, price_fft_nobs = hsurf_cos_nobs.price_fft(**kwargs_price_fft)

# control prices
kwargs_price["k"] = k_fft
price_control = hsurf_cos.price(**kwargs_price)

# plot comparison between Cosine methods
_, ax = plt.subplots(layout="tight", figsize=(12, 8))
ax.loglog(k_fft, np.abs(price_fft), label="Cosine FFT")
ax.loglog(k_fft, np.abs(price_fft_nobs), label="Cosine NOBS FFT")
ax.loglog(k_fft, np.abs(price_control), label="Control Price")
ax.grid(axis="y")
ax.legend()

plt.xlabel("k")
plt.show()
pass
