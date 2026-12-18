import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from pyheston.heston.chebyshev.objects import HestonChebyshev

# Example market data
x0 = 100  # Underlying price
r = 0.05  # Risk-free rate

k = np.array([70, 80, 90, 100, 110, 120, 130])  # Strikes
t = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0])  # Maturities in years

# Market implied volatilities for different maturities and strikes
vol_mkt = np.array(
    [
        [0.31, 0.28, 0.25, 0.22, 0.20, 0.19, 0.18],  # 0.25Y
        [0.30, 0.27, 0.24, 0.21, 0.19, 0.18, 0.17],  # 0.5Y
        [0.29, 0.26, 0.23, 0.20, 0.18, 0.17, 0.16],  # 1.0Y
        [0.28, 0.25, 0.22, 0.19, 0.17, 0.16, 0.15],  # 1.5Y
        [0.27, 0.24, 0.21, 0.18, 0.16, 0.15, 0.14],  # 2.0Y
        [0.26, 0.23, 0.20, 0.17, 0.15, 0.14, 0.13],  # 3.0Y
    ]
)

########################################################################################################################
# Calibrate Heston model parameters
hsurf, ls = HestonChebyshev.fit_single(t, k, x0, vol_mkt, r=r)

########################################################################################################################
# Plotting the Volatility Surface

# Create grid for surface
strike_grid = np.linspace(k.min(), k.max(), 50)
maturity_grid = np.linspace(t.min(), t.max(), 50)
S, T = np.meshgrid(strike_grid, maturity_grid)

# Flatten input data for interpolation
points = np.array([(kk, tt) for tt in t for kk in k])
vols = vol_mkt.flatten()

# Interpolate implied volatilities
vol_surface = griddata(points, vols, (S, T), method="cubic")

# Heston model surface
heston_surface = np.vstack(
    [hsurf.greeks(tt, strike_grid, x0, r)[1] for tt in maturity_grid]
)

# Plot volatility surface
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(
    S,
    T,
    vol_surface,
    cmap="viridis",
    alpha=0.5,
    edgecolor="none",
    label="Market Volatility",
)
ax.plot_surface(
    S,
    T,
    heston_surface,
    cmap="autumn",
    edgecolor="none",
    label="Heston Model Volatility",
)
ax.set_xlabel("Strike")
ax.set_ylabel("Maturity (Years)")
ax.set_zlabel("Implied Volatility")
ax.set_title("Equity Volatility Surface")
ax.legend()
plt.tight_layout()
plt.show()
