"""
Calibration of Heston model.
"""

from functools import cached_property

import numpy as np
from numba import get_num_threads
from scipy.optimize import Bounds, least_squares
from scipy.optimize._optimize import MemoizeJac

from pyheston.blackscholes import bs_price_ufunc, bs_vol
from pyheston.heston.chebyshev.common import map_y
from pyheston.heston.chebyshev.pricing import heston_multi_ufunc


class CalibrationHeston:
    """Run calibration of (single) Heston model"""

    # floor for parameters
    eps = 1e-4

    def __init__(
        self,
        t,
        k,
        fwd,
        disc,
        vol_mkt,
        alpha=0.0,
        n=150,
        flag_linear_approx=True,
    ):
        self.t = t
        self.fwd = fwd
        self.k = k
        self.disc = disc
        self.vol_mkt = vol_mkt
        self.alpha = alpha
        self.n = n
        self.flag_linear_approx = flag_linear_approx

        # tranform t, fwd, disc to 2D arrays
        self.t_ = self.t[:, None]
        self.fwd_ = self.fwd[:, None]
        self.disc_ = self.disc[:, None]

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, value):
        self._n = value
        self._v, self._x = map_y(value)

    @property
    def k(self):
        return self._k

    @k.setter
    def k(self, value):

        nt = len(self.t)

        if np.isscalar(value):
            value = np.full((nt, 1), value, dtype=np.float64)

        elif value.ndim == 1:
            value = np.tile(value, (nt, 1))

        elif value.ndim != 2:
            raise ValueError(
                f"Invalid shape for strikes {value.shape}. Expected 1D or 2D array."
            )

        elif len(value) != nt:
            raise ValueError(
                f"Number of strikes {len(value)} does not match number of expiries {nt}"
            )

        self._k = value

        # initialize vector for heston calibration
        n, m = value.shape
        self.hs = np.empty((n, m), dtype=np.float64)
        self.hs_params = np.empty((n, m, 5), dtype=np.float64)

    @cached_property
    def log_fwdk(self):
        return np.log(self.fwd[:, None] / self.k)

    @cached_property
    def bs_price(self):
        return bs_price_ufunc(
            self.k, self.fwd_, self.log_fwdk, self.disc_, self.t_, self.vol_mkt, True
        )

    @cached_property
    def _x0(self):
        """Initial guess"""

        # Default Initialization
        # Approximate v0 via 2M volatility
        v2t = np.nanmean(self.vol_mkt**2, axis=1) * self.t
        v0_approx = np.interp(1 / 6, self.t, v2t) * 6
        theta_approx = np.nanmean(self.vol_mkt**2)

        _x0 = np.array([v0_approx, 1.0, theta_approx, 0.01, 0.0])
        return _x0

    def fit(self, x0=None):
        """Least square fitting of Heston model"""
        # upper and lower bounds
        l_bounds = np.array([self.eps, self.eps, self.eps, self.eps, -1 + self.eps])

        u_bounds = np.array([2, np.inf, 2, 5, 1 - self.eps])

        # functions that need to be minimized
        obj = MemoizeJac(self._obj)

        # fitting
        fit = least_squares(
            obj,
            x0=x0 if x0 is not None else self._x0,
            bounds=Bounds(l_bounds, u_bounds),
            jac=obj.derivative,
        )

        return fit.x, np.sum(fit.fun**2)

    def _price(self, x):
        """Calculate Heston Price given parameters. The function does not return anything but modifies object data"""

        # Heston pricing
        heston_multi_ufunc(
            self.k,
            self.fwd,
            self.log_fwdk,
            self.disc,
            self.t,
            x[0],
            x[1:],
            self._x,
            self._v,
            self.alpha,
            True,
            get_num_threads(),
            self.hs,
            self.hs_params,
        )

    def _obj(self, x):
        """
        Objective function that needs to be minimized for the calibration.

        If flag_linear_approx is True, least squares are calculated from the price difference, normalized by the vega
        """

        # calculate Heston prices
        self._price(x)

        if self.flag_linear_approx:
            price_mkt, vega, _ = self.bs_price

            # residuals
            f_resid = ((self.hs - price_mkt) / vega).flatten()

        else:
            # calculate volatilities
            vol_hs = bs_vol(
                self.k, self.fwd_, self.log_fwdk, self.disc_, self.t_, self.hs
            )

            # calculate Heston vega.
            _, vega, _ = bs_price_ufunc(
                self.k, self.fwd_, self.log_fwdk, self.disc_, self.t_, vol_hs, True
            )

            # residuals
            f_resid = (vol_hs - self.vol_mkt).flatten()

        # gradient
        grad_f_resid = self.hs_params / vega[:, :, None]
        grad_f_resid = grad_f_resid.reshape(-1, grad_f_resid.shape[-1])

        return f_resid, grad_f_resid
