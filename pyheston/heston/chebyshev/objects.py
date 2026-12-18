from functools import lru_cache

import numpy as np

from pyheston.heston.chebyshev.calibration import CalibrationHeston
from pyheston.heston.chebyshev.common import heston_integral_chebyshev, map_y
from pyheston.heston.chebyshev.distribution import _h_cdf, _h_pdf
from pyheston.heston.chebyshev.pricing import _h_price
from pyheston.heston.objects import HestonBase

try:
    from pyheston.heston.chebyshev.dct import dct
except ModuleNotFoundError:
    # define using scipy

    from scipy.fft import dct as dct_sp

    def dct(x):
        """Equivalent to implementation in pyheston.heston.chebyshev.dct but slower"""
        c = dct_sp(x, type=2, norm="forward")
        c[1:] *= 2.0
        return c


class HestonChebyshev(HestonBase):
    """Chebyshev method"""

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
        n: int = 150,
        alpha: float = 0.0,
        mu: float = 1.0,
    ):
        """
        Initialize Heston Surface object.

        Parameters
        ----------
        kappa: float
            Kappa parameter.
        theta: float
            Theta parameter.
        sigma: float
            Sigma parameter.
        rho: float
            Rho parameter.
        v0: float
            Initial value of the variance.
        n: int, default = 150
            Number of Chebyshev points.
        alpha: float, default = 0.0
            Damping parameter.
        mu: float, default 1.0
            Multiplier for scale parameter. Use to smoothen the integrand behavior.
        """
        super().__init__(kappa, theta, sigma, rho, v0, alpha, mu)
        self.n = n

        # cache functions. Cache is deleted when object is deleted
        self.h = lru_cache(128)(self._h)
        self.dct_coef = lru_cache(128)(self._dct_coef)

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, value):
        self._n = value
        self._v, self._x = map_y(value)

    def _dct_coef(self, t, target, alpha):
        """Chebyshev coefficients. Use DCT to calculate coefficients"""
        h = self.h(t, target, alpha)

        # Use DCT for extra speed
        c = dct(h)
        return c

    def _h(self, t, target, alpha):
        """h function"""

        v0b = self.v0_bs(t, alpha)
        c = self.c(t, alpha)

        # integrand
        if target == "pdf":
            h = _h_pdf(self._x, t, self.v0, v0b, self.params, c, self._v)
        elif target == "cdf":
            h = _h_cdf(self._x, t, self.v0, v0b, self.params, c, self._v)
        elif target == "price":
            h = _h_price(self._x, alpha, t, self.v0, v0b, self.params, c, self._v)
        else:
            raise ValueError("Invalid target for _h function")

        return h

    def _integral(self, t, log_fwdk, target="price"):
        """Common function for integration"""

        # for cdf and pdf use alpha = -1.0
        alpha = self.alpha if target == "price" else -1.0

        coef = self.dct_coef(t, target, alpha)
        c = self.c(t, alpha)

        int_cheb = heston_integral_chebyshev(log_fwdk, c, coef)

        return int_cheb

    def _integral_pdf(self, t, log_fwdk):
        return self._integral(t, log_fwdk, target="pdf")

    def _integral_cdf(self, t, log_fwdk):
        return self._integral(t, log_fwdk, target="cdf")

    def _integral_price(self, t, log_fwdk):
        return self._integral(t, log_fwdk, target="price")

    @staticmethod
    def fit_single(
        t,
        k,
        x0,
        vol_mkt,
        r=0.0,
        alpha=0.0,
        n=150,
        flag_linear_approx=True,
    ):
        """
        Calibration of the Heston model for a currency pair ccy1 / ccy2.

        Parameters
        ----------
        t: (n,) ndarray
            Times to expiry.
        k: (n, m) ndarray
            Strikes for the calibration.
        x0: float
            Current value of underlying.
        vol_mkt: (n, m) ndarray
            Market volatilities for the calibration.
        r: float
            Assumed interest rate. Default = 0.0.
        alpha: float, default = 0.0
            Damping parameter.
        n: int, default = 150
            Number of Chebyshev points.
        flag_linear_approx: bool, default = True
            If True, use linear approximation for the calibration.

        Returns
        -------
        hsurf: HestonSurface
            Calibrated HestonSurface object
        ls: float
            Least squares value from fitting

        """

        disc = np.exp(-r * t)  # Discount factors
        fwd = x0 / disc  # Forward prices

        # fit parameters
        calib = CalibrationHeston(
            t,
            k,
            fwd,
            disc,
            vol_mkt,
            alpha,
            n,
            flag_linear_approx,
        )

        # run calibration
        x, ls = calib.fit()
        v0, kappa, theta, sigma, rho = x

        # build surface. Always for the direct pair
        hsurf = HestonChebyshev(
            kappa,
            theta,
            sigma,
            rho,
            v0,
            n=n,
            alpha=alpha,
        )

        return hsurf, ls
