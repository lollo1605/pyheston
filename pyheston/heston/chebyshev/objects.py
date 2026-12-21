from functools import lru_cache

import numpy as np

from pyheston.heston.chebyshev.calibration import CalibrationHeston
from pyheston.heston.chebyshev.common import heston_integral_chebyshev, map_y
from pyheston.heston.chebyshev.dct import dct
from pyheston.heston.chebyshev.distribution import _h_cdf, _h_pdf
from pyheston.heston.chebyshev.pricing import _h_price
from pyheston.heston.objects import HestonBase


class HestonChebyshev(HestonBase):
    """Heston surface using Chebyshev method.

    The method supports price, PDF, CDF, and single-surface calibration.
    """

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
        Initialize a Chebyshev-based Heston surface.

        Parameters
        ----------
        kappa : float
            Mean-reversion speed of variance.
        theta : float
            Long-run variance.
        sigma : float
            Volatility of variance.
        rho : float
            Correlation between asset and variance Brownian motions.
        v0 : float
            Initial variance.
        n : int, default=150
            Number of Chebyshev points.
        alpha : float, default=0.0
            Damping parameter.
        mu : float, default=1.0
            Multiplier used to calculate scale.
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
        Calibrate a Heston model to a grid of market implied volatilities.

        Parameters
        ----------
        t : ndarray, shape (n_expiries,)
            Expiries in years.
        k : float or ndarray
            Strike or strikes. A scalar is broadcast to all expiries; an array
            may have shape ``(n_strikes,)`` (shared across expiries) or
            ``(n_expiries, n_strikes)`` (one row per expiry).
        x0 : float
            Current spot price.
        vol_mkt : ndarray, shape (n_expiries, n_strikes)
            Market implied volatilities.
        r : float, default=0.0
            Discount rate.
        alpha : float, default=0.0
            Damping parameter.
        n : int, default=150
            Number of Chebyshev points.
        flag_linear_approx : bool, default=True
            If True, fit price residuals scaled by Black-Scholes vega;
            otherwise, fit implied-volatility residuals.

        Returns
        -------
        hsurf : HestonChebyshev
            Calibrated Heston surface.
        ls : float
            Sum of squared calibration residuals.

        Examples
        --------
        Fit to a volatility grid with one strike array shared across expiries:

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> expiries = np.array([0.5, 1.0])
        >>> strikes = np.array([90.0, 100.0, 110.0])
        >>> market_vols = np.array([[0.23, 0.20, 0.19],
        ...                         [0.22, 0.20, 0.21]])
        >>> surface, residual = HestonChebyshev.fit_single(
        ...     t=expiries, k=strikes, x0=100.0, vol_mkt=market_vols, r=0.03
        ... )
        >>> fitted_vols = np.vstack(
        ...     [surface.greeks(t_i, strikes, 100.0, r=0.03)[1] for t_i in expiries]
        ... )
        >>> fitted_vols.shape
        (2, 3)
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

        # build surface.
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
