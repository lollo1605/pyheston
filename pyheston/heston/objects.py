"""
Heston surface object. Implement a caching technique

The base model is assumed to be as below. Note that we can assume mu=0 by switching to forward prices instead of spot
prices

   dx = (mu - v / 2) * dt + sqrt(v) * dW1
   dv = kappa * (theta - v) * dt + sigma * sqrt(v) * dW2
   dW1 * dW2 = rho * dt
"""

import warnings
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np
from scipy.optimize import root_scalar

from pyheston.blackscholes import bs_delta, bs_vol
from pyheston.heston.characteristic import scale, v0_bs
from pyheston.heston.distribution import _heston_cdf, _heston_pdf
from pyheston.heston.pricing import _heston_price


class HestonBase(ABC):
    """Base Heston surface"""

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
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
        alpha: float, default 0.0
            Damping parameter. Only used for pricing.
        mu: float, default 1.0
            Multiplier for scale parameter. Use to smoothen the integrand behavior.
        """

        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.params = np.array([kappa, theta, sigma, rho])
        self.v0 = v0
        self.alpha = float(alpha)
        self.mu = mu

        # cache functions. Cache is deleted when object is deleted
        self.v0_bs = lru_cache(128)(self._v0_bs)
        self.c = lru_cache(128)(self._c)

        # vectorize
        self.ppf = np.vectorize(self._ppf)
        self.price_from_delta = np.vectorize(self._price_from_delta)

    def _v0_bs(self, t, alpha):
        """
        Black-Scholes volatility for control method

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        alpha: float.
            Damping parameter.

        Returns
        -------
        v0b: float
            Black-Scholes volatility
        """
        return v0_bs(t, self.v0, self.params, alpha)

    def _c(self, t, alpha):
        """Scale parameter

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        alpha: float. Optional
            Damping parameter.

        Returns
        -------
        c: float
            Scale parameter
        """
        if self.mu > 1.0:
            warnings.warn(
                "Using scale multiplier > 1.0 may lead to inaccurate results."
            )

        return scale(t, self.v0, self.v0_bs(t, alpha), self.params, self.mu)

    @abstractmethod
    def _integral_pdf(self, t, log_fwds):
        """Calculate integral of Heston pdf formula"""
        pass

    @abstractmethod
    def _integral_cdf(self, t, log_fwds):
        """Calculate integral of Heston cdf formula"""
        pass

    @abstractmethod
    def _integral_price(self, t, log_fwdk):
        """Calculate integral of Heston pricing formula"""
        pass

    def log_fwdk(self, fwd, k):
        """Calculate log(fwd/k)"""
        return np.log(fwd / k)

    def pdf(
        self,
        t: float,
        log_s: float | np.ndarray,
        x0: float,
        r: float = 0.0,
    ) -> float | np.ndarray:
        """
        Calculate Heston pdf. Use log_s (log spot at expiry) as variable.

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        log_s: float | np.ndarray
            Log of Value of underlying at expiry.
        x0: float
            Current value of underlying.
        r: float
            Assumed interest rate. Default = 0.0.

        Returns
        -------
        pdf: float | np.ndarray
            Heston pdf.
        """

        fwd = x0 / np.exp(-r * t)
        log_fwds = np.log(fwd) - log_s

        # calculate difference between Heston pdf and BS pdf, using characteristic function
        pdf_diff = self._integral_pdf(t, log_fwds)

        # equivalent Black-Scholes volatility
        v0b = self.v0_bs(t, -1.0)

        pdf = _heston_pdf(log_fwds, t, v0b, pdf_diff)
        return pdf

    def cdf(
        self,
        t: float,
        log_s: float | np.ndarray,
        x0: float,
        r: float = 0.0,
    ) -> float | np.ndarray:
        """
        Calculate Heston cdf. Use log_s (log spot at expiry) as variable.

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        log_s: float | np.ndarray
            Log of Value of underlying at expiry.
        x0: float
            Current value of underlying.
        r: float
            Assumed interest rate. Default = 0.0.

        Returns
        -------
        cdf: float | np.ndarray
            Heston cdf.
        """

        fwd = x0 / np.exp(-r * t)
        log_fwds = np.log(fwd) - log_s

        # calculate difference between Heston cdf and BS cdf, using characteristic function
        cdf_diff = self._integral_cdf(t, log_fwds)

        # equivalent Black-Scholes volatility
        v0b = self.v0_bs(t, -1.0)

        cdf = _heston_cdf(log_fwds, t, v0b, cdf_diff)
        return cdf

    def _ppf(
        self,
        t: float,
        p: float,
        x0: float,
        r: float = 0.0,
    ) -> float:
        """
        Calculate Heston percent point function (inverse of cdf). Use log_s (log spot at expiry) as variable.

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        p: float
            Probability level.
        x0: float
            Current value of underlying.
        r: float
            Assumed interest rate. Default = 0.0.
        Returns
        -------
        log_s: float
            Value of underlying at expiry corresponding to probability level p.
        """

        # use root finding to get ppf
        log_s_root = root_scalar(
            lambda log_s: self.cdf(t, log_s, x0, r) - p,
            bracket=(-1000, 1000),  # very wide bracket
            method="brentq",
            maxiter=1000,
        ).root

        return log_s_root

    def price(
        self,
        t: float,
        k: float | np.ndarray,
        x0: float,
        r: float = 0.0,
        flag_call: bool = True,
        log_fwdk: float | np.ndarray | None = None,
    ) -> float | np.ndarray:
        """
        Calculate price of a Vanilla option.

        Heston Model is rewritten in terms of T-Forwards so that mu = 0.

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        k: float | np.ndarray
            Option strike.
        x0: float
            Current value of underlying.
        r: float
            Assumed interest rate. Default = 0.0.
        flag_call: bool, default = True
            True for call option False for put.
        log_fwdk: float | np.ndarray | None, default = None
            Precomputed log(fwd/k). If None it will be computed internally.

        Returns
        -------
        hs: float | np.ndarray
            Option price.
        """

        # forward price and discount factor
        disc = np.exp(-r * t)
        fwd = x0 / disc

        # calculate Heston integral
        if log_fwdk is None:
            log_fwdk = self.log_fwdk(fwd, k)

        int_heston = self._integral_price(t, log_fwdk)

        # equivalent Black-Scholes volatility
        v0b = self.v0_bs(t, self.alpha)

        # calculate heston price
        hs = _heston_price(
            k, fwd, log_fwdk, disc, t, v0b, int_heston, self.alpha, flag_call
        )

        return hs

    def greeks(
        self,
        t: float,
        k: float | np.ndarray,
        x0: float,
        r: float = 0.0,
        flag_call=True,
        log_fwdk: float | np.ndarray | None = None,
    ) -> tuple[
        float | np.ndarray, float | np.ndarray, float | np.ndarray, float | np.ndarray
    ]:
        """
        Calculate Option volatility

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        k: float | np.ndarray
            Option strike.
        x0: float
            Current value of underlying.
        r: float
            Assumed interest rate. Default = 0.0.
        flag_call: bool, default = True
            True for call option False for put.
        log_fwdk: float | np.ndarray | None, default = None
            Precomputed log(fwd/k). If None it will be computed internally.

        Returns
        -------
        hs: float | np.ndarray
            Option price.
        sigma: float | np.ndarray
            Equivalent BS volatility.
        delta: float | np.ndarray
            Equivalent BS delta.
        delta_k: float | np.ndarray
            Derivative of delta wrt strike.
        """

        # forward price and discount factor
        disc = np.exp(-r * t)
        fwd = x0 / disc
        if log_fwdk is None:
            log_fwdk = self.log_fwdk(fwd, k)

        # calculate log_fwdk and price
        hs = self.price(t, k, x0, r, flag_call)

        # calculate volatility. use put-call parity to get call price if put
        hs_call = hs - disc * (k - fwd) if not flag_call else hs
        sigma = bs_vol(k, fwd, log_fwdk, disc, t, hs_call)

        # calculate delta
        delta, delta_k = bs_delta(k, fwd, log_fwdk, disc, t, sigma, flag_call)

        return hs, sigma, delta, delta_k

    def _price_from_delta(
        self,
        t: float,
        delta: float,
        x0: float,
        r: float = 0.0,
        flag_call: bool = True,
    ) -> tuple[float, float]:
        """
        Calculate price of a Vanilla option for given delta. This is done via inverting the price function.

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        delta: float
            Option delta.
        x0: float
            Current value of underlying.
        r: float
            Assumed interest rate. Default = 0.0.
        flag_call: bool, default = True
            True for call option False for put.

        Returns
        -------
        k: float
            Strike corresponding to the delta
        hs: float
            Option price.
        """

        # TODO fix put delta caclulation
        # TODO handle cases where delta is on the boundary
        if flag_call and not (0.0 < delta < 1.0):
            raise ValueError("Delta for call option must be in (0, 1)")
        if not flag_call and not (-1.0 < delta < 0.0):
            raise ValueError("Delta for put option must be in (-1, 0)")

        # forward price and discount factor
        disc = np.exp(-r * t)
        fwd = x0 / disc
        log_fwd = np.log(fwd)

        # use newton raphson to find strike for given delta
        def func(log_k):
            k = np.exp(log_k)
            log_fwdk = log_fwd - log_k
            _, _, d, delta_k = self.greeks(t, k, x0, r, flag_call, log_fwdk)
            delta_logk = delta_k * k
            return d - delta, delta_logk

        logk = root_scalar(
            func, x0=np.log(fwd), fprime=True, method="newton", maxiter=1000
        ).root

        # calculate price for found strike
        k = np.exp(logk)
        log_fwdk = log_fwd - logk
        hs = self.price(t, k, x0, r, flag_call, log_fwdk)

        return k, hs
