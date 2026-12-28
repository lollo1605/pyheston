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
    """Base class for Heston-model pricing and distribution surfaces.

    Subclasses provide the numerical integration method. Public
    methods accept scalar or array-valued strikes/log-prices where indicated.

    Warnings
    --------
    ``HestonBase`` is abstract and cannot be instantiated directly.
    Use a concrete subclass, such as :class:`~pyheston.HestonChebyshev`.

    """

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
        Initialize a Heston surface.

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
        alpha : float, default=0.0
            Damping parameter used for option pricing.
        mu : float, default=1.0
            Multiplier used to scale and smooth the integration variable.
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
        """Calculate log-moneyness from forward price and strike.

        Parameters
        ----------
        fwd : float or ndarray
            Forward price or prices.
        k : float or ndarray
            Strike or strikes.

        Returns
        -------
        log_fwdk : float or ndarray
            ``log(fwd / k)``.
        """
        return np.log(fwd / k)

    def pdf(
        self,
        t: float,
        log_s: float | np.ndarray,
        x0: float,
        r: float = 0.0,
    ) -> float | np.ndarray:
        """
        Evaluate the density of the log spot at expiry.

        Parameters
        ----------
        t : float
            Time to expiry, in years.
        log_s : float or ndarray
            Log spot price at expiry; density is with respect to this variable.
        x0 : float
            Current spot price.
        r : float, default=0.0
            Discount rate.

        Returns
        -------
        pdf : float or ndarray
            Probability density at ``log_s``.


        Examples
        --------
        Evaluate the log-spot density at three expiry spot levels.

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> surface = HestonChebyshev(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> log_spots = np.log([90.0, 100.0, 110.0])
        >>> pdfs = surface.pdf(t=1.0, log_s=log_spots, x0=100.0, r=0.03)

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
        Evaluate the cumulative distribution of the log spot at expiry.

        Parameters
        ----------
        t : float
            Time to expiry, in years.
        log_s : float or ndarray
            Log spot price at expiry.
        x0 : float
            Current spot price.
        r : float, default=0.0
            Discount rate.

        Returns
        -------
        cdf : float or ndarray
            Probability that the log spot at expiry is less than or equal to
            ``log_s``.

        Examples
        --------
        Compute the probability that the expiry spot is at or below each level.

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> surface = HestonChebyshev(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> log_spots = np.log([90.0, 100.0, 110.0])
        >>> cdfs = surface.cdf(
        ...     t=1.0, log_s=log_spots, x0=100.0, r=0.03
        ... )
        """

        fwd = x0 / np.exp(-r * t)
        log_fwds = np.log(fwd) - log_s

        # calculate difference between Heston cdf and BS cdf, using characteristic function
        cdf_diff = self._integral_cdf(t, log_fwds)

        # equivalent Black-Scholes volatility
        v0b = self.v0_bs(t, -1.0)

        cdf = _heston_cdf(log_fwds, t, v0b, cdf_diff)
        return cdf

    def ppf(
        self,
        t: float,
        p: float | np.ndarray,
        x0: float,
        r: float = 0.0,
    ) -> float | np.ndarray:
        """
        Calculate a log-spot quantile by inverting the CDF.

        Parameters
        ----------
        t : float
            Time to expiry, in years.
        p : float | np.ndarray
            Percentile, strictly between 0 and 1.
        x0 : float
            Current spot price.
        r : float, default=0.0
            Discount rate.

        Returns
        -------
        log_s : float
            Log spot price at expiry corresponding to probability level ``p``.

        Examples
        --------
        Compute the 5th, 50th, and 95th percentiles of the spot price at expiry.

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> surface = HestonChebyshev(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> p = np.array([0.05, 0.50, 0.95])
        >>> log_quantiles = surface.ppf(t=1.0, p=p, x0=100.0, r=0.03)
        >>> spot_quantiles = np.exp(log_quantiles)

        """
        return np.vectorize(self._ppf)(t, p, x0, r)

    def _ppf(
        self,
        t: float,
        p: float,
        x0: float,
        r: float = 0.0,
    ) -> float:
        """ppf for single percentile. Use root finding to get ppf."""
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
        Calculate the price of a European vanilla option.

        The model is expressed in terms of maturity forwards.

        Parameters
        ----------
        t : float
            Time to expiry, in years.
        k : float or ndarray
            Option strike or strikes.
        x0 : float
            Current spot price.
        r : float, default=0.0
            Discount rate.
        flag_call : bool, default=True
            If True, price a call; otherwise, price a put.
        log_fwdk : float or ndarray or None, default=None
            Precomputed ``log(fwd / k)``. If None, it is computed internally.

        Returns
        -------
        price : float or ndarray
            Discounted option price or prices.

        Examples
        --------
        Price one-year calls at three strikes.

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> surface = HestonChebyshev(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> strikes = np.array([90.0, 100.0, 110.0])
        >>> prices = surface.price(t=1.0, k=strikes, x0=100.0, r=0.03)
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
        Calculate price and Black-Scholes-equivalent Greeks.

        Parameters
        ----------
        t : float
            Time to expiry, in years.
        k : float or ndarray
            Option strike or strikes.
        x0 : float
            Current spot price.
        r : float, default=0.0
            Discount rate.
        flag_call : bool, default=True
            If True, calculate call Greeks; otherwise, calculate put Greeks.
        log_fwdk : float or ndarray or None, default=None
            Precomputed ``log(fwd / k)``. If None, it is computed internally.

        Returns
        -------
        price : float or ndarray
            Heston option price.
        sigma : float or ndarray
            Black-Scholes implied volatility corresponding to the price.
        delta : float or ndarray
            Black-Scholes undiscounted forward delta.
        delta_k : float or ndarray
            Derivative of ``delta`` with respect to strike.

        Examples
        --------
        Compute call prices, implied volatilities, forward deltas, and
        strike derivatives of delta at three strikes.

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> surface = HestonChebyshev(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> strikes = np.array([90.0, 100.0, 110.0])
        >>> prices, implied_vols, deltas, delta_k = surface.greeks(
        ...     t=1.0, k=strikes, x0=100.0, r=0.03
        ... )
        """

        # forward price and discount factor
        disc = np.exp(-r * t)
        fwd = x0 / disc

        # calculate log_fwdk and price
        if log_fwdk is None:
            log_fwdk = self.log_fwdk(fwd, k)
        hs = self.price(t, k, x0, r, flag_call, log_fwdk)

        # calculate volatility. use put-call parity to get call price if put
        hs_call = hs - disc * (k - fwd) if not flag_call else hs
        sigma = bs_vol(k, fwd, log_fwdk, disc, t, hs_call)

        # calculate delta
        delta, delta_k = bs_delta(k, fwd, log_fwdk, disc, t, sigma, flag_call)

        return hs, sigma, delta, delta_k

    def price_from_delta(
        self,
        t: float,
        delta: float | np.ndarray,
        x0: float,
        r: float = 0.0,
        flag_call: bool = True,
    ) -> tuple[float | np.ndarray, float]:
        """
        Find the strike and price corresponding to a target forward delta.

        Parameters
        ----------
        t : float
            Time to expiry, in years.
        delta : float | np.ndarray
            Target Black-Scholes forward delta. Must lie in ``(0, 1)`` for a
            call or ``(-1, 0)`` for a put.
        x0 : float
            Current spot price.
        r : float, default=0.0
            Discount rate.
        flag_call : bool, default=True
            If True, solve for a call; otherwise, solve for a put.

        Returns
        -------
        k : float | np.ndarray
            Strike corresponding to ``delta``.
        price : float | np.ndarray
            Option price at the returned strike.

        Examples
        --------
        Find the strikes and prices for one-year calls with undiscounted
        Black-Scholes forward deltas of 0.25, 0.50, and 0.75.

        >>> import numpy as np
        >>> from pyheston import HestonChebyshev
        >>> surface = HestonChebyshev(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> deltas = np.array([0.25, 0.50, 0.75])
        >>> strikes, prices = surface.price_from_delta(
        ...     t=1.0, delta=deltas, x0=100.0, r=0.03, flag_call=True
        ... )
        """

        return np.vectorize(self._price_from_delta)(t, delta, x0, r, flag_call)

    def _price_from_delta(
        self,
        t: float,
        delta: float,
        x0: float,
        r: float = 0.0,
        flag_call: bool = True,
    ) -> tuple[float, float]:
        """
        `price_from_delta` from single delta. Use root finding to get strike for given delta.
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
