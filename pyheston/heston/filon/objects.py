from abc import abstractmethod
from functools import lru_cache

import numpy as np
from scipy.optimize import root_scalar

from pyheston.heston.filon.modsim import modsim
from pyheston.heston.filon.pricing import integrand_price, integrateFlinn
from pyheston.heston.objects import HestonBase


class HestonFilon(HestonBase):
    """Abstract base for Heston surfaces using Filon integration."""

    trunc_eps = 1e-8

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
        alpha: float = 0.0,
    ):
        """
        Initialize a Filon-based Heston surface.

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
            Damping parameter.
        """
        super().__init__(kappa, theta, sigma, rho, v0, alpha)

        # Cache functions. Cache is deleted when object is deleted
        self.truncation = lru_cache(128)(self._truncation)
        self.integrand_price = lru_cache(128)(self._integrand_price)

    @abstractmethod
    def _integrand_price(self, t: float):
        """Heston integrand"""
        pass

    def _truncation(self, t: float):
        """Find truncation domain"""

        # asymptotic behavior of characteristic function
        c = self.c(t, self.alpha)

        # solve -c * u - ln(u) = ln(eps). Done via taking the exponent
        f = lambda u: np.exp(-u * c) - u * self.trunc_eps
        fit = root_scalar(f, bracket=(0, 1 / self.trunc_eps))
        trunc = fit.root

        return trunc

    def _integral_pdf(self, t, log_fwdk):
        raise NotImplementedError("PDF integral not implemented in HestonFilon")

    def _integral_cdf(self, t, log_fwdk):
        raise NotImplementedError("CDF integral not implemented in HestonFilon")

    def _integral_price(self, t, log_fwdk):
        # evaluate integrand
        u, c, s, c_d, s_d = self.integrand_price(t)

        int_heston = integrateFlinn(u, c, s, c_d, s_d, -log_fwdk)

        return int_heston


class HestonFilonAdaptive(HestonFilon):
    """Filon integration with adaptively selected Newton-Cotes points."""

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
        tol: float = 1e-8,
        alpha=0,
    ):
        """
        Initialize an adaptively sampled Filon surface.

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
        tol : float, default=1e-8
            Error tolerance used by the adaptive integration algorithm.
        alpha : float, default=0.0
            Damping parameter.
        """
        super().__init__(kappa, theta, sigma, rho, v0, alpha)
        self.tol = tol

    def _integrand_price(self, t: float):
        """Integrand with Adaptive Newton-Cotes Algorithm."""

        # get truncation and v0b
        trunc = self.truncation(t)
        v0b = self.v0_bs(t, self.alpha)

        data = modsim(trunc, t, self.alpha, self.v0, v0b, self.params, self.tol)

        # sort data
        ind = np.argsort(data[:, 0])
        data = data[ind]

        # extract data
        u = np.ascontiguousarray(data[:, 0])
        c = np.ascontiguousarray(data[:, 1])
        s = np.ascontiguousarray(data[:, 2])
        c_d = np.ascontiguousarray(data[:, 3])
        s_d = np.ascontiguousarray(data[:, 4])

        return u, c, s, c_d, s_d


class HestonFilonUniform(HestonFilon):
    """Filon integration on a uniformly spaced frequency grid."""

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
        n: int = 150,
        alpha: float = 0.0,
    ):
        """
        Initialize a uniformly sampled Filon surface.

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
            Number of points in the frequency grid.
        alpha : float, default=0.0
            Damping parameter.
        """
        super().__init__(kappa, theta, sigma, rho, v0, alpha)
        self.n = n

    def _integrand_price(self, t: float):
        """Integrand with uniformly spaced points"""

        # get truncation
        trunc = self.truncation(t)

        # linearly spaced point
        u = np.linspace(0, trunc, self.n)

        # calculate integrand
        v0b = self.v0_bs(t, self.alpha)
        c, s, c_d, s_d = integrand_price(u, self.alpha, t, self.v0, v0b, self.params)

        return u, c, s, c_d, s_d
