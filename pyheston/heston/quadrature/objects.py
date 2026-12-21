from functools import lru_cache

from pyheston.heston.objects import HestonBase
from pyheston.heston.quadrature.distribution import (
    _integrand_pdf_quadrature_nb,
    _integrand_cdf_quadrature_nb,
)
from pyheston.heston.quadrature.pricing import (
    _integrand_price_quadrature_nb,
    integral_price_quadrature,
    quadrature,
)


class HestonQuadrature(HestonBase):
    """Heston surface evaluated with direct numerical quadrature."""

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
        method: str = "legendre",
    ):
        """
        Initialize a quadrature-based Heston surface.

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
            Number of quadrature points.
        alpha : float, default=0.0
            Damping parameter.
        mu : float, default=1.0
            Multiplier used to calculate scale.
        method : {"legendre", "laguerre", "chebyshev"}, default="legendre"
            Quadrature rule used to approximate the integral.
        """
        super().__init__(kappa, theta, sigma, rho, v0, alpha, mu)
        self.method = method
        self.n = n

        # cache functions. Cache is deleted when object is deleted
        self.integrand = lru_cache(128)(self._integrand)

    @property
    def n(self):
        return self._n

    @n.setter
    def n(self, value):
        self._n = value
        self._x, self._w = quadrature(value, self.method)

    def _integrand(self, t, target, alpha):
        """Integrand for quadrature method"""
        v0b = self.v0_bs(t, alpha)
        c = self.c(t, alpha)

        if target == "pdf":
            out = _integrand_pdf_quadrature_nb(
                self._x, t, self.v0, v0b, self.params, c, self._w
            )
        elif target == "cdf":
            out = _integrand_cdf_quadrature_nb(
                self._x, t, self.v0, v0b, self.params, c, self._w
            )
        elif target == "price":
            out = _integrand_price_quadrature_nb(
                self._x, alpha, t, self.v0, v0b, self.params, c, self._w
            )
        else:
            raise ValueError("Invalid target for _integrand function")

        return out

    def _integral(self, t, log_fwdk, target):
        alpha = self.alpha if target == "price" else -1.0
        integrand = self.integrand(t, target, alpha)
        return integral_price_quadrature(log_fwdk, integrand, self._x, self.c(t, alpha))

    def _integral_pdf(self, t, log_fwdk):
        return self._integral(t, log_fwdk, "pdf")

    def _integral_cdf(self, t, log_fwdk):
        return self._integral(t, log_fwdk, "cdf")

    def _integral_price(self, t, log_fwdk):
        return self._integral(t, log_fwdk, "price")
