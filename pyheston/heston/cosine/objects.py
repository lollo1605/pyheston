from functools import lru_cache

import numpy as np
from scipy.fft import ifft

from pyheston.heston.cosine.pricing import _ab, integral_cosine, phi_un
from pyheston.heston.objects import HestonBase
from pyheston.heston.pricing import _heston_price


class HestonCOS(HestonBase):
    """Heston surface priced with the Fourier-cosine (COS) method.

    Pricing is supported; PDF and CDF evaluation are not implemented.
    """

    def __init__(
        self,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        v0: float,
        n: int = 150,
        L: float = 12.0,
        alpha: float = 0.0,
    ):
        """
        Initialize a COS-based Heston surface.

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
            Number of terms in the cosine expansion.
        L : float, default=12.0
            Width parameter for the characteristic-function truncation range.
        alpha : float, default=0.0
            Damping parameter. Must be either 0.0 or -1.0.
        """
        super().__init__(kappa, theta, sigma, rho, v0, alpha)
        self.n = n
        self.L = L

        # cache functions. Cache is deleted when object is deleted
        self.ab = lru_cache(128)(self._ab)
        self.phi_un = lru_cache(128)(self._phi_un)
        self.log_fwdk_fft = lru_cache(128)(self._log_fwdk_fft)

    @property
    def alpha(self):
        """Damping parameter"""
        return self._alpha

    @alpha.setter
    def alpha(self, value):
        if value not in [0.0, -1.0]:
            raise ValueError("alpha must be 0.0 or -1.0 for COS method")

        self._alpha = value

        # set default flag_call. This determines whether the COS method calculate call or put prices before applying put-call parity
        self.flag_call_default = False if value == -1.0 else True

    def _ab(self, t):
        # return -self.L * np.sqrt(t), self.L * np.sqrt(t)
        return _ab(t, self.v0, *self.params, self.L)

    def _phi_un(self, t):
        a, b = self.ab(t)
        v0b = self.v0_bs(t, self.alpha)
        return phi_un(
            self.n, a, b, t, self.v0, v0b, self.params, self.flag_call_default
        )

    def _integral_pdf(self, t, log_fwdk):
        # TODO this is actually easy to implement
        raise NotImplementedError("PDF integral not implemented in HestonCOS")

    def _integral_cdf(self, t, log_fwdk):
        raise NotImplementedError("CDF integral not implemented in HestonCOS")

    def _integral_price(self, t, log_fwdk):
        """Calculate COS integral. we return -np.pi * int_cosine to align with HestonBase"""
        # extremes of integration and evaluated characteristic function
        a, b = self.ab(t)
        phi_un = self.phi_un(t)

        int_cosine = integral_cosine(log_fwdk, phi_un, a, b)
        return -np.pi * int_cosine

    def _log_fwdk_fft(self, t):
        """Calculate the grid of log forward k for FFT"""
        a, b = self.ab(t)
        return np.linspace(a, 2 * b - a, self.n + 1)[:-1]

    def _heston_integral_fft(self, t):
        """Calculate COS integral for FFT grid given by _log_fwdk_fft"""

        # extremes of integration and evaluated characteristic function
        log_fwdk_fft = self.log_fwdk_fft(t)

        # calculate integrak using inverse FFT
        phi_un = self.phi_un(t)
        int_cosine = ifft(phi_un, norm="forward").real
        int_fft = -np.pi * int_cosine

        return log_fwdk_fft, int_fft

    def price_fft(
        self,
        t: float,
        x0: float,
        r: float = 0.0,
        flag_call: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate price of a Vanilla option for strikes given by FFT grid.

        Heston Model is rewritten in terms of T-Forwards so that mu = 0.

        Parameters
        ----------
        t: float
            Time to expiry (in years).
        x0: float
            Current value of underlying.
        r: float, Default = 0.0
            Risk-free rate. Default = 0.0.
        flag_call: bool, default = True
            True for call option False for put.

        Returns
        -------
        k:  np.ndarray
            Strikes of FFT grid.
        hs: np.ndarray
            Option prices.


        Warnings
        --------
        The FFT strike grid is determined internally and contains exactly
        ``n`` strikes. It cannot be supplied by the caller. To price at
        user-specified strikes, use :meth:`~pyheston.HestonBase.price` instead.

        Examples
        --------
        Price one-year calls across the FFT strike grid. The method
        returns the strikes and their corresponding prices.

        >>> from pyheston import HestonCOS
        >>> surface = HestonCOS(
        ...     kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04, n=256
        ... )
        >>> strikes, prices = surface.price_fft(
        ...     t=1.0, x0=100.0, r=0.03, flag_call=True
        ... )
        """

        # forward price and discount factor
        disc = np.exp(-r * t)
        fwd = x0 / disc

        # find log_fwdk and integrals
        log_fwdk, int_heston = self._heston_integral_fft(t)

        # strike
        k = np.exp(np.log(fwd) - log_fwdk)

        # equivalent Black-Scholes volatility
        v0b = self.v0_bs(t, self.alpha)

        hs = _heston_price(
            k, fwd, log_fwdk, disc, t, v0b, int_heston, self.alpha, flag_call
        )

        return k, hs


class HestonCOSAltTrunc(HestonCOS):
    """COS surface using an alternative characteristic-function truncation.

    The truncation avoids evaluating the characteristic function at zero.
    """

    trunc_eps = 1e-8

    def _ab(self, t):
        """First find truncation range, and then derive a and b which satisfy a = -b"""

        # asymptotic behavior of characteristic function
        c = self.c(t, self.alpha)

        # same last point as in HestonCOS
        y = -0.5 * np.pi / self.n
        u = -np.cos(y)
        v = np.sin(y)
        um1 = u - 1
        up1 = -(v**2) / um1
        L_phi = -np.log(up1 / 2) / c

        # select a and b based on L_phi and the value of n
        b = self.n * np.pi / 2 / L_phi

        return -b, b


class HestonCOSnoBS(HestonCOS):
    """COS method without a Black-Scholes control variate."""

    def _v0_bs(self, t, alpha):
        """Return 0 for no Black-Scholes control variate"""
        return 0.0
