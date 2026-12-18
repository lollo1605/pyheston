"""
Unit tests for Heston probability distributions
"""

import pytest
from scipy.integrate import quad

from pyheston.heston.cosine.pricing import cumulants_heston
from tests.common import *
from tests.common_heston import hsurf, p

# Constants
INTEGRATION_LIMIT = 200
TOLERANCE = 1e-4
INTEGRATION_BOUNDS = (-5, 5)


def _pdf(hsurf, p):
    """Return PDF function with parameters bound."""
    return lambda log_s: hsurf.pdf(t=p.t, log_s=log_s, x0=p.x0, r=p.r)


def _cdf(hsurf, p, log_strike):
    """Get CDF value at given log strike."""
    return hsurf.cdf(t=p.t, log_s=log_strike, x0=p.x0, r=p.r)


@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
def test_pdf_normalization(p, hsurf):
    """Test that the PDF integrates to 1 over the entire domain."""
    pdf = _pdf(hsurf, p)
    pdf(0)
    pdf(0)
    total_probability = quad(pdf, -math.inf, math.inf)[0]
    assert total_probability == pytest.approx(1.0, rel=TOLERANCE)


@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
@pytest.mark.parametrize(
    "multipliers",
    [
        (0.8, 0.9),  # ITM narrow range
        (1.1, 1.2),  # OTM narrow range
        (0.8, 1.2),  # Wide range
    ],
)
def test_pdf_cdf_consistency(p, hsurf, multipliers):
    """Test PDF integration matches CDF difference over intervals.

    Verifies that ∫[log_s0 to log_s1] PDF(s) ds = CDF(log_s1) - CDF(log_s0)
    """
    multiplier_lower, multiplier_upper = multipliers

    pdf = _pdf(hsurf, p)
    log_s0 = math.log(p.fwd * multiplier_lower)
    log_s1 = math.log(p.fwd * multiplier_upper)

    cdf_diff_integral = quad(pdf, log_s0, log_s1, limit=INTEGRATION_LIMIT)[0]
    cdf_diff = _cdf(hsurf, p, log_s1) - _cdf(hsurf, p, log_s0)

    assert cdf_diff_integral == pytest.approx(cdf_diff, rel=TOLERANCE)


@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
@pytest.mark.parametrize("probability", [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
def test_ppf_cdf_inversion(p, hsurf, probability):
    """Test that PPF is the inverse of CDF for various probability values."""
    log_s = hsurf.ppf(t=p.t, p=probability, x0=p.x0, r=p.r)
    cdf = _cdf(hsurf, p, log_s)
    assert cdf == pytest.approx(probability, rel=TOLERANCE)


@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
def test_option_price_via_pdf_integration(p, hsurf):
    """Test that option price can be computed by integrating PDF against payoff."""
    price = hsurf.price(t=p.t, k=p.k, x0=p.x0, r=p.r)

    def payoff_integrand(log_s):
        s = math.exp(log_s)
        payoff = max(s - p.k, 0)
        pdf = hsurf.pdf(t=p.t, log_s=log_s, x0=p.x0, r=p.r)
        return p.disc * payoff * pdf

    price_integral = quad(
        payoff_integrand,
        *INTEGRATION_BOUNDS,
        limit=INTEGRATION_LIMIT,
    )[0]

    assert price_integral == pytest.approx(price, rel=TOLERANCE)


@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
def test_fwd_price_via_pdf(p, hsurf):
    """Test that forward price can be computed by integrating PDF against spot."""

    def spot_integrand(log_s):
        s = math.exp(log_s)
        pdf = hsurf.pdf(t=p.t, log_s=log_s, x0=p.x0, r=p.r)
        return s * pdf

    fwd_integral = quad(
        spot_integrand,
        *INTEGRATION_BOUNDS,
        limit=INTEGRATION_LIMIT,
    )[0]

    assert fwd_integral == pytest.approx(p.fwd, rel=TOLERANCE)


@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
def test_cumulants(p, hsurf):
    """
    Test that cumulants computed via integration match analytical cumulants.

    The test fails when using -inf, inf as extremes. Therfore we use -100, 100  which should be sufficient for
    practical purposes.
    """
    mean, var = cumulants_heston(p.t, p.v0, p.kappa, p.theta, p.sigma, p.rho)

    pdf = _pdf(hsurf, p)

    # adjust by log(fwd) to get cumulants of log-spot
    log_fwd = math.log(p.fwd)
    mean_integral = quad(
        lambda log_s: (log_s - log_fwd) * pdf(log_s),
        -100.0,
        100.0,
        limit=INTEGRATION_LIMIT,
    )[0]

    mean_square_integral = quad(
        lambda log_s: (log_s - log_fwd) ** 2 * pdf(log_s),
        -100.0,
        100.0,
        limit=INTEGRATION_LIMIT,
    )[0]

    var_integral = mean_square_integral - mean_integral**2

    assert mean_integral == pytest.approx(mean, rel=TOLERANCE)
    assert var_integral == pytest.approx(var, rel=TOLERANCE)


@pytest.mark.skip("Benchmark function, not a real test")
@pytest.mark.parametrize("hsurf", ["cpu", "gpu"], indirect=True)
def test_plot_cdf_comparison(p, hsurf):

    def _pdf(log_s_):
        return hsurf.pdf(t=p.t, log_s=log_s_, x0=p.x0, r=p.r)

    def _cdf(log_s):
        return hsurf.cdf(t=p.t, log_s=log_s, x0=p.x0, r=p.r)

    @np.vectorize
    def _cdf_quad(log_s):
        return quad(_pdf, -math.inf, log_s, limit=200)[0]

    x = np.linspace(-2, 2, 100)
    cdf = _cdf(x)
    cdf_quad = _cdf_quad(x)

    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots()
    ax1.plot(x, cdf, label="CDF")
    ax1.plot(x, cdf_quad, label="Integral of PDF", linestyle="dashed")
    ax1.legend(loc="upper left")
    ax1.set_ylabel("CDF / Integral of PDF")

    # Add difference on right axis
    ax2 = ax1.twinx()
    diff = cdf - cdf_quad
    ax2.plot(x, diff, color="red", label="Difference (CDF - Integral)", linestyle=":")
    ax2.set_ylabel("Difference")
    ax2.legend(loc="upper right")

    plt.show()
    pass
