"""
Compare Heston characteristic functions on ω = u - i (alpha = 0).
"""

import math
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from pyheston.heston.characteristic import heston_cf, heston_cf_legacy, v0_bs, scale
from pyheston.special import expm1_x, expm1mx_x2
from tools.data import TestCase


def heston_cf_sigma0(t, omega, v0, params):
    """Heston characteristic function. Set σ = 0 (deterministic volatility)."""
    kappa, theta, _, rho = params

    z = -kappa * t
    C = 0.5 * theta * expm1mx_x2(z) * z * t
    D = -0.5 * expm1_x(z) * t

    log_phi = omega * (1j + omega) * (C + D * v0)
    return np.exp(log_phi)


def assess_case(
    case: TestCase, us: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate both formulations for the same parameters and contour."""
    if not math.isfinite(case.sigma) or case.sigma <= 0:
        raise ValueError("σ must be finite and positive")

    x0 = math.log(case.x0) + case.r * case.t
    params = case.params

    # stable method
    stable = np.array(
        [heston_cf(case.t, complex(u, -1), x0, case.v0, params) for u in us]
    )

    # gatheral method
    gatheral = np.array(
        [heston_cf_legacy(case.t, complex(u, -1), x0, case.v0, params) for u in us]
    )

    # exact value for σ = 0
    cf_sigma0 = np.array(
        [heston_cf_sigma0(case.t, complex(u, -1), case.v0, params) for u in us]
    )

    return stable, gatheral, cf_sigma0


def main(test_case=2, sigma=None, eps=1e-4, n_points=10_000) -> None:
    case = TestCase.get_test(test_case)
    if sigma is not None:
        case = replace(case, sigma=sigma)

    # estimate maximum u for plotting, from asymptotic behavior of characteristic function
    v0bs = v0_bs(case.t, case.v0, case.params, 0.0)
    c = scale(case.t, case.v0, v0bs, case.params, mu=1.0)
    max_u = np.log(eps) / -c

    us = np.linspace(0.0, max_u, n_points)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True)

    stable, gatheral, cf_sigma0 = assess_case(case, us)
    difference = np.abs(stable - gatheral)
    index = np.argmax(difference)
    print(
        f"Case 2, σ={case.sigma:g}: "
        f"max |Stable - Gatheral| = {difference[index]:.3e} at u={us[index]:g}"
    )
    for col, component in enumerate(("real", "imag")):
        ax = axes[col]
        ax.plot(us, getattr(stable, component), color="tab:blue", label="Stable")
        ax.plot(
            us,
            getattr(gatheral, component),
            "--",
            color="tab:orange",
            label="Gatheral",
            alpha=0.7,
        )
        if sigma is not None:
            ax.plot(
                us,
                getattr(cf_sigma0, component),
                ":",
                color="tab:green",
                label="BS limit (σ=0)",
            )
        ax.set_title(f"σ={case.sigma:g}: {component}")
        ax.legend()

    axes[2].semilogy(
        us,
        np.ma.masked_equal(difference, 0),
        "--",
        color="tab:orange",
        label="|Gatheral - Stable|",
    )
    if sigma is not None:
        axes[2].semilogy(
            us,
            np.ma.masked_equal(np.abs(cf_sigma0 - stable), 0),
            ":",
            color="tab:green",
            label="|BS limit - Stable|",
        )
    axes[2].set_title(f"σ={case.sigma:g}: absolute differences")
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("u (ω = u - i)")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
    main(sigma=1e-8)
