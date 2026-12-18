"""
Benchmarking library for Heston model option pricing.

IMPORTANT: use these env variables to reduce scheduling overhead and improve timing accuracy
NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=8
"""

import functools
import gc
import time
import timeit
from functools import cached_property

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data import TestCase
from scipy.optimize import root_scalar

from pyheston import *
from pyheston.heston.objects import HestonBase
from pyheston_gpu import HestonChebyshevGPU, HestonQuadratureGPU

COS_METHODS = {
    "CosineL6": (6, -1.0),
    "CosineAlpha0L6": (6, 0.0),
    "Cosine": (12, -1.0),
    "CosineAlpha0": (12, 0.0),
    "CosineL24": (24, -1.0),
    "CosineAlpha0L24": (24, 0.0),
}

# Monkey patch functools.update_wrapper to reduce overhead during benchmarking
original_update_wrapper = functools.update_wrapper
functools.update_wrapper = lambda wrapper, wrapped, *args, **kwargs: wrapper


class BenchmarkHeston:
    """
    Benchmarking class for Heston model option pricing.

    Attributes:
        test_n (int): The test case number to benchmark.
        eps (float): Determines strike range based on cdf between [eps, 1-eps].
        alpha (float): Damping parameter.
        flag_call (bool): True for call prices, False for put prices.
        n_steps (int): Number of strike points to evaluate.

    """

    n_exact = 1000000
    method_quadrature = "chebyshev"
    mu = 0.5

    def __init__(self, test_number, eps=1e-8, alpha=0.0, flag_call=True, n_steps=10000):
        self.test_n = test_number
        self.eps = eps
        self.alpha = alpha
        self.flag_call = flag_call
        self.n_steps = n_steps

        # vectorize
        self.benchmark_hsurf = np.vectorize(self._benchmark_hsurf, otypes=[object])
        self.filon_tol_equivalent = np.vectorize(self._filon_tol_equivalent)

    @property
    def test_n(self):
        return self._test_n

    @test_n.setter
    def test_n(self, value):
        self._test_n = value
        self.test = TestCase.get_test(value)

    def build_hsurf(self, pricing_class: type[HestonBase], **kwargs) -> HestonBase:
        """Create Heston pricing surface with model parameters."""
        return pricing_class(
            kappa=self.test.kappa,
            theta=self.test.theta,
            sigma=self.test.sigma,
            rho=self.test.rho,
            v0=self.test.v0,
            **kwargs,
        )

    # --- Heston pricing surfaces

    def hsurf_chebyshev(self, n, mu):
        """Heston Chebyshev pricing surface."""
        return self.build_hsurf(
            HestonChebyshev,
            n=n,
            alpha=self.alpha,
            mu=mu,
        )

    def hsurf_chebyshev_gpu(self, n, mu):
        """Heston Chebsyshev pricing surface. GPU"""
        return self.build_hsurf(
            HestonChebyshevGPU,
            n=n,
            alpha=self.alpha,
            mu=mu,
        )

    def hsurf_quadrature(self, n, mu, method=None):
        """Heston Quadrature pricing surface."""
        return self.build_hsurf(
            HestonQuadrature,
            n=n,
            alpha=self.alpha,
            method=method if method else self.method_quadrature,
            mu=mu,
        )

    def hsurf_quadrature_gpu(self, n, mu, method=None):
        """Heston Quadrature pricing surface. GPU"""
        return self.build_hsurf(
            HestonQuadratureGPU,
            n=n,
            alpha=self.alpha,
            method=method if method else self.method_quadrature,
            mu=mu,
        )

    def hsurf_cosine(self, n, alpha, L):
        """Heston Cosine pricing surface."""
        return self.build_hsurf(HestonCosine, n=n, L=L, alpha=alpha)

    def hsurf_filon_uniform(self, n):
        """Heston Filon Uniform pricing surface."""
        return self.build_hsurf(HestonFilonUniform, alpha=self.alpha, n=n)

    def hsurf_filon_adaptive(self, tol):
        """Heston Filon Adaptive pricing surface."""
        return self.build_hsurf(HestonFilonAdaptive, alpha=self.alpha, tol=tol)

    def hsurf(self, name, x):
        """Get Heston surface by name."""
        if name in COS_METHODS:
            L, alpha = COS_METHODS[name]
            return self.hsurf_cosine(x, alpha=alpha, L=L)
        match name:
            case "Chebyshev":
                return self.hsurf_chebyshev(x, 1.0)
            case "ChebyshevMu":
                return self.hsurf_chebyshev(x, self.mu)
            case "ChebyshevGPU":
                return self.hsurf_chebyshev_gpu(x, self.mu)
            case "Quadrature":
                return self.hsurf_quadrature(x, self.mu)
            case "QuadratureGPU":
                return self.hsurf_quadrature_gpu(x, self.mu)
            case "FilonUniform":
                return self.hsurf_filon_uniform(x)
            case "FilonAdaptive":
                return self.hsurf_filon_adaptive(x)
            case _:
                raise ValueError(f"Unknown surface name: {name}")

    def hsurf_price(self, name, x, k=None):
        """Get prices for the Heston surface, also return the surface"""
        hsurf = self.hsurf(name, x)
        if k is None:
            k = self.strike_range

        prices = hsurf.price(
            t=self.test.t,
            k=k,
            x0=self.test.x0,
            r=self.test.r,
            flag_call=self.flag_call,
        )
        return prices, hsurf

    # --- Exact Heston pricing surface and prices. Cached for speed

    @cached_property
    def hsurf_exact(self):
        """Exact Heston pricing surface. Cached"""
        return self.build_hsurf(
            HestonQuadratureGPU, alpha=0.0, n=self.n_exact, method="chebyshev", mu=0.5
        )

    @cached_property
    def strike_range(self):
        """Range of strikes for benchmarking."""
        log_s0, log_s1 = self.hsurf_exact.ppf(
            self.test.t, [self.eps, 1 - self.eps], self.test.x0, self.test.r
        )
        log_kk = np.linspace(log_s0, log_s1, self.n_steps)
        return np.exp(log_kk)

    def strike_range_sample(self, n):
        """Extract n strike from strike range"""
        k = self.strike_range
        k_ext = np.array([k[0], *k, k[-1]])
        perc = np.linspace(1 / (n + 1), n / (n + 1), n)
        return np.quantile(k_ext, perc)

    @cached_property
    def strike_range_prob_space(self):
        """Range of strikes for benchmarking. Linspace in probability space"""
        print("Calculating strike range for benchmarking.")

        # create range of probabilities
        if self.n_steps == 1:
            p = 0.5  # get mid point
        else:
            # use sigmoid of linspace in logit space to get more points near tails
            logit = lambda p: np.log(p / (1 - p))
            sigmoid = lambda x: 1 / (1 + np.exp(-x))
            x = np.linspace(logit(self.eps), logit(1 - self.eps), self.n_steps)
            p = sigmoid(x)

        log_s = self.hsurf_exact.ppf(self.test.t, p, self.test.x0, self.test.r)
        return np.exp(log_s)

    @cached_property
    def price_exact(self):
        """Exact prices for the strike range."""
        return self.hsurf_exact.price(
            t=self.test.t,
            k=self.strike_range,
            x0=self.test.x0,
            r=self.test.r,
            flag_call=self.flag_call,
        )

    # --- Benchmarking functions

    @staticmethod
    def _time_function(func, number=50, repeat=5):
        """Minimum per-call time with an untimed warmup before each repeat."""

        # we do a garbage collection before timing to reduce noise from previous runs
        # setup include a warmap call to the function to ensure any compilation or caching is done before timing
        gc.collect()
        timer = timeit.Timer(func, setup=func, timer=time.perf_counter)
        times = timer.repeat(repeat=repeat, number=number)
        avg_time = np.min(times) / number
        return avg_time

    def _benchmark_hsurf(self, name, x, n_grid=1, number=50, repeat=5):
        """Time one fresh price at spot and amortized reused pricing."""
        prices_benchmark, hsurf = self.hsurf_price(name, x)

        max_err = np.max(np.abs(self.price_exact - prices_benchmark))

        timing_kwargs = {"number": number, "repeat": repeat}

        first_price_time = self._time_function(
            lambda: self.hsurf_price(name, x, self.test.x0), **timing_kwargs
        )

        k_benchmark = self.strike_range_sample(n_grid)
        reused_time = self._time_function(
            lambda: hsurf.price(
                t=self.test.t,
                k=k_benchmark,
                x0=self.test.x0,
                r=self.test.r,
                flag_call=self.flag_call,
            ),
            **timing_kwargs,
        )
        reused_time /= n_grid

        # get number of quadrature points
        n = len(hsurf.integrand_price(self.test.t)[0]) if name == "FilonAdaptive" else x
        result = {
            "n": n,
            "max_err": max_err,
            "first_price_time": first_price_time,
            "n_benchmark": n_grid,
            "reused_time": reused_time,
        }

        print(
            f"N: {n}, first_price_time: {first_price_time}, "
            f"reused_time: {reused_time}, max_err: {max_err}"
        )
        return result

    def benchmark_hsurf_df(self, method, xs, **kwargs):
        """Return benchmark results as DataFrame."""
        print("Running benchmark for method:", method)
        results = self.benchmark_hsurf(method, xs, **kwargs)
        return pd.DataFrame(list(np.atleast_1d(results))).assign(Method=method)

    def _filon_tol_equivalent(self, n, min_tol=1e-14):
        """Get equivalent tolerance for number of integration points for Filon method"""

        dict_cache = {}  # keep track of function calls

        def target(log_tol):
            tol = np.exp(log_tol)
            val = (
                len(self.hsurf_filon_adaptive(tol).integrand_price(self.test.t)[0]) - n
            )
            dict_cache[log_tol] = val
            return val

        min_log_tol = np.log(min_tol)
        max_log_tol = -min_log_tol
        if (_min := target(max_log_tol)) > 0:
            # n is too small even for max tolerance. Increase n and then scale
            n_min = _min + n
            return self._filon_tol_equivalent(n_min + 1, min_tol=min_tol) * 1.01

        if (_max := target(min_log_tol)) < 0:
            # n is too large even for min tolerance. Decrease n and then scale
            n_max = _max + n
            return self._filon_tol_equivalent(n_max - 1, min_tol=min_tol) * 0.99

        # run bisect method. This also populates the cache
        sol = root_scalar(target, bracket=[min_log_tol, max_log_tol], method="bisect")

        # get best tol from cache
        log_tol_equiv = min(dict_cache.keys(), key=lambda k: abs(dict_cache[k]))
        tol_equiv = np.exp(log_tol_equiv)
        return tol_equiv

    def run_benchmark(self, n, **kwargs):
        """
        Run the full benchmark for single n.
        """

        # find equivalent tolerance that matches n
        print("Finding equivalent Filon tolerance.")
        tol = self.filon_tol_equivalent(n)

        # run tests
        methods = [
            "Chebyshev",
            "ChebyshevMu",
            "Quadrature",
            *COS_METHODS,
            "FilonAdaptive",
        ]
        df = pd.concat(
            [
                self.benchmark_hsurf_df(
                    method, tol if method == "FilonAdaptive" else n, **kwargs
                ).assign(nIndex=n)
                for method in methods
            ],
            ignore_index=True,
        )

        return df

    def run_benchmark_range(self, ns=None, n_min=10, n_max=1000, **kwargs):
        """
        Run the full benchmark for a range of ns.
        """
        if ns is None:
            ns = np.arange(n_min, n_max)
        else:
            ns = np.sort(ns).astype(int)
            n_min = min(ns)
            n_max = max(ns)

        # find minimum and maximum tolerance that matches n_min and n_max
        print("Finding equivalent Filon tolerances.")
        tol_min = self.filon_tol_equivalent(n_min)
        tol_max = self.filon_tol_equivalent(n_max)

        tols = np.logspace(np.log10(tol_min), np.log10(tol_max), 100)

        # run tests
        df = pd.concat(
            [
                self.benchmark_hsurf_df(method, ns, **kwargs)
                for method in [
                    "Chebyshev",
                    "ChebyshevMu",
                    "Quadrature",
                    *COS_METHODS,
                ]
            ],
            ignore_index=True,
        )

        # special case for Filon: interpolate results to match ns
        df_filon = self.benchmark_hsurf_df("FilonAdaptive", tols, **kwargs)
        df_filon = df_filon.sort_values("n")
        df_filon_interpolated = pd.DataFrame(
            {
                "Method": "FilonAdaptive_Interp",
                "n": ns,
                **{
                    column: np.interp(ns, df_filon["n"], df_filon[column])
                    for column in df_filon.columns
                    if column not in {"Method", "n"}
                },
            }
        )

        df = pd.concat([df, df_filon_interpolated], ignore_index=True)

        return df


def smooth_monotone_increasing(x):
    """De-Noise a monotone increasing sequence"""
    from scipy.optimize import lsq_linear

    n = len(x)
    A = np.tril(np.ones((n, n)))

    # lower and upper bounds
    ubounds = np.full(n, np.inf)
    lbounds = np.zeros(n) + 1e-10  # sum small number to ensure strict monotonicity
    lbounds[0] = -np.inf

    fit = lsq_linear(
        A,
        x,
        bounds=(lbounds, ubounds),
        lsq_solver="exact",
        method="bvls",
        verbose=2,
    )
    return A @ fit.x


def equivalent_time_error(t, x, t_new):
    """Map error to time"""
    # get indices corresponding to t_new
    ind = np.searchsorted(t, t_new, side="right") - 1
    return np.where(ind < 0, np.nan, x[np.clip(ind, 0, len(x) - 1)])


def _plot_group(ax, data, methods, styles, title, xlabel, ylabel, logx=False, raw=None):
    for method in methods:
        if method not in data:
            continue
        label, color, linestyle = styles[method]
        style = {"color": color, "linestyle": linestyle}
        if raw is not None:
            ax.plot(raw.index, raw[method], alpha=0.2, **style)
        ax.plot(data.index, data[method], label=label, **style)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if logx:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True)
    if ax.lines:
        ax.legend(loc="upper right")


def plot_results(df_benchmark):
    """Plot N versus error, N versus raw/smooth time, and smooth time versus error."""
    styles = {
        "Chebyshev": ("Chebyshev (μ=1)", "tab:blue", "-"),
        "ChebyshevMu": ("Chebyshev (μ=0.5)", "tab:orange", "-"),
        "Quadrature": ("Quadrature", "tab:green", "-"),
        "FilonAdaptive_Interp": ("Filon", "tab:brown", "-"),
    }
    cos_linestyles = {6: "-", 12: "--", 24: ":"}
    cos_colors = {-1.0: "tab:red", 0.0: "tab:purple"}
    styles.update(
        {
            name: (f"COS (L={L}, α={alpha:g})", cos_colors[alpha], cos_linestyles[L])
            for name, (L, alpha) in COS_METHODS.items()
        }
    )
    groups = {
        "Non-COS methods": [
            "Chebyshev",
            "ChebyshevMu",
            "Quadrature",
            "FilonAdaptive_Interp",
        ],
        "COS methods + Chebyshev (μ=0.5)": [*COS_METHODS, "ChebyshevMu"],
    }

    metrics = {
        "first_price_time": "s/strike (with setup)",
        "reused_time": "s/strike (no setup)",
    }
    df_pivot = df_benchmark.pivot(
        index="n", columns="Method", values=["max_err", *metrics]
    )
    fig_error, error_axes = plt.subplots(2, 1, sharex=True, figsize=(16, 11))
    fig_time, time_axes = plt.subplots(2, len(metrics), figsize=(16, 11))
    fig_time_error, time_error_axes = plt.subplots(2, len(metrics), figsize=(16, 11))
    for row, (title, methods) in enumerate(groups.items()):
        _plot_group(
            error_axes[row],
            df_pivot["max_err"],
            methods,
            styles,
            title,
            "N",
            "Max Error",
        )
    for column, (metric, label) in enumerate(metrics.items()):
        raw = df_pivot[metric]
        smooth = raw.apply(lambda values: smooth_monotone_increasing(values.to_numpy()))
        for row, (title, methods) in enumerate(groups.items()):
            _plot_group(
                time_axes[row, column],
                smooth,
                methods,
                styles,
                title,
                "N",
                label,
                raw=raw,
            )
        times = np.unique(smooth.to_numpy())
        errors = pd.DataFrame(
            {
                method: equivalent_time_error(
                    smooth[method].to_numpy(),
                    df_pivot["max_err"][method].to_numpy(),
                    times,
                )
                for method in smooth.columns
            },
            index=times,
        )
        for row, (title, methods) in enumerate(groups.items()):
            _plot_group(
                time_error_axes[row, column],
                errors,
                methods,
                styles,
                title,
                label,
                "Max Error",
                logx=True,
            )
    for figure in (fig_error, fig_time, fig_time_error):
        figure.tight_layout()

    plt.show()


def small_primes_range(n_min, n_max):
    """Generate numbers that are products of small primes within a range."""
    from itertools import product

    primes = [2, 3, 5, 7]
    primes_n = [
        [p**i for i in range(int(np.log(n_max) / np.log(p)) + 1)] for p in primes
    ]

    numbers = [np.prod(comb) for comb in product(*primes_n)]
    numbers = [num for num in numbers if n_min <= num <= n_max]

    return np.sort(numbers)


if __name__ == "__main__":
    # plot for test ID 2
    benchmark = BenchmarkHeston(test_number=2, eps=1e-2)

    # run benchmarking only for products of small primes
    df_benchmark_range = benchmark.run_benchmark_range(
        ns=small_primes_range(16, 4096), n_grid=100, number=200, repeat=100
    )
    plot_results(df_benchmark_range)

    # run benchmarking for all test sets
    df_benchmark = pd.DataFrame()
    for tn in range(6):
        benchmark = BenchmarkHeston(test_number=tn, eps=1e-2)
        ns = [32, 64, 128, 256, 512, 1024, 2048, 4096]
        df = benchmark.run_benchmark(ns, number=1, repeat=1).assign(ID=tn)
        df_benchmark = pd.concat([df_benchmark, df], ignore_index=True)

    df_benchmark = df_benchmark.pivot(
        index=["ID", "nIndex"], columns="Method", values="max_err"
    ).sort_values(by=["nIndex", "ID"])

    df_benchmark.to_csv("output/benchmark.csv")
