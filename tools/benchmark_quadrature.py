import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from benchmark import BenchmarkHeston


class BenchmarkQuadrature(BenchmarkHeston):
    methods = {
        "QuadratureLegendre": "Legendre (μ=1)",
        "QuadratureLaguerre": "Laguerre (μ=1)",
        "QuadratureChebyshev": "Chebyshev (μ=1)",
        "QuadratureLegendreMu": "Legendre (μ=0.5)",
        "QuadratureLaguerreMu": "Laguerre (μ=0.5)",
        "QuadratureChebyshevMu": "Chebyshev (μ=0.5)",
    }

    def hsurf(self, name, x):
        """Get Heston surface by name."""
        match name:
            case "QuadratureLegendre":
                return self.hsurf_quadrature(x, 1.0, method="legendre")
            case "QuadratureLaguerre":
                return self.hsurf_quadrature(x, 1.0, method="laguerre")
            case "QuadratureChebyshev":
                return self.hsurf_quadrature(x, 1.0, method="chebyshev")
            case "QuadratureLegendreMu":
                return self.hsurf_quadrature(x, self.mu, method="legendre")
            case "QuadratureLaguerreMu":
                return self.hsurf_quadrature(x, self.mu, method="laguerre")
            case "QuadratureChebyshevMu":
                return self.hsurf_quadrature(x, self.mu, method="chebyshev")

    def run_benchmark(self, n, **kwargs):
        """
        Run the full benchmark for single n.
        """

        # run tests
        df = pd.concat(
            [self.benchmark_hsurf_df(method, n, **kwargs) for method in self.methods],
            ignore_index=True,
        )

        return df

    def run_benchmark_range(self, n_min=2, n_max=256, **kwargs):
        """
        Run the full benchmark for a range of ns.
        """
        ns = np.arange(n_min, n_max + 1)

        # run tests
        df = pd.concat(
            [self.benchmark_hsurf_df(method, ns, **kwargs) for method in self.methods],
            ignore_index=True,
        )
        return df


def plot_results(df_benchmark):
    """Plot benchmark results"""
    # Plot results
    df_pivot = df_benchmark.pivot(
        index="n", columns="Method", values=["max_err", "first_price_time"]
    )

    methods = BenchmarkQuadrature.methods
    colors = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red",
        "tab:purple",
        "tab:brown",
    ]

    fig, ax = plt.subplots(figsize=(12, 9 * 12 / 16))

    df_max_err = df_pivot["max_err"].reset_index()
    df_max_err.rename(
        columns=methods,
        inplace=True,
    )
    df_max_err.plot(
        x="n",
        y=methods.values(),
        logy=True,
        xlabel="N",
        ylabel="Max Error",
        ax=ax,
        grid=True,
        color=colors,
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    df_benchmark = pd.DataFrame()
    for tn in range(6):
        benchmark = BenchmarkQuadrature(test_number=tn, eps=1e-2)
        ns = [32, 64, 128, 256]
        df = benchmark.run_benchmark(ns, repeat=1).assign(ID=tn)
        df_benchmark = pd.concat([df_benchmark, df], ignore_index=True)

    df_benchmark = df_benchmark.pivot(
        index=["ID", "n"], columns="Method", values="max_err"
    ).sort_values(by=["n", "ID"])

    df_benchmark.to_csv("output/benchmark_quadrature.csv")

    # plot results for test ID 2
    benchmark = BenchmarkQuadrature(test_number=2, eps=1e-2)
    df_benchmark_range = benchmark.run_benchmark_range(
        n_benchmark=10, number=1, repeat=1
    )
    plot_results(df_benchmark_range)
    pass
