"""Verify CPU imports and GPU aliases without optional numerical backends."""

import subprocess
import sys
import textwrap


def test_cpu_fallback_without_optional_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import sys
                import warnings

                for name in ("cupy", "mkl_fft", "rocket_fft"):
                    sys.modules[name] = None

                from pyheston import HestonChebyshev, HestonQuadrature

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    from pyheston_gpu import HestonChebyshevGPU, HestonQuadratureGPU

                assert HestonChebyshevGPU is HestonChebyshev
                assert HestonQuadratureGPU is HestonQuadrature
                assert any(
                    issubclass(w.category, RuntimeWarning)
                    and "CuPy is not installed" in str(w.message)
                    for w in caught
                )
                params = (0.7, 0.03, 0.4, -0.5, 0.01)
                expected = 0.11423967655220299
                for cls in (HestonChebyshevGPU, HestonQuadratureGPU):
                    price = cls(*params, n=1024).price(4.0, 1.1, 1.0, 0.03)
                    assert abs(price - expected) < 1e-8, price
                """),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
