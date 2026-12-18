#pragma once
#include "common.cuh"
#include <math_constants.h>
#include <thrust/complex.h>

inline constexpr double INVPI = 0.3183098861837906715444265; // 1/pi

using thrust::abs;
using thrust::complex;
using thrust::exp;
using thrust::sqrt;

template <typename T>
__device__ complex<T> log_heston_cf(T t, complex<T> omega, T x0, T v0, T kappa,
                                    T theta, T sigma, T rho) {
  /* Logarithm of the (Joint) Characteristic function of the Heston model */

  // Calculate C and D so that
  //
  //      log(phi) = omega (1j + omega) (C + D * v0)

  T rs = rho * sigma;
  complex<T> c(kappa + rs * omega.imag(), -rs * omega.real());

  // omega * (omega + 1j)
  complex<T> x = omega * complex<T>(omega.real(), omega.imag() + T(1.0));
  complex<T> d = sqrt(c * c + sigma * sigma * x);

  complex<T> z = -t * d;
  complex<T> h, h2;
  if (abs(z) >= T(0.01)) {
    // handle cases away from the origin
    complex<T> ee = -expm1(z);
    complex<T> inv_d = 1 / d;
    h = ee * inv_d;
    h2 = (ee + z) * (inv_d * inv_d);

  } else {
    // handle cases near the origin
    h = t * expm1_x<T>(z);
    h2 = -t * t * expm1mx_x2<T>(z);
  }

  complex<T> foo = T(0.5) * (c - d) * h;
  complex<T> h3 = logp1mx_x<T>(foo);

  // C and D
  complex<T> tmp;
  if (sigma == T(0.0)) {
    tmp = T(0.5) * h2;
  } else {
    tmp = (h3 * h + h2 * d) / (c + d);
  }
  complex<T> C = kappa * theta * tmp;
  complex<T> D = -T(0.5) * h / (T(1.0) + foo);

  // Calculate log(phi)
  complex<T> log_phi = x * (C + D * v0) + omega * complex<T>(0.0, x0);
  return log_phi;
}

template <typename T>
__device__ inline complex<T>
diff_heston_cf_scaled(complex<T> omega, complex<T> x, T t, T v0, T v0b, T kappa,
                      T theta, T sigma, T rho, T c) {
  /*
     Calculate value of

     (phi(omega) - phi_bs(omega)) * exp(c * u)

     with omega = u - (alpha + 1) * i
 */

  // characteristic functions
  complex<T> _log_phi =
      log_heston_cf<T>(t, omega, T(0.0), v0, kappa, theta, sigma, rho);
  complex<T> _log_phi_bs = -T(0.5) * v0b * t * x;

  // difference of (shifted) characteristic function. Shift is used for
  // quadrature
  complex<T> cf_diff =
      -exp(_log_phi + c * omega.real()) * expm1<T>(_log_phi_bs - _log_phi);
  return cf_diff;
}

enum class IntegrandType { PDF, CDF, PRICE };

template <typename T, IntegrandType IT>
__device__ complex<T> integrand(T u, T alpha, T t, T v0, T v0b, T kappa,
                                T theta, T sigma, T rho, T c) {
  /*
  Calculate value of

  (phi(omega) - phi_bs(omega)) / omega / (i + omega) * exp(c * u)

  with omega = u - (alpha + 1) * i
  */

  // omega and (omega + 1j) * omega
  complex<T> omega(u, -(alpha + T(1.0)));
  complex<T> x(u * u - alpha * (alpha + T(1.0)),
               -u * (T(2.0) * alpha + T(1.0)));

  // difference of (shifted) characteristic function. Shift is used for
  // quadrature
  complex<T> cf_diff = diff_heston_cf_scaled<T>(omega, x, t, v0, v0b, kappa,
                                                theta, sigma, rho, c);

  // three different cases handled by constant expression
  if constexpr (IT == IntegrandType::PDF) {
    // PDF integrand
    cf_diff *= T(INVPI);

  } else if constexpr (IT == IntegrandType::CDF) {
    // CDF integrand
    cf_diff *= complex<T>(T(0.0), T(INVPI)) / omega;

  } else if constexpr (IT == IntegrandType::PRICE) {
    // Price integrand
    cf_diff /= x;
  }

  return cf_diff;
}

template <typename T, IntegrandType IT>
__device__ inline complex<T> h_common(T v, T x, T alpha, T t, T v0, T v0b,
                                      T kappa, T theta, T sigma, T rho, T c) {
  /* Common function for h calculations*/

  if (x == T(0.0)) {
    // handle singularity at x = 0
    return complex<T>(0.0);
  } else {
    // calculate integrand. We already divide by 2c
    T tmp = T(0.5) * v / c;
    complex<T> out = tmp * integrand<T, IT>(x / c, alpha, t, v0, v0b, kappa,
                                            theta, sigma, rho, c);
    return out;
  }
}

template <typename T, IntegrandType IT>
__device__ void h(int n, T *v, T *x, T alpha, T t, T v0, T v0b, T kappa,
                  T theta, T sigma, T rho, T c, complex<T> *out) {
  /* G function used for integration */
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;

  out[idx] = h_common<T, IT>(v[idx], x[idx], alpha, t, v0, v0b, kappa, theta,
                             sigma, rho, c);
}

template <typename T, IntegrandType IT>
__device__ void h_dct(int n, T *v, T *x, T alpha, T t, T v0, T v0b, T kappa,
                      T theta, T sigma, T rho, T c, complex<T> *out) {
  /* G function used for integration. outputs are rearranged for dct
   * calculations  */
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;

  // find the output index for dct calculations. Saving at this index comes at
  // the cost of non-coalesced memory access but it prevent a kernel call for
  // DCT calculations
  int a = idx / 2;
  int b = idx % 2;

  int id_out = (1 - b) * a + b * (n - 1 - a);

  out[id_out] = h_common<T, IT>(v[idx], x[idx], alpha, t, v0, v0b, kappa, theta,
                                sigma, rho, c);
}

template <typename T> __device__ inline void map_y(int n, T *v_out, T *x_out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx >= n)
    return;

  T y, v, u, up1, um1;
  if (idx <= (n - 1) / 2) {
    y = (idx + T(0.5)) / T(n); // no PI since we use sincospi
    sincospi(y, &v, &u);

    up1 = u + T(1.0);
    um1 = -v * v / up1;
    x_out[idx] = -log(up1 / T(2.0));

  } else {
    y = (n - idx - T(0.5)) / T(n); // no PI since we use sincospi
    sincospi(y, &v, &u);
    u *= -1.0; // flip sign for the second half

    um1 = u - T(1.0);
    up1 = -v * v / um1;
    x_out[idx] = -log(up1 / T(2.0));
  }

  // set v to positive as it corresponds to sqrt(1-u^2)
  T v_abs = fabs(v);
  v_out[idx] = v_abs;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#define INSTANTIATE_H_KERNELS(bits, type, itype)                               \
  extern "C" __global__ void h_##itype##_##bits(                               \
      int n, type *v, type *x, type alpha, type t, type v0, type v0b,          \
      type kappa, type theta, type sigma, type rho, type c,                    \
      complex<type> *out) {                                                    \
    h<type, IntegrandType::itype>(n, v, x, alpha, t, v0, v0b, kappa, theta,    \
                                  sigma, rho, c, out);                         \
  }                                                                            \
  extern "C" __global__ void h_dct_##itype##_##bits(                           \
      int n, type *v, type *x, type alpha, type t, type v0, type v0b,          \
      type kappa, type theta, type sigma, type rho, type c,                    \
      complex<type> *out) {                                                    \
    h_dct<type, IntegrandType::itype>(n, v, x, alpha, t, v0, v0b, kappa,       \
                                      theta, sigma, rho, c, out);              \
  }

INSTANTIATE_H_KERNELS(32, float, PDF)
INSTANTIATE_H_KERNELS(64, double, PDF)
INSTANTIATE_H_KERNELS(32, float, CDF)
INSTANTIATE_H_KERNELS(64, double, CDF)
INSTANTIATE_H_KERNELS(32, float, PRICE)
INSTANTIATE_H_KERNELS(64, double, PRICE)

#define INSTANTIATE_MAP_Y_KERNEL(bits, type)                                   \
  extern "C" __global__ void map_y_##bits(int n, type *v, type *x) {           \
    map_y<type>(n, v, x);                                                      \
  }

INSTANTIATE_MAP_Y_KERNEL(32, float)
INSTANTIATE_MAP_Y_KERNEL(64, double)
