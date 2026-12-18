#pragma once
#include "characteristic.cuh"
#include "vector.h"
#include <cub/cub.cuh>
#include <thrust/complex.h>
using thrust::complex;
using thrust::exp;

inline constexpr int N_BLOCKS_QUAD = 128;

template <typename T, IntegrandType IT>
__device__ void integrand_quadrature(T *x, T *w, int n, T alpha, T t, T v0,
                                     T v0b, T kappa, T theta, T sigma, T rho,
                                     T c, T *out_real, T *out_imag) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;

  complex<T> phi = integrand<T, IT>(x[idx] / c, alpha, t, v0, v0b, kappa, theta,
                                    sigma, rho, c) /
                   c;

  // save to output
  out_real[idx] = w[idx] * phi.real();
  out_imag[idx] = w[idx] * phi.imag();
}

template <typename T>
__device__ inline T phase_integrand(T l, T x, T ir, T ii) {
  /*Phase factor*/
  T y = l * x;
  T sin_y, cos_y;
  sincos(y, &sin_y, &cos_y);
  T res = cos_y * ir - sin_y * ii;
  return res;
}

template <typename T, int BLOCK_THREADS>
__device__ void integral_quadrature(const T *log_fwdk_c,
                                    const T *integrand_real,
                                    const T *integrand_imag, const T *x,
                                    const int n_x, const int n_y, T *output) {
  /*
   Heston Integral for Quadrature Method.
  */
  using BlockReduce =
      cub::BlockReduce<T, 1, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_THREADS>;

  // Shared memory for BlockReduce
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int idx = blockIdx.x * blockDim.x + threadIdx.x; // log_fwdk
  const int idy = blockIdx.y * blockDim.y + threadIdx.y; // quadrature points

  if (idx >= n_x)
    return;

  // variable that need to be summed
  T out[4];
  T l = log_fwdk_c[idx];

  // extract data for the thread
  const T4<T> x_thread = load4(x, idy, n_y);
  const T4<T> ir = load4(integrand_real, idy, n_y);
  const T4<T> ii = load4(integrand_imag, idy, n_y);

  int loc = 4 * idy;
  out[0] =
      (loc >= n_y) ? T(0.0) : phase_integrand<T>(l, x_thread.x, ir.x, ii.x);
  out[1] =
      (loc + 1 >= n_y) ? T(0.0) : phase_integrand<T>(l, x_thread.y, ir.y, ii.y);
  out[2] =
      (loc + 2 >= n_y) ? T(0.0) : phase_integrand<T>(l, x_thread.z, ir.z, ii.z);
  out[3] =
      (loc + 3 >= n_y) ? T(0.0) : phase_integrand<T>(l, x_thread.w, ir.w, ii.w);

  // Reduce within the block using cub::BlockReduce
  T block_result = BlockReduce(temp_storage).Sum(out);

  // Write the block result to output (thread 0 of each block writes)
  if (threadIdx.y == 0) {
    atomicAdd(&output[idx], block_result);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#define INSTANTIATE_INTEGRAND_KERNEL(bits, type, itype)                        \
  extern "C" __global__ void integrand_quadrature_##itype##_##bits(            \
      type *x, type *w, int n, type alpha, type t, type v0, type v0b,          \
      type kappa, type theta, type sigma, type rho, type c, type *out_real,    \
      type *out_imag) {                                                        \
    integrand_quadrature<type, IntegrandType::itype>(                          \
        x, w, n, alpha, t, v0, v0b, kappa, theta, sigma, rho, c, out_real,     \
        out_imag);                                                             \
  }

INSTANTIATE_INTEGRAND_KERNEL(32, float, PDF)
INSTANTIATE_INTEGRAND_KERNEL(64, double, PDF)
INSTANTIATE_INTEGRAND_KERNEL(32, float, CDF)
INSTANTIATE_INTEGRAND_KERNEL(64, double, CDF)
INSTANTIATE_INTEGRAND_KERNEL(32, float, PRICE)
INSTANTIATE_INTEGRAND_KERNEL(64, double, PRICE)

#define INSTANTIATE_INTEGRAL_KERNEL(bits, type)                                \
  extern "C" __global__ void integral_quadrature_##bits(                       \
      const type *log_fwdk_c, const type *integrand_real,                      \
      const type *integrand_imag, const type *x, const int n_x, const int n_y, \
      type *output) {                                                          \
    integral_quadrature<type, N_BLOCKS_QUAD>(                                  \
        log_fwdk_c, integrand_real, integrand_imag, x, n_x, n_y, output);      \
  }

INSTANTIATE_INTEGRAL_KERNEL(32, float)
INSTANTIATE_INTEGRAL_KERNEL(64, double)
