#pragma once
#include "vector.h"
#include <cub/cub.cuh>
#include <thrust/complex.h>
using thrust::complex;

inline constexpr int N_BLOCKS_CHEB = 128;

template <typename T> __device__ inline complex<T> factor(T l, T l2, int n) {
  /* Multiplicative factor*/

  T n_ = T(n);
  T c = (T(1.0) - T(2.0) * n_) / (n_ * n_ + l2);
  T real_res = fma(c, n_, T(1.0));
  T imag_res = c * l;

  return complex<T>(real_res, imag_res);
}

template <typename T, int BLOCK_THREADS>
__device__ void integral_chebyshev(const T *log_fwdk_c, const T *cheb_coef_real,
                                   const T *cheb_coef_imag, const int nk,
                                   const int n_cheb, const complex<T> *in,
                                   T *integral) {
  /*
   Calculate the integral using Chebyshev method.

   Note:
   Differently from the CPU case, i_n is (pre)calculated for each block, so that
   we can use parallel scan and reduction directly within the block. For the cpu
   case only i_0 is calculated and all other integrals are obtained via
   recurrence.
  */

  using BlockScan =
      cub::BlockScan<complex<T>, 1, cub::BLOCK_SCAN_WARP_SCANS, BLOCK_THREADS>;
  using BlockReduce =
      cub::BlockReduce<complex<T>, 1, cub::BLOCK_REDUCE_WARP_REDUCTIONS,
                       BLOCK_THREADS>;

  __shared__ union {
    typename BlockScan::TempStorage scan;
    typename BlockReduce::TempStorage reduce;
  } temp_storage;

  const int idx = blockIdx.x * blockDim.x + threadIdx.x; // log_fwdk
  const int idy = blockIdx.y * blockDim.y + threadIdx.y; // n_cheb
  const int id_in = idx * gridDim.y + blockIdx.y;

  if (idx >= nk)
    return;

  // variable for reduction
  complex<T> f[4];
  T l = log_fwdk_c[idx];
  T l2 = l * l;

  int loc = 4 * idy;

  f[0] = (threadIdx.y == 0 || loc >= n_cheb) ? complex<T>(1.0)
                                             : factor<T>(l, l2, loc);
  f[1] = (loc + 1 >= n_cheb) ? complex<T>(1.0) : factor<T>(l, l2, loc + 1);
  f[2] = (loc + 2 >= n_cheb) ? complex<T>(1.0) : factor<T>(l, l2, loc + 2);
  f[3] = (loc + 3 >= n_cheb) ? complex<T>(1.0) : factor<T>(l, l2, loc + 3);

  // Perform inclusive prefix scan within the block using cub::BlockScan
  BlockScan(temp_storage.scan).InclusiveScan(f, f, thrust::multiplies<>());
  __syncthreads();

  const T4<T> cr = load4(cheb_coef_real, idy, n_cheb);
  const T4<T> ci = load4(cheb_coef_imag, idy, n_cheb);

  // Multiply by cheb_coef
  f[0] *= (loc >= n_cheb) ? T(0.0) : complex<T>(cr.x, ci.x);
  f[1] *= (loc + 1 >= n_cheb) ? T(0.0) : complex<T>(cr.y, ci.y);
  f[2] *= (loc + 2 >= n_cheb) ? T(0.0) : complex<T>(cr.z, ci.z);
  f[3] *= (loc + 3 >= n_cheb) ? T(0.0) : complex<T>(cr.w, ci.w);

  complex<T> out = BlockReduce(temp_storage.reduce).Sum(f);

  // Write to storage
  if (threadIdx.y == 0) {
    complex<T> in_ = in[id_in];
    atomicAdd(&integral[idx],
              out.real() * in_.real() - out.imag() * in_.imag());
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#define INSTANTIATE_CHEBYSHEV_KERNELS(bits, type)                              \
  extern "C" __global__ void integral_chebyshev_##bits(                        \
      const type *log_fwdk_c, const type *cheb_coef_real,                      \
      const type *cheb_coef_imag, const int nk, const int n_cheb,              \
      const complex<type> *in, type *integral) {                               \
    integral_chebyshev<type, N_BLOCKS_CHEB>(                                   \
        log_fwdk_c, cheb_coef_real, cheb_coef_imag, nk, n_cheb, in, integral); \
  }

INSTANTIATE_CHEBYSHEV_KERNELS(32, float)
INSTANTIATE_CHEBYSHEV_KERNELS(64, double)
