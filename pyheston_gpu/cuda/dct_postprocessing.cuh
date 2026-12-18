#pragma once
#include <thrust/complex.h>

using thrust::complex;
using thrust::exp;
using thrust::polar;

template <typename T> __device__ inline complex<T> tweak(int j, int n) {
  /* Correction to FFT to get DCT. See Makhoul */

  T inv_2n = T(1.0) / T(n * 2);
  T k = -T(j) * inv_2n;
  T cos_y, sin_y;
  sincospi(k, &sin_y, &cos_y);
  T C = T(2.0) * inv_2n;
  complex<T> res(C * cos_y, C * sin_y);
  return res;
}

template <typename T>
__device__ void postprocessing(complex<T> *x, int n_max, int n, T *out_real,
                               T *out_imag) {
  /* Post-process the FFT result to get DCT-II.*/

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_max)
    return;

  complex<T> _twi = tweak<T>(idx, n);
  if (idx == 0) {
    complex<T> out = x[0] * _twi;
    out_real[0] = out.real();
    out_imag[0] = out.imag();
  } else {
    int i = n - idx;
    complex<T> amb = x[idx] - x[i];
    complex<T> apb = x[idx] + x[i];

    // process data in place
    complex<T> out_idx =
        complex<T>(_twi.real() * apb.real() - _twi.imag() * amb.imag(),
                   _twi.real() * apb.imag() + _twi.imag() * amb.real());
    complex<T> out_i =
        complex<T>(-_twi.real() * amb.imag() - _twi.imag() * apb.real(),
                   _twi.real() * amb.real() - _twi.imag() * apb.imag());
    out_real[idx] = out_idx.real();
    out_imag[idx] = out_idx.imag();
    out_real[i] = out_i.real();
    out_imag[i] = out_i.imag();
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#define INSTANTIATE_POSTPROCESSING_KERNEL(bits, type)                          \
  extern "C" __global__ void postprocessing_##bits(                            \
      complex<type> *x, int n_max, int n, type *out_real, type *out_imag) {    \
    postprocessing<type>(x, n_max, n, out_real, out_imag);                     \
  }

INSTANTIATE_POSTPROCESSING_KERNEL(32, float)
INSTANTIATE_POSTPROCESSING_KERNEL(64, double)
