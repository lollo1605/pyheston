#pragma once
#include <thrust/complex.h>

using thrust::abs;
using thrust::complex;
using thrust::exp;

template <typename T> __device__ inline complex<T> expm1(complex<T> z) {
  /* Complex exp(z) - 1 */

  // expm1 of real part
  T expm1_x = expm1(z.real());

  T cos_y, sin_y, cosm1_y;
  sincos(z.imag(), &sin_y, &cos_y);

  if (cos_y >= T(0.0)) {
    cosm1_y = -(sin_y * sin_y) / (cos_y + T(1.0));
  } else {
    cosm1_y = cos_y - T(1.0);
  }

  // result
  complex<T> res(expm1_x * cos_y + cosm1_y, expm1_x * sin_y + sin_y);

  return res;
}

template <typename T> __device__ inline complex<T> expm1_x(complex<T> z) {
  /* Complex (exp(z) - 1) / z */
  complex<T> res;

  // split cases
  if (z == complex<T>(0.0)) {
    res = complex<T>(1.0);
  } else {
    res = expm1<T>(z) / z;
  }

  return res;
}

template <typename T>
__device__ inline complex<T> expm1mx_x2_series(complex<T> z) {
  /* Series expansion of (exp(z) -1 - z) / z ** 2 */
  complex<T> res(0.5);
  complex<T> res_;
  complex<T> c(0.5);

  // series expansion
  for (int i = 3; i < 100; i++) {
    c *= z / i;
    res_ = res + c;

    if (res_ == res) {
      break;
    } else {
      res = res_;
    }
  }

  return res;
}

template <typename T> __device__ inline complex<T> expm1mx_x2(complex<T> z) {
  /* Complex (exp(z) -1 - z) / z ** 2 */
  complex<T> res;

  if (abs(z) >= T(0.01)) {
    // handle cases far from origin
    res = (expm1<T>(z) - z) / z / z;

  } else {
    // series expansion near the origin
    res = expm1mx_x2_series(z);
  }

  return res;
}

template <typename T> __device__ inline complex<T> log1p(complex<T> z) {
  /* Complex log(1 + z) */
  complex<T> res;

  // |1 + x|**2 - 1
  T norm2_min_1 = z.real() * (T(2.0) + z.real()) + z.imag() * z.imag();

  // result
  res = complex<T>(log1p(norm2_min_1) / T(2.0),
                   atan2(z.imag(), T(1.0) + z.real()));
  return res;
}

template <typename T>
__device__ inline complex<T> logp1mx_x_series(complex<T> z) {
  /* Series expansion of (log(1 + z) - z) / z */
  complex<T> res(0.0);

  // series expansion near the origin
  complex<T> z_(1.0);
  complex<T> res_;
  int c = 1;

  // series expansion
  for (int i = 2; i < 100; i++) {
    z_ *= z;
    c *= -1;
    res_ = res + c * z_ / i;

    if (res_ == res) {
      break;
    } else {
      res = res_;
    }
  }

  return res;
}

template <typename T> __device__ inline complex<T> logp1mx_x(complex<T> z) {
  /* Complex (log(1 + z) - z) / z */
  complex<T> res;

  if (abs(z) >= T(0.01)) {
    // handle cases far from origin
    res = (log1p<T>(z) - z) / z;

  } else {
    // series expansion near the origin
    res = logp1mx_x_series(z);
  }

  return res;
}
