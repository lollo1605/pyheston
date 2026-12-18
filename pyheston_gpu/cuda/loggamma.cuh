#pragma once
#include "common.cuh"
#include <math_constants.h>
#include <thrust/complex.h>

inline constexpr double LOGPI = 1.1447298858494001741434262; // log(pi)
inline constexpr double HLOG2PI = 0.918938533204672742;      // log(2*pi)/2
inline constexpr double LOG4 = 1.3862943611198906;           // log(4)
inline constexpr double SMALLX = 7.0;
inline constexpr double SMALLY = 7.0;
inline constexpr double TAYLOR_RADIUS = 0.2;

using thrust::abs;
using thrust::complex;
using thrust::conj;
using thrust::exp;
using thrust::log;
using thrust::sin;
using thrust::sqrt;

// Stirling series coefficients for log-Gamma. Reverse order
// The coefficients are B[2*n]/(2*n*(2*n - 1)) where B[2*n] is the (2*n)th
// Bernoulli number
template <typename T> __device__ __constant__ T stirling_coeffs[8];

template <>
__device__ __constant__ double stirling_coeffs<double>[8] = {
    -2.955065359477124183E-2,  6.4102564102564102564E-3,
    -1.9175269175269175269E-3, 8.4175084175084175084E-4,
    -5.952380952380952381E-4,  7.9365079365079365079E-4,
    -2.7777777777777777778E-3, 8.3333333333333333333E-2};

template <>
__device__ __constant__ float stirling_coeffs<float>[8] = {
    -2.955065359477124183E-2f,  6.4102564102564102564E-3f,
    -1.9175269175269175269E-3f, 8.4175084175084175084E-4f,
    -5.952380952380952381E-4f,  7.9365079365079365079E-4f,
    -2.7777777777777777778E-3f, 8.3333333333333333333E-2f};

// Taylor series coefficients for log-Gamma around z = 1. Reverse order
template <typename T> __device__ __constant__ T taylor_coeffs[23];

template <>
__device__ __constant__ double taylor_coeffs<double>[23] = {
    -4.3478266053040259361E-2, 4.5454556293204669442E-2,
    -4.7619070330142227991E-2, 5.000004769810169364E-2,
    -5.2631679379616660734E-2, 5.5555767627403611102E-2,
    -5.8823978658684582339E-2, 6.2500955141213040742E-2,
    -6.6668705882420468033E-2, 7.1432946295361336059E-2,
    -7.6932516411352191473E-2, 8.3353840546109004025E-2,
    -9.0954017145829042233E-2, 1.0009945751278180853E-1,
    -1.1133426586956469049E-1, 1.2550966952474304242E-1,
    -1.4404989676884611812E-1, 1.6955717699740818995E-1,
    -2.0738555102867398527E-1, 2.7058080842778454788E-1,
    -4.0068563438653142847E-1, 8.2246703342411321824E-1,
    -5.7721566490153286061E-1};

template <>
__device__ __constant__ float taylor_coeffs<float>[23] = {
    -4.3478266053040259361E-2f, 4.5454556293204669442E-2f,
    -4.7619070330142227991E-2f, 5.000004769810169364E-2f,
    -5.2631679379616660734E-2f, 5.5555767627403611102E-2f,
    -5.8823978658684582339E-2f, 6.2500955141213040742E-2f,
    -6.6668705882420468033E-2f, 7.1432946295361336059E-2f,
    -7.6932516411352191473E-2f, 8.3353840546109004025E-2f,
    -9.0954017145829042233E-2f, 1.0009945751278180853E-1f,
    -1.1133426586956469049E-1f, 1.2550966952474304242E-1f,
    -1.4404989676884611812E-1f, 1.6955717699740818995E-1f,
    -2.0738555102867398527E-1f, 2.7058080842778454788E-1f,
    -4.0068563438653142847E-1f, 8.2246703342411321824E-1f,
    -5.7721566490153286061E-1f};

template <typename T>
__device__ inline complex<T> loggamma_stirling(complex<T> z) {
  /* Stirling series for log-Gamma
   *
   * The coefficients are B[2*n]/(2*n*(2*n - 1)) where B[2*n] is the
   * (2*n)th Bernoulli number. See (1.1) in [1].
   */
  complex<T> rz = T(1.0) / z;
  complex<T> rzz = rz / z;

  // Evaluate polynomial using Horner's method
  complex<T> poly_result = stirling_coeffs<T>[0] * rzz + stirling_coeffs<T>[1];

#pragma unroll
  for (int i = 2; i < 8; i++) {
    poly_result = poly_result * rzz + stirling_coeffs<T>[i];
  }

  return (z - T(0.5)) * log(z) - z + T(HLOG2PI) + rz * poly_result;
}

template <typename T>
__device__ inline complex<T> loggamma_recurrence(complex<T> z) {
  /* Backward recurrence relation.
   *
   * See Proposition 2.2 in [1] and the Julia implementation [2].
   */
  int signflips = 0;
  bool sb = false;
  complex<T> shiftprod = z;

  z += T(1.0);
  while (z.real() <= T(SMALLX)) {
    shiftprod *= z;
    z += T(1.0);

    // count sign change
    bool nsb = shiftprod.imag() < T(0.0);
    signflips += nsb && !sb;
    sb = nsb;
  }

  return loggamma_stirling<T>(z) - log(shiftprod) -
         signflips * T(2.0) * T(CUDART_PI) * complex<T>(T(0.0), T(1.0));
}

template <typename T>
__device__ inline complex<T> loggamma_taylor(complex<T> z) {
  /* Taylor series for log-Gamma around z = 1.
   *
   * It is
   *
   * loggamma(z + 1) = -gamma*z + zeta(2)*z**2/2 - zeta(3)*z**3/3 ...
   *
   * where gamma is the Euler-Mascheroni constant.
   */
  z -= T(1.0);

  // Evaluate polynomial using Horner's method
  complex<T> result = taylor_coeffs<T>[0] * z + taylor_coeffs<T>[1];

#pragma unroll
  for (int i = 2; i < 23; i++) {
    result = result * z + taylor_coeffs<T>[i];
  }

  return z * result;
}

template <typename T> __device__ complex<T> loggamma(complex<T> z) {
  /* Compute the principal branch of log-Gamma for complex z */

  if (z.imag() == T(0.0)) {
    return complex<T>(lgamma(z.real()));
  }

  else if (z.real() > T(SMALLX) || abs(z.imag()) > T(SMALLY)) {
    return loggamma_stirling<T>(z);
  }

  else if (abs(z - T(1.0)) < T(TAYLOR_RADIUS)) {
    return loggamma_taylor<T>(z);
  }

  else if (abs(z - T(2.0)) < T(TAYLOR_RADIUS)) {
    // Recurrence relation and the Taylor series around 1.
    return log1p<T>(z - T(2.0)) + loggamma_taylor<T>(z - T(1.0));
  }

  else if (z.real() < T(0.1)) {
    // Reflection formula; see Proposition 3.1 in [1]
    T tmp = copysign(T(2.0) * T(CUDART_PI), z.imag()) *
            floor(T(0.5) * z.real() + T(0.25));
    return complex<T>(T(LOGPI), tmp) - log(sin(T(CUDART_PI) * z)) -
           loggamma<T>(T(1.0) - z);
  }

  else if (z.imag() >= T(0.0)) {
    // z.imag() >= 0
    return loggamma_recurrence<T>(z);
  }

  else {
    return conj(loggamma_recurrence<T>(conj(z)));
  }
}

template <typename T>
__device__ void calc_i0(T *log_fwdk_c, int nk, complex<T> *i0) {
  // Calculate the integral i0
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nk)
    return;

  complex<T> omega(T(0.0), -log_fwdk_c[idx]);

  complex<T> lg1 = loggamma(T(2.0) * omega + T(1.0));
  complex<T> lg2 = T(2.0) * loggamma(omega + T(1.0));
  i0[idx] = T(CUDART_PI) * exp(lg1 - lg2 - omega * T(LOG4));
}

template <typename T>
__device__ void calc_in(T *log_fwdk_c, int nk, int degree_step, int ndegree,
                        complex<T> *in) {
  // Calculate the integral in for n = 0, degree_step, 2*degree_step, ...,
  // (ndegree-1)*degree_step
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int idy = blockIdx.y * blockDim.y + threadIdx.y;

  if (idx >= nk || idy >= ndegree)
    return;

  complex<T> omega(T(0.0), -log_fwdk_c[idx]);
  T d = T(idy * degree_step);

  complex<T> lg1 = loggamma(T(2.0) * omega + T(1.0));
  complex<T> lg2 = loggamma(omega + d + T(1.0));
  complex<T> lg3 = (idy == 0) ? lg2 : loggamma(omega - d + T(1.0));

  in[idx * ndegree + idy] =
      T(CUDART_PI) * exp(lg1 - lg2 - lg3 - omega * T(LOG4));
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#define INSTANTIATE_CALC_I_KERNEL(bits, type)                                  \
  extern "C" __global__ void loggamma_kernel_##bits(complex<type> *omega,      \
                                                    complex<type> *out) {      \
    int idx = blockIdx.x * blockDim.x + threadIdx.x;                           \
    out[idx] = loggamma(omega[idx]);                                           \
  }                                                                            \
  extern "C" __global__ void calc_in_##bits(type *log_fwdk_c, int nk,          \
                                            int degree_step, int ndegree,      \
                                            complex<type> *in) {               \
    calc_in<type>(log_fwdk_c, nk, degree_step, ndegree, in);                   \
  }

INSTANTIATE_CALC_I_KERNEL(32, float)
INSTANTIATE_CALC_I_KERNEL(64, double)
