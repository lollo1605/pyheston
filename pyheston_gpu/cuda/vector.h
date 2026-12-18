#pragma once
#include <thrust/complex.h>
using thrust::complex;

template <typename T> struct alignas(sizeof(complex<T>) * 2) complex2 {
  complex<T> x;
  complex<T> y;
};

template <typename T> struct alignas(sizeof(complex<T>) * 4) complex4 {
  complex<T> x;
  complex<T> y;
  complex<T> z;
  complex<T> w;
};

template <typename T, int n> struct vec; // dummy
template <> struct vec<float, 2> {
  typedef float2 Type;
};
template <> struct vec<double, 2> {
  typedef double2 Type;
};
template <> struct vec<float, 4> {
  typedef float4 Type;
};
template <> struct vec<double, 4> {
  typedef double4 Type;
};
template <> struct vec<complex<float>, 2> {
  typedef complex2<float> Type;
};
template <> struct vec<complex<double>, 2> {
  typedef complex2<double> Type;
};
template <> struct vec<complex<float>, 4> {
  typedef complex4<float> Type;
};
template <> struct vec<complex<double>, 4> {
  typedef complex4<double> Type;
};

template <typename T> using T2 = typename vec<T, 2>::Type;

template <typename T> using T4 = typename vec<T, 4>::Type;

template <typename T> using CT2 = typename vec<complex<T>, 2>::Type;

template <typename T> using CT4 = typename vec<complex<T>, 4>::Type;

template <typename T>
__device__ inline T4<T> load4(const T *data, int index, int n) {
  // CuPy allocations satisfy the alignment required by T4<T>.
  const int loc = 4 * index;
  T4<T> value{};

  if (loc + 3 < n) {
    value = reinterpret_cast<const T4<T> *>(data)[index];
  } else {
    value.x = loc < n ? data[loc] : T(0.0);
    value.y = loc + 1 < n ? data[loc + 1] : T(0.0);
    value.z = loc + 2 < n ? data[loc + 2] : T(0.0);
    value.w = loc + 3 < n ? data[loc + 3] : T(0.0);
  }

  return value;
}
