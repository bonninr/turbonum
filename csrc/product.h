// Kernels for products of matrices of whole numbers.
#pragma once

#include <cstdint>

namespace turbo {

// tile(k, a, b, out, row): out[i * row + j] += the sum over k of a and b, which
// lie in strips of `rows` and `columns` items side by side.
template <class T>
struct Tiles {
  std::int64_t rows, columns;
  void (*tile)(std::int64_t k, const T* a, const T* b, T* out, std::int64_t row);
};
struct Kernels {
  Tiles<std::uint32_t> four;
  Tiles<std::uint64_t> narrow, wide;  // narrow: all items fit 32 bits, with their sign
};
namespace avx2_product {
Kernels kernels();
}
namespace sse4_product {
Kernels kernels();
}

#ifdef Py_PYTHON_H
// one @ two for small matrices and vectors; nullptr without an error for others.
PyObject* little_product(PyObject* one, PyObject* two);
PyObject* quiet_product(PyObject* one, PyObject* two);  // leaves the flags for the caller
#endif

}  // namespace turbo
