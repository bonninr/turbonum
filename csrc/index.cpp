// a[mask], a[places] and a[mask] = value on all cores.
//
// These go through two pointers in the type of arrays. What is not listed
// here, and every error, goes on to numpy.
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "copies.h"
#include "loop.h"
#include "pool.h"
#include "stream.h"

namespace py = pybind11;

namespace turbo {
namespace {

binaryfunc g_get = nullptr;
objobjargproc g_set = nullptr;
npy_intp g_found = 0;

constexpr int kWarnOnWrite = static_cast<int>(1u << 31);    // numpy's own flag for a result of diagonal() and the like
constexpr npy_intp kLeast = 2048;       // items to look at, for a call to be worth a look
constexpr npy_intp kGrain = 1 << 14;    // items to look at that are worth a thread
constexpr npy_intp kBytes = 1 << 18;    // bytes to copy that are

struct Word16 {
  std::uint64_t part[2];
};

// Calls f with a value of the type that has the size of an item.
template <class F>
bool by_size(npy_intp size, const F& f) {
  switch (size) {
    case 1: return f(std::uint8_t{}), true;
    case 2: return f(std::uint16_t{}), true;
    case 4: return f(std::uint32_t{}), true;
    case 8: return f(std::uint64_t{}), true;
    case 16: return f(Word16{}), true;
    default: return false;
  }
}

bool simple(PyArrayObject* a) {  // items that are nothing but their bytes
  return !PyDataType_REFCHK(PyArray_DESCR(a)) && !PyDataType_HASSUBARRAY(PyArray_DESCR(a)) && PyArray_ITEMSIZE(a) > 0 &&
         PyArray_DESCR(a)->type_num < NPY_NTYPES_LEGACY && PyArray_DESCR(a)->type_num != NPY_VOID;
}

npy_intp share(npy_intp items, npy_intp bytes) {
  if (threads() < 2 || is_inline()) return 1;
  return std::clamp<npy_intp>(std::max(items / kGrain, bytes / kBytes), 1, 3 * threads());
}

npy_intp count_true(const std::uint8_t* m, npy_intp n) {
  npy_intp count = 0;
  while (n > 0) {
    const npy_intp part = std::min<npy_intp>(n, 255);
    std::uint8_t some = 0;
    for (npy_intp i = 0; i < part; ++i) some = static_cast<std::uint8_t>(some + (m[i] != 0));
    count += some;
    m += part;
    n -= part;
  }
  return count;
}

std::uint64_t eight(const std::uint8_t* m) {
  std::uint64_t v;
  std::memcpy(&v, m, 8);
  return v;
}

// The items of `a` where the mask is true, `count` of them.
template <class T>
void pick(const char* a, const std::uint8_t* m, npy_intp n, char* out, npy_intp count) {
  npy_intp k = 0, i = 0;
  constexpr npy_intp size = sizeof(T);
  while (k < count) {
    if (i + 8 <= n) {
      const std::uint64_t some = eight(m + i);
      if (some == 0) {
        i += 8;
        continue;
      }
      if (some == 0x0101010101010101u) {
        std::memcpy(out + k * size, a + i * size, 8 * sizeof(T));
        k += 8;
        i += 8;
        continue;
      }
      if (k + 8 <= count) {
        for (int j = 0; j < 8; ++j) {
          std::memcpy(out + k * size, a + (i + j) * size, sizeof(T));
          k += m[i + j] != 0;
        }
        i += 8;
        continue;
      }
    }
    if (m[i]) std::memcpy(out + k++ * size, a + i * size, sizeof(T));
    ++i;
  }
}

// a[mask]: for a mask of the shape of `a`, or of its first axis.
PyObject* get_mask(PyArrayObject* a, PyArrayObject* mask) {
  const int ndim = PyArray_NDIM(a), depth = PyArray_NDIM(mask);
  if (!(depth == ndim || depth == 1) || !PyArray_IS_C_CONTIGUOUS(mask) || !PyArray_IS_C_CONTIGUOUS(a) ||
      !PyArray_CompareLists(PyArray_DIMS(a), PyArray_DIMS(mask), depth))
    return nullptr;
  const npy_intp n = PyArray_SIZE(mask);
  npy_intp row = PyArray_ITEMSIZE(a);
  std::array<npy_intp, NPY_MAXDIMS> shape;
  for (int i = depth; i < ndim; ++i) {
    row *= PyArray_DIM(a, i);
    shape[static_cast<std::size_t>(i - depth + 1)] = PyArray_DIM(a, i);
  }
  if (row == 0) return nullptr;
  const auto* m = static_cast<const std::uint8_t*>(PyArray_DATA(mask));
  const char* from = PyArray_BYTES(a);
  const npy_intp pieces = share(n, n * row / 2);
  std::vector<npy_intp> at(static_cast<std::size_t>(pieces) + 1, 0);
  const auto start = [&](npy_intp t) { return n * t / pieces; };
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) { at[static_cast<std::size_t>(t) + 1] = count_true(m + start(t), start(t + 1) - start(t)); });
  Py_END_ALLOW_THREADS
  for (std::size_t t = 1; t < at.size(); ++t) at[t] += at[t - 1];
  shape[0] = at.back();
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  PyObject* made = PyArray_NewFromDescr(&PyArray_Type, d, ndim - depth + 1, shape.data(), nullptr, nullptr, 0, nullptr);
  if (!made) return nullptr;
  char* out = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = start(t), hi = start(t + 1), k = at[static_cast<std::size_t>(t)], count = at[static_cast<std::size_t>(t) + 1] - k;
    if (by_size(row, [&](auto kind) { pick<decltype(kind)>(from + lo * row, m + lo, hi - lo, out + k * row, count); })) return;
    char* to = out + k * row;
    for (npy_intp i = lo; i < hi;) {
      if (!m[i]) {
        ++i;
        continue;
      }
      npy_intp end = i + 1;
      while (end < hi && m[end]) ++end;
      copy_bytes(to, from + i * row, static_cast<std::size_t>((end - i) * row));
      to += (end - i) * row;
      i = end;
    }
  });
  Py_END_ALLOW_THREADS
  return made;
}

// Rows of `size` bytes, `step` apart, from the places given in `index`; false
// if one is outside.
template <class I>
bool take(const char* a, npy_intp rows, npy_intp step, npy_intp size, const char* index, npy_intp n, char* out) {
  const auto place = [&](npy_intp i, std::uint64_t& bad) {
    I v;
    std::memcpy(&v, index + i * static_cast<npy_intp>(sizeof(I)), sizeof(I));
    auto p = static_cast<std::uint64_t>(v);
    if constexpr (std::is_signed_v<I>) p += v < 0 ? static_cast<std::uint64_t>(rows) : 0;
    const bool outside = p >= static_cast<std::uint64_t>(rows);
    bad |= outside;
    return outside ? npy_intp{0} : static_cast<npy_intp>(p);
  };
  std::uint64_t bad = 0;
  const bool one = by_size(size, [&](auto kind) {
    using T = decltype(kind);
    if (step == static_cast<npy_intp>(sizeof(T)))
      for (npy_intp i = 0; i < n; ++i) std::memcpy(out + i * static_cast<npy_intp>(sizeof(T)), a + place(i, bad) * static_cast<npy_intp>(sizeof(T)), sizeof(T));
    else
      for (npy_intp i = 0; i < n; ++i) std::memcpy(out + i * static_cast<npy_intp>(sizeof(T)), a + place(i, bad) * step, sizeof(T));
  });
  if (!one)
    for (npy_intp i = 0; i < n; ++i) std::memcpy(out + i * size, a + place(i, bad) * step, static_cast<std::size_t>(size));
  return !bad;
}

// a[places]: whole numbers in any shape, for rows of `a`.
PyObject* get_places(PyArrayObject* a, PyArrayObject* index) {
  const int ndim = PyArray_NDIM(a), depth = PyArray_NDIM(index);
  if (depth < 1 || depth + ndim - 1 > NPY_MAXDIMS || !PyArray_IS_C_CONTIGUOUS(index) || !PyArray_ISNOTSWAPPED(index)) return nullptr;
  if (ndim > 1 && !PyArray_IS_C_CONTIGUOUS(a)) return nullptr;
  const npy_intp n = PyArray_SIZE(index), rows = PyArray_DIM(a, 0);
  std::array<npy_intp, NPY_MAXDIMS> shape;
  for (int i = 0; i < depth; ++i) shape[static_cast<std::size_t>(i)] = PyArray_DIM(index, i);
  npy_intp size = PyArray_ITEMSIZE(a);
  for (int i = 1; i < ndim; ++i) {
    size *= PyArray_DIM(a, i);
    shape[static_cast<std::size_t>(depth + i - 1)] = PyArray_DIM(a, i);
  }
  if (size == 0 || rows == 0) return nullptr;
  bool (*job)(const char*, npy_intp, npy_intp, npy_intp, const char*, npy_intp, char*) = nullptr;
  const npy_intp width = PyArray_ITEMSIZE(index);
  if (PyArray_ISSIGNED(index)) job = width == 8 ? &take<std::int64_t> : width == 4 ? &take<std::int32_t> : width == 2 ? &take<std::int16_t> : &take<std::int8_t>;
  else job = width == 8 ? nullptr : width == 4 ? &take<std::uint32_t> : width == 2 ? &take<std::uint16_t> : &take<std::uint8_t>;
  if (!job) return nullptr;  // numpy does not take uint64 without a word
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  PyObject* made = PyArray_NewFromDescr(&PyArray_Type, d, depth + ndim - 1, shape.data(), nullptr, nullptr, 0, nullptr);
  if (!made) return nullptr;
  char* out = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  const char *from = PyArray_BYTES(a), *places = PyArray_BYTES(index);
  const npy_intp step = PyArray_STRIDE(a, 0), pieces = share(n, n * size);
  std::atomic<bool> good{true};
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = n * t / pieces, hi = n * (t + 1) / pieces;
    if (!job(from, rows, step, size, places + lo * width, hi - lo, out + lo * size)) good = false;
  });
  Py_END_ALLOW_THREADS
  if (good) return made;
  Py_DECREF(made);
  return nullptr;  // numpy names the place that is outside
}

template <class T>
void fill(char* a, const std::uint8_t* m, npy_intp n, const char* value) {
  T v;
  std::memcpy(&v, value, sizeof v);
  constexpr npy_intp size = sizeof(T);
  npy_intp i = 0;
  for (; i + 32 <= n; i += 32) {
    if ((eight(m + i) | eight(m + i + 8) | eight(m + i + 16) | eight(m + i + 24)) == 0) continue;
    if constexpr (sizeof(T) <= 8) {
      T* o = reinterpret_cast<T*>(a + i * size);
      for (int j = 0; j < 32; ++j) o[j] = m[i + j] ? v : o[j];
    } else {
      for (int j = 0; j < 32; ++j)
        if (m[i + j]) std::memcpy(a + (i + j) * size, &v, sizeof v);
    }
  }
  for (; i < n; ++i)
    if (m[i]) std::memcpy(a + i * size, &v, sizeof v);
}

// a[mask] = one value: 1 if done, 0 for numpy, -1 for an error.
int set_mask(PyArrayObject* a, PyArrayObject* mask, PyObject* value) {
  const int ndim = PyArray_NDIM(a);
  if (PyArray_NDIM(mask) != ndim || !PyArray_IS_C_CONTIGUOUS(mask) || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISBEHAVED(a) ||
      (PyArray_FLAGS(a) & kWarnOnWrite) || !PyArray_CompareLists(PyArray_DIMS(a), PyArray_DIMS(mask), ndim))
    return 0;
  if (!(PyLong_CheckExact(value) || PyFloat_CheckExact(value) || PyBool_Check(value) || PyComplex_CheckExact(value) ||
        PyArray_IsScalar(value, Generic)))
    return 0;
  const npy_intp n = PyArray_SIZE(mask), size = PyArray_ITEMSIZE(a);
  const char *lo = PyArray_BYTES(a), *mask_lo = PyArray_BYTES(mask);
  if (lo < mask_lo + n && mask_lo < lo + n * size && !(lo == mask_lo && size == 1)) return 0;
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  PyObject* made = PyArray_FromAny(value, d, 0, 0, NPY_ARRAY_FORCECAST, nullptr);  // as numpy converts it
  if (!made) return -1;
  auto* one = reinterpret_cast<PyArrayObject*>(made);
  int done = 0;
  if (PyArray_NDIM(one) == 0 && PyArray_TYPE(one) == PyArray_TYPE(a) && PyArray_ITEMSIZE(one) == size) {
    char* to = PyArray_BYTES(a);
    const auto* m = static_cast<const std::uint8_t*>(PyArray_DATA(mask));
    const char* v = PyArray_BYTES(one);
    const npy_intp pieces = share(n, n * size / 2);
    Py_BEGIN_ALLOW_THREADS
    done = by_size(size, [&](auto kind) {
      run(static_cast<int>(pieces), [&](int t) {
        const npy_intp from = n * t / pieces & ~npy_intp{63}, end = t + 1 == pieces ? n : n * (t + 1) / pieces & ~npy_intp{63};
        fill<decltype(kind)>(to + from * size, m + from, end - from, v);
      });
    });
    Py_END_ALLOW_THREADS
  }
  Py_DECREF(made);
  return done;
}

// Whether an index is one that is worth looking at.
PyArrayObject* large(PyObject* self, PyObject* key) {
  if (!PyArray_CheckExact(key) || !PyArray_CheckExact(self)) return nullptr;
  auto* k = reinterpret_cast<PyArrayObject*>(key);
  auto* a = reinterpret_cast<PyArrayObject*>(self);
  if (PyArray_SIZE(k) < kLeast && !(PyArray_NDIM(a) > 1 && PyArray_NDIM(k) == 1 && PyArray_SIZE(k) > 0 && PyArray_DIM(a, 0) > 0 &&
                                    PyArray_SIZE(k) * (PyArray_NBYTES(a) / PyArray_DIM(a, 0)) >= 2 * kBytes))
    return nullptr;
  return PyArray_NDIM(a) > 0 && simple(a) ? k : nullptr;
}

PyObject* get(PyObject* self, PyObject* key) {
  if (PyArrayObject* k = large(self, key)) {
    auto* a = reinterpret_cast<PyArrayObject*>(self);
    PyObject* found = PyArray_TYPE(k) == NPY_BOOL ? get_mask(a, k) : PyArray_ISINTEGER(k) ? get_places(a, k) : nullptr;
    if (found) ++g_found;
    if (found || PyErr_Occurred()) return found;
  }
  return g_get(self, key);
}

bool is_basic(PyObject* key) {
  return PySlice_Check(key) || PyLong_CheckExact(key) || key == Py_Ellipsis || key == Py_None;
}

// a[1:, ::2] = b for a large b: 1 done, 0 numpy's to do.
int set_part(PyObject* self, PyObject* key, PyArrayObject* value) {
  auto* a = reinterpret_cast<PyArrayObject*>(self);
  if (!simple(a) || !PyArray_ISBEHAVED(a) || (PyArray_FLAGS(a) & kWarnOnWrite)) return 0;
  if (PyTuple_CheckExact(key)) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(key); ++i)
      if (!is_basic(PyTuple_GET_ITEM(key, i))) return 0;
  } else if (!is_basic(key)) {
    return 0;
  }
  // Written over itself, as after a[1:] += b: nothing to do there.
  const char *lo = PyArray_BYTES(a), *at = PyArray_BYTES(value);
  if (PyArray_IS_C_CONTIGUOUS(a) && at >= lo && at < lo + PyArray_NBYTES(a)) return 0;
  PyObject* part = g_get(self, key);
  if (!part) {
    PyErr_Clear();  // numpy says it again
    return 0;
  }
  const int done = PyArray_CheckExact(part) && copy_all(reinterpret_cast<PyArrayObject*>(part), value);
  Py_DECREF(part);
  return done;
}

int set(PyObject* self, PyObject* key, PyObject* value) {
  if (value && PyArray_CheckExact(value) && PyArray_CheckExact(self) && PyArray_NBYTES(reinterpret_cast<PyArrayObject*>(value)) >= kLeastCopy &&
      set_part(self, key, reinterpret_cast<PyArrayObject*>(value))) {
    ++g_found;
    return 0;
  }
  if (value) {
    if (PyArrayObject* k = large(self, key); k && PyArray_TYPE(k) == NPY_BOOL) {
      const int done = set_mask(reinterpret_cast<PyArrayObject*>(self), k, value);
      if (done > 0) ++g_found;
      if (done) return done > 0 ? 0 : -1;
    }
  }
  return g_set(self, key, value);
}

}  // namespace

void add_index(py::module_& m) {
  m.def("take_indexing", [] {
    PyMappingMethods* methods = PyArray_Type.tp_as_mapping;
    if (methods->mp_subscript == &get) return;
    g_get = methods->mp_subscript;
    g_set = methods->mp_ass_subscript;
    methods->mp_subscript = &get;
    methods->mp_ass_subscript = &set;
  });
  m.def("give_back_indexing", [] {
    PyMappingMethods* methods = PyArray_Type.tp_as_mapping;
    if (methods->mp_subscript == &get) methods->mp_subscript = g_get;
    if (methods->mp_ass_subscript == &set) methods->mp_ass_subscript = g_set;
  });
  m.def("indexed", [] { return g_found; });
}

}  // namespace turbo
