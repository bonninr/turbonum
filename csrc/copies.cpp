// Copies of large arrays: a.copy(), a[1:] = b, concatenate, fills, and choices
// between two arrays or numbers.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "copies.h"
#include "loop.h"
#include "method.h"
#include "pool.h"
#include "stream.h"

namespace turbo {
namespace {

struct Word16 {
  std::uint64_t part[2];
};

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

bool plain(PyArrayObject* a) {
  const int type = PyArray_TYPE(a);
  return (type == NPY_BOOL || PyTypeNum_ISNUMBER(type) || type == NPY_DATETIME || type == NPY_TIMEDELTA) && type != NPY_LONGDOUBLE && type != NPY_CLONGDOUBLE;
}

npy_intp pieces_of(npy_intp bytes) {
  return threads() < 2 || is_inline() ? 1 : evenly(std::clamp<npy_intp>(bytes >> 18, 1, 2 * threads()));
}

// Two arrays of one shape, neighbouring axes joined where both walk on.
struct Walk {
  int axes = 0;
  std::array<npy_intp, NPY_MAXDIMS> dims{}, to{}, from{};
  npy_intp size = 0, total = 1;

  Walk(PyArrayObject* t, PyArrayObject* f) : size(PyArray_ITEMSIZE(t)) {
    for (int k = PyArray_NDIM(t); k-- > 0;) {  // innermost first
      const npy_intp d = PyArray_DIM(t, k), a = PyArray_STRIDE(t, k), b = PyArray_STRIDE(f, k);
      total *= d;
      if (d == 1) continue;
      if (axes) {
        const auto last = static_cast<std::size_t>(axes - 1);
        if (a == to[last] * dims[last] && b == from[last] * dims[last]) {
          dims[last] *= d;
          continue;
        }
      }
      const auto at = static_cast<std::size_t>(axes++);
      dims[at] = d;
      to[at] = a;
      from[at] = b;
    }
    if (!axes) {
      axes = 1;
      dims[0] = 1;
      to[0] = from[0] = size;
    }
  }
};

// What a walk moves through the caches: items that lie apart bring a line each.
npy_intp traffic(const Walk& w) {
  const npy_intp far = std::max(std::abs(w.to[0]), std::abs(w.from[0]));
  return w.total * std::clamp<npy_intp>(far, w.size, 64);
}

template <class T>
void copy_lines(char* to, const char* from, npy_intp lines, npy_intp n, const Walk& w) {
  const npy_intp ts = w.to[0], fs = w.from[0], tl = w.axes > 1 ? w.to[1] : 0, fl = w.axes > 1 ? w.from[1] : 0;
  constexpr npy_intp kSize = sizeof(T);
  if (ts == kSize && fs == kSize) {
    for (npy_intp l = 0; l < lines; ++l) copy_bytes(to + l * tl, from + l * fl, static_cast<std::size_t>(n * kSize));
    return;
  }
  // In tiles: where one side walks along lines, the other one jumps.
  const npy_intp tile = lines == 1 ? std::max<npy_intp>(n, 1) : 64 / std::min<npy_intp>(kSize, 8) * 2;
  for (npy_intp i = 0; i < n; i += tile) {
    const npy_intp end = std::min(n, i + tile);
    for (npy_intp l = 0; l < lines; ++l) {
      char* t = to + l * tl;
      const char* f = from + l * fl;
      if (ts == kSize)
        for (npy_intp k = i; k < end; ++k) reinterpret_cast<T*>(t)[k] = *reinterpret_cast<const T*>(f + k * fs);
      else
        for (npy_intp k = i; k < end; ++k) *reinterpret_cast<T*>(t + k * ts) = *reinterpret_cast<const T*>(f + k * fs);
    }
  }
}

template <class T>
void copy(char* to, const char* from, const Walk& w) {
  const npy_intp line = w.dims[0], lines = w.total / line, pieces = pieces_of(traffic(w));
  const bool whole = lines >= 4 * pieces;
  run(static_cast<int>(pieces), [&](int t) {
    npy_intp lo, hi;  // items
    if (whole) lo = lines * t / pieces * line, hi = lines * (t + 1) / pieces * line;
    else lo = t ? w.total * t / pieces & ~npy_intp{63} : 0, hi = t + 1 == pieces ? w.total : w.total * (t + 1) / pieces & ~npy_intp{63};
    while (lo < hi) {
      npy_intp row = lo / line;
      const npy_intp column = lo - row * line;
      npy_intp many = 1, n = std::min(line - column, hi - lo);
      if (column == 0 && n == line && w.axes > 1) many = std::min<npy_intp>({(hi - lo) / line, w.dims[1] - row % w.dims[1], 32});
      npy_intp a = column * w.to[0], b = column * w.from[0];
      for (int k = 1; k < w.axes && row; ++k) {
        const auto x = static_cast<std::size_t>(k);
        a += row % w.dims[x] * w.to[x];
        b += row % w.dims[x] * w.from[x];
        row /= w.dims[x];
      }
      copy_lines<T>(to + a, from + b, many, n, w);
      lo += many * n;
    }
  });
}

std::pair<const char*, const char*> extent(PyArrayObject* a) {
  const char *lo = PyArray_BYTES(a), *hi = lo + PyArray_ITEMSIZE(a);
  for (int i = 0; i < PyArray_NDIM(a); ++i) {
    const npy_intp reach = (PyArray_DIM(a, i) - 1) * PyArray_STRIDE(a, i);
    (reach < 0 ? lo : hi) += reach;
  }
  return {lo, hi};
}

bool in_rows(PyArrayObject* a) {
  npy_intp after = 1;
  for (int k = PyArray_NDIM(a); k-- > 0;) {
    if (PyArray_DIM(a, k) == 1) continue;
    if (PyArray_STRIDE(a, k) < after) return false;
    after = PyArray_STRIDE(a, k);
  }
  return true;
}

// ---- a.copy()

npy_intp g_copies = 0;

PyObject* copied(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);
Method g_copy{"copy", &copied};

PyObject* copied(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  auto* a = reinterpret_cast<PyArrayObject*>(self);
  if (count == 0 && !names && PyArray_CheckExact(self) && PyArray_NBYTES(a) >= kLeastCopy && plain(a)) {
    PyObject* made = PyArray_NewLikeArray(a, NPY_CORDER, nullptr, 0);
    if (!made) return nullptr;
    if (copy_all(reinterpret_cast<PyArrayObject*>(made), a)) return made;
    Py_DECREF(made);
  }
  return g_copy.pass_on(self, args, count, names);
}

// ---- functions

// Short pieces of each array side by side, as np.dstack puts them: some lines of
// the result at a time, so that each is written once.
bool weave(const std::vector<py::object>& parts, int axis, PyArrayObject* out) {
  constexpr npy_intp kWidest = 256, kSome = 1 << 13;  // bytes
  npy_intp lines = 1, width = PyArray_ITEMSIZE(out);
  for (int k = 0; k < axis; ++k) lines *= PyArray_DIM(out, k);
  npy_intp unit = width;
  for (int k = axis + 1; k < PyArray_NDIM(out); ++k) unit *= PyArray_DIM(out, k);
  width = unit * PyArray_DIM(out, axis);
  if (width > kWidest || lines < 64) return false;
  for (const py::object& p : parts)
    if (!PyArray_IS_C_CONTIGUOUS(reinterpret_cast<PyArrayObject*>(p.ptr()))) return false;
  struct Piece {
    const char* from;
    npy_intp at, bytes;
  };
  std::vector<Piece> pieces;
  npy_intp at = 0;
  for (const py::object& p : parts) {
    auto* a = reinterpret_cast<PyArrayObject*>(p.ptr());
    pieces.push_back({PyArray_BYTES(a), at, PyArray_DIM(a, axis) * unit});
    at += pieces.back().bytes;
  }
  char* to = PyArray_BYTES(out);
  const npy_intp many = pieces_of(2 * lines * width), some = std::max<npy_intp>(kSome / width, 1);
  const py::gil_scoped_release free;
  run(static_cast<int>(many), [&](int t) {
    for (npy_intp lo = lines * t / many, end = lines * (t + 1) / many; lo < end; lo += some) {
      const npy_intp hi = std::min(end, lo + some);
      for (const Piece& p : pieces) {
        const bool known = by_size(p.bytes, [&](auto kind) {
          using T = decltype(kind);
          const T* f = reinterpret_cast<const T*>(p.from);
          char* o = to + p.at;
          for (npy_intp i = lo; i < hi; ++i) std::memcpy(o + i * width, f + i, sizeof(T));
        });
        if (!known)
          for (npy_intp i = lo; i < hi; ++i) std::memcpy(to + i * width + p.at, p.from + i * p.bytes, static_cast<std::size_t>(p.bytes));
      }
    }
  });
  return true;
}

py::object concatenate(const py::sequence& arrays, int axis) {
  const auto n = static_cast<Py_ssize_t>(py::len(arrays));
  std::vector<py::object> parts;
  npy_intp bytes = 0;
  for (Py_ssize_t i = 0; i < n; ++i) {
    parts.push_back(arrays[static_cast<std::size_t>(i)]);
    PyObject* o = parts.back().ptr();
    if (!PyArray_CheckExact(o)) return py::none();
    bytes += PyArray_NBYTES(reinterpret_cast<PyArrayObject*>(o));
  }
  if (n == 0 || bytes < kLeastCopy) return py::none();
  auto* first = reinterpret_cast<PyArrayObject*>(parts[0].ptr());
  const int ndim = PyArray_NDIM(first), type = PyArray_TYPE(first);
  if (axis < 0) axis += ndim;
  if (axis < 0 || axis >= ndim || type == NPY_DATETIME || type == NPY_TIMEDELTA || !plain(first)) return py::none();
  std::array<npy_intp, NPY_MAXDIMS> shape{};
  std::copy_n(PyArray_DIMS(first), ndim, shape.begin());
  shape[static_cast<std::size_t>(axis)] = 0;
  for (const py::object& o : parts) {
    auto* a = reinterpret_cast<PyArrayObject*>(o.ptr());
    if (PyArray_NDIM(a) != ndim || PyArray_TYPE(a) != type || !PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a) || PyArray_SIZE(a) == 0 || !in_rows(a) ||
        PyDataType_METADATA(PyArray_DESCR(a)))
      return py::none();
    for (int k = 0; k < ndim; ++k)
      if (k != axis && PyArray_DIM(a, k) != shape[static_cast<std::size_t>(k)]) return py::none();
    shape[static_cast<std::size_t>(axis)] += PyArray_DIM(a, axis);
  }
  PyObject* made = PyArray_SimpleNew(ndim, shape.data(), type);
  if (!made) throw py::error_already_set();
  py::object out = py::reinterpret_steal<py::object>(made);
  auto* o = reinterpret_cast<PyArrayObject*>(made);
  char* to = PyArray_BYTES(o);
  if (weave(parts, axis, o)) {
    ++g_copies;
    return out;
  }
  for (const py::object& part : parts) {
    auto* a = reinterpret_cast<PyArrayObject*>(part.ptr());
    PyArray_Descr* d = PyArray_DESCR(o);
    Py_INCREF(d);
    const py::object view = py::reinterpret_steal<py::object>(
        PyArray_NewFromDescr(&PyArray_Type, d, ndim, PyArray_DIMS(a), PyArray_STRIDES(o), to, NPY_ARRAY_WRITEABLE | NPY_ARRAY_ALIGNED, nullptr));
    if (!view) throw py::error_already_set();
    auto* v = reinterpret_cast<PyArrayObject*>(view.ptr());
    if (!copy_all(v, a) && PyArray_CopyInto(v, a) < 0) throw py::error_already_set();
    to += PyArray_DIM(a, axis) * PyArray_STRIDE(o, axis);
  }
  ++g_copies;
  return out;
}

// pick ? x : y, where x and y are arrays without gaps or one item each. The
// arrays may have axes before those of `pick`, which is then used again and again.
py::object choose_any(const py::array& pick, const py::array& x, const py::array& y) {
  auto *p = reinterpret_cast<PyArrayObject*>(pick.ptr()), *a = reinterpret_cast<PyArrayObject*>(x.ptr()), *b = reinterpret_cast<PyArrayObject*>(y.ptr());
  PyArrayObject* shape = PyArray_NDIM(a) ? a : PyArray_NDIM(b) ? b : p;
  const npy_intp n = PyArray_SIZE(shape), size = PyArray_ITEMSIZE(a), period = PyArray_SIZE(p);
  const int before = PyArray_NDIM(shape) - PyArray_NDIM(p);
  if (before < 0 || !PyArray_CompareLists(PyArray_DIMS(shape) + before, PyArray_DIMS(p), PyArray_NDIM(p)) || period == 0) return py::none();
  if (PyArray_TYPE(p) != NPY_BOOL || PyArray_TYPE(a) != PyArray_TYPE(b) || !plain(a) || !PyArray_IS_C_CONTIGUOUS(p)) return py::none();
  for (PyArrayObject* v : {a, b})
    if (!PyArray_ISALIGNED(v) || !PyArray_ISNOTSWAPPED(v) || !PyArray_IS_C_CONTIGUOUS(v) ||
        (PyArray_NDIM(v) && (PyArray_NDIM(v) != PyArray_NDIM(shape) || !PyArray_CompareLists(PyArray_DIMS(v), PyArray_DIMS(shape), PyArray_NDIM(v)))))
      return py::none();
  PyObject* made = PyArray_SimpleNew(PyArray_NDIM(shape), PyArray_DIMS(shape), PyArray_TYPE(a));
  if (!made) throw py::error_already_set();
  py::object out = py::reinterpret_steal<py::object>(made);
  char* to = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  const bool one_a = PyArray_NDIM(a) == 0, one_b = PyArray_NDIM(b) == 0;
  const npy_intp bytes = n * (1 + size * (3 - one_a - one_b));
  const bool past = worth_streaming(static_cast<std::size_t>(bytes));
  bool known;
  {
    const py::gil_scoped_release free;
    known = by_size(size, [&](auto kind) {
      using T = decltype(kind);
      const npy_intp pieces = pieces_of(bytes);
      const auto* m = reinterpret_cast<const std::uint8_t*>(PyArray_BYTES(p));
      const T *s = reinterpret_cast<const T*>(PyArray_BYTES(a)), *u = reinterpret_cast<const T*>(PyArray_BYTES(b));
      run(static_cast<int>(pieces), [&](int t) {
        write_blocks(reinterpret_cast<T*>(to), n * t / pieces, n * (t + 1) / pieces, past, [&](T* o, std::int64_t i, std::int64_t end) {
          for (std::int64_t many; i < end; i += many, o += many) {
            many = std::min<std::int64_t>(end - i, period - i % period);
            const std::uint8_t* q = m + i % period;
            if (one_a && one_b) {
              const T v = *s, w = *u;
              for (std::int64_t k = 0; k < many; ++k) o[k] = q[k] ? v : w;
            } else if (one_a) {
              const T v = *s;
              const T* w = u + i;
              for (std::int64_t k = 0; k < many; ++k) o[k] = q[k] ? v : w[k];
            } else if (one_b) {
              const T w = *u;
              const T* v = s + i;
              for (std::int64_t k = 0; k < many; ++k) o[k] = q[k] ? v[k] : w;
            } else {
              const T *v = s + i, *w = u + i;
              for (std::int64_t k = 0; k < many; ++k) {
                const T c = v[k], d = w[k];
                o[k] = q[k] ? c : d;
              }
            }
          }
        });
      });
    });
  }
  return known ? out : py::none();
}

// numpy.copyto(to, value, casting="unsafe") for one number.
bool fill_with(const py::array& to, const py::handle& value) {
  auto* a = reinterpret_cast<PyArrayObject*>(to.ptr());
  PyObject* v = value.ptr();
  if (!(PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyBool_Check(v) || PyArray_IsScalar(v, Number) || PyArray_IsScalar(v, Bool))) return false;
  if (PyArray_NBYTES(a) < kLeastCopy || !plain(a) || !PyArray_ISBEHAVED(a) || !PyArray_IS_C_CONTIGUOUS(a)) return false;
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  const py::object one = py::reinterpret_steal<py::object>(PyArray_FromAny(v, d, 0, 0, NPY_ARRAY_FORCECAST, nullptr));
  if (!one) throw py::error_already_set();
  auto* o = reinterpret_cast<PyArrayObject*>(one.ptr());
  return PyArray_NDIM(o) == 0 && PyArray_TYPE(o) == PyArray_TYPE(a) && fill_all(a, PyArray_BYTES(o));
}

}  // namespace

bool copy_all(PyArrayObject* to, PyArrayObject* from) {
  const npy_intp bytes = PyArray_NBYTES(from);
  if (bytes < kLeastCopy || !plain(from) || PyArray_TYPE(to) != PyArray_TYPE(from) || PyArray_ITEMSIZE(to) != PyArray_ITEMSIZE(from) ||
      !PyArray_ISBEHAVED(to) || !PyArray_ISALIGNED(from) || !PyArray_ISNOTSWAPPED(from) || PyArray_NDIM(to) != PyArray_NDIM(from) ||
      !PyArray_CompareLists(PyArray_DIMS(to), PyArray_DIMS(from), PyArray_NDIM(to)))
    return false;
  if ((PyArray_TYPE(to) == NPY_DATETIME || PyArray_TYPE(to) == NPY_TIMEDELTA) && !PyArray_EquivTypes(PyArray_DESCR(to), PyArray_DESCR(from))) return false;
  const auto a = extent(to), b = extent(from);
  if (a.first < b.second && b.first < a.second) return false;
  const Walk walk(to, from);
  bool known;
  Py_BEGIN_ALLOW_THREADS
  known = by_size(walk.size, [&](auto kind) { copy<decltype(kind)>(PyArray_BYTES(to), PyArray_BYTES(from), walk); });
  Py_END_ALLOW_THREADS
  g_copies += known;
  return known;
}

// The same for an array whose items lie apart.
bool fill_apart(PyArrayObject* to, const char* item) {
  const Walk w(to, to);
  // Nothing waits for these writes: they take half a nanosecond each.
  const npy_intp pieces = pieces_of(std::max(w.total * w.size, w.total * 4));
  if (pieces < 2 || !plain(to) || !PyArray_ISBEHAVED(to)) return false;
  bool known;
  Py_BEGIN_ALLOW_THREADS
  known = by_size(w.size, [&](auto kind) {
    using T = decltype(kind);
    T v;
    std::memcpy(&v, item, sizeof(T));
    run(static_cast<int>(pieces), [&](int t) {
      for (npy_intp lo = w.total * t / pieces, hi = w.total * (t + 1) / pieces; lo < hi;) {
        npy_intp row = lo / w.dims[0];
        const npy_intp column = lo - row * w.dims[0], n = std::min(w.dims[0] - column, hi - lo), step = w.to[0];
        char* o = PyArray_BYTES(to) + column * step;
        for (int k = 1; k < w.axes && row; ++k) {
          const auto x = static_cast<std::size_t>(k);
          o += row % w.dims[x] * w.to[x];
          row /= w.dims[x];
        }
        if (step == static_cast<npy_intp>(sizeof(T))) std::fill_n(reinterpret_cast<T*>(o), n, v);
        else for (npy_intp i = 0; i < n; ++i) *reinterpret_cast<T*>(o + i * step) = v;
        lo += n;
      }
    });
  });
  Py_END_ALLOW_THREADS
  g_copies += known;
  return known;
}

bool fill_all(PyArrayObject* to, const char* item) {
  const npy_intp n = PyArray_SIZE(to), bytes = PyArray_NBYTES(to);
  if (!PyArray_IS_C_CONTIGUOUS(to)) return fill_apart(to, item);
  const npy_intp pieces = pieces_of(bytes);
  if (pieces < 2) return false;
  const bool past = worth_streaming(static_cast<std::size_t>(bytes));
  bool known;
  Py_BEGIN_ALLOW_THREADS
  known = by_size(PyArray_ITEMSIZE(to), [&](auto kind) {
    using T = decltype(kind);
    T v;
    std::memcpy(&v, item, sizeof(T));
    run(static_cast<int>(pieces), [&](int t) {
      write_blocks(reinterpret_cast<T*>(PyArray_BYTES(to)), n * t / pieces, n * (t + 1) / pieces, past, [&](T* o, std::int64_t i, std::int64_t end) { std::fill_n(o, end - i, v); });
    });
  });
  Py_END_ALLOW_THREADS
  g_copies += known;
  return known;
}

void add_copies(py::module_& m) {
  m.def("concatenate", &concatenate, py::arg("arrays"), py::arg("axis"));
  m.def("choose_any", &choose_any, py::arg("pick"), py::arg("x"), py::arg("y"));
  m.def("fill_with", &fill_with, py::arg("to"), py::arg("value"));
  m.def("take_copy", [] { g_copy.take(&PyArray_Type); });
  m.def("give_back_copy", [] { g_copy.give_back(&PyArray_Type); });
  m.def("copies", [] { return g_copies; });
}

}  // namespace turbo
