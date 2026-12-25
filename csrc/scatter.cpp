// Writes and reads at places given by arrays, where numpy goes one by one
// through a general iterator: ufunc.at, put_along_axis, take_along_axis. And
// ufunc.outer, which is a call of the ufunc in another dress.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "chain.h"
#include "loop.h"
#include "pool.h"
#include "raised.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr int kWarnOnWrite = static_cast<int>(1u << 31);  // numpy's own flag for a result of diagonal() and the like

PyArrayObject* array_of(PyObject* o) { return PyArray_CheckExact(o) ? reinterpret_cast<PyArrayObject*>(o) : nullptr; }

bool are_places(PyArrayObject* i) {
  return PyArray_ISINTEGER(i) && PyArray_ISSIGNED(i) && PyArray_ITEMSIZE(i) == sizeof(npy_intp) && PyArray_IS_C_CONTIGUOUS(i) && PyArray_ISBEHAVED_RO(i);
}

std::pair<const char*, const char*> extent(PyArrayObject* a) {
  const char *lo = PyArray_BYTES(a), *hi = lo + PyArray_ITEMSIZE(a);
  for (int i = 0; i < PyArray_NDIM(a); ++i) {
    const npy_intp reach = (PyArray_DIM(a, i) - 1) * PyArray_STRIDE(a, i);
    (reach < 0 ? lo : hi) += reach;
  }
  return {lo, hi};
}

bool touch(PyArrayObject* a, PyArrayObject* b) {
  const auto x = extent(a), y = extent(b);
  return x.first < y.second && y.first < x.second;
}

// ---- ufunc.at

PyObject *g_at = nullptr, *g_outer = nullptr;  // numpy's methods
npy_intp g_done = 0;

template <class T, bool kMinus>
void add_at(PyArrayObject* a, const std::vector<const npy_intp*>& places, npy_intp n, const T* values, T one) {
  constexpr npy_intp kBlock = 256;
  char* base = PyArray_BYTES(a);
  npy_intp at[kBlock];
  for (npy_intp from = 0; from < n; from += kBlock) {
    const npy_intp some = std::min(kBlock, n - from);
    std::fill_n(at, some, npy_intp{0});
    for (std::size_t k = 0; k < places.size(); ++k) {
      const npy_intp size = PyArray_DIM(a, static_cast<int>(k)), step = PyArray_STRIDE(a, static_cast<int>(k));
      const npy_intp* v = places[k] + from;
      for (npy_intp i = 0; i < some; ++i) at[i] += (v[i] + (v[i] < 0 ? size : 0)) * step;
    }
#if defined(__GNUC__)
    for (npy_intp i = 0; i < some; ++i) __builtin_prefetch(base + at[i], 1);
#endif
    for (npy_intp i = 0; i < some; ++i) {
      T& to = *reinterpret_cast<T*>(base + at[i]);
      const T v = values ? values[from + i] : one;
      if constexpr (std::is_integral_v<T>) {
        using U = std::make_unsigned_t<T>;
        to = static_cast<T>(kMinus ? static_cast<U>(to) - static_cast<U>(v) : static_cast<U>(to) + static_cast<U>(v));
      } else {
        to = kMinus ? to - v : to + v;
      }
    }
  }
}

// 1 done, 0 numpy's to do, -1 with an error set.
int at_places(PyUFuncObject* u, PyObject* const* args) {
  static PyObject *const umath = PyImport_ImportModule("numpy._core.umath");
  static PyObject *const add = umath ? PyObject_GetAttrString(umath, "add") : nullptr, *const subtract = umath ? PyObject_GetAttrString(umath, "subtract") : nullptr;
  const bool minus = reinterpret_cast<PyObject*>(u) == subtract;
  PyArrayObject* a = array_of(args[0]);
  if ((!minus && reinterpret_cast<PyObject*>(u) != add) || !a) return 0;
  const int ndim = PyArray_NDIM(a), type = PyArray_TYPE(a);
  if (ndim == 0 || ndim > 8 || !PyArray_ISBEHAVED(a) || (PyArray_FLAGS(a) & kWarnOnWrite)) return 0;
  PyArrayObject* first = nullptr;
  std::vector<const npy_intp*> places;
  for (int k = 0; k < ndim; ++k) {
    PyObject* o = args[1];
    if (PyTuple_CheckExact(o) && PyTuple_GET_SIZE(o) == ndim) o = PyTuple_GET_ITEM(o, k);
    else if (ndim > 1) return 0;
    PyArrayObject* i = array_of(o);
    if (!i || PyArray_NDIM(i) == 0 || !are_places(i) || touch(a, i)) return 0;
    if (!first) first = i;
    else if (PyArray_NDIM(i) != PyArray_NDIM(first) || !PyArray_CompareLists(PyArray_DIMS(i), PyArray_DIMS(first), PyArray_NDIM(i))) return 0;
    places.push_back(static_cast<const npy_intp*>(PyArray_DATA(i)));
  }
  const npy_intp n = PyArray_SIZE(first);
  if (n < 64 || PyArray_SIZE(a) == 0) return 0;
  PyArrayObject* values = array_of(args[2]);
  double number = 0;
  long long whole = 0;
  if (values) {
    if (PyArray_TYPE(values) != type || !PyArray_IS_C_CONTIGUOUS(values) || !PyArray_ISBEHAVED_RO(values) || PyArray_NDIM(values) != PyArray_NDIM(first) ||
        !PyArray_CompareLists(PyArray_DIMS(values), PyArray_DIMS(first), PyArray_NDIM(first)) || touch(a, values))
      return 0;
  } else if (PyLong_CheckExact(args[2])) {
    int over = 0;
    whole = PyLong_AsLongLongAndOverflow(args[2], &over);
    if (over || std::llabs(whole) > 1LL << 53 || (type != NPY_DOUBLE && type != NPY_INT64)) return 0;
    number = static_cast<double>(whole);
  } else if (PyFloat_CheckExact(args[2]) && type == NPY_DOUBLE) {
    number = PyFloat_AS_DOUBLE(args[2]);
  } else {
    return 0;
  }
  if (type != NPY_DOUBLE && type != NPY_FLOAT && type != NPY_INT64 && type != NPY_INT32) return 0;
  bool good = true;
  int raised = 0;
  Py_BEGIN_ALLOW_THREADS
  for (std::size_t k = 0; k < places.size(); ++k) {
    const npy_intp size = PyArray_DIM(a, static_cast<int>(k));
    std::uint64_t bad = 0;
    for (npy_intp i = 0; i < n; ++i) bad |= static_cast<std::uint64_t>(places[k][i] < -size) | static_cast<std::uint64_t>(places[k][i] >= size);
    good = good && !bad;
  }
  if (good) {
    std::feclearexcept(FE_ALL_EXCEPT);
    const auto go = [&](auto one) {
      using T = decltype(one);
      const T* v = values ? static_cast<const T*>(PyArray_DATA(values)) : nullptr;
      minus ? add_at<T, true>(a, places, n, v, one) : add_at<T, false>(a, places, n, v, one);
    };
    if (type == NPY_DOUBLE) go(number);
    else if (type == NPY_FLOAT) go(0.0f);
    else if (type == NPY_INT64) go(static_cast<std::int64_t>(whole));
    else go(std::int32_t{0});
    raised = std::fetestexcept(FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID);
    std::feclearexcept(FE_ALL_EXCEPT);
  }
  Py_END_ALLOW_THREADS
  if (!good) return 0;
  ++g_done;
  return raised && PyUFunc_GiveFloatingpointErrors(u->name, numpys_flags(raised)) < 0 ? -1 : 1;
}

PyObject* pass_on(PyObject* method, PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  const Py_ssize_t all = count + (names ? PyTuple_GET_SIZE(names) : 0);
  std::vector<PyObject*> own{self};
  own.insert(own.end(), args, args + all);
  return PyObject_Vectorcall(method, own.data(), static_cast<std::size_t>(count + 1), names);
}

PyObject* at_method(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (waiting() && !settle_all()) return nullptr;
  if (count == 3 && !names)
    if (const int done = at_places(reinterpret_cast<PyUFuncObject*>(self), args)) return done > 0 ? Py_NewRef(Py_None) : nullptr;
  return pass_on(g_at, self, args, count, names);
}

// ---- ufunc.outer

PyObject* outer_method(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (waiting() && !settle_all()) return nullptr;
  if (count == 2 && !names && is_taken(self) && reinterpret_cast<PyUFuncObject*>(self)->nin == 2) {
    PyArrayObject *a = array_of(args[0]), *b = array_of(args[1]);
    if (a && b && PyArray_NDIM(a) + PyArray_NDIM(b) <= 8 && PyArray_SIZE(a) * PyArray_SIZE(b) >= 1024) {
      npy_intp shape[8];
      std::copy_n(PyArray_DIMS(a), PyArray_NDIM(a), shape);
      std::fill_n(shape + PyArray_NDIM(a), PyArray_NDIM(b), npy_intp{1});
      PyArray_Dims dims{shape, PyArray_NDIM(a) + PyArray_NDIM(b)};
      PyObject* turned[3] = {nullptr, PyArray_Newshape(a, &dims, NPY_CORDER), args[1]};
      if (!turned[1]) return nullptr;
      PyObject* made = PyObject_Vectorcall(self, turned + 1, 2 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr);
      Py_DECREF(turned[1]);
      return made;
    }
  }
  return pass_on(g_outer, self, args, count, names);
}

PyMethodDef g_methods[2] = {
    {"at", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&at_method)), METH_FASTCALL | METH_KEYWORDS, nullptr},
    {"outer", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&outer_method)), METH_FASTCALL | METH_KEYWORDS, nullptr}};
bool g_taken = false;

void take_places() {
  if (g_taken) return;
  PyObject* dict = PyUFunc_Type.tp_dict;
  static PyObject* const ours[2] = {PyDescr_NewMethod(&PyUFunc_Type, &g_methods[0]), PyDescr_NewMethod(&PyUFunc_Type, &g_methods[1])};
  PyObject** const kept[2] = {&g_at, &g_outer};
  for (int k = 0; k < 2; ++k) {
    PyObject* original = PyDict_GetItemString(dict, g_methods[k].ml_name);
    if (!original || !ours[k]) throw std::runtime_error("turbonum: a method of ufuncs is missing");
    Py_INCREF(original);
    Py_XSETREF(*kept[k], original);
    if (PyDict_SetItemString(dict, g_methods[k].ml_name, ours[k]) < 0) throw py::error_already_set();
  }
  PyType_Modified(&PyUFunc_Type);
  g_taken = true;
}

void give_back_places() {
  if (!g_taken) return;
  PyDict_SetItemString(PyUFunc_Type.tp_dict, "at", g_at);
  PyDict_SetItemString(PyUFunc_Type.tp_dict, "outer", g_outer);
  PyType_Modified(&PyUFunc_Type);
  g_taken = false;
}

// ---- along an axis

// a[places along `axis`] = values, or the items at the places as a new array if
// there are none. Lines along the axis are independent of each other. None if
// that is numpy's to do.
py::object along(const py::array& array, const py::array& indices, const py::object& given, int axis) {
  auto *a = reinterpret_cast<PyArrayObject*>(array.ptr()), *i = reinterpret_cast<PyArrayObject*>(indices.ptr());
  const int ndim = PyArray_NDIM(a);
  if (PyArray_NDIM(i) != ndim || ndim == 0 || ndim > 8 || axis < 0 || axis >= ndim || !are_places(i) || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISBEHAVED_RO(a)) return py::none();
  const int type = PyArray_TYPE(a);
  const npy_intp size = PyArray_ITEMSIZE(a);
  if (!(type == NPY_BOOL || PyTypeNum_ISNUMBER(type)) || (size != 1 && size != 2 && size != 4 && size != 8)) return py::none();
  npy_intp outer = 1, inner = 1;
  for (int k = 0; k < ndim; ++k) {
    if (k == axis) continue;
    if (PyArray_DIM(a, k) != PyArray_DIM(i, k)) return py::none();
    (k < axis ? outer : inner) *= PyArray_DIM(a, k);
  }
  const npy_intp n = PyArray_DIM(a, axis), many = PyArray_DIM(i, axis), total = PyArray_SIZE(i);
  if (total == 0 || n == 0) return py::none();
  const bool writes = !given.is_none();
  py::object made;
  // Steps of the values along the three axes, in bytes.
  npy_intp by[3] = {many * inner * size, inner * size, size};
  char* other = nullptr;
  if (writes) {
    auto* v = reinterpret_cast<PyArrayObject*>(given.ptr());
    if (!PyArray_CheckExact(given.ptr()) || PyArray_TYPE(v) != type || !PyArray_ISBEHAVED_RO(v) || !PyArray_ISWRITEABLE(a) || (PyArray_FLAGS(a) & kWarnOnWrite) || touch(a, i) || touch(a, v))
      return py::none();
    if (PyArray_NDIM(v) == 0) {
      by[0] = by[1] = by[2] = 0;
    } else if (PyArray_NDIM(v) == ndim && PyArray_IS_C_CONTIGUOUS(v)) {
      // All of one shape, or one value for a whole line of the last axes.
      bool same = true, thin = true;
      for (int k = 0; k < ndim; ++k) {
        same = same && PyArray_DIM(v, k) == PyArray_DIM(i, k);
        thin = thin && PyArray_DIM(v, k) == (k > axis ? 1 : PyArray_DIM(i, k));
      }
      if (!same && !thin) return py::none();
      if (!same) by[0] = many * size, by[1] = size, by[2] = 0;
    } else {
      return py::none();
    }
    other = PyArray_BYTES(v);
  } else {
    PyObject* o = PyArray_SimpleNew(ndim, PyArray_DIMS(i), type);
    if (!o) throw py::error_already_set();
    made = py::reinterpret_steal<py::object>(o);
    other = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(o));
  }
  const auto* places = static_cast<const npy_intp*>(PyArray_DATA(i));
  char* base = PyArray_BYTES(a);
  std::atomic<bool> good{true};
  {
    const py::gil_scoped_release free;
    const auto share = [&](npy_intp most) { return threads() < 2 || is_inline() ? npy_intp{1} : std::clamp<npy_intp>(total >> 14, 1, std::min<npy_intp>(most, 2 * threads())); };
    const auto look = [&](npy_intp from, npy_intp some) {
      std::uint64_t bad = 0;
      for (npy_intp k = from; k < from + some; ++k) bad |= static_cast<std::uint64_t>(places[k] < -n) | static_cast<std::uint64_t>(places[k] >= n);
      return !bad;
    };
    const npy_intp checks = share(total);
    run(static_cast<int>(checks), [&](int t) {
      if (!look(total * t / checks, total * (t + 1) / checks - total * t / checks)) good = false;
    });
    if (good) {
      // Pieces are lines of the outer axes, or some columns of the inner ones.
      const bool columns = outer < 2 * threads() && inner > 1;
      const npy_intp tasks = columns ? outer * std::min<npy_intp>(inner, 2 * threads()) : outer, wide = columns ? tasks / outer : 1;
      const npy_intp pieces = share(tasks);
      const auto go = [&](auto kind) {
        using T = decltype(kind);
        run(static_cast<int>(pieces), [&](int t) {
          for (npy_intp task = tasks * t / pieces; task < tasks * (t + 1) / pieces; ++task) {
            const npy_intp o = task / wide, lo = inner * (task % wide) / wide, hi = inner * (task % wide + 1) / wide;
            T* line = reinterpret_cast<T*>(base) + o * n * inner;
            for (npy_intp k = 0; k < many; ++k) {
              const npy_intp* p = places + (o * many + k) * inner;
              char* v = other + o * by[0] + k * by[1];
              for (npy_intp c = lo; c < hi; ++c) {
                T& item = line[(p[c] + (p[c] < 0 ? n : 0)) * inner + c];
                T& out = *reinterpret_cast<T*>(v + c * by[2]);
                if (writes) item = out;
                else out = item;
              }
            }
          }
        });
      };
      if (size == 1) go(std::uint8_t{});
      else if (size == 2) go(std::uint16_t{});
      else if (size == 4) go(std::uint32_t{});
      else go(std::uint64_t{});
    }
  }
  if (!good) return py::none();
  return writes ? py::object(py::bool_(true)) : made;
}

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

void add_scatter(py::module_& m) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  m.def("take_places", &take_places);
  m.def("give_back_places", &give_back_places);
  m.def("places_done", [] { return g_done; });
  m.def("along", &along, py::arg("a"), py::arg("indices"), py::arg("values"), py::arg("axis"));
}

}  // namespace turbo
