// The kernels as Python functions. They take contiguous, aligned, native
// arrays only, which the Python side sees to, and return None for an input
// that is better left to numpy.
#include "kernels.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <numpy/arrayobject.h>

#include "lookup.h"
#include "order.h"
#include "routed.h"

namespace turbo {
namespace {

PyArrayObject* raw(const py::array& a) { return reinterpret_cast<PyArrayObject*>(a.ptr()); }

template <class T>
const T* data(const py::array& a) {
  return static_cast<const T*>(PyArray_DATA(raw(a)));
}
template <class T>
T* target(py::array& a) {
  return static_cast<T*>(PyArray_DATA(raw(a)));
}

py::array like(const py::array& a, i64 n) {
  npy_intp dims[] = {static_cast<npy_intp>(n)};
  PyArray_Descr* d = PyArray_DESCR(raw(a));
  Py_INCREF(d);
  PyObject* made = PyArray_NewFromDescr(&PyArray_Type, d, 1, dims, nullptr, nullptr, 0, nullptr);
  if (!made) throw py::error_already_set();
  return py::reinterpret_steal<py::array>(made);
}

py::array fresh(int type, i64 n) {
  npy_intp dims[] = {static_cast<npy_intp>(n)};
  PyObject* made = PyArray_SimpleNew(1, dims, type);
  if (!made) throw py::error_already_set();
  return py::reinterpret_steal<py::array>(made);
}

template <class F>
auto without_gil(F&& f) {
  py::gil_scoped_release release;
  return f();
}

// f(T{}) for the type of the items; None for types without a kernel.
template <class F>
py::object with_type(const py::array& a, F&& f) {
  const char kind = a.dtype().kind();
  const auto size = a.itemsize();
  if (kind == 'f' && size == 8) return f(double{});
  if (kind == 'f' && size == 4) return f(float{});
  if (kind == 'i' && size == 8) return f(std::int64_t{});
  if (kind == 'i' && size == 4) return f(std::int32_t{});
  if (kind == 'u' && size == 8) return f(std::uint64_t{});
  if (kind == 'u' && size == 4) return f(std::uint32_t{});
  return py::none();
}

py::object sort_array(const py::array& a, bool stable) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    py::array out = like(a, a.size());
    const T* v = data<T>(a);
    T* to = target<T>(out);
    if (!without_gil([&, n = a.size()] { return sort_values(v, n, stable, to); })) return py::none();
    return out;
  });
}

py::object sort_matrix(const py::array& a) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    PyObject* made = PyArray_NewLikeArray(raw(a), NPY_CORDER, nullptr, 0);
    if (!made) throw py::error_already_set();
    py::array out = py::reinterpret_steal<py::array>(made);
    const T* v = data<T>(a);
    T* to = target<T>(out);
    without_gil([&, rows = a.shape(0), length = a.shape(1)] {
      sort_rows(v, rows, length, to);
      return true;
    });
    return out;
  });
}

py::object argsort_array(const py::array& a, bool distinct) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    py::array out = fresh(NPY_INTP, a.size());
    const T* v = data<T>(a);
    i64* to = target<i64>(out);
    if (!without_gil([&, n = a.size()] { return argsort(v, n, distinct, to); })) return py::none();
    return out;
  });
}

py::object select_array(const py::array& a, const std::vector<i64>& places, bool skip_nan) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    const i64 count = static_cast<i64>(places.size());
    py::array out = like(a, count);
    const T* v = data<T>(a);
    T* to = target<T>(out);
    if (!without_gil([&, n = a.size()] { return select(v, n, places.data(), count, skip_nan, to); })) return py::none();
    return out;
  });
}

py::object count_nan(const py::array& a) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    const T* v = data<T>(a);
    return py::int_(without_gil([&, n = a.size()] {
      std::atomic<i64> all{0};
      run_ranges(tasks_for(n), n, [&](int, i64 lo, i64 hi) {
        i64 count = 0;
        for (i64 i = lo; i < hi; ++i) count += Keys<T>::nan(v[i]);
        all += count;
      });
      return all.load();
    }));
  });
}

py::object unique_array(const py::array& a, bool index, bool inverse, bool counts, bool equal_nan) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    const i64 n = a.size();
    const T* v = data<T>(a);
    Unique<T> unique;
    if (!without_gil([&] { return unique.find(v, n, index, inverse, equal_nan); })) return py::none();
    py::list found;
    py::object room = py::none();
    if (unique.wants_room()) {
      py::array all = like(a, n);
      T* to = target<T>(all);
      without_gil([&] {
        unique.sort(v, to);
        return true;
      });
      room = all;
    }
    py::array values = unique.all_distinct() ? py::array(room) : like(a, unique.size());
    found.append(values);
    i64* to[3] = {};
    const auto want = [&](bool wanted, i64*& place, i64 length) {
      if (!wanted) return;
      py::array made = fresh(NPY_INTP, length);
      place = target<i64>(made);
      found.append(made);
    };
    want(index, to[0], unique.size());
    want(inverse, to[1], n);
    want(counts, to[2], unique.size());
    T* first = target<T>(values);
    without_gil([&] {
      unique.read(first, to[0], to[1], to[2]);
      return true;
    });
    return py::tuple(found);
  });
}

py::object isin_array(const py::array& a, const py::array& set, bool invert) {
  return with_type(a, [&](auto zero) -> py::object {
    using T = decltype(zero);
    py::array out = fresh(NPY_BOOL, a.size());
    const T *v = data<T>(a), *s = data<T>(set);
    bool* to = target<bool>(out);
    if (!without_gil([&, n = a.size(), m = set.size()] { return isin(v, n, s, m, invert, to); })) return py::none();
    return out;
  });
}

py::object bincount_array(const py::array& a, i64 least) {
  const auto count = [&](auto zero) -> py::object {
    using T = decltype(zero);
    const T* v = data<T>(a);
    const i64 n = a.size();
    const auto range = without_gil([&] { return extent(v, n); });
    // The largest value first: one more than the largest integer wraps around.
    if (range.first < 0 || range.second >= n / 4 || least > n / 4) return py::none();
    const i64 size = std::max<i64>(least, static_cast<i64>(range.second) + 1);
    py::array out = fresh(NPY_INTP, size);
    i64* to = target<i64>(out);
    without_gil([&] {
      bincount(v, n, to, size);
      return true;
    });
    return out;
  };
  return a.itemsize() == 8 ? count(std::int64_t{}) : count(std::int32_t{});
}

template <class T>
py::object places_of(const py::array& a) {
  const T* v = data<T>(a);
  const auto found = without_gil([&, n = a.size()] { return Nonzero<T>(v, n); });
  py::array out = fresh(NPY_INTP, found.size());
  i64* to = target<i64>(out);
  without_gil([&] {
    found.read(to);
    return true;
  });
  return out;
}

py::object nonzero_array(const py::array& a) {
  if (a.dtype().kind() == 'b') return places_of<bool>(a);
  return with_type(a, [&](auto zero) { return places_of<decltype(zero)>(a); });
}

py::object choose_array(const py::array& pick, const py::array& x, const py::array& y) {
  const auto write = [&](auto zero) -> py::object {
    using U = decltype(zero);  // whole bit patterns: a NaN keeps its own
    py::array out = like(x, x.size());
    const bool* p = data<bool>(pick);
    const U *a = data<U>(x), *b = data<U>(y);
    U* to = target<U>(out);
    without_gil([&, n = x.size()] {
      choose(p, a, b, n, to);
      return true;
    });
    return out;
  };
  return x.itemsize() == 8 ? write(u64{}) : write(u32{});
}

py::object cumsum_array(const py::array& a) {
  py::array out = fresh(NPY_INTP, a.size());
  const i64* v = data<i64>(a);
  i64* to = target<i64>(out);
  without_gil([&, n = a.size()] {
    cumsum(v, n, to);
    return true;
  });
  return out;
}

template <class T>
void take_sort(int type) {
  PyArray_Descr* d = PyArray_DescrFromType(type);
  if (!d) throw py::error_already_set();
  if (const PyArray_ArrFuncs* f = PyDataType_GetArrFuncs(d)) g_sort<T> = f->sort[NPY_QUICKSORT];
  Py_DECREF(d);
}

}  // namespace

void add_kernels(py::module_& m) {
  add_routed(m);
  take_sort<double>(NPY_DOUBLE);
  take_sort<float>(NPY_FLOAT);
  take_sort<std::int64_t>(NPY_INT64);
  take_sort<std::int32_t>(NPY_INT32);
  take_sort<std::uint64_t>(NPY_UINT64);
  take_sort<std::uint32_t>(NPY_UINT32);
  m.def("sort", &sort_array, py::arg("a"), py::arg("stable"));
  m.def("sort_rows", &sort_matrix, py::arg("a"));
  m.def("argsort", &argsort_array, py::arg("a"), py::arg("distinct"));
  m.def("select", &select_array, py::arg("a"), py::arg("places"), py::arg("skip_nan"));
  m.def("count_nan", &count_nan);
  m.def("unique", &unique_array, py::arg("a"), py::arg("index"), py::arg("inverse"), py::arg("counts"),
        py::arg("equal_nan"));
  m.def("isin", &isin_array, py::arg("a"), py::arg("set"), py::arg("invert"));
  m.def("bincount", &bincount_array, py::arg("a"), py::arg("least"));
  m.def("nonzero", &nonzero_array);
  m.def("choose", &choose_array);
  m.def("cumsum", &cumsum_array);
}

}  // namespace turbo
