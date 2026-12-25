// Functions that numpy writes in Python, for inputs that are plain enough.
//
// In a program of many calls on short arrays the way through these functions
// takes longer than what they compute. The steps here are those of numpy, on
// the same loops. Whatever would raise or warn goes to numpy.
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <numpy/npy_math.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "chain.h"
#include "copies.h"
#include "loop.h"
#include "product.h"
#include "reduce.h"
#include "routed.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr int kFlags = FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID;

PyArrayObject* array_of(PyObject* o) { return PyArray_CheckExact(o) ? reinterpret_cast<PyArrayObject*>(o) : nullptr; }
PyObject* object_of(PyArrayObject* a) { return reinterpret_cast<PyObject*>(a); }

bool small_number(PyObject* o, npy_intp& to) {
  if (!PyLong_CheckExact(o)) return false;
  int over = 0;
  const long long v = PyLong_AsLongLongAndOverflow(o, &over);
  to = static_cast<npy_intp>(v);
  return !over && std::llabs(v) < 1LL << 40;
}

void clear_flags() {
  if (std::fetestexcept(kFlags)) std::feclearexcept(FE_ALL_EXCEPT);
}

// np.eye(n), np.eye(n, m)
PyObject* eye(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  npy_intp n = 0, m = 0;
  if (names || count < 1 || count > 2 || !small_number(args[0], n)) return nullptr;
  if (count == 1 || args[1] == Py_None) m = n;
  else if (!small_number(args[1], m)) return nullptr;
  if (n < 0 || m < 0 || n > 4096 || m > 4096) return nullptr;
  npy_intp shape[2] = {n, m};
  PyObject* made = PyArray_ZEROS(2, shape, NPY_DOUBLE, 0);
  if (!made) return nullptr;
  auto* out = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
  for (npy_intp i = 0; i < std::min(n, m); ++i) out[i * (m + 1)] = 1;
  return made;
}

// np.roll(a, shift, axis)
PyObject* roll(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyObject *shift = count > 1 ? args[1] : nullptr, *axis = count > 2 ? args[2] : nullptr;
  for (Py_ssize_t i = 0; names && i < PyTuple_GET_SIZE(names); ++i) {
    PyObject* name = PyTuple_GET_ITEM(names, i);
    if (!shift && PyUnicode_CompareWithASCIIString(name, "shift") == 0) shift = args[count + i];
    else if (!axis && PyUnicode_CompareWithASCIIString(name, "axis") == 0) axis = args[count + i];
    else return nullptr;
  }
  PyArrayObject* a = count > 0 && count < 4 ? array_of(args[0]) : nullptr;
  if (!a || !shift) return nullptr;
  npy_intp by[4];
  int at[4], n = 0;
  const int ndim = PyArray_NDIM(a);
  const auto one = [&](PyObject* s, PyObject* x) {
    npy_intp k = 0;
    if (PyArray_IsScalar(s, Long)) by[n] = static_cast<npy_intp>(PyArrayScalar_VAL(s, Long));
    else if (!small_number(s, by[n])) return false;
    if (std::llabs(static_cast<long long>(by[n])) >= 1LL << 40 || !small_number(x, k) || k < -ndim || k >= ndim) return false;
    at[n++] = static_cast<int>(k < 0 ? k + ndim : k);
    return true;
  };
  if (!axis || axis == Py_None) {
    if (!small_number(shift, by[0])) return nullptr;
    return rolled(a, by, nullptr, 1);
  }
  if (PyTuple_CheckExact(shift) && PyTuple_CheckExact(axis)) {
    if (PyTuple_GET_SIZE(shift) != PyTuple_GET_SIZE(axis) || PyTuple_GET_SIZE(axis) > 4 || PyTuple_GET_SIZE(axis) == 0) return nullptr;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(axis); ++i)
      if (!one(PyTuple_GET_ITEM(shift, i), PyTuple_GET_ITEM(axis, i))) return nullptr;
  } else if (!one(shift, axis)) {
    return nullptr;
  }
  return rolled(a, by, at, n);
}

// ---- numpy.linalg

struct Solver {  // a loop of numpy.linalg._umath_linalg for float64
  PyUFuncGenericFunction loop = nullptr;
  void* data = nullptr;
};

Solver find_solver(const char* name) {
  Solver found;
  PyObject* module = PyImport_ImportModule("numpy.linalg._umath_linalg");
  PyObject* o = module ? PyObject_GetAttrString(module, name) : nullptr;
  if (o && PyObject_TypeCheck(o, &PyUFunc_Type)) {
    auto* u = reinterpret_cast<PyUFuncObject*>(o);
    for (int j = 0; j < u->ntypes && !found.loop; ++j) {
      const char* t = u->types + j * u->nargs;
      if (std::all_of(t, t + u->nargs, [](char c) { return c == NPY_DOUBLE; })) found = {u->functions[j], u->data ? const_cast<void*>(u->data[j]) : nullptr};
    }
  }
  PyErr_Clear();
  Py_XDECREF(module);  // the module table holds it, and it holds the ufunc
  return found;
}

constexpr npy_intp kMostSolved = 48;  // rows; for more, letting go of the lock pays

PyArrayObject* square_matrix(PyObject* o) {
  PyArrayObject* a = array_of(o);
  return a && PyArray_NDIM(a) == 2 && PyArray_TYPE(a) == NPY_DOUBLE && PyArray_ISBEHAVED_RO(a) && PyArray_DIM(a, 0) == PyArray_DIM(a, 1) && PyArray_DIM(a, 0) > 0 &&
                 PyArray_DIM(a, 0) <= kMostSolved
             ? a
             : nullptr;
}

npy_intp step(PyArrayObject* a, int axis) { return PyArray_DIM(a, axis) == 1 ? 0 : PyArray_STRIDE(a, axis); }

// Runs the loop; gives `made` back, or lets go of it if numpy has something to say.
PyObject* solved(const Solver& s, char** args, const npy_intp* sizes, const npy_intp* steps, PyObject* made) {
  clear_flags();
  s.loop(args, sizes, steps, s.data);
  const int raised = std::fetestexcept(kFlags);
  if (raised) std::feclearexcept(FE_ALL_EXCEPT);
  if (!(raised & FE_INVALID)) return made;
  Py_DECREF(made);
  return nullptr;
}

PyObject* inverse(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyArrayObject* a = count == 1 && !names ? square_matrix(args[0]) : nullptr;
  if (!a) return nullptr;
  static const Solver kSolver = find_solver("inv");
  if (!kSolver.loop) return nullptr;
  PyObject* made = PyArray_SimpleNew(2, PyArray_DIMS(a), NPY_DOUBLE);
  if (!made) return nullptr;
  auto* r = reinterpret_cast<PyArrayObject*>(made);
  char* at[2] = {PyArray_BYTES(a), PyArray_BYTES(r)};
  const npy_intp sizes[2] = {1, PyArray_DIM(a, 0)}, steps[6] = {0, 0, step(a, 0), step(a, 1), step(r, 0), step(r, 1)};
  return solved(kSolver, at, sizes, steps, made);
}

PyObject* solve(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyArrayObject* a = count == 2 && !names ? square_matrix(args[0]) : nullptr;
  PyArrayObject* b = a ? array_of(args[1]) : nullptr;
  if (!b || PyArray_TYPE(b) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(b) || PyArray_NDIM(b) < 1 || PyArray_NDIM(b) > 2 || PyArray_DIM(b, 0) != PyArray_DIM(a, 0)) return nullptr;
  const bool one = PyArray_NDIM(b) == 1;
  if (!one && (PyArray_DIM(b, 1) == 0 || PyArray_DIM(b, 1) > kMostSolved)) return nullptr;
  static const Solver kOne = find_solver("solve1"), kMany = find_solver("solve");
  const Solver& s = one ? kOne : kMany;
  if (!s.loop) return nullptr;
  PyObject* made = PyArray_SimpleNew(PyArray_NDIM(b), PyArray_DIMS(b), NPY_DOUBLE);
  if (!made) return nullptr;
  auto* r = reinterpret_cast<PyArrayObject*>(made);
  char* at[3] = {PyArray_BYTES(a), PyArray_BYTES(b), PyArray_BYTES(r)};
  const npy_intp n = PyArray_DIM(a, 0);
  if (one) {
    const npy_intp sizes[2] = {1, n}, steps[7] = {0, 0, 0, step(a, 0), step(a, 1), step(b, 0), step(r, 0)};
    return solved(s, at, sizes, steps, made);
  }
  const npy_intp sizes[3] = {1, n, PyArray_DIM(b, 1)}, steps[9] = {0, 0, 0, step(a, 0), step(a, 1), step(b, 0), step(b, 1), step(r, 0), step(r, 1)};
  return solved(s, at, sizes, steps, made);
}

// One line of numbers without gaps, as a view; or the array itself.
// All items in a row without gaps: the library sums them in another order where
// they lie apart.
PyObject* one_line(PyArrayObject* a) {
  if (PyArray_NDIM(a) == 1) return PyArray_IS_C_CONTIGUOUS(a) ? Py_NewRef(object_of(a)) : PyArray_NewCopy(a, NPY_CORDER);
  npy_intp n = PyArray_SIZE(a);
  PyArray_Dims shape{&n, 1};
  return PyArray_Newshape(a, &shape, NPY_ANYORDER);
}

// np.linalg.norm(x) and np.linalg.norm(x, axis=k)
PyObject* norm(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyArrayObject* a = count == 1 ? array_of(args[0]) : nullptr;
  if (!a || (PyArray_TYPE(a) != NPY_DOUBLE && PyArray_TYPE(a) != NPY_FLOAT) || PyArray_NDIM(a) == 0 || PyArray_SIZE(a) == 0 || !PyArray_ISBEHAVED_RO(a)) return nullptr;
  if (names) {
    if (PyTuple_GET_SIZE(names) != 1 || PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "axis") != 0 || !PyLong_CheckExact(args[1])) return nullptr;
    return root_of_squares(a, args[1]);
  }
  if (PyArray_SIZE(a) > 4096 || !(PyArray_IS_C_CONTIGUOUS(a) || PyArray_IS_F_CONTIGUOUS(a) || (PyArray_NDIM(a) == 1 && PyArray_STRIDE(a, 0) > 0))) return nullptr;
  PyObject* line = one_line(a);
  if (!line) return nullptr;
  if (PyArray_DIM(reinterpret_cast<PyArrayObject*>(line), 0) != PyArray_SIZE(a)) return Py_DECREF(line), nullptr;
  clear_flags();
  PyObject* made = quiet_product(line, line);
  Py_DECREF(line);
  if (!made) return nullptr;
  if (std::fetestexcept(kFlags)) return std::feclearexcept(FE_ALL_EXCEPT), Py_DECREF(made), nullptr;
  if (PyArray_TYPE(a) == NPY_DOUBLE) PyArrayScalar_ASSIGN(made, Double, std::sqrt(PyArrayScalar_VAL(made, Double)));
  else PyArrayScalar_ASSIGN(made, Float, std::sqrt(PyArrayScalar_VAL(made, Float)));
  if (std::fetestexcept(kFlags)) return std::feclearexcept(FE_ALL_EXCEPT), Py_DECREF(made), nullptr;
  return made;
}

// np.dot(v, w) of two vectors: the same function as in np.matmul, but for items
// in an order that np.dot turns into copies first.
PyObject* dot(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (count != 2 || names) return nullptr;
  PyArrayObject *a = array_of(args[0]), *b = array_of(args[1]);
  if (!a || !b) return nullptr;
  for (PyArrayObject* v : {a, b})
    if (PyArray_NDIM(v) != 1 || PyArray_STRIDE(v, 0) <= 0 || PyArray_STRIDE(v, 0) % PyArray_ITEMSIZE(v) != 0) return nullptr;
  clear_flags();
  PyObject* made = quiet_product(args[0], args[1]);
  if (made && std::fetestexcept(kFlags)) return std::feclearexcept(FE_ALL_EXCEPT), Py_DECREF(made), nullptr;
  return made;
}

// np.median(v) for one short line.
PyObject* median(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyArrayObject* a = count == 1 && !names ? array_of(args[0]) : nullptr;
  if (!a || PyArray_NDIM(a) != 1 || PyArray_TYPE(a) != NPY_DOUBLE || !PyArray_ISBEHAVED_RO(a)) return nullptr;
  const npy_intp n = PyArray_SIZE(a);
  if (n == 0 || n > 1 << 15) return nullptr;
  std::vector<double> v(static_cast<std::size_t>(n));
  bool odd = false;
  for (npy_intp i = 0; i < n; ++i) {
    std::memcpy(&v[static_cast<std::size_t>(i)], PyArray_BYTES(a) + i * PyArray_STRIDE(a, 0), 8);
    // Zeros of both signs are equal, and which one comes out is up to numpy.
    odd |= !std::isfinite(v[static_cast<std::size_t>(i)]);
  }
  if (odd) return nullptr;
  const auto middle = v.begin() + static_cast<std::ptrdiff_t>(n / 2);
  std::nth_element(v.begin(), middle, v.end());
  clear_flags();
  double found = 0;
  if (n % 2) found = found + (-0.0 + *middle);
  else found = (found + ((-0.0 + *std::max_element(v.begin(), middle)) + *middle)) / 2.0;
  if (std::fetestexcept(kFlags)) return std::feclearexcept(FE_ALL_EXCEPT), nullptr;
  PyObject* made = PyArrayScalar_New(Double);
  if (made) PyArrayScalar_ASSIGN(made, Double, found);
  return made;
}

template <class T>
npy_intp drop_repeated(T* v, npy_intp n) {
  npy_intp k = 1;
  for (npy_intp i = 1; i < n; ++i) {
    v[k] = v[i];  // k is never past i, and the one before is the last that stayed
    k += v[k] != v[k - 1];
  }
  return k;
}

// np.unique(a) by numpy's sort, for up to 65535 numbers. For whole ones numpy has
// a table, which takes longer.
PyObject* unique(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyArrayObject* a = count == 1 && !names ? array_of(args[0]) : nullptr;
  if (!a) return nullptr;
  const int type = PyArray_TYPE(a);
  const npy_intp n = PyArray_SIZE(a);
  if (n == 0 || n >= 1 << 16 || !(PyTypeNum_ISINTEGER(type) || type == NPY_FLOAT || type == NPY_DOUBLE) || !PyArray_ISNOTSWAPPED(a) || PyDataType_METADATA(PyArray_DESCR(a))) return nullptr;
  PyObject* line = PyArray_Flatten(a, NPY_CORDER);
  if (!line) return nullptr;
  auto* l = reinterpret_cast<PyArrayObject*>(line);
  if (PyArray_Sort(l, 0, NPY_QUICKSORT) < 0) return Py_DECREF(line), nullptr;
  void* v = PyArray_DATA(l);
  npy_intp many = 0;
  if (type == NPY_DOUBLE || type == NPY_FLOAT) {
    const double last = type == NPY_DOUBLE ? static_cast<const double*>(v)[n - 1] : static_cast<double>(static_cast<const float*>(v)[n - 1]);
    if (last != last) return Py_DECREF(line), nullptr;  // which NaN stays is numpy's to say
    many = type == NPY_DOUBLE ? drop_repeated(static_cast<double*>(v), n) : drop_repeated(static_cast<float*>(v), n);
  } else {
    switch (PyArray_ITEMSIZE(a)) {
      case 1: many = drop_repeated(static_cast<std::uint8_t*>(v), n); break;
      case 2: many = drop_repeated(static_cast<std::uint16_t*>(v), n); break;
      case 4: many = drop_repeated(static_cast<std::uint32_t*>(v), n); break;
      default: many = drop_repeated(static_cast<std::uint64_t*>(v), n);
    }
  }
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  PyObject* made = PyArray_NewFromDescr(&PyArray_Type, d, 1, &many, nullptr, nullptr, 0, nullptr);
  if (made) std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)), v, static_cast<std::size_t>(many * PyArray_ITEMSIZE(a)));
  Py_DECREF(line);
  return made;
}

const QuickEntry kEntries[] = {{"eye", &eye}, {"unique", &unique}, {"roll", &roll}, {"inv", &inverse}, {"solve", &solve}, {"norm", &norm}, {"dot", &dot}, {"median", &median}};

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

void add_small(py::module_&) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  add_quick(kEntries);
}

}  // namespace turbo
