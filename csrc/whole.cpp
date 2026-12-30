// Operations on whole arrays on all cores.
//
// numpy walks through arrays of several axes, slices with gaps, and pairs of
// arrays that are stretched over each other in many short loops, each too short
// for threads. Here the whole operation is cut into ranges. numpy's own
// iterator, one copy for each thread, walks through a range: it says how the
// result lies in memory, stretches the operands and converts their types. So
// the loops see what they see in numpy, and the values are the same.
//
// Every call of a ufunc, operators such as a + b included, goes through the
// pointer `vectorcall` of the ufunc. Calls of small arrays and all that is out
// of the ordinary go on to numpy from there.
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/npy_math.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "chain.h"
#include "loop.h"
#include "pool.h"
#include "raised.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr int kFlags = FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID;
constexpr int kWeakInt = 100, kWeakFloat = 101, kWeakComplex = 102;  // Python's own numbers, next to numpy's types

struct Ref {  // owns a reference
  PyObject* o = nullptr;
  Ref() = default;
  explicit Ref(PyObject* p) : o(p) {}
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  ~Ref() { Py_XDECREF(o); }
  void set(PyObject* p) { Py_XSETREF(o, p); }
  PyArrayObject* array() const { return reinterpret_cast<PyArrayObject*>(o); }
};

struct Resolved {
  std::array<int, kMaxArgs> given{};  // types of the inputs
  std::array<int, kMaxArgs> types{};  // of all arguments of the loop
  const Loop* loop = nullptr;         // nullptr: numpy's to do
  void* data = nullptr;
};

struct Whole {
  PyUFuncObject* ufunc = nullptr;
  bool power = false;  // a loop that does other sums for one exponent than for many
  vectorcallfunc original = nullptr;
  npy_intp least = 0;
  std::vector<Resolved> known;
};

// Few ufuncs and very many calls: a table by address.
constexpr std::size_t kTable = 1024;
Whole* g_table[kTable];
std::vector<std::unique_ptr<Whole>> g_all;

std::size_t place(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) >> 4) * 0x9E3779B97F4A7C15u >> 54; }

Whole* find(const PyObject* ufunc) {
  std::size_t at = place(ufunc);
  while (g_table[at] && reinterpret_cast<PyObject*>(g_table[at]->ufunc) != ufunc) at = (at + 1) % kTable;
  return g_table[at];
}

bool is_plain(int type) {
  return type == NPY_BOOL || PyTypeNum_ISINTEGER(type) || type == NPY_FLOAT || type == NPY_DOUBLE || type == NPY_CFLOAT ||
         type == NPY_CDOUBLE;
}

// The type of an input as numpy sees it, or -1.
int type_of(PyObject* o) {
  int type = -1;
  if (Py_IS_TYPE(o, &PyDoubleArrType_Type)) return NPY_DOUBLE;
  if (PyArray_CheckExact(o)) {
    auto* a = reinterpret_cast<PyArrayObject*>(o);
    if (PyArray_ISALIGNED(a) && PyArray_ISNOTSWAPPED(a)) type = PyArray_TYPE(a);
  } else if (PyLong_CheckExact(o)) {
    return kWeakInt;
  } else if (PyFloat_CheckExact(o)) {
    return kWeakFloat;
  } else if (PyComplex_CheckExact(o)) {
    return kWeakComplex;
  } else if (PyBool_Check(o)) {
    return NPY_BOOL;
  } else if (PyArray_IsScalar(o, Number) || PyArray_IsScalar(o, Bool)) {
    PyArray_Descr* d = PyArray_DescrFromScalar(o);
    if (!d) PyErr_Clear();
    else type = d->type_num;
    Py_XDECREF(d);
  }
  return type >= 0 && is_plain(type) ? type : -1;
}

// Asks numpy which loop it would take.
Resolved ask(const Whole& w, const std::array<int, kMaxArgs>& given) {
  Resolved r;
  r.given = given;
  const PyUFuncObject* u = w.ufunc;
  Ref types(PyTuple_New(u->nargs));
  if (!types.o) return r;
  for (int i = 0; i < u->nargs; ++i) {
    PyObject* type;
    if (i >= u->nin) type = Py_NewRef(Py_None);
    else if (given[static_cast<std::size_t>(i)] == kWeakInt) type = Py_NewRef(reinterpret_cast<PyObject*>(&PyLong_Type));
    else if (given[static_cast<std::size_t>(i)] == kWeakFloat) type = Py_NewRef(reinterpret_cast<PyObject*>(&PyFloat_Type));
    else if (given[static_cast<std::size_t>(i)] == kWeakComplex) type = Py_NewRef(reinterpret_cast<PyObject*>(&PyComplex_Type));
    else type = reinterpret_cast<PyObject*>(PyArray_DescrFromType(given[static_cast<std::size_t>(i)]));
    if (!type) return r;
    PyTuple_SET_ITEM(types.o, i, type);
  }
  Ref found(PyObject_CallMethod(reinterpret_cast<PyObject*>(w.ufunc), "resolve_dtypes", "(O)", types.o));
  if (!found.o || !PyTuple_CheckExact(found.o) || PyTuple_GET_SIZE(found.o) != u->nargs) return r;
  for (int i = 0; i < u->nargs; ++i) {
    PyObject* d = PyTuple_GET_ITEM(found.o, i);
    if (!PyArray_DescrCheck(d)) return r;
    const int type = reinterpret_cast<PyArray_Descr*>(d)->type_num;
    if (!is_plain(type)) return r;
    r.types[static_cast<std::size_t>(i)] = type;
  }
  for (int k = 0; k < u->ntypes; ++k) {
    if (!std::equal(u->types + k * u->nargs, u->types + (k + 1) * u->nargs, r.types.begin(), [](char a, int b) { return a == b; })) continue;
    r.loop = loop_of(u, k);
    r.data = u->data ? const_cast<void*>(u->data[k]) : nullptr;
    break;  // numpy takes the first
  }
  return r;
}

const Resolved& resolve(Whole& w, const std::array<int, kMaxArgs>& given) {
  for (const Resolved& r : w.known)
    if (r.given == given) return r;
  PyObject *type, *value, *trace;
  PyErr_Fetch(&type, &value, &trace);
  Resolved r = ask(w, given);
  PyErr_Clear();
  PyErr_Restore(type, value, trace);
  w.known.push_back(r);
  return w.known.back();
}

}  // namespace

PyObject* as_array(PyObject* o, int given, int wanted) {
  if (given < kWeakInt && !PyBool_Check(o)) return PyArray_FromScalar(o, nullptr);
  if (given == kWeakFloat && (wanted == NPY_FLOAT || wanted == NPY_CFLOAT)) {
    const double v = PyFloat_AS_DOUBLE(o);
    if (std::isfinite(v) && std::fabs(v) > FLT_MAX) return nullptr;  // numpy has something to say
  }
  PyArray_Descr* d = PyArray_DescrFromType(wanted);
  if (!d) return nullptr;
  Ref a(PyArray_NewFromDescr(&PyArray_Type, d, 0, nullptr, nullptr, nullptr, 0, nullptr));
  if (!a.o || PyArray_Pack(PyArray_DESCR(a.array()), PyArray_DATA(a.array()), o) < 0) return nullptr;
  return Py_NewRef(a.o);
}

namespace {

// From the first byte of an array to the one after its last.
std::pair<const char*, const char*> extent(PyArrayObject* a) {
  const char *lo = PyArray_BYTES(a), *hi = lo + PyArray_ITEMSIZE(a);
  for (int i = 0; i < PyArray_NDIM(a); ++i) {
    const npy_intp reach = (PyArray_DIM(a, i) - 1) * PyArray_STRIDE(a, i);
    (reach < 0 ? lo : hi) += reach;
  }
  return {lo, hi};
}

}  // namespace

// Whether an element of `out` is written after, or as, the same element of `in` is read.
bool apart(PyArrayObject* in, PyArrayObject* out) {
  const auto a = extent(in), b = extent(out);
  if (a.second <= b.first || b.second <= a.first) return true;
  const int n = PyArray_NDIM(out);
  return PyArray_DATA(in) == PyArray_DATA(out) && PyArray_NDIM(in) == n && PyArray_ITEMSIZE(in) == PyArray_ITEMSIZE(out) &&
         PyArray_CompareLists(PyArray_DIMS(in), PyArray_DIMS(out), n) &&
         PyArray_CompareLists(PyArray_STRIDES(in), PyArray_STRIDES(out), n);
}

// Whether no two elements of an array share memory: its axes, from the closest
// steps to the widest, each step over all that the ones before reach.
bool no_overlap(PyArrayObject* a) {
  std::array<std::pair<npy_intp, npy_intp>, NPY_MAXDIMS> axes;
  std::size_t n = 0;
  for (int i = 0; i < PyArray_NDIM(a); ++i)
    if (PyArray_DIM(a, i) > 1) axes[n++] = {std::abs(PyArray_STRIDE(a, i)), PyArray_DIM(a, i)};
  std::sort(axes.begin(), axes.begin() + static_cast<std::ptrdiff_t>(n));
  npy_intp reach = PyArray_ITEMSIZE(a);
  for (std::size_t i = 0; i < n; ++i) {
    if (axes[i].first < reach) return false;
    reach += (axes[i].second - 1) * axes[i].first;
  }
  return true;
}

namespace {

struct Iterators {  // one for each thread
  std::vector<NpyIter*> all;
  ~Iterators() {
    for (NpyIter* i : all) NpyIter_Deallocate(i);
  }
};

// Calls taken over, and the reason why the last one was not: for tests.
npy_intp g_taken = 0, g_reason = 0, g_little = 0;

constexpr npy_intp kFew = 2048;  // elements that are done sooner than a thread could help, with the lock held
constexpr int kFewAxes = 6;

// A number as the loop reads it; false if numpy has to look at it.
bool put_number(PyObject* o, int given, int wanted, char* to) {
  if (wanted == NPY_DOUBLE) {
    double v;
    if (given == kWeakFloat || Py_IS_TYPE(o, &PyDoubleArrType_Type)) {
      v = PyFloat_AS_DOUBLE(o);
    } else if (given == kWeakInt) {
      int over = 0;
      const long long whole = PyLong_AsLongLongAndOverflow(o, &over);
      if (over || std::llabs(whole) > 1LL << 53) return false;
      v = static_cast<double>(whole);
    } else {
      return false;
    }
    std::memcpy(to, &v, sizeof v);
    return true;
  }
  if (wanted == NPY_FLOAT && given == kWeakFloat && !(std::fabs(PyFloat_AS_DOUBLE(o)) > FLT_MAX)) {
    const float v = static_cast<float>(PyFloat_AS_DOUBLE(o));
    std::memcpy(to, &v, sizeof v);
    return true;
  }
  if (wanted == NPY_INTP && given == kWeakInt) {
    int over = 0;
    const long long whole = PyLong_AsLongLongAndOverflow(o, &over);
    const npy_intp v = static_cast<npy_intp>(whole);
    if (over || v != whole) return false;
    std::memcpy(to, &v, sizeof v);
    return true;
  }
  return false;
}

// Whether some exponents, but not all, are for several numbers each. numpy's
// iterator then hands most of them over one by one, and squares are powers like
// others there.
bool shares_exponents(const Whole& w, PyObject* const* args, const npy_intp* shape, int ndim) {
  if (!w.power || !PyArray_CheckExact(args[1])) return false;
  auto* a = reinterpret_cast<PyArrayObject*>(args[1]);
  return PyArray_SIZE(a) > 1 && !(PyArray_NDIM(a) == ndim && PyArray_CompareLists(PyArray_DIMS(a), shape, ndim));
}

// The result of a call for few elements, at once: numpy's own way there takes
// longer than the loop. nullptr without an error for what is numpy's to do.
PyObject* little(Whole& w, PyObject* const* args) {
  const PyUFuncObject* u = w.ufunc;
  const int nin = u->nin;
  std::array<int, kMaxArgs> given{};
  int ndim = 0;
  for (int i = 0; i < nin; ++i) {
    if (!PyArray_CheckExact(args[i])) continue;
    auto* a = reinterpret_cast<PyArrayObject*>(args[i]);
    ndim = std::max(ndim, PyArray_NDIM(a));
  }
  if (ndim == 0 || ndim > kFewAxes) return nullptr;
  npy_intp shape[kFewAxes], total = 1;
  for (int k = 1; k <= ndim; ++k) {
    npy_intp size = 1;
    for (int i = 0; i < nin; ++i) {
      if (!PyArray_CheckExact(args[i])) continue;
      auto* a = reinterpret_cast<PyArrayObject*>(args[i]);
      const npy_intp own = k <= PyArray_NDIM(a) ? PyArray_DIM(a, PyArray_NDIM(a) - k) : 1;
      if (own == 1 || own == size) continue;
      if (size != 1) return nullptr;
      size = own;
    }
    shape[ndim - k] = size;
    total *= size;
  }
  if (total == 0 || total > kFew || shares_exponents(w, args, shape, ndim)) return nullptr;
  for (int i = 0; i < nin; ++i)
    if ((given[static_cast<std::size_t>(i)] = type_of(args[i])) < 0) return nullptr;
  const Resolved& found = resolve(w, given);
  if (!found.loop) return nullptr;
  const Resolved r = found;

  alignas(16) char numbers[kMaxArgs][16];
  char* at[kMaxArgs];
  npy_intp steps[kMaxArgs][kFewAxes];
  Gather turn[kMaxArgs] = {};
  npy_intp wide[kMaxArgs] = {};
  bool turns_any = false;
  for (int i = 0; i < nin; ++i) {
    const auto k = static_cast<std::size_t>(i);
    npy_intp* own = steps[i];
    std::fill(own, own + ndim, npy_intp{0});
    PyArrayObject* a = PyArray_CheckExact(args[i]) ? reinterpret_cast<PyArrayObject*>(args[i]) : nullptr;
    if (!a) {
      at[i] = numbers[i];
      if (put_number(args[i], given[k], r.types[k], numbers[i])) continue;
      const Ref one(as_array(args[i], given[k], r.types[k]));
      if (!one.o) {
        PyErr_Clear();
        return nullptr;
      }
      const Gather g = gather_of(PyArray_TYPE(one.array()), r.types[k]);
      if (!g) return nullptr;
      g(PyArray_BYTES(one.array()), 0, 1, 0, 1, numbers[i]);
      continue;
    }
    at[i] = PyArray_BYTES(a);
    const int behind = ndim - PyArray_NDIM(a);
    npy_intp after = 1;
    for (int d = PyArray_NDIM(a); d-- > 0;) {
      if (PyArray_DIM(a, d) == 1) continue;
      const npy_intp step = PyArray_STRIDE(a, d);
      if (step < after) return nullptr;  // lies in memory in another order, and so would numpy's result
      own[behind + d] = after = step;
    }
    if (!PyArray_EquivTypenums(given[k], r.types[k])) {
      turn[i] = gather_of(given[k], r.types[k]);
      if (!turn[i]) return nullptr;
      wide[i] = r.loop->sizes[k];
      turns_any = true;
    }
  }
  PyObject* made = PyArray_SimpleNew(ndim, shape, r.types[static_cast<std::size_t>(nin)]);
  if (!made) return nullptr;
  const npy_intp item = r.loop->sizes[static_cast<std::size_t>(nin)];
  // Axes of one item go; those that all operands walk through as one are one.
  int axes = 0;
  for (int k = 0; k < ndim; ++k) {
    if (shape[k] == 1) continue;
    bool joins = axes > 0;
    for (int i = 0; i < nin && joins; ++i) joins = steps[i][axes - 1] == steps[i][k] * shape[k];
    if (!joins) ++axes;
    shape[axes - 1] = joins ? shape[axes - 1] * shape[k] : shape[k];
    for (int i = 0; i < nin; ++i) steps[i][axes - 1] = steps[i][k];
  }
  if (axes == 0) {
    axes = 1;
    shape[0] = 1;
    for (int i = 0; i < nin; ++i) steps[i][0] = 0;
  }
  const int line = axes - 1;
  const npy_intp n = shape[line];
  char* out = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  if (std::fetestexcept(kFlags)) std::feclearexcept(FE_ALL_EXCEPT);
  npy_intp place[kFewAxes] = {};
  std::unique_ptr<char[]> turned;
  if (turns_any) turned.reset(new char[static_cast<std::size_t>(n * 16 * nin)]);
  for (npy_intp done = 0;;) {
    char* now[kMaxArgs];
    npy_intp by[kMaxArgs];
    for (int i = 0; i < nin; ++i) {
      now[i] = at[i];
      by[i] = steps[i][line];
      if (turn[i]) {
        char* to = turned.get() + i * n * 16;
        if (by[i] || n == 1) turn[i](at[i], 0, 1, by[i], n, to);
        else turn[i](at[i], 0, 1, 0, 1, to);
        now[i] = to;
        by[i] = by[i] ? wide[i] : 0;
      }
    }
    now[nin] = out;
    by[nin] = item;
    run_piece(*r.loop, now, n, by, r.data);
    done += n;
    if (done >= total) break;
    out += n * item;
    for (int k = line - 1; k >= 0; --k) {
      const bool wraps = ++place[k] == shape[k];
      for (int i = 0; i < nin; ++i) at[i] += wraps ? -steps[i][k] * (shape[k] - 1) : steps[i][k];
      if (!wraps) break;
      place[k] = 0;
    }
  }
  if (const int raised = std::fetestexcept(kFlags)) {
    std::feclearexcept(FE_ALL_EXCEPT);
    if (PyUFunc_GiveFloatingpointErrors(u->name, numpys_flags(raised)) < 0) {
      Py_DECREF(made);
      return nullptr;
    }
  }
  ++g_little;
  return made;
}

PyObject* no(int reason) {
  g_reason = reason;
  return nullptr;
}

// The result of the call, or nullptr: without an error for what is numpy's to do.
PyObject* whole(Whole& w, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  const PyUFuncObject* u = w.ufunc;
  const int nin = u->nin;
  PyObject* out = nullptr;
  if (names) {
    if (count != nin || PyTuple_GET_SIZE(names) != 1 || PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, 0), "out") != 0) return no(1);
    out = args[count];
    if (PyTuple_CheckExact(out) && PyTuple_GET_SIZE(out) == 1) out = PyTuple_GET_ITEM(out, 0);
  } else if (count == nin + 1) {
    out = args[nin];
  } else if (count != nin) {
    return no(2);
  }
  if (out == Py_None || out == Py_Ellipsis) out = nullptr;

  int ndim = 0;
  bool alike = true;  // one line, or arrays of one shape and order without gaps: one long loop
  bool rows = true, columns = true;
  PyArrayObject* first = nullptr;
  for (int i = 0; i < nin; ++i) {
    if (!PyArray_CheckExact(args[i])) continue;
    auto* a = reinterpret_cast<PyArrayObject*>(args[i]);
    ndim = std::max(ndim, PyArray_NDIM(a));
    if (PyArray_NDIM(a) == 0) continue;
    if (!first) first = a;
    if (PyArray_NDIM(a) > 1) {
      rows = rows && PyArray_IS_C_CONTIGUOUS(a);
      columns = columns && PyArray_IS_F_CONTIGUOUS(a);
    }
    alike = alike && PyArray_NDIM(a) == PyArray_NDIM(first) && PyArray_CompareLists(PyArray_DIMS(a), PyArray_DIMS(first), PyArray_NDIM(a));
  }
  if (!first) return no(3);
  std::array<npy_intp, NPY_MAXDIMS> shape;
  npy_intp total = 1;
  for (int k = 1; k <= ndim; ++k) {
    npy_intp size = 1;
    for (int i = 0; i < nin; ++i) {
      if (!PyArray_CheckExact(args[i])) continue;
      auto* a = reinterpret_cast<PyArrayObject*>(args[i]);
      const npy_intp own = k <= PyArray_NDIM(a) ? PyArray_DIM(a, PyArray_NDIM(a) - k) : 1;
      if (own == 1 || own == size) continue;
      if (size != 1) return no(4);  // do not fit
      size = own;
    }
    shape[static_cast<std::size_t>(ndim - k)] = size;
    total *= size;
  }
  const bool large = total >= w.least && threads() >= 2 && !is_inline();
  if (!large && total < least_chain()) return no(5);
  if (shares_exponents(w, args, shape.data(), ndim)) return no(19);

  std::array<int, kMaxArgs> given{};
  for (int i = 0; i < nin; ++i)
    if ((given[static_cast<std::size_t>(i)] = type_of(args[i])) < 0) return no(6);
  const Resolved r = resolve(w, given);
  if (r.loop) {
    PyObject* found = chained({w.ufunc, args, nin, out, ndim, shape.data(), total, given, r.types, r.loop, r.data});
    if (found || PyErr_Occurred()) return found;
  }
  if (waiting() && !settle_all()) return no(18);
  if (!large) return no(5);
  if (!r.loop || total < 2 * r.loop->grain.load(std::memory_order_relaxed)) return no(7);
  if (total < r.loop->alone.load(std::memory_order_relaxed)) {
    int flags = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS;
    for (int i = 0; i < nin; ++i)
      if (PyArray_Check(args[i])) flags &= PyArray_FLAGS(reinterpret_cast<PyArrayObject*>(args[i]));
    if (flags) return no(7);
  }
  bool converts = false;
  for (int i = 0; i < nin; ++i) converts = converts || (PyArray_CheckExact(args[i]) && PyArray_NDIM(reinterpret_cast<PyArrayObject*>(args[i])) && !PyArray_EquivTypenums(given[static_cast<std::size_t>(i)], r.types[static_cast<std::size_t>(i)]));

  if (out) {
    if (!PyArray_CheckExact(out)) return no(8);
    auto* o = reinterpret_cast<PyArrayObject*>(out);
    if (!PyArray_ISBEHAVED(o) || PyArray_TYPE(o) != r.types[static_cast<std::size_t>(nin)] || PyArray_NDIM(o) != ndim ||
        !PyArray_CompareLists(PyArray_DIMS(o), shape.data(), ndim) || !no_overlap(o))
      return no(9);
    if (ndim > 1) {
      rows = rows && PyArray_IS_C_CONTIGUOUS(o);
      columns = columns && PyArray_IS_F_CONTIGUOUS(o);
    }
  }
  if (alike && (rows || columns) && !converts) return no(10);  // the loop itself goes on threads

  Ref ops[kMaxArgs];
  PyArrayObject* op[kMaxArgs];
  Ref descrs[kMaxArgs];
  PyArray_Descr* dtypes[kMaxArgs];
  npy_uint32 op_flags[kMaxArgs];
  for (int i = 0; i < nin; ++i) {
    PyObject* o = PyArray_CheckExact(args[i]) ? Py_NewRef(args[i]) : as_array(args[i], given[static_cast<std::size_t>(i)], r.types[static_cast<std::size_t>(i)]);
    if (!o) {
      PyErr_Clear();
      return no(11);
    }
    ops[i].set(o);
    op[i] = ops[i].array();
    op_flags[i] = NPY_ITER_READONLY | NPY_ITER_ALIGNED | NPY_ITER_OVERLAP_ASSUME_ELEMENTWISE;
    if (out && !apart(op[i], reinterpret_cast<PyArrayObject*>(out))) return no(12);
  }
  op[nin] = reinterpret_cast<PyArrayObject*>(out);
  op_flags[nin] = NPY_ITER_WRITEONLY | NPY_ITER_ALIGNED | NPY_ITER_ALLOCATE | NPY_ITER_NO_BROADCAST | NPY_ITER_NO_SUBTYPE |
                  NPY_ITER_OVERLAP_ASSUME_ELEMENTWISE;
  for (int i = 0; i <= nin; ++i) {
    dtypes[i] = PyArray_DescrFromType(r.types[static_cast<std::size_t>(i)]);
    if (!dtypes[i]) return no(13);
    descrs[i].set(reinterpret_cast<PyObject*>(dtypes[i]));
  }

  Iterators its;
  its.all.push_back(NpyIter_AdvancedNew(nin + 1, op,
                                        NPY_ITER_EXTERNAL_LOOP | NPY_ITER_BUFFERED | NPY_ITER_GROWINNER | NPY_ITER_DELAY_BUFALLOC | NPY_ITER_RANGED,
                                        NPY_KEEPORDER, NPY_UNSAFE_CASTING, op_flags, dtypes, -1, nullptr, nullptr, 0));
  if (!its.all[0]) {
    its.all.clear();
    PyErr_Clear();
    return no(14);
  }
  NpyIter* iter = its.all[0];
  NpyIter_IterNextFunc* next = NpyIter_GetIterNext(iter, nullptr);
  if (!next || NpyIter_IterationNeedsAPI(iter)) {
    PyErr_Clear();
    return no(15);
  }
  const npy_intp grain = r.loop->grain.load(std::memory_order_relaxed);
  // Pieces of whole lines where there are many, for whichever thread is free.
  PyArrayObject* made = NpyIter_GetOperandArray(iter)[nin];
  const npy_intp line = PyArray_IS_F_CONTIGUOUS(made) && !PyArray_IS_C_CONTIGUOUS(made) ? shape[0] : shape[static_cast<std::size_t>(ndim - 1)];
  const npy_intp pieces = evenly(std::clamp<npy_intp>(total / grain, 2, 3 * threads()));
  const npy_intp step = total / line >= 2 * pieces ? line : std::min<npy_intp>(64, total / pieces);
  const npy_intp steps_all = total / step;
  while (static_cast<npy_intp>(its.all.size()) < std::min<npy_intp>(pieces, threads())) {
    NpyIter* more = NpyIter_Copy(iter);
    if (!more) {
      PyErr_Clear();
      break;
    }
    its.all.push_back(more);
  }

  std::vector<NpyIter*> free = its.all;
  std::mutex lock;
  std::atomic<int> raised{0};
  std::atomic<bool> failed{false};
  const Loop& f = *r.loop;
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(std::min<npy_intp>(pieces, static_cast<npy_intp>(its.all.size()) == 1 ? 1 : pieces)), [&](int t) {
    const npy_intp count_all = static_cast<npy_intp>(its.all.size()) == 1 ? 1 : pieces;
    const npy_intp lo = steps_all * t / count_all * step, hi = t + 1 == count_all ? total : steps_all * (t + 1) / count_all * step;
    if (lo >= hi) return;
    NpyIter* it;
    {
      const std::lock_guard<std::mutex> hold(lock);
      it = free.back();
      free.pop_back();
    }
    char* message = nullptr;  // asked for: without it, numpy would want the GIL to say what is wrong
    watched(raised, [&] {
      if (NpyIter_ResetToIterIndexRange(it, lo, hi, &message) != NPY_SUCCEED) {
        failed = true;
        return;
      }
      char** at = NpyIter_GetDataPtrArray(it);
      const npy_intp* strides = NpyIter_GetInnerStrideArray(it);
      const npy_intp* size = NpyIter_GetInnerLoopSizePtr(it);
      do {
        if (goes_past(f, at, *size, strides, total)) run_past(f, at, *size, strides, r.data);
        else run_piece(f, at, *size, strides, r.data);
      } while (next(it));
    });
    const std::lock_guard<std::mutex> hold(lock);
    free.push_back(it);
  });
  Py_END_ALLOW_THREADS
  if (failed) {
    PyErr_SetString(PyExc_RuntimeError, "turbonum: numpy's iterator failed");
    return no(16);
  }
  const int flags = numpys_flags(raised);
  if (flags && PyUFunc_GiveFloatingpointErrors(u->name, flags) < 0) return no(17);
  ++g_taken;
  return Py_NewRef(reinterpret_cast<PyObject*>(made));
}

// ufunc(a, b, out=o, where=mask): the loop runs over each stretch of places
// that the mask names, as in numpy. nullptr without an error for all else.
PyObject* masked(Whole& w, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  constexpr int kAxes = 8;
  const int nin = w.ufunc->nin;
  if (count != nin || PyTuple_GET_SIZE(names) != 2) return nullptr;
  PyObject *out = nullptr, *mask = nullptr;
  for (int i = 0; i < 2; ++i) {
    PyObject* name = PyTuple_GET_ITEM(names, i);
    if (PyUnicode_CompareWithASCIIString(name, "out") == 0) out = args[count + i];
    else if (PyUnicode_CompareWithASCIIString(name, "where") == 0) mask = args[count + i];
  }
  if (out && PyTuple_CheckExact(out) && PyTuple_GET_SIZE(out) == 1) out = PyTuple_GET_ITEM(out, 0);
  if (!out || !mask || !PyArray_CheckExact(out) || !PyArray_CheckExact(mask)) return nullptr;
  auto *o = reinterpret_cast<PyArrayObject*>(out), *m = reinterpret_cast<PyArrayObject*>(mask);
  const int ndim = PyArray_NDIM(o);
  const npy_intp total = PyArray_SIZE(o);
  if (PyArray_TYPE(m) != NPY_BOOL || ndim == 0 || ndim > kAxes || total < 256 || !PyArray_ISBEHAVED(o) || !no_overlap(o) || !apart(m, o)) return nullptr;
  std::array<int, kMaxArgs> given{};
  for (int i = 0; i < nin; ++i)
    if ((given[static_cast<std::size_t>(i)] = type_of(args[i])) < 0) return nullptr;
  const Resolved r = resolve(w, given);
  if (!r.loop || PyArray_TYPE(o) != r.types[static_cast<std::size_t>(nin)]) return nullptr;
  if (waiting() && !settle_all()) return nullptr;
  Ref ops[kMaxArgs];
  std::array<std::array<npy_intp, kAxes>, kMaxArgs + 1> steps{};  // of the inputs, the result and the mask
  std::array<char*, kMaxArgs + 1> data{};
  const auto lay = [&](std::size_t k, PyArrayObject* a) {
    const int behind = ndim - PyArray_NDIM(a);
    if (behind < 0) return false;
    data[k] = PyArray_BYTES(a);
    for (int d = 0; d < PyArray_NDIM(a); ++d) {
      const npy_intp n = PyArray_DIM(a, d);
      if (n != 1 && n != PyArray_DIM(o, behind + d)) return false;
      steps[k][static_cast<std::size_t>(behind + d)] = n == 1 ? 0 : PyArray_STRIDE(a, d);
    }
    return true;
  };
  for (int i = 0; i < nin; ++i) {
    const auto k = static_cast<std::size_t>(i);
    const bool array = PyArray_CheckExact(args[i]);
    if (array && !PyArray_EquivTypenums(given[k], r.types[k])) return nullptr;
    ops[i].set(array ? Py_NewRef(args[i]) : as_array(args[i], given[k], r.types[k]));
    if (!ops[i].o) return PyErr_Clear(), nullptr;
    PyArrayObject* a = ops[i].array();
    if (!PyArray_ISBEHAVED_RO(a) || !lay(k, a) || (array && PyArray_NDIM(a) && !apart(a, o))) return nullptr;
  }
  if (shares_exponents(w, args, PyArray_DIMS(o), ndim)) return nullptr;
  const auto last = static_cast<std::size_t>(nin), sign = last + 1, inner = static_cast<std::size_t>(ndim - 1);
  if (!lay(last, o) || !lay(sign, m)) return nullptr;
  // Along a short last axis, as of points in space, the loop would run for a few
  // items at a time: the longest axis takes its place then.
  std::array<npy_intp, kAxes> shape{};
  std::copy_n(PyArray_DIMS(o), ndim, shape.begin());
  if (const auto longest = static_cast<std::size_t>(std::max_element(shape.begin(), shape.begin() + ndim) - shape.begin()); shape[inner] < 16 && shape[longest] >= 4 * shape[inner]) {
    std::swap(shape[inner], shape[longest]);
    for (std::size_t j = 0; j <= sign; ++j) std::swap(steps[j][inner], steps[j][longest]);
  }
  const npy_intp line = shape[inner], lines = total / line;
  const npy_intp pieces = threads() < 2 || is_inline() ? 1 : std::min<npy_intp>(lines, evenly(std::clamp<npy_intp>(total / (1 << 14), 1, 3 * threads())));
  std::atomic<int> raised{0};
  const Loop& f = *r.loop;
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    watched(raised, [&] {
      for (npy_intp row = lines * t / pieces; row < lines * (t + 1) / pieces; ++row) {
        std::array<char*, kMaxArgs + 1> at = data;
        for (npy_intp k = ndim - 1, rest = row; k-- > 0 && rest;) {
          const npy_intp d = shape[static_cast<std::size_t>(k)], own = rest % d;
          for (std::size_t j = 0; j <= sign; ++j) at[j] += own * steps[j][static_cast<std::size_t>(k)];
          rest /= d;
        }
        const char* named = at[sign];
        const npy_intp by = steps[sign][inner];
        npy_intp strides[kMaxArgs];
        for (std::size_t j = 0; j <= last; ++j) strides[j] = steps[j][inner];
        for (npy_intp i = 0; i < line;) {
          npy_intp end = line;
          if (by) {
            if (by == 1)
              for (std::uint64_t eight; i + 8 <= line; i += 8)
                if (std::memcpy(&eight, named + i, 8), eight) break;
            while (i < line && !named[i * by]) ++i;
            for (end = i; end < line && named[end * by];) ++end;
          } else if (!*named) {
            break;
          }
          if (end == i) break;
          char* here[kMaxArgs];
          for (std::size_t j = 0; j <= last; ++j) here[j] = at[j] + i * strides[j];
          run_piece(f, here, end - i, strides, r.data);
          i = end;
        }
      }
    });
  });
  Py_END_ALLOW_THREADS
  const int flags = numpys_flags(raised);
  if (flags && PyUFunc_GiveFloatingpointErrors(w.ufunc->name, flags) < 0) return nullptr;
  ++g_taken;
  return Py_NewRef(out);
}

PyObject* call(PyObject* self, PyObject* const* args, std::size_t flags, PyObject* names) {
  Whole* w = find(self);
  const Py_ssize_t count = PyVectorcall_NARGS(flags);
  PyObject* turned[3] = {};  // the first is a place that the callee may write to
  if (count == 2 && !names && waiting() && turns(self, args)) {
    turned[1] = args[1], turned[2] = args[0];
    args = turned + 1;
  }
  if (count > 0 && count <= kMaxArgs) {
    npy_intp most = 0;
    for (int i = 0; i < std::min<Py_ssize_t>(count, w->ufunc->nin); ++i)
      if (PyArray_CheckExact(args[i])) most = std::max(most, PyArray_SIZE(reinterpret_cast<PyArrayObject*>(args[i])));
    if (most > 0 && most <= kFew && count == w->ufunc->nin && !names && !waiting()) {
      PyObject* found = little(*w, args);
      if (found || PyErr_Occurred()) return found;
    }
    if (names && PyTuple_GET_SIZE(names) == 2) {
      PyObject* found = masked(*w, args, count, names);
      if (found || PyErr_Occurred()) return found;
    }
    if (most >= 160) {
      PyObject* found = whole(*w, args, count, names);
      if (found || PyErr_Occurred()) return found;
    }
  }
  if (waiting() && !settle_all()) return nullptr;
  return w->original(self, args, flags, names);
}

bool take_over(const py::object& o, npy_intp grain) {
  if (!PyObject_TypeCheck(o.ptr(), &PyUFunc_Type)) throw py::type_error("expected a ufunc");
  auto* u = reinterpret_cast<PyUFuncObject*>(o.ptr());
  if (u->core_enabled || u->nout != 1 || u->nargs >= kMaxArgs || u->iter_flags || !u->vectorcall) return false;
  if (u->op_flags && std::any_of(u->op_flags, u->op_flags + u->nargs, [](npy_uint32 f) { return f != 0; })) return false;
  Whole* w = find(o.ptr());
  if (!w) {
    if (g_all.size() >= kTable / 2) return false;
    g_all.push_back(std::make_unique<Whole>());
    w = g_all.back().get();
    Py_INCREF(u);  // its address names the entry
    w->ufunc = u;
    w->power = std::strcmp(u->name, "power") == 0 || std::strcmp(u->name, "float_power") == 0;
    std::size_t at = place(u);
    while (g_table[at]) at = (at + 1) % kTable;
    g_table[at] = w;
  }
  if (u->vectorcall == &call) return true;
  w->least = 2 * grain;
  w->known.clear();
  w->original = u->vectorcall;
  u->vectorcall = &call;
  return true;
}

void give_back(const py::object& o) {
  auto* u = reinterpret_cast<PyUFuncObject*>(o.ptr());
  if (u->vectorcall == &call) u->vectorcall = find(o.ptr())->original;
}

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

bool is_taken(PyObject* ufunc) { return Py_IS_TYPE(ufunc, &PyUFunc_Type) && reinterpret_cast<PyUFuncObject*>(ufunc)->vectorcall == &call; }

void add_whole(py::module_& m) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  m.def("take_over", &take_over, py::arg("ufunc"), py::arg("grain"));
  m.def("give_back", &give_back, py::arg("ufunc"));
  m.def("little_calls", [] { return g_little; });
  m.def("whole_calls", [] { return py::make_tuple(g_taken, g_reason); });
}

}  // namespace turbo
