// Methods of arrays that numpy runs on one core: conversions, the place of an
// extreme, running sums and extremes, rolled copies.
//
// Each stands in the dictionary of its type in place of numpy's method, takes
// the plain cases, and passes everything else on.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/npy_math.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "chain.h"
#include "copies.h"
#include "loop.h"
#include "method.h"
#include "pool.h"
#include "raised.h"
#include "stream.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr npy_intp kLeast = 1 << 14;  // items, for a call to be worth a look
npy_intp g_taken = 0;

npy_intp share(npy_intp bytes, npy_intp each) {
  if (threads() < 2 || is_inline()) return 1;
  return evenly(std::clamp<npy_intp>(bytes / each, 1, 3 * threads()));
}

// Arguments by name or place into `to`; false if one does not belong.
template <std::size_t N>
bool arguments(const std::array<const char*, N>& names, PyObject* const* args, Py_ssize_t count, PyObject* given, std::array<PyObject*, N>& to) {
  if (count > static_cast<Py_ssize_t>(N)) return false;
  for (Py_ssize_t i = 0; i < count; ++i) to[static_cast<std::size_t>(i)] = args[i];
  for (Py_ssize_t i = 0; given && i < PyTuple_GET_SIZE(given); ++i) {
    std::size_t k = 0;
    while (k < N && PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(given, i), names[k]) != 0) ++k;
    if (k == N || static_cast<Py_ssize_t>(k) < count) return false;
    to[k] = args[count + i];
  }
  return true;
}

bool whole_number(PyObject* o, int ndim, int& axis) {
  if (!PyLong_CheckExact(o)) return false;
  const long k = PyLong_AsLong(o);
  if (k == -1 && PyErr_Occurred()) {
    PyErr_Clear();
    return false;
  }
  if (k < -ndim || k >= ndim) return false;
  axis = static_cast<int>(k < 0 ? k + ndim : k);
  return true;
}

// ---- astype ----

using Convert = void (*)(const char*, char*, npy_intp);

struct Truth {  // a boolean: every byte but zero is true
  std::uint8_t byte;
  template <class T>
  explicit operator T() const {
    return static_cast<T>(byte != 0);
  }
};

// A number in another type. Floats beyond a small whole type are up to the
// compiler; on x86 numpy keeps the low bits of a 32-bit integer, where vectors
// of some compilers stop at the ends of the small type.
template <class To, class From>
To number(From v) {
#if defined(_M_X64) || defined(__x86_64__)
  if constexpr (std::is_floating_point_v<From> && std::is_integral_v<To> && sizeof(To) < sizeof(std::int32_t))
    return static_cast<To>(static_cast<std::int32_t>(v));
#endif
  return static_cast<To>(v);
}

template <class From, class To, bool ToBool>
void convert(const char* in, char* out, npy_intp n) {
  const From* __restrict a = reinterpret_cast<const From*>(in);
  To* __restrict o = reinterpret_cast<To*>(out);
  for (npy_intp i = 0; i < n; ++i) {
    if constexpr (std::is_same_v<From, Truth>) o[i] = static_cast<To>(a[i]);
    else if constexpr (ToBool) o[i] = a[i] != From(0);
    else o[i] = number<To>(a[i]);
  }
}

template <class From>
Convert convert_to(int type) {
  switch (type) {
    case NPY_BOOL: return &convert<From, npy_bool, true>;
    case NPY_BYTE: return &convert<From, npy_byte, false>;
    case NPY_UBYTE: return &convert<From, npy_ubyte, false>;
    case NPY_SHORT: return &convert<From, npy_short, false>;
    case NPY_USHORT: return &convert<From, npy_ushort, false>;
    case NPY_INT: return &convert<From, npy_int, false>;
    case NPY_UINT: return &convert<From, npy_uint, false>;
    case NPY_LONG: return &convert<From, npy_long, false>;
    case NPY_ULONG: return &convert<From, npy_ulong, false>;
    case NPY_LONGLONG: return &convert<From, npy_longlong, false>;
    case NPY_ULONGLONG: return &convert<From, npy_ulonglong, false>;
    case NPY_FLOAT: return &convert<From, npy_float, false>;
    case NPY_DOUBLE: return &convert<From, npy_double, false>;
    default: return nullptr;
  }
}

Convert conversion(int from, int to) {
  switch (from) {
    case NPY_BOOL: return convert_to<Truth>(to);
    case NPY_BYTE: return convert_to<npy_byte>(to);
    case NPY_UBYTE: return convert_to<npy_ubyte>(to);
    case NPY_SHORT: return convert_to<npy_short>(to);
    case NPY_USHORT: return convert_to<npy_ushort>(to);
    case NPY_INT: return convert_to<npy_int>(to);
    case NPY_UINT: return convert_to<npy_uint>(to);
    case NPY_LONG: return convert_to<npy_long>(to);
    case NPY_ULONG: return convert_to<npy_ulong>(to);
    case NPY_LONGLONG: return convert_to<npy_longlong>(to);
    case NPY_ULONGLONG: return convert_to<npy_ulonglong>(to);
    case NPY_FLOAT: return convert_to<npy_float>(to);
    case NPY_DOUBLE: return convert_to<npy_double>(to);
    default: return nullptr;
  }
}

// The unit of a time type: 'D', 'M' or 'Y' for one of these, 0 for all else.
char calendar_unit(PyArray_Descr* d) {
  if (d->type_num != NPY_DATETIME || PyDataType_ISBYTESWAPPED(d) || PyDataType_METADATA(d)) return 0;
  const auto* own = reinterpret_cast<const PyArray_DatetimeDTypeMetaData*>(PyDataType_C_METADATA(d));
  if (!own || own->meta.num != 1) return 0;
  return own->meta.base == NPY_FR_D ? 'D' : own->meta.base == NPY_FR_M ? 'M' : own->meta.base == NPY_FR_Y ? 'Y' : 0;
}

// Days since 1970 as months or years since then; false for days too far off.
//
// The year is taken to begin in March, so that the day that comes and goes is
// its last one. From day 0 of such a calendar, 400 years are 146097 days, four
// years of a century 1461, and five months 153. Days often come in order: those
// that share a month (or most of a year) with the one before take its number.
bool from_days(const npy_int64* in, npy_int64* out, npy_intp n, bool years) {
  constexpr npy_int64 kFar = 1'000'000'000, kAges = 10000, kStart = 719468 + kAges * 146097;  // 1970-01-01, some ages after the year 0
  npy_int64 from = 0, value = 0;
  std::uint64_t length = 0;
  for (npy_intp i = 0; i < n; ++i) {
    const npy_int64 day = in[i];
    if (static_cast<std::uint64_t>(day) - static_cast<std::uint64_t>(from) >= length) {
      if (day == NPY_DATETIME_NAT) {
        out[i] = day;
        continue;
      }
      if (day < -kFar || day > kFar) return false;
      const npy_int64 quarters = 4 * (day + kStart) + 3, century = quarters / 146097;
      const npy_int64 left = quarters % 146097 / 4 * 4 + 3, year = 100 * century + left / 1461, in_year = left % 1461 / 4;
      const npy_int64 month = (5 * in_year + 2) / 153;  // 0 is March
      const npy_int64 civil = year + (month >= 10) - 1970 - 400 * kAges;
      if (years) {
        value = civil;
        from = day - in_year + (month >= 10 ? 306 : 0);
        length = month >= 10 ? 59 : 306;
      } else {
        value = 12 * civil + (month + 2) % 12;
        from = day - in_year + (153 * month + 2) / 5;
        length = 28;
      }
      if (day - from >= static_cast<npy_int64>(length)) length = 0;
    }
    out[i] = value;
  }
  return true;
}

PyObject* calendar(PyArrayObject* a, PyArray_Descr* to, char unit) {
  const npy_intp n = PyArray_SIZE(a), pieces = share(16 * n, 1 << 18);
  Py_INCREF(to);
  PyObject* made = PyArray_NewLikeArray(a, NPY_KEEPORDER, to, 0);
  if (!made) return nullptr;
  const auto* in = static_cast<const npy_int64*>(PyArray_DATA(a));
  auto* out = static_cast<npy_int64*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
  std::atomic<bool> good{true};
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = n * t / pieces;
    if (!from_days(in + lo, out + lo, n * (t + 1) / pieces - lo, unit == 'Y')) good = false;
  });
  Py_END_ALLOW_THREADS
  if (!good) return Py_DECREF(made), nullptr;
  ++g_taken;
  return made;
}

// `a` in another type, in its own order; nullptr for what is numpy's to do.
PyObject* converted(PyArrayObject* a, PyArray_Descr* to) {
  if (!(PyArray_IS_C_CONTIGUOUS(a) || PyArray_IS_F_CONTIGUOUS(a)) || !PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a) || PyDataType_ISBYTESWAPPED(to))
    return nullptr;
  const int from_type = PyArray_TYPE(a), to_type = to->type_num;
  if (from_type == NPY_DATETIME && calendar_unit(PyArray_DESCR(a)) == 'D')
    if (const char unit = calendar_unit(to); unit == 'M' || unit == 'Y') return calendar(a, to, unit);
  const Convert job = conversion(from_type, to_type);
  if (!job || !conversion(to_type, from_type)) return nullptr;
  const npy_intp n = PyArray_SIZE(a), in_size = PyArray_ITEMSIZE(a), out_size = PyDataType_ELSIZE(to);
  const npy_intp pieces = share(n * (in_size + out_size), 1 << 18);
  if (pieces < 2) return nullptr;
  Py_INCREF(to);
  PyObject* made = PyArray_NewLikeArray(a, NPY_KEEPORDER, to, 0);
  if (!made) return nullptr;
  const char* in = PyArray_BYTES(a);
  char* out = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  std::atomic<int> raised{0};
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = n * t / pieces & ~npy_intp{63}, hi = t + 1 == pieces ? n : n * (t + 1) / pieces & ~npy_intp{63};
    watched(raised, [&] {
      if (from_type == to_type) copy_bytes(out + lo * out_size, in + lo * in_size, static_cast<std::size_t>((hi - lo) * in_size));
      else job(in + lo * in_size, out + lo * out_size, hi - lo);
    });
  });
  Py_END_ALLOW_THREADS
  // A number that does not fit: what comes out is up to numpy's own loop.
  if (numpys_flags(raised)) {
    Py_DECREF(made);
    return nullptr;
  }
  ++g_taken;
  return made;
}

PyObject* astype(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);
Method g_astype{"astype", &astype};

PyObject* astype(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  auto* a = reinterpret_cast<PyArrayObject*>(self);
  if (PyArray_CheckExact(self) && PyArray_SIZE(a) >= kLeast) {
    std::array<PyObject*, 5> all{};
    static constexpr std::array<const char*, 5> kNames{"dtype", "order", "casting", "subok", "copy"};
    if (arguments(kNames, args, count, names, all) && all[0] && !all[1] && !all[2] && !all[3] && (!all[4] || PyBool_Check(all[4]))) {
      PyArray_Descr* to = nullptr;
      if (PyArray_DescrConverter(all[0], &to) == NPY_SUCCEED && to) {
        PyObject* made = nullptr;
        if (count == 1 && !names && !PyDataType_ISBYTESWAPPED(to) && !PyDataType_METADATA(to)) made = chained_cast(a, to->type_num, g_astype.descriptor, args, count);
        if (!made && waiting() && !settle_all()) {
          Py_DECREF(to);
          return nullptr;
        }
        if (!made && !(all[4] == Py_False && to->type_num == PyArray_TYPE(a))) made = converted(a, to);
        Py_DECREF(to);
        if (made || PyErr_Occurred()) return made;
      } else {
        PyErr_Clear();
      }
    }
  }
  return g_astype.pass_on(self, args, count, names);
}

// ---- argmin, argmax ----

bool is_nan(const char* p, int type) {
  if (type == NPY_FLOAT) {
    float v;
    std::memcpy(&v, p, sizeof v);
    return v != v;
  }
  if (type == NPY_DOUBLE) {
    double v;
    std::memcpy(&v, p, sizeof v);
    return v != v;
  }
  return false;
}

PyObject* place_of(PyArrayObject* a, PyObject* axis, bool most) {
  const int ndim = PyArray_NDIM(a), type = PyArray_TYPE(a);
  if (ndim == 0 || !(PyArray_ISINTEGER(a) || type == NPY_BOOL || type == NPY_FLOAT || type == NPY_DOUBLE) || !PyArray_IS_C_CONTIGUOUS(a) ||
      !PyArray_ISBEHAVED_RO(a))
    return nullptr;
  int k = 0;
  const bool all = !axis || axis == Py_None;
  if (!all && !whole_number(axis, ndim, k)) return nullptr;
  auto* const funcs = PyDataType_GetArrFuncs(PyArray_DESCR(a));
  PyArray_ArgFunc* const find = most ? funcs->argmax : funcs->argmin;
  if (!find) return nullptr;
  const npy_intp size = PyArray_ITEMSIZE(a), total = PyArray_SIZE(a);
  char* in = PyArray_BYTES(a);
  if (all || ndim == 1) {
    const npy_intp pieces = share(total * size, 1 << 18);
    if (pieces < 2) return nullptr;
    std::vector<npy_intp> at(static_cast<std::size_t>(pieces));
    npy_intp best = 0;
    Py_BEGIN_ALLOW_THREADS
    run(static_cast<int>(pieces), [&](int t) {
      const npy_intp lo = total * t / pieces, hi = total * (t + 1) / pieces;
      npy_intp here = 0;
      find(in + lo * size, hi - lo, &here, a);
      at[static_cast<std::size_t>(t)] = lo + here;
    });
    // The first of the best ones, and the first NaN before all, as in numpy.
    best = at[0];
    for (std::size_t t = 1; t < at.size() && !is_nan(in + best * size, type); ++t) {
      if (is_nan(in + at[t] * size, type)) {
        best = at[t];
        break;
      }
      std::array<char, 32> two;
      std::memcpy(two.data(), in + best * size, static_cast<std::size_t>(size));
      std::memcpy(two.data() + size, in + at[t] * size, static_cast<std::size_t>(size));
      npy_intp which = 0;
      find(two.data(), 2, &which, a);
      if (which == 1) best = at[t];
    }
    Py_END_ALLOW_THREADS
    ++g_taken;
    PyArray_Descr* d = PyArray_DescrFromType(NPY_INTP);
    PyObject* found = PyArray_Scalar(&best, d, nullptr);
    Py_DECREF(d);
    return found;
  }
  const npy_intp n = PyArray_DIM(a, k);
  if (n == 0) return nullptr;
  std::array<npy_intp, NPY_MAXDIMS> shape;
  npy_intp outer = 1, inner = 1;
  for (int i = 0, j = 0; i < ndim; ++i) {
    if (i == k) continue;
    shape[static_cast<std::size_t>(j++)] = PyArray_DIM(a, i);
    (i < k ? outer : inner) *= PyArray_DIM(a, i);
  }
  PyObject* made = PyArray_SimpleNew(ndim - 1, shape.data(), NPY_INTP);
  if (!made) return nullptr;
  auto* out = static_cast<npy_intp*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
  const npy_intp lines = outer * inner, pieces = std::min(lines, share(total * std::max<npy_intp>(size, 4), 1 << 17));
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = lines * t / pieces, hi = lines * (t + 1) / pieces;
    if (inner == 1) {
      for (npy_intp j = lo; j < hi; ++j) find(in + j * n * size, n, out + j, a);
      return;
    }
    constexpr npy_intp kColumns = 16;
    std::vector<char> lined(static_cast<std::size_t>(n * size * kColumns));
    for (npy_intp j = lo; j < hi;) {
      const npy_intp o = j / inner, c = j % inner, some = std::min({kColumns, hi - j, inner - c});
      const char* from = in + (o * n * inner + c) * size;
      const auto turn = [&](auto kind) {
        using T = decltype(kind);
        for (npy_intp i = 0; i < n; ++i)
          for (npy_intp s = 0; s < some; ++s)
            std::memcpy(lined.data() + (s * n + i) * static_cast<npy_intp>(sizeof(T)), from + (i * inner + s) * static_cast<npy_intp>(sizeof(T)), sizeof(T));
      };
      size == 1 ? turn(std::uint8_t{}) : size == 2 ? turn(std::uint16_t{}) : size == 4 ? turn(std::uint32_t{}) : turn(std::uint64_t{});
      for (npy_intp s = 0; s < some; ++s) find(lined.data() + s * n * size, n, out + j + s, a);
      j += some;
    }
  });
  Py_END_ALLOW_THREADS
  ++g_taken;
  return made;
}

PyObject* argmin(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);
PyObject* argmax(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);
Method g_argmin{"argmin", &argmin}, g_argmax{"argmax", &argmax};

PyObject* find_place(const Method& method, bool most, PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  auto* a = reinterpret_cast<PyArrayObject*>(self);
  if (PyArray_CheckExact(self) && PyArray_SIZE(a) >= kLeast) {
    std::array<PyObject*, 2> all{};
    static constexpr std::array<const char*, 2> kNames{"axis", "out"};
    if (arguments(kNames, args, count, names, all) && (!all[1] || all[1] == Py_None)) {
      PyObject* found = place_of(a, all[0], most);
      if (found || PyErr_Occurred()) return found;
    }
  }
  return method.pass_on(self, args, count, names);
}

PyObject* argmin(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  return find_place(g_argmin, false, self, args, count, names);
}
PyObject* argmax(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  return find_place(g_argmax, true, self, args, count, names);
}

// ---- accumulate ----

std::array<const PyObject*, 4> g_running{};  // add, multiply, maximum, minimum

template <class In>
void running_sum(const char* before, const char* in, char* out, npy_intp n, npy_intp step) {
  // out[i] = before[i] + in[i], `step` items on from each other; `before` may lie in `out`.
  for (npy_intp i = 0; i < n; ++i) {
    std::uint64_t v;
    std::memcpy(&v, before + i * step * 8, 8);
    v += static_cast<std::uint64_t>(reinterpret_cast<const In*>(in)[i * step]);
    std::memcpy(out + i * step * 8, &v, 8);
  }
}
template <class In>
void widen(const char* in, char* out, npy_intp n) {
  for (npy_intp i = 0; i < n; ++i) {
    const auto v = static_cast<std::uint64_t>(reinterpret_cast<const In*>(in)[i]);
    std::memcpy(out + i * 8, &v, 8);
  }
}

// Running sums or products along up to four lines at once, whose first items
// are written already. The last result stays in a register, where numpy's loop
// waits for it to come back from memory. False if a line ends in NaN: which
// one it is, is up to numpy's loop.
template <class T, bool kTimes>
bool along(const char* in, char* out, npy_intp n, npy_intp lines) {
  const T* v = reinterpret_cast<const T*>(in);
  T* to = reinterpret_cast<T*>(out);
  const auto next = [](T a, T b) { return kTimes ? a * b : a + b; };
  if (lines == 4) {
    T a = to[0], b = to[n], c = to[2 * n], d = to[3 * n];
    for (npy_intp i = 1; i < n; ++i) {
      to[i] = a = next(a, v[i]);
      to[n + i] = b = next(b, v[n + i]);
      to[2 * n + i] = c = next(c, v[2 * n + i]);
      to[3 * n + i] = d = next(d, v[3 * n + i]);
    }
    return a == a && b == b && c == c && d == d;
  }
  bool fine = true;
  for (npy_intp l = 0; l < lines; ++l, v += n, to += n) {
    T a = to[0];
    for (npy_intp i = 1; i < n; ++i) to[i] = a = next(a, v[i]);
    fine = fine && a == a;
  }
  return fine;
}

PyObject* accumulated(PyObject* self, PyArrayObject* a, PyObject* axis) {
  const int ndim = PyArray_NDIM(a), type = PyArray_TYPE(a);
  const bool number = PyArray_ISINTEGER(a) || type == NPY_BOOL;
  if (ndim < 1 || !(number || type == NPY_FLOAT || type == NPY_DOUBLE) || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISBEHAVED_RO(a)) return nullptr;
  const auto which = std::find(g_running.begin(), g_running.end(), self) - g_running.begin();
  if (which == 4) return nullptr;
  int k = 0;
  if (axis && !whole_number(axis, ndim, k)) return nullptr;
  const npy_intp n = PyArray_DIM(a, k), total = PyArray_SIZE(a), in_size = PyArray_ITEMSIZE(a);
  const npy_intp pieces_wanted = share(total * std::max<npy_intp>(in_size, 8), 1 << 18);
  // One line is one after the other, on one core.
  const bool quick = which < 2 && !number;
  if (n < 2 || (ndim == 1 ? !quick : pieces_wanted < 2)) return nullptr;
  npy_intp outer = 1, inner = 1;
  for (int i = 0; i < ndim; ++i)
    if (i != k) (i < k ? outer : inner) *= PyArray_DIM(a, i);

  int result = type;
  const Loop* loop = nullptr;
  void* data = nullptr;
  void (*add)(const char*, const char*, char*, npy_intp, npy_intp) = nullptr;
  void (*start)(const char*, char*, npy_intp) = nullptr;
  if (number && which == 0) {
    result = in_size == 8 ? type : PyTypeNum_ISUNSIGNED(type) && type != NPY_BOOL ? NPY_UINTP : NPY_INTP;
    if (sizeof(npy_intp) != 8) return nullptr;
    const auto use = [&](auto kind) {
      add = &running_sum<decltype(kind)>;
      start = &widen<decltype(kind)>;
    };
    const bool sign = !PyTypeNum_ISUNSIGNED(type);
    if (type == NPY_BOOL) use(Truth{});
    else if (in_size == 1 && !sign) use(std::uint8_t{});
    else if (in_size == 1) use(std::int8_t{});
    else if (in_size == 2) sign ? use(std::int16_t{}) : use(std::uint16_t{});
    else if (in_size == 4) sign ? use(std::int32_t{}) : use(std::uint32_t{});
    else use(std::uint64_t{});
  } else {
    if (number && (which == 1 || type == NPY_BOOL)) return nullptr;
    const auto* u = reinterpret_cast<const PyUFuncObject*>(self);
    for (int j = 0; j < u->ntypes && !loop; ++j) {
      const char* t = u->types + j * u->nargs;
      if (t[0] != type || t[1] != type || t[2] != type) continue;
      loop = loop_of(u, j);
      data = u->data ? const_cast<void*>(u->data[j]) : nullptr;
      break;
    }
    if (!loop) return nullptr;
  }
  PyObject* made = PyArray_SimpleNew(ndim, PyArray_DIMS(a), result);
  if (!made) return nullptr;
  char *in = PyArray_BYTES(a), *out = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  const npy_intp out_size = PyArray_ITEMSIZE(reinterpret_cast<PyArrayObject*>(made));
  const npy_intp lines = outer * inner, pieces = std::min(lines, pieces_wanted);
  std::atomic<int> raised{0};
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = lines * t / pieces, hi = lines * (t + 1) / pieces;
    watched(raised, [&] {
      for (npy_intp j = lo; j < hi;) {
        // Lines side by side, as many as stay in the cache, a step of all at a time.
        const npy_intp o = j / inner, c = j % inner, some = inner == 1 ? 1 : std::min({npy_intp{1024}, hi - j, inner - c});
        char *from = in + (o * n * inner + c) * in_size, *to = out + (o * n * inner + c) * out_size;
        if (inner == 1 && quick) {
          const npy_intp many = std::min<npy_intp>(4, hi - j);
          for (npy_intp l = 0; l < many; ++l) std::memcpy(to + l * n * out_size, from + l * n * in_size, static_cast<std::size_t>(out_size));
          const bool fine = type == NPY_DOUBLE ? (which ? along<double, true>(from, to, n, many) : along<double, false>(from, to, n, many))
                                               : (which ? along<float, true>(from, to, n, many) : along<float, false>(from, to, n, many));
          for (npy_intp l = 0; l < many && !fine; ++l) {
            char* args[3] = {to + l * n * out_size, from + (l * n + 1) * in_size, to + (l * n + 1) * out_size};
            const npy_intp steps[3] = {out_size, in_size, out_size}, rest = n - 1;
            loop->original(args, &rest, steps, data);
          }
          j += many;
          continue;
        }
        if (loop) std::memcpy(to, from, static_cast<std::size_t>(some * out_size));
        else start(from, to, some);
        if (inner == 1) {
          if (loop) {
            char* args[3] = {to, from + in_size, to + out_size};
            const npy_intp steps[3] = {out_size, in_size, out_size}, rest = n - 1;
            loop->original(args, &rest, steps, data);
          } else {
            add(to, from + in_size, to + out_size, n - 1, 1);
          }
        } else {
          for (npy_intp i = 1; i < n; ++i) {
            char *before = to + (i - 1) * inner * out_size, *row = from + i * inner * in_size;
            if (loop) {
              char* args[3] = {before, row, to + i * inner * out_size};
              const npy_intp steps[3] = {out_size, in_size, out_size};
              loop->original(args, &some, steps, data);
            } else {
              add(before, row, to + i * inner * out_size, some, 1);
            }
          }
        }
        j += some;
      }
    });
  });
  Py_END_ALLOW_THREADS
  if (const int flags = numpys_flags(raised); flags && loop && PyUFunc_GiveFloatingpointErrors("accumulate", flags) < 0) {
    Py_DECREF(made);
    return nullptr;
  }
  ++g_taken;
  return made;
}

PyObject* accumulate(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);
Method g_accumulate{"accumulate", &accumulate};

PyObject* accumulate(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  std::array<PyObject*, 4> all{};
  static constexpr std::array<const char*, 4> kNames{"array", "axis", "dtype", "out"};
  if (count > 0 && PyArray_CheckExact(args[0]) && PyArray_SIZE(reinterpret_cast<PyArrayObject*>(args[0])) >= kLeast &&
      arguments(kNames, args, count, names, all) && (!all[2] || all[2] == Py_None) && (!all[3] || all[3] == Py_None)) {
    PyObject* found = accumulated(self, reinterpret_cast<PyArrayObject*>(args[0]), all[1]);
    if (found || PyErr_Occurred()) return found;
  }
  return g_accumulate.pass_on(self, args, count, names);
}

// ---- dot ----

PyObject* g_matmul = nullptr;

PyObject* dot(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);
Method g_dot{"dot", &dot};

// Of whole numbers of one type: the sums of numpy.matmul, which has a kernel.
PyObject* dot(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (count == 1 && !names && PyArray_CheckExact(self) && PyArray_CheckExact(args[0])) {
    auto *a = reinterpret_cast<PyArrayObject*>(self), *b = reinterpret_cast<PyArrayObject*>(args[0]);
    const int type = PyArray_TYPE(a);
    if (PyArray_NDIM(a) == 2 && PyArray_NDIM(b) == 2 && type == PyArray_TYPE(b) && (PyTypeNum_ISINTEGER(type) || type == NPY_BOOL) &&
        PyArray_DIM(a, 1) == PyArray_DIM(b, 0) && static_cast<double>(PyArray_SIZE(a)) * static_cast<double>(PyArray_DIM(b, 1)) >= 4096)
      return PyObject_CallFunctionObjArgs(g_matmul, self, args[0], nullptr);
  }
  return g_dot.pass_on(self, args, count, names);
}

// ---- roll ----

// Part of a line of `n` items, `step` bytes apart, that lies `by` places further on in `out`.
template <class T>
void turn_line(const char* in, npy_intp step, npy_intp n, npy_intp by, T* out) {
  if (step == static_cast<npy_intp>(sizeof(T))) {
    copy_bytes(out + by, in, static_cast<std::size_t>(n - by) * sizeof(T));
    copy_bytes(out, in + (n - by) * step, static_cast<std::size_t>(by) * sizeof(T));
    return;
  }
  for (npy_intp i = 0; i < by; ++i) out[i] = *reinterpret_cast<const T*>(in + (n - by + i) * step);
  for (npy_intp i = by; i < n; ++i) out[i] = *reinterpret_cast<const T*>(in + (i - by) * step);
}
struct Word16 {
  std::uint64_t part[2];
};

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

PyObject* rolled(PyArrayObject* a, const npy_intp* shifts, const int* axes, int count) {
  const int whole = PyArray_NDIM(a), type = PyArray_TYPE(a);
  if (whole == 0 || whole > 8 || PyArray_SIZE(a) == 0 || PyDataType_REFCHK(PyArray_DESCR(a)) || type >= NPY_NTYPES_LEGACY || type == NPY_VOID || !PyArray_ISALIGNED(a)) return nullptr;
  const bool dense = PyArray_IS_C_CONTIGUOUS(a);
  if (!dense) {  // the result lies in memory as `a` does
    npy_intp after = 1;
    for (int k = whole; k-- > 0;) {
      if (PyArray_DIM(a, k) == 1) continue;
      if (PyArray_STRIDE(a, k) < after) return nullptr;
      after = PyArray_STRIDE(a, k);
    }
    if (!axes && whole > 1) return nullptr;
  }
  npy_intp dims[9], steps[9], by[9] = {};
  int ndim = whole;
  const npy_intp item = PyArray_ITEMSIZE(a);
  if (axes) {
    std::copy_n(PyArray_DIMS(a), whole, dims);
    std::copy_n(PyArray_STRIDES(a), whole, steps);
  } else {
    ndim = 1;
    dims[0] = PyArray_SIZE(a);
    steps[0] = dense ? item : PyArray_STRIDE(a, 0);
  }
  for (int i = 0; i < count; ++i) {
    const int k = axes ? axes[i] : 0;
    by[k] = ((by[k] + shifts[i] % dims[k]) % dims[k] + dims[k]) % dims[k];
  }
  // Axes inside the last one that moves are part of its items, if nothing lies between them.
  npy_intp unit = item;
  while (ndim > 1 && by[ndim - 1] == 0 && steps[ndim - 1] == unit) unit *= dims[--ndim];
  if (steps[ndim - 1] == unit) {
    dims[ndim - 1] *= unit;
    by[ndim - 1] *= unit;
    steps[ndim - 1] = unit = 1;
  }
  if (!(unit == 1 || unit == 2 || unit == 4 || unit == 8 || unit == 16)) return nullptr;
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  PyObject* made = PyArray_NewFromDescr(&PyArray_Type, d, whole, PyArray_DIMS(a), nullptr, nullptr, 0, nullptr);
  if (!made) return nullptr;
  const char* in = PyArray_BYTES(a);
  char* out = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made));
  const npy_intp n = dims[ndim - 1], step = steps[ndim - 1], head = by[ndim - 1], line = n * unit, bytes = PyArray_NBYTES(a), lines = bytes / line;
  const auto row_of = [&](npy_intp row) {  // where the row of the result comes from
    npy_intp from = 0;
    for (int i = ndim - 2; i >= 0; --i) {
      const npy_intp own = row % dims[i];
      from += (own >= by[i] ? own - by[i] : own - by[i] + dims[i]) * steps[i];
      row /= dims[i];
    }
    return in + from;
  };
  const auto one = [&](npy_intp row) {
    const char* from = row_of(row);
    char* to = out + row * line;
    if (unit == 1) turn_line(from, step, n, head, reinterpret_cast<std::uint8_t*>(to));
    else if (unit == 2) turn_line(from, step, n, head, reinterpret_cast<std::uint16_t*>(to));
    else if (unit == 4) turn_line(from, step, n, head, reinterpret_cast<std::uint32_t*>(to));
    else if (unit == 8) turn_line(from, step, n, head, reinterpret_cast<std::uint64_t*>(to));
    else turn_line(from, step, n, head, reinterpret_cast<Word16*>(to));
  };
  ++g_taken;
  if (bytes <= 1 << 14) {
    for (npy_intp row = 0; row < lines; ++row) one(row);
    return made;
  }
  Py_BEGIN_ALLOW_THREADS
  // Items that lie apart bring a line of the cache each.
  const npy_intp pieces = share(dense ? bytes : bytes / unit * std::clamp<npy_intp>(step, unit, 64), 1 << 18);
  if (lines >= 2 * pieces || unit != 1) {
    run(static_cast<int>(std::min(pieces, lines)), [&](int t) {
      const npy_intp all = std::min(pieces, lines);
      for (npy_intp row = lines * t / all; row < lines * (t + 1) / all; ++row) one(row);
    });
  } else {
    run(static_cast<int>(pieces), [&](int t) {
      npy_intp at = bytes * t / pieces & ~npy_intp{63};
      const npy_intp end = t + 1 == pieces ? bytes : bytes * (t + 1) / pieces & ~npy_intp{63};
      while (at < end) {
        const npy_intp row = at / line, stop = std::min(line, end - row * line);
        const char* from = row_of(row);
        for (npy_intp here = at - row * line; here < stop;) {
          const npy_intp until = here < head ? std::min(head, stop) : stop;
          copy_bytes(out + row * line + here, from + (here < head ? here + line - head : here - head), static_cast<std::size_t>(until - here));
          here = until;
        }
        at = row * line + stop;
      }
    });
  }
  Py_END_ALLOW_THREADS
  return made;
}

void add_methods(py::module_& m) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  m.def("take_methods", [] {
    if (!g_running[0]) {
      const py::object umath = py::module_::import("numpy._core.umath");
      const std::array<const char*, 4> names{"add", "multiply", "maximum", "minimum"};
      for (std::size_t i = 0; i < 4; ++i) g_running[i] = py::object(umath.attr(names[i])).release().ptr();
      g_matmul = py::object(umath.attr("matmul")).release().ptr();
    }
    g_astype.take(&PyArray_Type);
    g_argmin.take(&PyArray_Type);
    g_argmax.take(&PyArray_Type);
    g_dot.take(&PyArray_Type);
    g_accumulate.take(&PyUFunc_Type);
  });
  m.def("give_back_methods", [] {
    g_astype.give_back(&PyArray_Type);
    g_argmin.give_back(&PyArray_Type);
    g_argmax.give_back(&PyArray_Type);
    g_dot.give_back(&PyArray_Type);
    g_accumulate.give_back(&PyUFunc_Type);
  });
  m.def("methods_taken", [] { return g_taken; });
}

}  // namespace turbo
