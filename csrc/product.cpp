// a @ b where numpy has no BLAS for it, and stacks of small matrices.
//
// numpy multiplies whole numbers item by item, down the columns of the second
// matrix. Here both matrices are copied into strips that fit the cache, and
// the result is made in tiles. Sums of whole numbers are the same in any order.
//
// A stack is a loop over BLAS calls: with small matrices each call has one core.
// Matrices times vectors are shared out, call by call. Matrices times matrices
// are not: each of those calls takes BLAS's lock for a buffer.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/npy_math.h>
#include <numpy/ufuncobject.h>

#include "product.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "chain.h"
#include "loop.h"
#include "parallel.h"
#include "raised.h"
#include "stream.h"
#include "vector.h"

namespace py = pybind11;

namespace turbo {
namespace {

const Kernels* kernels() {
  static const Kernels* const found = []() -> const Kernels* {
#if defined(TURBO_X86) && defined(__GNUC__)
    const char* wanted = std::getenv("TURBONUM_SIMD");
    const auto is = [&](const char* name) { return wanted && std::strcmp(wanted, name) == 0; };
    static Kernels all;
    if (!is("basic") && !is("sse4") && vector_code_any()) return &(all = avx2_product::kernels());
    if (!is("basic") && __builtin_cpu_supports("sse4.1")) return &(all = sse4_product::kernels());
#endif
    return nullptr;
  }();
  return found;
}

enum class Truth : npy_ubyte {};  // a boolean: npy_bool is the type of small numbers too

struct Side {  // of a product: steps in bytes
  const char* at;
  npy_intp row, column;
};

// Strips of `wide` lines side by side, the last one filled up with zeros. Gives
// the bits that tell whether all items fit 32 with their sign.
template <class In, class T>
u64 strip(const char* from, npy_intp across, npy_intp along, npy_intp lines, npy_intp k, npy_intp wide, T* to) {
  u64 seen = 0;
  for (npy_intp i = 0; i < k; ++i, to += wide) {
    for (npy_intp j = 0; j < lines; ++j) {
      const In v = *reinterpret_cast<const In*>(from + i * along + j * across);
      if constexpr (sizeof(In) == 8) seen |= static_cast<u64>(v) + 0x80000000u;
      if constexpr (std::is_same_v<In, Truth>) to[j] = v != Truth{};
      else to[j] = static_cast<T>(v);
    }
    for (npy_intp j = lines; j < wide; ++j) to[j] = 0;
  }
  return seen >> 32;
}

constexpr npy_intp kStretch = 256;  // of k: a strip of it fits the first cache

template <class In, class T>
void multiplied(npy_intp m, npy_intp k, npy_intp n, Side a, Side b, char* out, npy_intp down_step, npy_intp right_step) {
  const Tiles<T>* tiles;
  if constexpr (sizeof(T) == 4) tiles = &kernels()->four;
  else tiles = &kernels()->wide;
  const npy_intp wide = tiles->columns;
  const npy_intp columns = (n + wide - 1) / wide;
  const auto cut = [](npy_intp all, npy_intp t, npy_intp count) { return all * t / count; };
  // Strips of six rows hold those of three as well, in another order: which
  // tiles there will be is known when the items have been seen.
  std::atomic<u64> seen{0};
  const auto right = room<T>(columns * wide * k + 16);
  T* const r = right.get() + to_line(right.get()) / sizeof(T);
  const npy_intp b_tasks = std::clamp<npy_intp>(columns * wide * k >> 13, 1, std::min<npy_intp>(columns, 2 * threads()));
  const npy_intp looks = sizeof(In) == 8 ? std::clamp<npy_intp>(m * k >> 14, 1, std::min<npy_intp>(m, 2 * threads())) : 0;
  run_checked(static_cast<int>(b_tasks + looks), [&](int t) {
    u64 mine = 0;
    if (t < b_tasks) {
      for (npy_intp j = cut(columns, t, b_tasks); j < cut(columns, t + 1, b_tasks); ++j)
        mine |= strip<In>(b.at + j * wide * b.column, b.column, b.row, std::min(wide, n - j * wide), k, wide, r + j * k * wide);
    } else if constexpr (sizeof(In) == 8) {
      for (npy_intp i = cut(m, t - b_tasks, looks); i < cut(m, t - b_tasks + 1, looks); ++i)
        for (npy_intp x = 0; x < k; ++x) mine |= static_cast<u64>(*reinterpret_cast<const In*>(a.at + i * a.row + x * a.column)) + 0x80000000u;
      mine >>= 32;
    }
    if (mine) seen |= mine;
  });
  if constexpr (sizeof(T) == 8)
    if (!seen) tiles = &kernels()->narrow;
  const npy_intp high = tiles->rows, rows = (m + high - 1) / high;
  const double work = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  const npy_intp blocks = std::clamp<npy_intp>(static_cast<npy_intp>(work / 1e5), 1, 3 * threads());
  const npy_intp down = std::min(rows, std::max(blocks, (rows + 15) / 16)), across = std::min(columns, std::max<npy_intp>(1, (blocks + down - 1) / down));
  run_checked(static_cast<int>(down * across), [&](int t) {
    const npy_intp y = t / across, x = t % across, i0 = cut(rows, y, down), i1 = cut(rows, y + 1, down), j0 = cut(columns, x, across), j1 = cut(columns, x + 1, across);
    const npy_intp broad = (j1 - j0) * wide;
    const auto left = room<T>((i1 - i0) * high * std::min(k, kStretch) + 16), sums = room<T>((i1 - i0) * high * broad + 16);
    T *const l = left.get() + to_line(left.get()) / sizeof(T), *const s = sums.get() + to_line(sums.get()) / sizeof(T);
    std::fill_n(s, (i1 - i0) * high * broad, T{0});
    for (npy_intp at = 0; at < k; at += kStretch) {
      const npy_intp size = std::min(kStretch, k - at);
      for (npy_intp i = i0; i < i1; ++i) strip<In>(a.at + i * high * a.row + at * a.column, a.row, a.column, std::min(high, m - i * high), size, high, l + (i - i0) * size * high);
      for (npy_intp j = j0; j < j1; ++j)
        for (npy_intp i = i0; i < i1; ++i) tiles->tile(size, l + (i - i0) * size * high, r + (j * k + at) * wide, s + (i - i0) * high * broad + (j - j0) * wide, broad);
    }
    for (npy_intp i = i0 * high; i < std::min(m, i1 * high); ++i) {
      const T* from = s + (i - i0 * high) * broad;
      char* to = out + i * down_step + j0 * wide * right_step;
      const npy_intp many = std::min(n, j1 * wide) - j0 * wide;
      for (npy_intp j = 0; j < many; ++j, to += right_step) {
        if constexpr (std::is_same_v<In, Truth>) *reinterpret_cast<npy_bool*>(to) = from[j] != 0;
        else *reinterpret_cast<In*>(to) = static_cast<In>(from[j]);
      }
    }
  });
}

struct Given {  // numpy's loop
  PyUFuncGenericFunction loop = nullptr;
};
std::array<Given, NPY_NTYPES_LEGACY> g_given{};
npy_intp g_products = 0;

// Up to here BLAS keeps to one core, and to a buffer on the stack.
constexpr double kAlone = 9000;
constexpr npy_intp kOnStack = 2048 - 160;

template <int kType, class In>
void product(char** args, npy_intp const* sizes, npy_intp const* steps, void* data) {
  const PyUFuncGenericFunction plain = g_given[kType].loop;
  const npy_intp outer = sizes[0], m = sizes[1], k = sizes[2], n = sizes[3];
  constexpr bool kWhole = !std::is_void_v<In>;
  constexpr npy_intp kItem = kType == NPY_FLOAT ? 4 : kType == NPY_CDOUBLE ? 16 : 8;
  // numpy stops at the first pair of true items: only large ones gain.
  constexpr double kLeast = kType == NPY_BOOL ? 5e5 : 2048;
  const double each = static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
  if (each == 0 || outer == 0) return plain(args, sizes, steps, data);
  const double work = each * static_cast<double>(outer);
  if constexpr (kWhole) {
    if (m > 1 && k > 1 && n > 1 && each >= kLeast && kernels()) {
      using T = std::conditional_t<sizeof(In) == 8, u64, u32>;
      const auto one = [&](npy_intp o) {
        multiplied<In, T>(m, k, n, {args[0] + o * steps[0], steps[3], steps[4]}, {args[1] + o * steps[1], steps[5], steps[6]}, args[2] + o * steps[2], steps[7], steps[8]);
      };
      try {
        if (const npy_intp tasks = std::min<npy_intp>(outer, 3 * threads()); outer >= threads() && each < 1e6)
          run_checked(static_cast<int>(tasks), [&](int t) {
            for (npy_intp o = outer * t / tasks; o < outer * (t + 1) / tasks; ++o) one(o);
          });
        else
          for (npy_intp o = 0; o < outer; ++o) one(o);
        ++g_products;
        return;
      } catch (const std::bad_alloc&) {  // numpy's loop needs no memory
      }
    }
  }
  const bool light = (m == 1 || n == 1) && each <= kAlone && (k + std::max(m, n)) * kItem <= kOnStack;
  const npy_intp tasks = std::min({outer, static_cast<npy_intp>((work + 60.0 * static_cast<double>(outer)) / 60000), npy_intp{3} * threads()});
  if (tasks < 2 || threads() < 2 || is_inline() || (!kWhole && !light)) return plain(args, sizes, steps, data);
  std::atomic<int> raised{0};
  run(static_cast<int>(tasks), [&](int t) {
    const npy_intp lo = outer * t / tasks, hi = outer * (t + 1) / tasks;
    char* at[3] = {args[0] + lo * steps[0], args[1] + lo * steps[1], args[2] + lo * steps[2]};
    const npy_intp own[4] = {hi - lo, m, k, n};
    watched(raised, [&] { plain(at, own, steps, data); });
  });
  if (raised) std::feraiseexcept(raised);
  ++g_products;
}

// f(type number, stand-in) for every type.
template <class F>
void for_types(const F& f) {
  const auto whole = [&]<int kType, class In>() { f(kType, &product<kType, In>); };
  whole.template operator()<NPY_BOOL, Truth>();
  whole.template operator()<NPY_BYTE, npy_byte>();
  whole.template operator()<NPY_UBYTE, npy_ubyte>();
  whole.template operator()<NPY_SHORT, npy_short>();
  whole.template operator()<NPY_USHORT, npy_ushort>();
  whole.template operator()<NPY_INT, npy_int>();
  whole.template operator()<NPY_UINT, npy_uint>();
  whole.template operator()<NPY_LONG, npy_long>();
  whole.template operator()<NPY_ULONG, npy_ulong>();
  whole.template operator()<NPY_LONGLONG, npy_longlong>();
  whole.template operator()<NPY_ULONGLONG, npy_ulonglong>();
  whole.template operator()<NPY_FLOAT, void>();
  whole.template operator()<NPY_DOUBLE, void>();
  whole.template operator()<NPY_CFLOAT, void>();
  whole.template operator()<NPY_CDOUBLE, void>();
}

// ---- small matrices: the loop at once, without the preparations of numpy

vectorcallfunc g_matmul = nullptr;
PyObject* g_matmul_ufunc = nullptr;
npy_intp g_little = 0;
constexpr int kFlags = FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID;

// numpy's loop for a type of its table, or ours in its place.
PyUFuncGenericFunction loop_for(const PyUFuncObject* u, int type) {
  for (int j = 0; j < u->ntypes; ++j) {
    const char* t = u->types + 3 * j;
    if (t[0] == type && t[1] == type && t[2] == type) return u->functions[j];
  }
  return nullptr;
}

}  // namespace

PyObject* quiet_product(PyObject* one, PyObject* two) {
  if (!g_matmul_ufunc || !PyArray_CheckExact(one) || !PyArray_CheckExact(two)) return nullptr;
  auto *a = reinterpret_cast<PyArrayObject*>(one), *b = reinterpret_cast<PyArrayObject*>(two);
  const int type = PyArray_TYPE(a), an = PyArray_NDIM(a), bn = PyArray_NDIM(b);
  if (type != PyArray_TYPE(b) || (type != NPY_DOUBLE && type != NPY_FLOAT) || an < 1 || an > 2 || bn < 1 || bn > 2 || !PyArray_ISALIGNED(a) || !PyArray_ISALIGNED(b) ||
      !PyArray_ISNOTSWAPPED(a) || !PyArray_ISNOTSWAPPED(b))
    return nullptr;
  const npy_intp m = an == 2 ? PyArray_DIM(a, 0) : 1, k = PyArray_DIM(a, an - 1), n = bn == 2 ? PyArray_DIM(b, 1) : 1;
  if (k != PyArray_DIM(b, 0) || m == 0 || k == 0 || n == 0 || m > 256 || n > 256 || k > 4096 || m * k * n > 4096) return nullptr;
  static const PyUFuncGenericFunction kDouble = loop_for(reinterpret_cast<PyUFuncObject*>(g_matmul_ufunc), NPY_DOUBLE), kSingle = loop_for(reinterpret_cast<PyUFuncObject*>(g_matmul_ufunc), NPY_FLOAT);
  const PyUFuncGenericFunction loop = type == NPY_DOUBLE ? kDouble : kSingle;
  if (!loop) return nullptr;
  const npy_intp item = type == NPY_DOUBLE ? 8 : 4;
  npy_intp shape[2];
  int ndim = 0;
  if (an == 2) shape[ndim++] = m;
  if (bn == 2) shape[ndim++] = n;
  PyObject* made = PyArray_SimpleNew(ndim, shape, type);
  if (!made) return nullptr;
  const auto step = [](PyArrayObject* x, int axis) { return PyArray_DIM(x, axis) == 1 ? 0 : PyArray_STRIDE(x, axis); };
  const npy_intp sizes[4] = {1, m, k, n};
  const npy_intp steps[9] = {0, 0, 0, an == 2 ? step(a, 0) : 0, step(a, an - 1), step(b, 0), bn == 2 ? step(b, 1) : 0, m == 1 ? 0 : (bn == 2 ? n : 1) * item, n == 1 ? 0 : item};
  char* args[3] = {PyArray_BYTES(a), PyArray_BYTES(b), PyArray_BYTES(reinterpret_cast<PyArrayObject*>(made))};
  if (std::fetestexcept(kFlags)) std::feclearexcept(FE_ALL_EXCEPT);
  loop(args, sizes, steps, nullptr);
  ++g_little;
  return PyArray_Return(reinterpret_cast<PyArrayObject*>(made));
}

PyObject* little_product(PyObject* one, PyObject* two) {
  PyObject* made = quiet_product(one, two);
  if (!made) return nullptr;
  if (const int raised = std::fetestexcept(kFlags)) {
    std::feclearexcept(FE_ALL_EXCEPT);
    if (PyUFunc_GiveFloatingpointErrors("matmul", numpys_flags(raised)) < 0) {
      Py_DECREF(made);
      return nullptr;
    }
  }
  return made;
}

namespace {

// Whether the product is one that the library of numpy gives to its threads.
bool shares_work(PyObject* const* args, Py_ssize_t count) {
  if (count < 2 || !PyArray_CheckExact(args[0]) || !PyArray_CheckExact(args[1])) return false;
  auto *a = reinterpret_cast<PyArrayObject*>(args[0]), *b = reinterpret_cast<PyArrayObject*>(args[1]);
  const int type = PyArray_TYPE(a), ndim = PyArray_NDIM(b);
  return type == PyArray_TYPE(b) && (PyTypeNum_ISFLOAT(type) || PyTypeNum_ISCOMPLEX(type)) && ndim > 0 && PyArray_SIZE(a) * (ndim > 1 ? PyArray_DIM(b, ndim - 1) : 1) >= 1 << 16;
}

PyObject* matmul_call(PyObject* self, PyObject* const* args, std::size_t flags, PyObject* names) {
  if (waiting() && !settle_all()) return nullptr;
  if (PyVectorcall_NARGS(flags) == 2 && !names) {
    PyObject* made = little_product(args[0], args[1]);
    if (made || PyErr_Occurred()) return made;
  }
  if (shares_work(args, PyVectorcall_NARGS(flags))) rest();
  return g_matmul(self, args, flags, names);
}

void take_small_products(const py::object& ufunc, bool take) {
  auto* u = reinterpret_cast<PyUFuncObject*>(ufunc.ptr());
  if (!PyObject_TypeCheck(ufunc.ptr(), &PyUFunc_Type)) return;
  if (take && u->vectorcall != &matmul_call) {
    g_matmul = u->vectorcall;
    if (!g_matmul_ufunc) g_matmul_ufunc = Py_NewRef(ufunc.ptr());
    u->vectorcall = &matmul_call;
  } else if (!take && u->vectorcall == &matmul_call) {
    u->vectorcall = g_matmul;
  }
}

// Puts the loops above in place of those of numpy.matmul, or numpy's back.
void take_products(const py::object& ufunc, bool take) {
  auto* u = reinterpret_cast<PyUFuncObject*>(ufunc.ptr());
  if (!PyObject_TypeCheck(ufunc.ptr(), &PyUFunc_Type) || u->nin != 2 || u->nout != 1) return;
  for_types([&](int type, PyUFuncGenericFunction own) {
    for (int j = 0; j < u->ntypes; ++j) {
      const char* t = u->types + 3 * j;
      if (t[0] != type || t[1] != type || t[2] != type) continue;
      auto*& at = const_cast<PyUFuncGenericFunction&>(u->functions[j]);
      if (take && at != own) {
        g_given[static_cast<std::size_t>(type)].loop = at;
        at = own;
      } else if (!take && at == own) {
        at = g_given[static_cast<std::size_t>(type)].loop;
      }
      break;
    }
  });
  take_small_products(ufunc, take);
}

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

void add_product(py::module_& m) {
  if (import_ufuncs() < 0) throw py::error_already_set();
  m.def("take_products", &take_products, py::arg("ufunc"), py::arg("take"));
  m.def("products", [] { return g_products; });
  m.def("little_products", [] { return g_little; });
}

}  // namespace turbo
