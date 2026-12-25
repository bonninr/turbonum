// Runs the loops of existing ufuncs on all cores.
//
// numpy keeps the 1-D loops of a ufunc in a table and has an official way to
// replace one. The replacement here cuts a long loop into pieces and gives
// them to the original loop, so the values are those of numpy, bit for bit,
// and the ufunc stays the same object (`ufunc is np.exp` still holds).
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api.h"
#include "kernels.h"
#include "loop.h"
#include "math.h"
#include "memory.h"
#include "pool.h"
#include "stream.h"
#include "vector.h"

namespace {

using turbo::kMaxArgs;
using turbo::Loop;

constexpr int kMaxLoops = 1024;
constexpr npy_intp kLeastMath = 8;  // numbers worth a kernel of math.h

Loop g_loops[kMaxLoops];
int g_count = 0;

// Whether pieces of the loop can run in any order. A reduction keeps its
// output in place, and an accumulation reads what the step before wrote.
bool independent(const Loop& f, char** args, npy_intp n, const npy_intp* steps) {
  for (int o = f.nin; o < f.nargs; ++o) {
    const npy_intp so = steps[o], width = f.sizes[static_cast<std::size_t>(o)];
    if (std::abs(so) < width) return false;
    const auto range = [n](const char* p, npy_intp step, npy_intp size) {
      const auto at = reinterpret_cast<std::intptr_t>(p);
      const auto last = at + step * (n - 1);
      return std::pair{std::min(at, last), std::max(at, last) + size};
    };
    const auto out = range(args[o], so, width);
    for (int i = 0; i < f.nargs; ++i) {
      if (i == o || (i < f.nin && args[i] == args[o] && steps[i] == so)) continue;  // itself, or in place
      const auto other = range(args[i], steps[i], f.sizes[static_cast<std::size_t>(i)]);
      if (other.first < out.second && out.first < other.second) return false;
    }
  }
  return true;
}

}  // namespace

namespace turbo {

const Loop* loop_of(const PyUFuncObject* ufunc, int index) {
  for (int slot = 0; slot < g_count; ++slot)
    if (g_loops[slot].ufunc == ufunc && g_loops[slot].index == index) return &g_loops[slot];
  return nullptr;
}

void run_piece(const Loop& f, char** args, npy_intp n, const npy_intp* steps, void* data) {
  constexpr npy_intp kItem = sizeof(double), kBlock = kMathBlock;
  const int o = f.nin;
  bool fast = f.math && n >= kLeastMath && steps[o] == kItem;
  for (int k = 0; k < o && fast; ++k) {
    const npy_intp size = steps[k] ? n * kItem : kItem;
    fast = steps[k] == kItem ? args[k] == args[o] || args[k] >= args[o] + size || args[o] >= args[k] + size
                             : steps[k] == 0 && o == 2 && (args[k] >= args[o] + n * kItem || args[o] >= args[k] + size);
  }
  // numpy squares by a product instead, faster than any power.
  if (fast && f.math_kind == Math::power && steps[1] == 0) fast = *reinterpret_cast<const double*>(args[1]) != 2.0;
  if (!fast) {
    f.original(args, &n, steps, data);
    return;
  }
  int open[kBlock];
  double held[2][kBlock], asked[2][kBlock], found[kBlock];  // held: numbers in place of a scalar or of the output
  for (int k = 0; k < o; ++k)
    if (steps[k] == 0) std::fill(held[k], held[k] + kBlock, *reinterpret_cast<const double*>(args[k]));
  // A few first: with overflows, NaN and the like in most places all would be computed twice.
  for (npy_intp i = 0, length = 32; i < n; i += length, length = kBlock) {
    length = std::min(length, n - i);
    auto* out = reinterpret_cast<double*>(args[o]) + i;
    const double* in[2] = {};
    char* part[3];
    for (int k = 0; k < o; ++k) {
      in[k] = steps[k] ? reinterpret_cast<const double*>(args[k]) + i : held[k];
      if (in[k] == out) in[k] = std::copy(out, out + length, held[k]) - length;
      part[k] = steps[k] ? reinterpret_cast<char*>(asked[k]) : args[k];
    }
    const npy_intp count = f.math(in[0], in[1], static_cast<int>(length), out, open);
    if (count == 0) continue;
    for (int k = 0; k < o; ++k)
      for (npy_intp j = 0; j < count && steps[k]; ++j) asked[k][j] = in[k][open[j]];
    part[o] = reinterpret_cast<char*>(found);
    f.original(part, &count, steps, data);
    for (npy_intp j = 0; j < count; ++j) out[open[j]] = found[j];
    if (count > length / 2 && i + length < n) {
      const npy_intp left = n - i - length;
      for (int k = 0; k < f.nargs; ++k) part[k] = args[k] + (i + length) * steps[k];
      f.original(part, &left, steps, data);
      return;
    }
  }
}

// One output, next to each other, starting where an item of its size may.
void run_past(const Loop& f, char** args, npy_intp n, const npy_intp* steps, void* data) {
  constexpr std::size_t kBytes = 8192;
  alignas(kCacheLine) char block[kBytes];
  const int o = f.nin;
  const npy_intp size = steps[o];
  char* part[kMaxArgs];
  for (npy_intp i = 0; i < n;) {
    const npy_intp head = static_cast<npy_intp>(to_line(args[o] + i * size)) / size;
    const npy_intp length = std::min(n - i, head ? head : static_cast<npy_intp>(kBytes) / size);
    for (int k = 0; k < o; ++k) part[k] = args[k] + i * steps[k];
    part[o] = head ? args[o] + i * size : block;
    run_piece(f, part, length, steps, data);
    if (!head) stream(args[o] + i * size, block, static_cast<std::size_t>(length * size));
    i += length;
  }
  stream_end();
}

bool goes_past(const Loop& f, char** args, npy_intp n, const npy_intp* steps, npy_intp whole) {
  const int o = f.nin;
  const npy_intp size = f.sizes[static_cast<std::size_t>(o)];
  if (f.nargs != o + 1 || steps[o] != size || size > 16 || n * size < 4096 || reinterpret_cast<std::uintptr_t>(args[o]) % static_cast<std::size_t>(size))
    return false;
  npy_intp each = 0;
  for (int i = 0; i < f.nargs; ++i) {
    if (i < o && args[i] == args[o]) return false;  // in place: the line is in the cache already
    each += std::abs(steps[i]);
  }
  return worth_streaming(static_cast<std::size_t>(whole * each));
}

}  // namespace turbo

namespace {

using turbo::goes_past, turbo::run_past, turbo::run_piece;

void run_loop(const Loop& f, char** args, const npy_intp* dims, const npy_intp* steps, void* data) {
  const npy_intp n = dims[0], grain = f.grain.load(std::memory_order_relaxed);
  bool close = n < f.alone.load(std::memory_order_relaxed);
  for (int i = 0; i < f.nargs && close; ++i) close = steps[i] == 0 || steps[i] == f.sizes[static_cast<std::size_t>(i)];
  const npy_intp worth = close || n - grain < grain ? 1 : n / grain;
  // More pieces than threads: a thread that shares its core takes fewer.
  const npy_intp tasks = worth < 2 || turbo::threads() < 2 ? 1 : turbo::evenly(std::min<npy_intp>(worth, 4 * turbo::threads()));
  // numpy lets go of the GIL for long loops; a loop may want it to warn, so
  // waiting here with the GIL held could block for ever.
  if (tasks < 2 || PyGILState_Check() || !independent(f, args, n, steps)) {
    run_piece(f, args, n, steps, data);
    return;
  }
  const bool past = goes_past(f, args, n, steps, n);
  std::atomic<int> raised{0};
  turbo::run(static_cast<int>(tasks), [&](int t) {
    const npy_intp lo = n * t / tasks & ~npy_intp{63};
    const npy_intp hi = t + 1 == tasks ? n : n * (t + 1) / tasks & ~npy_intp{63};
    char* part[kMaxArgs];
    for (int i = 0; i < f.nargs; ++i) part[i] = args[i] + lo * steps[i];
    const npy_intp length = hi - lo;
    // Floating-point flags belong to a thread: numpy reads those of the caller.
    std::fexcept_t before;
    std::fegetexceptflag(&before, FE_ALL_EXCEPT);
    std::feclearexcept(FE_ALL_EXCEPT);
    if (past) run_past(f, part, length, steps, data);
    else run_piece(f, part, length, steps, data);
    raised |= std::fetestexcept(FE_ALL_EXCEPT);
    std::fesetexceptflag(&before, FE_ALL_EXCEPT);
  });
  if (const int flags = raised) std::feraiseexcept(flags);
}

// The table has no room for a pointer to the original, so each replaced loop
// has a function of its own.
template <int I>
void entry(char** args, const npy_intp* dims, const npy_intp* steps, void* data) {
  // A sum of short rows comes here for each row, where even a division would show.
  const Loop& f = g_loops[I];
  if (dims[0] < f.least.load(std::memory_order_relaxed)) f.original(args, dims, steps, data);
  else run_loop(f, args, dims, steps, data);
}

template <int... I>
constexpr std::array<PyUFuncGenericFunction, sizeof...(I)> entries(std::integer_sequence<int, I...>) {
  return {entry<I>...};
}

constexpr auto kEntries = entries(std::make_integer_sequence<int, kMaxLoops>{});

PyUFuncObject* as_ufunc(const py::object& o) {
  if (!PyObject_TypeCheck(o.ptr(), &PyUFunc_Type)) throw py::type_error("expected a ufunc");
  return reinterpret_cast<PyUFuncObject*>(o.ptr());
}

npy_intp item_size(int type) {
  PyArray_Descr* d = PyArray_DescrFromType(type);
  if (!d) throw py::error_already_set();
  const npy_intp size = PyDataType_ELSIZE(d);
  Py_DECREF(d);
  return size;
}

bool plain(int type) {
  return type == NPY_BOOL || PyTypeNum_ISINTEGER(type) || type == NPY_FLOAT || type == NPY_DOUBLE ||
         type == NPY_CFLOAT || type == NPY_CDOUBLE;
}

// f(x[i], y[i]) of the C library, in the order of turbo::Math.
double from_library(turbo::Math f, double x, double y) {
  using turbo::Math;
  switch (f) {
    case Math::exp: return std::exp(x);
    case Math::log: return std::log(x);
    case Math::sin: return std::sin(x);
    case Math::cos: return std::cos(x);
    case Math::arctan: return std::atan(x);
    case Math::power: return std::pow(x, y);
    case Math::arctan2: return std::atan2(x, y);
    default: return 0;
  }
}

// The kernel for a loop, if there is one and it gives the same bits.
//
// The kernels count on the errors that glibc states. numpy has loops of its own
// for some processors, with other errors: its loop has to agree with the C
// library everywhere, also where the rounding is in doubt.
turbo::MathLoop find_math(const Loop& f, const char* name, const int* types, void* data, turbo::Math& kind) {
  using turbo::Math;
  static constexpr std::pair<const char*, Math> kNames[] = {
      {"exp", Math::exp},     {"log", Math::log},         {"sin", Math::sin},   {"cos", Math::cos},
      {"arctan", Math::arctan}, {"power", Math::power},   {"float_power", Math::power}, {"arctan2", Math::arctan2},
      {"fmod", Math::fmod},   {"remainder", Math::remainder}, {"floor_divide", Math::floor_divide}};
  const auto* at = std::find_if(std::begin(kNames), std::end(kNames), [&](const auto& k) { return std::strcmp(k.first, name) == 0; });
  if (at == std::end(kNames) || !std::all_of(types, types + f.nargs, [](int t) { return t == NPY_DOUBLE; })) return nullptr;
  kind = at->second;
  if (kind < Math::fmod && !turbo::library_is_known(kind)) return nullptr;
#ifdef TURBO_X86
  if (kind < Math::fmod && !turbo::vector_code()) return nullptr;
#endif
  Loop tried;
  tried.original = f.original;
  tried.nin = f.nin;
  tried.nargs = f.nargs;
  tried.math = turbo::math_loop(kind);
  tried.math_kind = kind;
  if (!tried.math) return nullptr;
  constexpr npy_intp kTries = 2048;
  std::vector<double> x(kTries), y(kTries), expected(kTries), found(kTries);
  for (std::size_t i = 0; i < kTries; ++i) {
    x[i] = std::fabs(std::sin(static_cast<double>(i) * 1.7)) * (i % 3 ? 1.5 : 60.0) + 1e-3;
    y[i] = std::sin(static_cast<double>(i) * 2.3 + 1) * (i % 2 ? 1.0 : 30.0);
  }
  std::fexcept_t before;
  std::fegetexceptflag(&before, FE_ALL_EXCEPT);
  bool same = true;
  for (const npy_intp step : {npy_intp{sizeof(double)}, npy_intp{0}}) {
    const npy_intp steps[] = {sizeof(double), f.nin == 2 ? step : npy_intp{sizeof(double)}, sizeof(double)};
    char* args[] = {reinterpret_cast<char*>(x.data()), reinterpret_cast<char*>(y.data()), nullptr};
    for (auto* out : {&expected, &found}) {
      args[f.nin] = reinterpret_cast<char*>(out->data());
      if (out == &expected) f.original(args, &kTries, steps, data);
      else run_piece(tried, args, kTries, steps, data);
    }
    same = same && std::memcmp(expected.data(), found.data(), kTries * sizeof(double)) == 0;
    for (std::size_t i = 0; i < kTries && same && kind < Math::fmod; ++i)
      same = expected[i] == from_library(kind, x[i], y[step ? i : 0]);
  }
  std::fesetexceptflag(&before, FE_ALL_EXCEPT);
  return same ? tried.math : nullptr;
}

// Threads leave the result of a light loop in pieces in the caches of several
// cores, and who reads it next pays more for that than they saved: a call by
// itself takes them from this many bytes of its largest type on, as a sum does.
constexpr npy_intp kAlone = 12 << 18;

// Replaces every loop over plain numbers; returns the slots taken.
//
// `light`: the loop does little more than read and write, so what counts are
// the bytes, and `grain` is for elements of three doubles.
std::vector<int> parallelize(const py::object& ufunc, npy_intp grain, bool light) {
  PyUFuncObject* u = as_ufunc(ufunc);
  if (grain < 1) throw py::value_error("grain must be positive");
  std::vector<int> taken;
  if (u->core_enabled || u->nargs > kMaxArgs) return taken;
  for (int k = 0; k < u->ntypes; ++k) {
    int types[kMaxArgs];
    bool ok = u->functions[k] != nullptr;
    for (int i = 0; i < u->nargs; ++i) {
      types[i] = u->types[k * u->nargs + i];
      ok = ok && plain(types[i]);
    }
    // Whole numbers to a negative power are an error, which a loop can only
    // raise in the thread that waits for it.
    ok = ok && !(std::strcmp(u->name, "power") == 0 && (types[0] == NPY_BOOL || PyTypeNum_ISINTEGER(types[0])));
    // One of ours already, or a second loop of a signature: numpy finds the first.
    ok = ok && std::find(kEntries.begin(), kEntries.end(), u->functions[k]) == kEntries.end();
    for (int j = 0; j < k && ok; ++j)
      ok = !std::equal(u->types + j * u->nargs, u->types + (j + 1) * u->nargs, u->types + k * u->nargs);
    if (!ok) continue;
    // A loop replaced before gets its old slot: a thread may still be inside.
    int slot = 0;
    while (slot < g_count && (g_loops[slot].ufunc != u || g_loops[slot].index != k)) ++slot;
    if (slot == kMaxLoops) throw std::runtime_error("turbonum: too many loops");
    Loop& f = g_loops[slot];
    if (slot == g_count) {
      Py_INCREF(u);  // its address names the slot
      f.ufunc = u;
      f.index = k;
      f.nin = u->nin;
      f.nargs = u->nargs;
      f.original = u->functions[k];
      for (int i = 0; i < u->nargs; ++i) f.sizes[static_cast<std::size_t>(i)] = item_size(types[i]);
      f.math = find_math(f, u->name, types, u->data ? const_cast<void*>(u->data[k]) : nullptr, f.math_kind);
      ++g_count;
    } else if (f.original != u->functions[k]) {
      continue;  // somebody else replaced it since
    }
    npy_intp bytes = 0, widest = 0;
    for (int i = 0; i < f.nargs; ++i) {
      bytes += f.sizes[static_cast<std::size_t>(i)];
      widest = std::max(widest, f.sizes[static_cast<std::size_t>(i)]);
    }
    const npy_intp own = light ? std::max<npy_intp>(1, grain * 24 / bytes) : grain;
    f.grain = own;
    f.alone = light && widest >= 4 ? kAlone / std::min<npy_intp>(widest, 8) : 0;
    f.least = f.math ? kLeastMath : own;
    if (PyUFunc_ReplaceLoopBySignature(u, kEntries[static_cast<std::size_t>(slot)], types, nullptr) == 0)
      taken.push_back(slot);
  }
  return taken;
}

// The ufuncs with a kernel of math.h for float64, once replaced.
std::vector<std::string> math_kernels() {
  std::vector<std::string> names;
  for (int slot = 0; slot < g_count; ++slot)
    if (g_loops[slot].math) names.emplace_back(g_loops[slot].ufunc->name);
  return names;
}

// Puts the original loops back.
int restore(const py::object& ufunc) {
  PyUFuncObject* u = as_ufunc(ufunc);
  int count = 0;
  for (int k = 0; k < u->ntypes; ++k) {
    const auto at = std::find(kEntries.begin(), kEntries.end(), u->functions[k]);
    if (at == kEntries.end()) continue;
    int types[kMaxArgs];
    for (int i = 0; i < u->nargs; ++i) types[i] = u->types[k * u->nargs + i];
    PyUFunc_ReplaceLoopBySignature(u, g_loops[at - kEntries.begin()].original, types, nullptr);
    ++count;
  }
  return count;
}

void plain_exp(const double* x, std::int64_t n, double* out) {
  static const turbo::MathLoop fast = turbo::library_is_known(turbo::Math::exp) ? turbo::math_loop(turbo::Math::exp) : nullptr;
  constexpr std::int64_t kBlock = turbo::kMathBlock;
  int open[kBlock];
  double kept[kBlock];
  for (std::int64_t i = 0; i < n; i += kBlock) {
    const int length = static_cast<int>(std::min(kBlock, n - i));
    if (!fast) {
      for (int k = 0; k < length; ++k) out[i + k] = std::exp(x[i + k]);
      continue;
    }
    std::copy(x + i, x + i + length, kept);  // out may be x
    const int count = fast(kept, nullptr, length, out + i, open);
    for (int k = 0; k < count; ++k) out[i + open[k]] = std::exp(kept[open[k]]);
  }
}

const turbo::Api kApi = {
    turbo::Api::kVersion, &turbo::threads,
    [](int tasks, void (*job)(void*, int), void* data) { turbo::run(tasks, [=](int t) { job(data, t); }); },
    &turbo::cache_size, &plain_exp};

int import_numpy() {
  import_array1(-1);
  import_umath1(-1);
  return 0;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  if (import_numpy() != 0) throw py::error_already_set();
  m.def("parallelize", &parallelize, py::arg("ufunc"), py::arg("grain"), py::arg("light") = false);
  m.def("restore", &restore, py::arg("ufunc"));
  m.def("math_kernels", &math_kernels);
  m.def("threads", &turbo::threads);
  m.def("set_inline", &turbo::set_inline, py::arg("on"));
  m.def("set_threads", &turbo::set_threads, py::arg("n"));
  turbo::add_kernels(m);
  turbo::add_memory(m);
  turbo::add_whole(m);
  turbo::add_reduce(m);
  turbo::add_index(m);
  turbo::add_methods(m);
  turbo::add_counts(m);
  turbo::add_chain(m);
  turbo::add_random(m);
  turbo::add_copies(m);
  turbo::add_product(m);
  turbo::add_small(m);
  turbo::add_text(m);
  turbo::add_scatter(m);
  turbo::add_words(m);
  m.attr("api") = py::capsule(&kApi, turbo::Api::kName);
}
