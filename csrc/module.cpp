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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api.h"
#include "kernels.h"
#include "memory.h"
#include "pool.h"
#include "stream.h"
#include "vector.h"

namespace {

constexpr int kMaxArgs = 8, kMaxLoops = 1024;

struct Loop {
  PyUFuncGenericFunction original = nullptr;
  const PyUFuncObject* ufunc = nullptr;  // with `index`, the loop this slot belongs to for good
  int index = 0, nin = 0, nargs = 0;
  std::atomic<npy_intp> grain{0};  // fewest elements worth a thread
  std::array<npy_intp, kMaxArgs> sizes{};
  bool exp = false;  // vector_exp gives the same values
};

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

// The loop on one core.
void run_piece(const Loop& f, char** args, npy_intp n, const npy_intp* steps, void* data) {
  constexpr npy_intp kItem = sizeof(double);
  const char *x = args[0], *y = args[1];
  if (!f.exp || n < 8 || steps[0] != kItem || steps[1] != kItem || (x != y && x < y + n * kItem && y < x + n * kItem)) {
    f.original(args, &n, steps, data);
    return;
  }
  const auto fits = [&](npy_intp i) {  // below 700 on either side, asked without raising a flag for NaN
    return std::isless(std::fabs(reinterpret_cast<const double*>(x)[i]), 700.0);
  };
  if (!fits(0) && !fits(n / 2) && !fits(n - 1)) {  // likely none does, and all would be computed twice
    f.original(args, &n, steps, data);
    return;
  }
  constexpr npy_intp kBlock = 256;
  int open[kBlock];
  double x_open[kBlock], y_open[kBlock];
  for (npy_intp i = 0; i < n; i += kBlock) {
    const int length = static_cast<int>(std::min(kBlock, n - i));
    auto* out = reinterpret_cast<double*>(args[1] + i * kItem);
    const npy_intp count = turbo::vector_exp(reinterpret_cast<const double*>(args[0] + i * kItem), length, out, open, x_open);
    if (count == 0) continue;
    char* part[] = {reinterpret_cast<char*>(x_open), reinterpret_cast<char*>(y_open)};
    f.original(part, &count, steps, data);
    for (npy_intp k = 0; k < count; ++k) out[open[k]] = y_open[k];
    if (count > length / 2 && i + kBlock < n) {  // overflows, NaN: not worth trying on
      char* others[] = {args[0] + (i + kBlock) * kItem, args[1] + (i + kBlock) * kItem};
      const npy_intp left = n - i - kBlock;
      f.original(others, &left, steps, data);
      return;
    }
  }
}

// The same for a result that goes past the cache: one output, next to each
// other, starting where an item of its size may.
void run_past(const Loop& f, char** args, npy_intp n, const npy_intp* steps, void* data) {
  constexpr std::size_t kBytes = 8192;
  alignas(turbo::kCacheLine) char block[kBytes];
  const int o = f.nin;
  const npy_intp size = steps[o];
  char* part[kMaxArgs];
  for (npy_intp i = 0; i < n;) {
    const npy_intp head = static_cast<npy_intp>(turbo::to_line(args[o] + i * size)) / size;
    const npy_intp length = std::min(n - i, head ? head : static_cast<npy_intp>(kBytes) / size);
    for (int k = 0; k < o; ++k) part[k] = args[k] + i * steps[k];
    part[o] = head ? args[o] + i * size : block;
    run_piece(f, part, length, steps, data);
    if (!head) turbo::stream(args[o] + i * size, block, static_cast<std::size_t>(length * size));
    i += length;
  }
  turbo::stream_end();
}

bool goes_past(const Loop& f, char** args, npy_intp n, const npy_intp* steps) {
  const int o = f.nin;
  const npy_intp size = f.sizes[static_cast<std::size_t>(o)];
  if (f.nargs != o + 1 || steps[o] != size || size > 16 || reinterpret_cast<std::uintptr_t>(args[o]) % static_cast<std::size_t>(size))
    return false;
  npy_intp each = 0;
  for (int i = 0; i < f.nargs; ++i) {
    if (i < o && args[i] == args[o]) return false;  // in place: the line is in the cache already
    each += std::abs(steps[i]);
  }
  return turbo::worth_streaming(static_cast<std::size_t>(n * each));
}

void run_loop(const Loop& f, char** args, const npy_intp* dims, const npy_intp* steps, void* data) {
  const npy_intp n = dims[0];
  const npy_intp worth = n / f.grain.load(std::memory_order_relaxed);
  // More pieces than threads: a thread that shares its core takes fewer.
  const npy_intp tasks = worth < 2 || turbo::threads() < 2 ? 1 : std::min<npy_intp>(worth, 4 * turbo::threads());
  // numpy lets go of the GIL for long loops; a loop may want it to warn, so
  // waiting here with the GIL held could block for ever.
  if (tasks < 2 || PyGILState_Check() || !independent(f, args, n, steps)) {
    run_piece(f, args, n, steps, data);
    return;
  }
  const bool past = goes_past(f, args, n, steps);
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
  run_loop(g_loops[I], args, dims, steps, data);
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

// Whether a loop is the C library's exp, and that one as exact as vector_exp
// wants it. glibc states an error below 0.512 units in the last place since 2.28.
bool exact_exp(const PyUFuncObject* u, PyUFuncGenericFunction loop, void* data, const int* types) {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 28)
  if (!turbo::vector_code() || std::string(u->name) != "exp" || types[0] != NPY_DOUBLE || types[1] != NPY_DOUBLE) return false;
  constexpr int kTries = 2000;
  std::vector<double> x(kTries), y(kTries);
  for (int i = 0; i < kTries; ++i) x[static_cast<std::size_t>(i)] = std::sin(i * 1.7) * (i % 2 ? 1.5 : 690.0);
  char* args[] = {reinterpret_cast<char*>(x.data()), reinterpret_cast<char*>(y.data())};
  const npy_intp n = kTries, steps[] = {sizeof(double), sizeof(double)};
  loop(args, &n, steps, data);
  for (std::size_t i = 0; i < kTries; ++i)
    if (y[i] != std::exp(x[i])) return false;
  return true;
#else
  (void)u, (void)loop, (void)data, (void)types;
  return false;
#endif
}

// Replaces every loop over plain numbers; returns the slots taken.
std::vector<int> parallelize(const py::object& ufunc, npy_intp grain) {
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
      f.exp = exact_exp(u, f.original, u->data ? const_cast<void*>(u->data[k]) : nullptr, types);
      ++g_count;
    } else if (f.original != u->functions[k]) {
      continue;  // somebody else replaced it since
    }
    f.grain = grain;
    if (PyUFunc_ReplaceLoopBySignature(u, kEntries[static_cast<std::size_t>(slot)], types, nullptr) == 0)
      taken.push_back(slot);
  }
  return taken;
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

// Whether the C library's exp is as exact as vector_exp wants it.
bool exp_agrees() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 28)
  return turbo::vector_code_any();
#else
  return false;
#endif
}

void plain_exp(const double* x, std::int64_t n, double* out) {
  static const bool fast = exp_agrees();
  constexpr std::int64_t kBlock = 256;
  int open[kBlock];
  double x_open[kBlock];
  for (std::int64_t i = 0; i < n; i += kBlock) {
    const int length = static_cast<int>(std::min(kBlock, n - i));
    if (!fast) {
      for (int k = 0; k < length; ++k) out[i + k] = std::exp(x[i + k]);
      continue;
    }
    const int count = turbo::vector_exp(x + i, length, out + i, open, x_open);
    for (int k = 0; k < count; ++k) out[i + open[k]] = std::exp(x_open[k]);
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
  m.def("parallelize", &parallelize, py::arg("ufunc"), py::arg("grain"));
  m.def("restore", &restore, py::arg("ufunc"));
  m.def("threads", &turbo::threads);
  m.def("set_inline", &turbo::set_inline, py::arg("on"));
  m.def("set_threads", &turbo::set_threads, py::arg("n"));
  turbo::add_kernels(m);
  turbo::add_memory(m);
  m.attr("api") = py::capsule(&kApi, turbo::Api::kName);
}
