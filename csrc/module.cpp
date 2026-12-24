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
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels.h"
#include "memory.h"
#include "pool.h"

namespace {

constexpr int kMaxArgs = 8, kMaxLoops = 1024;

struct Loop {
  PyUFuncGenericFunction original = nullptr;
  const PyUFuncObject* ufunc = nullptr;  // with `index`, the loop this slot belongs to for good
  int index = 0, nin = 0, nargs = 0;
  std::atomic<npy_intp> grain{0};  // fewest elements worth a thread
  std::array<npy_intp, kMaxArgs> sizes{};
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

void run_loop(const Loop& f, char** args, const npy_intp* dims, const npy_intp* steps, void* data) {
  const npy_intp n = dims[0];
  const npy_intp worth = n / f.grain.load(std::memory_order_relaxed);
  const npy_intp tasks = worth < 2 ? 1 : std::min<npy_intp>(worth, turbo::threads());
  // numpy lets go of the GIL for long loops; a loop may want it to warn, so
  // waiting here with the GIL held could block for ever.
  if (tasks < 2 || PyGILState_Check() || !independent(f, args, n, steps)) {
    f.original(args, dims, steps, data);
    return;
  }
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
    f.original(part, &length, steps, data);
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
}
