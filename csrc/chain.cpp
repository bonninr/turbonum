// Chains of operations in one pass through memory.
//
// a * b + c walks through memory twice in numpy, and writes a * b in full only
// to read it again. Here a result that goes straight into the next operation
// (ahead.h says when that is certain) is held back: the array exists, but
// nothing is written to it. When a result is needed the whole chain runs in
// blocks that fit the first cache, each thread with blocks of its own. Every
// operation runs the same loop on the same values as it would alone, and what
// it raised is reported under its name, in the order of the program.
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/npy_math.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "ahead.h"
#include "chain.h"
#include "pool.h"
#include "raised.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr int kAxes = 8, kNodes = 24, kSlots = 40;
constexpr npy_intp kBytes = 8192;  // of one operand in a block
constexpr int kFlags = FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID;

npy_intp g_least = 1 << 14;      // fewest elements of a chain
bool g_turns = false;            // numpy turns the operands of some sums and products
npy_intp g_held = 0, g_ran = 0;  // results held back, and operations that ran within chains: for tests

struct Truth {  // a boolean: every byte but zero is true
  std::uint8_t byte;
};

template <class From, class To>
To turned(From v) {
  if constexpr (std::is_same_v<From, To>) return v;
  else if constexpr (std::is_same_v<From, Truth>) return static_cast<To>(v.byte != 0);
  else if constexpr (std::is_same_v<To, std::complex<float>>) return {static_cast<float>(v), 0.0f};
  else if constexpr (std::is_same_v<From, std::complex<float>>) return {static_cast<double>(v.real()), static_cast<double>(v.imag())};
  else if constexpr (std::is_same_v<To, std::complex<double>>) return {static_cast<double>(v), 0.0};
  else return static_cast<To>(v);
}

template <class From, class To>
void gather(const char* in, npy_intp outer, npy_intp rows, npy_intp step, npy_intp n, char* out) {
  constexpr npy_intp kSize = sizeof(From);
  To* o = reinterpret_cast<To*>(out);
  for (npy_intp r = 0; r < rows; ++r, in += outer, o += n) {
    const From* a = reinterpret_cast<const From*>(in);
    if (step == kSize) {
      for (npy_intp i = 0; i < n; ++i) o[i] = turned<From, To>(a[i]);
    } else if (step == 0) {
      std::fill(o, o + n, turned<From, To>(*a));
    } else {
      for (npy_intp i = 0; i < n; ++i) o[i] = turned<From, To>(*reinterpret_cast<const From*>(in + i * step));
    }
  }
}

template <class T>
constexpr bool is_complex = std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

// numpy converts operands only without loss, or what it takes for that.
template <class From, class To>
constexpr bool converts() {
  if constexpr (std::is_same_v<From, To> || std::is_same_v<From, Truth>) return true;
  else if constexpr (is_complex<From>) return is_complex<To> && sizeof(To) > sizeof(From);
  else if constexpr (is_complex<To>) return true;
  else if constexpr (std::is_floating_point_v<From>) return std::is_floating_point_v<To> && sizeof(To) > sizeof(From);
  else return std::is_floating_point_v<To> || sizeof(To) > sizeof(From) || (sizeof(To) == sizeof(From) && std::is_signed_v<To> != std::is_signed_v<From>);
}

template <class F>
Gather with_type(int type, const F& f) {
  switch (type) {
    case NPY_BYTE: return f(std::int8_t{});
    case NPY_UBYTE: return f(std::uint8_t{});
    case NPY_SHORT: return f(std::int16_t{});
    case NPY_USHORT: return f(std::uint16_t{});
    case NPY_INT: return f(std::int32_t{});
    case NPY_UINT: return f(std::uint32_t{});
    case NPY_LONG: return sizeof(npy_long) == 8 ? f(std::int64_t{}) : f(std::int32_t{});
    case NPY_ULONG: return sizeof(npy_long) == 8 ? f(std::uint64_t{}) : f(std::uint32_t{});
    case NPY_LONGLONG: return f(std::int64_t{});
    case NPY_ULONGLONG: return f(std::uint64_t{});
    case NPY_FLOAT: return f(float{});
    case NPY_DOUBLE: return f(double{});
    case NPY_CFLOAT: return f(std::complex<float>{});
    case NPY_CDOUBLE: return f(std::complex<double>{});
    default: return nullptr;
  }
}

}  // namespace

Gather gather_of(int from, int to) {
  if (from == NPY_BOOL && to == NPY_BOOL) return &gather<std::uint8_t, std::uint8_t>;  // as it is
  if (from == NPY_BOOL) return with_type(to, [](auto b) -> Gather { return &gather<Truth, decltype(b)>; });
  return with_type(from, [to](auto a) {
    return with_type(to, [](auto b) -> Gather {
      if constexpr (converts<decltype(a), decltype(b)>()) return &gather<decltype(a), decltype(b)>;
      else return nullptr;
    });
  });
}

namespace {

npy_intp size_of(int type) {
  PyArray_Descr* d = PyArray_DescrFromType(type);
  const npy_intp size = PyDataType_ELSIZE(d);
  Py_DECREF(d);
  return size;
}

struct Leaf {
  PyArrayObject* array = nullptr;  // holds a reference
  bool constant = false;           // one value for all
  bool convert = false;
  npy_intp size = 0, wanted = 0;  // bytes of an element, as it is and as the loop reads it
  Gather gather = nullptr;
  std::array<npy_intp, kAxes> steps{};
  alignas(16) char value[16] = {};
};

struct Node {
  PyUFuncObject* ufunc = nullptr;  // never freed: turbonum holds a reference
  const Loop* loop = nullptr;    // nullptr: only a conversion of its one leaf
  void* data = nullptr;
  int nin = 0;
  npy_intp size = 0;  // of an element of the result
  struct {
    bool leaf;
    int at;
    Gather gather;        // for a node of another type than the loop reads, else nullptr
    npy_intp wanted = 0;  // bytes of an element after that
  } in[kMaxArgs] = {};
};

struct Tree {
  std::vector<Node> nodes;  // in the order of the program; the last gives the result
  std::vector<Leaf> leaves;
  int ndim = 0;
  std::array<npy_intp, kAxes> shape{};
  npy_intp total = 0;
  PyArrayObject* result = nullptr;  // holds a reference
  Tree() = default;
  Tree(const Tree&) = delete;
  Tree& operator=(const Tree&) = delete;
  ~Tree() {
    for (Leaf& l : leaves) Py_XDECREF(l.array);
    Py_XDECREF(result);
  }
};

// Results held back by this thread, oldest first. The list is never freed: at
// the end of a thread there is no lock to give references back with.
std::vector<std::unique_ptr<Tree>>& held() {
  thread_local auto* all = new std::vector<std::unique_ptr<Tree>>;
  return *all;
}
thread_local bool t_waiting = false;

std::unique_ptr<Tree> take(PyObject* array) {
  auto& all = held();
  for (auto i = all.begin(); i != all.end(); ++i)
    if (reinterpret_cast<PyObject*>((*i)->result) == array) {
      auto tree = std::move(*i);
      all.erase(i);
      t_waiting = !all.empty();
      return tree;
    }
  return nullptr;
}

// Those that nobody else knows any more: an error ended their expression.
void drop_lost() {
  auto& all = held();
  for (std::size_t i = all.size(); i-- > 0;)
    if (Py_REFCNT(all[i]->result) == 1) {
      const auto gone = std::move(all[i]);
      all.erase(all.begin() + static_cast<std::ptrdiff_t>(i));
    }
  t_waiting = !all.empty();
}

// ---- running

// A tree laid out for running: neighbouring axes that all operands walk
// through as one are one, and every value within a block has its place.
struct Plan {
  const Tree& tree;
  int axes = 0;
  std::array<npy_intp, kAxes> dims{};
  std::vector<std::array<npy_intp, kAxes>> steps;  // of the leaves
  std::array<npy_intp, kAxes> out{};
  char* to = nullptr;
  npy_intp line = 1, block = 0;  // elements
  bool rows = false;             // blocks of several lines
  std::vector<char> dense;       // leaves without gaps
  bool out_dense = false;
  std::vector<int> place;                          // slot of each node
  std::vector<std::array<int, kMaxArgs>> fetched;  // slot of each input that is gathered, or -1
  int slots = 0;

  Plan(const Tree& t, PyArrayObject* result) : tree(t), to(PyArray_BYTES(result)) {
    npy_intp most = 1;
    for (const Node& n : t.nodes) {
      most = std::max(most, n.size);
      for (int k = 0; k < n.nin; ++k) most = std::max(most, n.in[k].wanted);
    }
    for (const Leaf& l : t.leaves) most = std::max(most, l.wanted);
    block = kBytes / most;

    steps.resize(t.leaves.size());
    dense.assign(t.leaves.size(), 0);
    const npy_intp* out_steps = PyArray_STRIDES(result);
    int at = kAxes;  // axes are filled from the last place
    for (int k = t.ndim; k-- > 0;) {
      const auto a = static_cast<std::size_t>(k);
      if (t.shape[a] == 1) continue;
      bool joins = at < kAxes;
      const auto next = static_cast<std::size_t>(at);
      if (joins) {
        joins = out_steps[k] == out[next] * dims[next];
        for (std::size_t j = 0; j < t.leaves.size() && joins; ++j) joins = t.leaves[j].constant || t.leaves[j].steps[a] == steps[j][next] * dims[next];
      }
      if (joins) {
        dims[next] *= t.shape[a];
        continue;
      }
      --at;
      dims[next - 1] = t.shape[a];
      out[next - 1] = out_steps[k];
      for (std::size_t j = 0; j < t.leaves.size(); ++j) steps[j][next - 1] = t.leaves[j].steps[a];
    }
    axes = kAxes - at;
    const auto shift = [&](std::array<npy_intp, kAxes>& a) { std::copy(a.begin() + at, a.end(), a.begin()); };
    shift(dims);
    shift(out);
    for (auto& s : steps) shift(s);

    line = dims[static_cast<std::size_t>(axes - 1)];
    rows = axes > 1 && 2 * line <= block;
    const auto without_gaps = [&](const std::array<npy_intp, kAxes>& s, npy_intp size) {
      for (int k = axes; k-- > 0; size *= dims[static_cast<std::size_t>(k)])
        if (s[static_cast<std::size_t>(k)] != size) return false;
      return true;
    };
    for (std::size_t j = 0; j < t.leaves.size(); ++j) dense[j] = without_gaps(steps[j], t.leaves[j].size);
    out_dense = without_gaps(out, t.nodes.back().size);

    // Slots, used again as soon as their value is read: the last freed first.
    std::vector<int> free;
    const auto new_slot = [&] {
      if (free.empty()) return slots++;
      const int s = free.back();
      free.pop_back();
      return s;
    };
    place.assign(t.nodes.size(), -1);
    fetched.resize(t.nodes.size());
    for (std::size_t i = 0; i < t.nodes.size(); ++i) {
      const Node& n = t.nodes[i];
      std::vector<int> read;
      for (int k = 0; k < n.nin; ++k) {
        int& f = fetched[i][static_cast<std::size_t>(k)] = -1;
        const auto from = static_cast<std::size_t>(n.in[k].at);
        if (!n.loop) continue;  // goes straight to the slot of the result
        if (!n.in[k].leaf) {
          read.push_back(place[from]);
          if (n.in[k].gather) read.push_back(f = new_slot());
        } else if (!t.leaves[from].constant && (t.leaves[from].convert || (rows && !dense[from]))) {
          read.push_back(f = new_slot());
        }
      }
      if (i + 1 < t.nodes.size() || (rows && !out_dense)) place[i] = new_slot();
      free.insert(free.end(), read.rbegin(), read.rend());
    }
  }

  npy_intp lines() const { return tree.total / line; }

  char* at(char* base, const std::array<npy_intp, kAxes>& s, npy_intp row, npy_intp column) const {
    base += column * s[static_cast<std::size_t>(axes - 1)];
    for (int k = axes - 1; k-- > 0 && row;) {
      const npy_intp d = dims[static_cast<std::size_t>(k)];
      base += row % d * s[static_cast<std::size_t>(k)];
      row /= d;
    }
    return base;
  }

  // Calls f(first line, lines) for stretches of lines the same step apart.
  template <class F>
  void stretches(npy_intp row, npy_intp many, const F& f) const {
    const npy_intp d = axes > 1 ? dims[static_cast<std::size_t>(axes - 2)] : 1;
    while (many > 0) {
      const npy_intp some = std::min(many, d - row % d);
      f(row, some);
      row += some;
      many -= some;
    }
  }

  // Elements lo <= i < hi of the result.
  void run_range(npy_intp lo, npy_intp hi, std::atomic<int>* raised) const {
    constexpr std::size_t kStep = static_cast<std::size_t>(kBytes) + 192;  // slots do not lie a multiple of 4096 bytes apart
    thread_local std::vector<char> memory;
    if (memory.size() < static_cast<std::size_t>(slots) * kStep + 64) memory.resize(static_cast<std::size_t>(slots) * kStep + 64);
    char* const base = memory.data() + (64 - reinterpret_cast<std::uintptr_t>(memory.data()) % 64) % 64;
    const auto slot = [&](int s) { return base + static_cast<std::size_t>(s) * kStep; };
    // Lines that are cut give pieces of about one length.
    const npy_intp cut = rows ? block / line * line : std::min(block, (line / ((line + block - 1) / block) + 63) / 64 * 64);
    const auto inner = static_cast<std::size_t>(axes - 1);
    const npy_intp outer_out = axes > 1 ? out[inner - 1] : 0;
    const auto fetch = [&](std::size_t j, npy_intp row, npy_intp column, npy_intp n, char* o) {
      const Leaf& leaf = tree.leaves[j];
      char* data = PyArray_BYTES(leaf.array);
      if (!rows || dense[j]) {
        leaf.gather(at(data, steps[j], row, column), 0, 1, rows ? leaf.size : steps[j][inner], n, o);
        return;
      }
      stretches(row, n / line, [&](npy_intp first, npy_intp many) {
        leaf.gather(at(data, steps[j], first, 0), steps[j][inner - 1], many, steps[j][inner], line, o);
        o += many * line * leaf.wanted;
      });
    };
    int seen[kNodes] = {};
    for (npy_intp from = lo; from < hi;) {
      const npy_intp row = from / line, column = from - row * line;
      const npy_intp n = std::min(rows ? cut : std::min(cut, line - column), hi - from);
      for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        const Node& node = tree.nodes[i];
        if (!node.loop) {
          fetch(static_cast<std::size_t>(node.in[0].at), row, column, n, place[i] < 0 ? at(to, out, row, column) : slot(place[i]));
          if (const int now = std::fetestexcept(kFlags)) {
            seen[i] |= now;
            std::feclearexcept(kFlags);
          }
          continue;
        }
        char* args[kMaxArgs];
        npy_intp by[kMaxArgs];
        for (int k = 0; k < node.nin; ++k) {
          const auto j = static_cast<std::size_t>(node.in[k].at);
          if (!node.in[k].leaf) {
            args[k] = slot(place[j]);
            by[k] = tree.nodes[j].size;
            if (node.in[k].gather) {
              char* turned = slot(fetched[i][static_cast<std::size_t>(k)]);
              node.in[k].gather(args[k], 0, 1, by[k], n, turned);
              args[k] = turned;
              by[k] = node.in[k].wanted;
            }
            continue;
          }
          const Leaf& leaf = tree.leaves[j];
          if (leaf.constant) {
            args[k] = const_cast<char*>(leaf.value);
            by[k] = 0;
            continue;
          }
          const int to_slot = fetched[i][static_cast<std::size_t>(k)];
          if (to_slot < 0) {
            args[k] = at(PyArray_BYTES(leaf.array), steps[j], row, column);
            by[k] = rows ? leaf.size : steps[j][inner];
            continue;
          }
          args[k] = slot(to_slot);
          by[k] = leaf.wanted;
          fetch(j, row, column, n, args[k]);
        }
        const bool last = i + 1 == tree.nodes.size(), direct = place[i] < 0;
        args[node.nin] = direct ? at(to, out, row, column) : slot(place[i]);
        by[node.nin] = direct && !rows ? out[inner] : node.size;
        if (last && direct && goes_past(*node.loop, args, n, by, tree.total)) run_past(*node.loop, args, n, by, node.data);
        else run_piece(*node.loop, args, n, by, node.data);
        if (const int now = std::fetestexcept(kFlags)) {
          seen[i] |= now;
          std::feclearexcept(kFlags);
        }
        if (last && !direct) scatter(slot(place[i]), node.size, row, n / line, outer_out);
      }
      from += n;
    }
    for (std::size_t i = 0; i < tree.nodes.size(); ++i)
      if (seen[i]) raised[i] |= seen[i];
  }

  void scatter(const char* in, npy_intp size, npy_intp row, npy_intp many, npy_intp outer) const {
    const npy_intp step = out[static_cast<std::size_t>(axes - 1)];
    stretches(row, many, [&](npy_intp first, npy_intp some) {
      char* o = at(to, out, first, 0);
      for (npy_intp r = 0; r < some; ++r, o += outer) {
        if (step == size) {
          std::memcpy(o, in, static_cast<std::size_t>(line * size));
          in += line * size;
        } else {
          for (npy_intp i = 0; i < line; ++i, in += size) std::memcpy(o + i * step, in, static_cast<std::size_t>(size));
        }
      }
    });
  }
};

// Computes the tree into an array of its shape; false with an error set.
bool evaluate(const Tree& tree, PyArrayObject* result) {
  const Plan plan(tree, result);
  std::array<std::atomic<int>, kNodes> raised{};
  double worth = 0, far = 0;
  for (const Node& n : tree.nodes) worth += static_cast<double>(tree.total) / static_cast<double>(n.loop ? n.loop->grain.load(std::memory_order_relaxed) : npy_intp{1} << 16);
  // Items that lie apart bring a line of the cache each.
  const auto apart = [&](npy_intp step, npy_intp size) { far += static_cast<double>(tree.total) * static_cast<double>(std::clamp<npy_intp>(std::abs(step), size, 64) - size) / (1 << 18); };
  for (std::size_t j = 0; j < tree.leaves.size(); ++j)
    if (!tree.leaves[j].constant) apart(plan.steps[j][static_cast<std::size_t>(plan.axes - 1)], tree.leaves[j].size);
  apart(plan.out[static_cast<std::size_t>(plan.axes - 1)], tree.nodes.back().size);
  const Loop* only = tree.nodes.size() == 1 ? tree.nodes[0].loop : nullptr;
  worth = only && far == 0 && tree.total < only->alone.load(std::memory_order_relaxed) ? 1 : worth + far;
  const npy_intp unit = plan.rows || plan.lines() >= 4 * threads() ? plan.line : 64;
  const npy_intp units = tree.total / unit;
  npy_intp pieces = threads() < 2 || is_inline() ? 1 : evenly(std::clamp<npy_intp>(static_cast<npy_intp>(worth), 1, 3 * threads()));
  pieces = std::clamp<npy_intp>(pieces, 1, std::max<npy_intp>(units, 1));
  Py_BEGIN_ALLOW_THREADS
  run(static_cast<int>(pieces), [&](int t) {
    const npy_intp lo = units * t / pieces * unit, hi = t + 1 == pieces ? tree.total : units * (t + 1) / pieces * unit;
    std::fexcept_t before;
    std::fegetexceptflag(&before, FE_ALL_EXCEPT);
    std::feclearexcept(FE_ALL_EXCEPT);
    plan.run_range(lo, hi, raised.data());
    std::fesetexceptflag(&before, FE_ALL_EXCEPT);
  });
  Py_END_ALLOW_THREADS
  g_ran += static_cast<npy_intp>(tree.nodes.size());
  for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
    const int flags = numpys_flags(raised[i]);
    if (flags && PyUFunc_GiveFloatingpointErrors(tree.nodes[i].loop ? tree.nodes[i].ufunc->name : "cast", flags) < 0) return false;
  }
  return true;
}

// ---- building

bool same_shape(PyArrayObject* a, int ndim, const npy_intp* shape) {
  return PyArray_NDIM(a) == ndim && PyArray_CompareLists(PyArray_DIMS(a), shape, ndim);
}

// Whether the axes go from the widest steps to the closest, forward: then the
// result has no gaps and lies row by row.
bool goes_row_by_row(PyArrayObject* a) {
  npy_intp after = 1;
  for (int k = PyArray_NDIM(a); k-- > 0;) {
    if (PyArray_DIM(a, k) == 1) continue;
    if (PyArray_STRIDE(a, k) < after) return false;
    after = PyArray_STRIDE(a, k);
  }
  return true;
}

// Whether a warning may become an exception: then an array must not be written
// before all that comes before it in the program is known to be right.
bool may_raise() {
  static PyObject* const ask = [] {
    PyObject* m = PyImport_ImportModule("numpy._core.umath");
    PyObject* f = m ? PyObject_GetAttrString(m, "_get_extobj_dict") : nullptr;
    Py_XDECREF(m);
    return f;
  }();
  static PyObject* const warnings = PyImport_ImportModule("warnings");
  bool found = true;
  PyObject* set = ask ? PyObject_CallNoArgs(ask) : nullptr;
  PyObject* filters = warnings ? PyObject_GetAttrString(warnings, "filters") : nullptr;
  if (set && filters && PyDict_Check(set) && PyList_Check(filters)) {
    found = false;
    PyObject *key, *value;
    for (Py_ssize_t at = 0; PyDict_Next(set, &at, &key, &value);)
      found = found || (PyUnicode_Check(value) && (PyUnicode_CompareWithASCIIString(value, "raise") == 0 || PyUnicode_CompareWithASCIIString(value, "call") == 0));
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(filters); ++i) {
      PyObject* f = PyList_GET_ITEM(filters, i);
      PyObject* action = PyTuple_Check(f) && PyTuple_GET_SIZE(f) ? PyTuple_GET_ITEM(f, 0) : nullptr;
      found = found || !action || !PyUnicode_Check(action) || PyUnicode_CompareWithASCIIString(action, "error") == 0;
    }
  }
  Py_XDECREF(set);
  Py_XDECREF(filters);
  PyErr_Clear();
  return found;
}

bool fits(const Call& c, const Tree& tree, PyArrayObject* out) {
  if (!PyArray_CheckExact(reinterpret_cast<PyObject*>(out)) || !PyArray_ISBEHAVED(out) || PyArray_TYPE(out) != c.types[static_cast<std::size_t>(c.nin)] ||
      !same_shape(out, c.ndim, c.shape) || !no_overlap(out))
    return false;
  for (const Leaf& l : tree.leaves)
    if (l.array && !l.constant && !apart(l.array, out)) return false;
  return !may_raise();
}

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

bool waiting() { return t_waiting; }
npy_intp least_chain() { return g_least; }

// In a * (b + c) nobody else has the sum, so numpy writes the product over it,
// as (b + c) * a (try_binary_elide). The order shows in the last bits of a
// product of complex numbers, and in which of two NaNs is kept.
bool turns(PyObject* ufunc, PyObject* const* args) {
  constexpr npy_intp kLeast = 256 * 1024;  // bytes
  const char* name = reinterpret_cast<PyUFuncObject*>(ufunc)->name;
  if (!g_turns || (std::strcmp(name, "multiply") != 0 && std::strcmp(name, "add") != 0) || !is_operator()) return false;
  const auto takes = [&](PyObject* one, PyObject* other) {
    auto* a = reinterpret_cast<PyArrayObject*>(one);
    const auto& all = held();
    if (std::none_of(all.begin(), all.end(), [&](const auto& t) { return t->result == a; })) return false;
    if (Py_REFCNT(one) != 2 || PyArray_NBYTES(a) < kLeast) return false;
    if (!PyArray_CheckExact(other) && !PyArray_CheckAnyScalar(other)) return false;
    auto* b = reinterpret_cast<PyArrayObject*>(PyArray_EnsureArray(Py_NewRef(other)));
    if (!b) {
      PyErr_Clear();
      return false;
    }
    const int n = PyArray_NDIM(b);
    const bool fit = (n == 0 || (n == PyArray_NDIM(a) && PyArray_CompareLists(PyArray_DIMS(a), PyArray_DIMS(b), n))) &&
                     PyArray_CanCastArrayTo(b, PyArray_DESCR(a), NPY_SAFE_CASTING);
    Py_DECREF(b);
    return fit;
  };
  return !takes(args[0], args[1]) && takes(args[1], args[0]);
}

bool settle_all() {
  drop_lost();
  auto& all = held();
  while (!all.empty()) {
    const auto tree = std::move(all.front());
    all.erase(all.begin());
    if (!evaluate(*tree, tree->result)) {
      all.clear();
      t_waiting = false;
      return false;
    }
  }
  t_waiting = false;
  return true;
}

bool settle(PyObject* array) {
  if (!t_waiting) return true;
  const auto tree = take(array);
  return !tree || evaluate(*tree, tree->result);
}

bool is_waiting(PyObject* array) {
  if (!t_waiting) return false;
  const auto& all = held();
  return std::any_of(all.begin(), all.end(), [&](const auto& t) { return reinterpret_cast<PyObject*>(t->result) == array; });
}

int settle_into(PyObject* array, PyArrayObject* out) {
  const auto tree = take(array);
  if (!tree) return 0;
  PyArrayObject* r = tree->result;
  // Known to the interpreter's stack and to the tree, and to nobody else.
  bool fit = Py_REFCNT(array) == 2 && PyArray_ISBEHAVED(out) && PyArray_TYPE(out) == PyArray_TYPE(r) && same_shape(out, tree->ndim, tree->shape.data()) && no_overlap(out);
  for (const Leaf& l : tree->leaves) fit = fit && (!l.array || l.constant || apart(l.array, out));
  fit = fit && !may_raise();
  if (!evaluate(*tree, fit ? out : r)) return -1;
  return fit;
}

PyObject* chained(const Call& c) {
  if (c.total < g_least || c.ndim > kAxes || c.ndim == 0) return nullptr;
  if (t_waiting) drop_lost();
  // Operands that are held back themselves.
  std::array<bool, kMaxArgs> child{};
  bool any = false;
  std::size_t nodes = 1;
  Gather gathers[kMaxArgs];
  for (int i = 0; i < c.nin; ++i) {
    const auto k = static_cast<std::size_t>(i);
    const int given = c.given[k] < NPY_NTYPES_LEGACY ? c.given[k] : c.types[k];
    gathers[i] = gather_of(given, c.types[k]);
    if (!gathers[i]) return nullptr;
    if (!PyArray_CheckExact(c.args[i])) continue;
    auto* a = reinterpret_cast<PyArrayObject*>(c.args[i]);
    if (t_waiting)
      for (const auto& t : held())
        if (t->result == a) {
          // Known to the interpreter's stack and to us, and to nobody else.
          if (Py_REFCNT(a) != 2 || !same_shape(a, c.ndim, c.shape)) return nullptr;
          child[k] = any = true;
          nodes += t->nodes.size();
        }
    if (!child[k] && PyArray_NDIM(a) > 0 && !goes_row_by_row(a)) return nullptr;
  }
  if (nodes > static_cast<std::size_t>(kNodes)) return nullptr;
  const bool later = is_passed_on(reinterpret_cast<PyObject*>(c.ufunc), c.args, c.nin, c.out);
  if (!later && !any) return nullptr;

  auto tree = std::make_unique<Tree>();
  tree->ndim = c.ndim;
  std::copy(c.shape, c.shape + c.ndim, tree->shape.begin());
  tree->total = c.total;
  Node node;
  node.ufunc = c.ufunc;
  node.loop = c.loop;
  node.data = c.data;
  node.nin = c.nin;
  node.size = size_of(c.types[static_cast<std::size_t>(c.nin)]);
  // The leaves first: they may turn out not to be for us.
  for (int i = 0; i < c.nin; ++i) {
    const auto k = static_cast<std::size_t>(i);
    if (child[k]) continue;
    Leaf leaf;
    const int wanted = c.types[k];
    leaf.gather = gathers[i];
    leaf.wanted = size_of(wanted);
    if (PyArray_CheckExact(c.args[i]) && PyArray_SIZE(reinterpret_cast<PyArrayObject*>(c.args[i])) > 1) {
      auto* a = reinterpret_cast<PyArrayObject*>(c.args[i]);
      leaf.array = a;
      Py_INCREF(a);
      leaf.size = PyArray_ITEMSIZE(a);
      leaf.convert = !PyArray_EquivTypenums(c.given[k], wanted);
      const int behind = c.ndim - PyArray_NDIM(a);
      for (int d = 0; d < PyArray_NDIM(a); ++d) leaf.steps[static_cast<std::size_t>(behind + d)] = PyArray_DIM(a, d) == 1 ? 0 : PyArray_STRIDE(a, d);
    } else {
      PyObject* one = PyArray_CheckExact(c.args[i]) ? Py_NewRef(c.args[i]) : as_array(c.args[i], c.given[k], wanted);
      if (!one) {
        PyErr_Clear();
        return nullptr;
      }
      auto* a = reinterpret_cast<PyArrayObject*>(one);
      leaf.constant = true;
      leaf.size = PyArray_ITEMSIZE(a);
      const Gather turn = gather_of(PyArray_TYPE(a), wanted);
      if (turn) turn(PyArray_BYTES(a), 0, 1, 0, 1, leaf.value);
      Py_DECREF(one);
      if (!turn) return nullptr;
    }
    node.in[i] = {true, static_cast<int>(tree->leaves.size()), nullptr, 0};
    tree->leaves.push_back(leaf);
  }
  if (!later && c.out) {
    if (!fits(c, *tree, reinterpret_cast<PyArrayObject*>(c.out))) return nullptr;
    for (const auto& t : held())
      for (int i = 0; i < c.nin; ++i)
        if (child[static_cast<std::size_t>(i)] && reinterpret_cast<PyObject*>(t->result) == c.args[i] && !fits(c, *t, reinterpret_cast<PyArrayObject*>(c.out))) return nullptr;
  }
  PyArrayObject* result;
  if (c.out && !later) {
    result = reinterpret_cast<PyArrayObject*>(Py_NewRef(c.out));
  } else {
    result = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(c.ndim, c.shape, c.types[static_cast<std::size_t>(c.nin)]));
    if (!result) return nullptr;
  }

  // The operations of the operands come before this one, the oldest first.
  if (any) {
    std::vector<PyObject*> order;
    for (const auto& t : held()) order.push_back(reinterpret_cast<PyObject*>(t->result));
    for (PyObject* o : order)
      for (int i = 0; i < c.nin; ++i) {
        if (!child[static_cast<std::size_t>(i)] || c.args[i] != o) continue;
        const auto below = take(o);
        if (!below) continue;  // the same array twice
        const int first_node = static_cast<int>(tree->nodes.size()), first_leaf = static_cast<int>(tree->leaves.size());
        for (Node n : below->nodes) {
          for (int k = 0; k < n.nin; ++k) n.in[k].at += n.in[k].leaf ? first_leaf : first_node;
          tree->nodes.push_back(n);
        }
        tree->leaves.insert(tree->leaves.end(), below->leaves.begin(), below->leaves.end());
        below->leaves.clear();  // their references went along
        for (int k = 0; k < c.nin; ++k)
          if (c.args[k] == o) {
            const int given = c.given[static_cast<std::size_t>(k)], wanted = c.types[static_cast<std::size_t>(k)];
            const bool turns = !PyArray_EquivTypenums(given, wanted);
            node.in[k] = {false, static_cast<int>(tree->nodes.size()) - 1, turns ? gathers[k] : nullptr, turns ? size_of(wanted) : 0};
          }
      }
  }
  tree->nodes.push_back(node);
  if (later) {
    tree->result = result;
    Py_INCREF(result);
    held().push_back(std::move(tree));
    t_waiting = true;
    ++g_held;
    return reinterpret_cast<PyObject*>(result);
  }
  // What else is held back comes before this in the program.
  if ((t_waiting && !settle_all()) || !evaluate(*tree, result)) {
    Py_DECREF(result);
    return nullptr;
  }
  return reinterpret_cast<PyObject*>(result);
}

PyObject* chained_cast(PyArrayObject* a, int type, PyObject* method, PyObject* const* args, Py_ssize_t count) {
  const npy_intp total = PyArray_SIZE(a);
  if (total < g_least || PyArray_NDIM(a) > kAxes || PyArray_NDIM(a) == 0 || !PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a) || !goes_row_by_row(a)) return nullptr;
  const Gather turn = gather_of(PyArray_TYPE(a), type);
  if (!turn || !is_method_passed_on(method, reinterpret_cast<PyObject*>(a), args, count)) return nullptr;
  if (t_waiting) drop_lost();
  auto tree = std::make_unique<Tree>();
  tree->ndim = PyArray_NDIM(a);
  std::copy_n(PyArray_DIMS(a), tree->ndim, tree->shape.begin());
  tree->total = total;
  Leaf leaf;
  leaf.gather = turn;
  leaf.size = PyArray_ITEMSIZE(a);
  leaf.wanted = size_of(type);
  leaf.convert = true;
  for (int d = 0; d < tree->ndim; ++d) leaf.steps[static_cast<std::size_t>(d)] = PyArray_DIM(a, d) == 1 ? 0 : PyArray_STRIDE(a, d);
  auto* result = reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(tree->ndim, PyArray_DIMS(a), type));
  if (!result) return nullptr;
  leaf.array = a;
  Py_INCREF(a);
  tree->leaves.push_back(leaf);
  Node node;
  node.nin = 1;
  node.size = leaf.wanted;
  node.in[0] = {true, 0, nullptr, 0};
  tree->nodes.push_back(node);
  tree->result = result;
  Py_INCREF(result);
  held().push_back(std::move(tree));
  t_waiting = true;
  ++g_held;
  return reinterpret_cast<PyObject*>(result);
}

void add_chain(py::module_& m) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  m.def("set_instructions", [](const py::dict& numbers, const py::dict& caches) { return set_instructions(numbers.ptr(), caches.ptr()); });
  m.def("chained", [] { return py::make_tuple(g_held, g_ran); });
  m.def("set_least_chain", [](npy_intp n) { std::swap(n, g_least); return n; });
  m.def("ahead", [] { return why(); });
  m.def("set_turns", [](bool on) { std::swap(on, g_turns); return on; });
}

}  // namespace turbo
