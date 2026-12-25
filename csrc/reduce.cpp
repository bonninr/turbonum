// Sums, extremes and the like over any axes of an array, on all cores.
//
// numpy calls the loop of the ufunc once for every line of the array, also
// where a line holds three numbers. The values depend on the order in which
// floating-point numbers are added, so the walk here takes the lines in
// numpy's order, but goes through short ones without a call. The axes that
// stay are cut into ranges for the threads: every value of the result is still
// made by one thread, in one order.
#include <pybind11/pybind11.h>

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
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "chain.h"
#include "loop.h"
#include "pool.h"
#include "raised.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr npy_intp kGrain = 1 << 15;

// Where the innermost two axes both go and do not join into one line, numpy
// copies lines into a buffer of this many items and adds that as one line,
// unless a line fills more than half of it.
constexpr npy_intp kBuffer = 8192;

enum class Kind { add, multiply, maximum, minimum, any, all, none };

struct Axis {
  npy_intp size = 1, in = 0, out = 0;  // steps in bytes
  bool kept = false;
};

// The line of `n` items at `in`, added to the value or the line at `out`.
// `first`: nothing is there yet, for operations without a value to start from.
struct Line {
  const Loop* loop = nullptr;
  void* data = nullptr;
  bool starts = false;  // without a value to start from
  npy_intp item_in = 0, item_out = 0;

  void operator()(char* out, char* in, npy_intp n, npy_intp step_in, npy_intp step_out, bool first) const {
    if (first && starts) {
      if (step_out == 0) {
        std::memcpy(out, in, static_cast<std::size_t>(item_out));
        in += step_in;
        if (--n == 0) return;
      } else {
        for (npy_intp i = 0; i < n; ++i) std::memcpy(out + i * step_out, in + i * step_in, static_cast<std::size_t>(item_out));
        return;
      }
    }
    char* args[3] = {out, in, out};
    const npy_intp steps[3] = {step_out, step_in, step_out};
    loop->original(args, &n, steps, data);
  }
};

template <class T>
T read(const char* p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
template <class T>
void write(char* p, T v) {
  std::memcpy(p, &v, sizeof v);
}

// numpy's order of adding floating-point numbers.
template <class T>
T pairwise(const char* a, npy_intp n, npy_intp step) {
  if (n < 8) {
    T sum = T(-0.0);
    for (npy_intp i = 0; i < n; ++i) sum += read<T>(a + i * step);
    return sum;
  }
  if (n <= 128) {
    T r[8];
    for (int k = 0; k < 8; ++k) r[k] = read<T>(a + k * step);
    npy_intp i = 8;
    for (; i < n - n % 8; i += 8)
      for (int k = 0; k < 8; ++k) r[k] += read<T>(a + (i + k) * step);
    T sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) sum += read<T>(a + i * step);
    return sum;
  }
  npy_intp half = n / 2;
  half -= half % 8;
  return pairwise<T>(a, half, step) + pairwise<T>(a + half * step, n - half, step);
}

// Lines of floating-point numbers, added.
template <class T>
struct AddFloats {
  static constexpr bool kStarts = false;
  // `m` lines of `n`, each to a value of its own (or all to the same one).
  static void values(char* out, const char* in, npy_intp m, npy_intp out_step, npy_intp in_step, npy_intp n, npy_intp step) {
    if (step == static_cast<npy_intp>(sizeof(T))) each<sizeof(T)>(out, in, m, out_step, in_step, n, step);
    else each<0>(out, in, m, out_step, in_step, n, step);
  }
  template <npy_intp Fixed>
  static void each(char* out, const char* in, npy_intp m, npy_intp out_step, npy_intp in_step, npy_intp n, npy_intp step) {
    const npy_intp s = Fixed ? Fixed : step;
    if (n < 8) {
      for (npy_intp j = 0; j < m; ++j, out += out_step, in += in_step) {
        T sum = T(-0.0);
        for (npy_intp i = 0; i < n; ++i) sum += read<T>(in + i * s);
        write<T>(out, read<T>(out) + sum);
      }
    } else {
      for (npy_intp j = 0; j < m; ++j, out += out_step, in += in_step) write<T>(out, read<T>(out) + pairwise<T>(in, n, s));
    }
  }
  // `m` lines of `n`, item by item, to one line.
  static void lines(char* out, const char* in, npy_intp m, npy_intp in_step, npy_intp n, npy_intp step) {
    if (step == static_cast<npy_intp>(sizeof(T))) {
      switch (n) {
        case 1: return few<1>(out, in, m, in_step);
        case 2: return few<2>(out, in, m, in_step);
        case 3: return few<3>(out, in, m, in_step);
        case 4: return few<4>(out, in, m, in_step);
        case 5: return few<5>(out, in, m, in_step);
        case 6: return few<6>(out, in, m, in_step);
        case 7: return few<7>(out, in, m, in_step);
        case 8: return few<8>(out, in, m, in_step);
        default: break;
      }
      for (npy_intp j = 0; j < m; ++j, in += in_step) {
        T* __restrict o = reinterpret_cast<T*>(out);
        const T* __restrict a = reinterpret_cast<const T*>(in);
        for (npy_intp i = 0; i < n; ++i) o[i] += a[i];
      }
      return;
    }
    for (npy_intp j = 0; j < m; ++j, in += in_step) {
      T* __restrict o = reinterpret_cast<T*>(out);
      for (npy_intp i = 0; i < n; ++i) o[i] += read<T>(in + i * step);
    }
  }
  template <int N>
  static void few(char* out, const char* in, npy_intp m, npy_intp in_step) {
    T sum[N];
    std::memcpy(sum, out, sizeof sum);
    for (npy_intp j = 0; j < m; ++j, in += in_step)
      for (int i = 0; i < N; ++i) sum[i] += read<T>(in + i * static_cast<npy_intp>(sizeof(T)));
    std::memcpy(out, sum, sizeof sum);
  }
};

// Whole numbers, added in 64 bits; the result as `Out`, which holds it exactly.
template <class In>
struct AddWhole {
  using Sum = std::uint64_t;
  static Sum of(const char* p) {
    if constexpr (std::is_same_v<In, bool>) return *p != 0;
    else return static_cast<Sum>(read<In>(p));
  }
  static Sum line(const char* in, npy_intp n, npy_intp step) {
    Sum sum = 0;
    if (step == static_cast<npy_intp>(sizeof(In))) {
      if constexpr (sizeof(In) == 1) {  // in 16 bits, as long as they last
        while (n >= 256) {
          const npy_intp part = 256;
          if constexpr (std::is_same_v<In, std::int8_t>) {
            std::int16_t some = 0;
            for (npy_intp i = 0; i < part; ++i) some = static_cast<std::int16_t>(some + static_cast<std::int8_t>(in[i]));
            sum += static_cast<Sum>(static_cast<std::int64_t>(some));
          } else {
            std::uint16_t some = 0;
            for (npy_intp i = 0; i < part; ++i) {
              const auto byte = static_cast<std::uint8_t>(in[i]);
              some = static_cast<std::uint16_t>(some + (std::is_same_v<In, bool> ? byte != 0 : byte));
            }
            sum += some;
          }
          in += part;
          n -= part;
        }
      }
      for (npy_intp i = 0; i < n; ++i) sum += of(in + i * static_cast<npy_intp>(sizeof(In)));
      return sum;
    }
    for (npy_intp i = 0; i < n; ++i) sum += of(in + i * step);
    return sum;
  }
  static void values(char* out, const char* in, npy_intp m, npy_intp out_step, npy_intp in_step, npy_intp n, npy_intp step) {
    for (npy_intp j = 0; j < m; ++j, out += out_step, in += in_step) write<Sum>(out, read<Sum>(out) + line(in, n, step));
  }
  static void lines(char* out, const char* in, npy_intp m, npy_intp in_step, npy_intp n, npy_intp step) {
    auto* __restrict o = reinterpret_cast<Sum*>(out);
    for (npy_intp j = 0; j < m; ++j, in += in_step) {
      if (step == static_cast<npy_intp>(sizeof(In)))
        for (npy_intp i = 0; i < n; ++i) o[i] += of(in + i * static_cast<npy_intp>(sizeof(In)));
      else
        for (npy_intp i = 0; i < n; ++i) o[i] += of(in + i * step);
    }
  }
};

using Values = void (*)(char*, const char*, npy_intp, npy_intp, npy_intp, npy_intp, npy_intp);
using Lines = void (*)(char*, const char*, npy_intp, npy_intp, npy_intp, npy_intp);

struct Work {
  Line line;
  Values values = nullptr;
  Lines lines = nullptr;
  std::vector<Axis> axes;  // from the outermost one
  bool exact = false;      // numpy's own loops, which choose among NaNs
  int item = 0;            // of floating-point numbers that are added, else 0

  // `rows` lines of `n` that end in one value, as numpy goes through them.
  void block(char* out, char* in, npy_intp rows, npy_intp row_step, npy_intp n, npy_intp step) const {
    const auto by = [&](auto zero) {
      using T = decltype(zero);
      T buffer[kBuffer];
      const npy_intp together = kBuffer / n;
      for (npy_intp from = 0; from < rows; from += together) {
        const npy_intp some = std::min(together, rows - from);
        T* to = buffer;
        for (npy_intp j = from; j < from + some; ++j)
          for (npy_intp i = 0; i < n; ++i) *to++ = read<T>(in + j * row_step + i * step);
        char* packed = reinterpret_cast<char*>(buffer);
        const npy_intp size = static_cast<npy_intp>(sizeof(T));
        if (exact) line(out, packed, some * n, size, 0, false);
        else values(out, packed, 1, 0, 0, some * n, size);
      }
    };
    item == 4 ? by(0.0f) : by(0.0);
  }

  // Everything below axis `k`; `first`: at the start of all axes that go.
  void walk(std::size_t k, char* out, char* in, bool first) const {
    const Axis& a = axes[k];
    const std::size_t left = axes.size() - k;
    const Values own_values = exact ? nullptr : values;
    const Lines own_lines = exact ? nullptr : lines;
    if (left == 1) {
      if (own_values && !a.kept) own_values(out, in, 1, 0, 0, a.size, a.in);
      else if (own_lines && a.kept) own_lines(out, in, 1, 0, a.size, a.in);
      else line(out, in, a.size, a.in, a.out, first);
      return;
    }
    if (left == 2) {
      const Axis& b = axes[k + 1];
      if (item && !a.kept && !b.kept && 2 * b.size <= kBuffer) return block(out, in, a.size, a.in, b.size, b.in);
      if (own_values && !b.kept) return own_values(out, in, a.size, a.out, a.in, b.size, b.in);
      if (own_lines && b.kept && !a.kept) return own_lines(out, in, a.size, a.in, b.size, b.in);
      for (npy_intp i = 0; i < a.size; ++i) {
        if (own_lines) own_lines(out + i * a.out, in + i * a.in, 1, 0, b.size, b.in);
        else line(out + i * a.out, in + i * a.in, b.size, b.in, b.out, first && (a.kept || i == 0));
      }
      return;
    }
    for (npy_intp i = 0; i < a.size; ++i) walk(k + 1, out + i * a.out, in + i * a.in, first && (a.kept || i == 0));
  }
};

// The original methods, and who has which operation.
PyObject* g_reduce = nullptr;  // known from the first use on: ours may be bound somewhere
bool g_taken = false;
std::array<std::pair<const PyObject*, Kind>, 6> g_kinds;

Kind kind_of(const PyObject* ufunc) {
  for (const auto& [u, kind] : g_kinds)
    if (u == ufunc) return kind;
  return Kind::none;
}

template <class In>
void use_whole(Work& w) {
  w.values = &AddWhole<In>::values;
  w.lines = &AddWhole<In>::lines;
}

const Loop* find_loop(const PyUFuncObject* u, int type, void*& data) {
  for (int k = 0; k < u->ntypes; ++k) {
    const char* t = u->types + k * u->nargs;
    if (t[0] != type || t[1] != type || t[2] != type) continue;
    data = u->data ? const_cast<void*>(u->data[k]) : nullptr;
    return loop_of(u, k);
  }
  return nullptr;
}

// The sum of a long line by threads, cut where numpy halves it.
template <class T>
T long_sum(const char* a, npy_intp n, npy_intp step, std::atomic<int>& raised) {
  struct Part {
    npy_intp at, n;
  };
  std::vector<Part> parts;
  const npy_intp most = std::max<npy_intp>(kGrain, n / (4 * threads()));
  // The order of the parts is that of the tree, so a second walk finds them.
  const auto cut = [&](const auto& self, npy_intp at, npy_intp size) -> void {
    if (size <= most) return parts.push_back({at, size});
    npy_intp half = size / 2;
    half -= half % 8;
    self(self, at, half);
    self(self, at + half, size - half);
  };
  cut(cut, 0, n);
  std::vector<T> sums(parts.size());
  run(static_cast<int>(parts.size()), [&](int t) {
    const Part p = parts[static_cast<std::size_t>(t)];
    watched(raised, [&] { sums[static_cast<std::size_t>(t)] = pairwise<T>(a + p.at * step, p.n, step); });
  });
  std::size_t next = 0;
  const auto join = [&](const auto& self, npy_intp size) -> T {
    if (size <= most) return sums[next++];
    npy_intp half = size / 2;
    half -= half % 8;
    const T left = self(self, half);
    return left + self(self, size - half);
  };
  T sum{};
  watched(raised, [&] { sum = join(join, n); });
  return sum;
}

// Whether any of the values is NaN, or zero if that counts as well.
bool any_odd(const char* p, npy_intp n, int type, bool zero) {
  const auto look = [&](auto kind) {
    using T = decltype(kind);
    int odd = 0;
    for (npy_intp i = 0; i < n; ++i) {
      const T v = read<T>(p + i * static_cast<npy_intp>(sizeof(T)));
      odd |= static_cast<int>(v != v) | (static_cast<int>(zero) & static_cast<int>(v == 0));
    }
    return odd != 0;
  };
  return type == NPY_FLOAT ? look(0.0f) : type == NPY_DOUBLE && look(0.0);
}

// The reduction, or nullptr: without an error for what is numpy's to do.
PyObject* reduce(PyObject* self, PyArrayObject* a, PyObject* axis, PyObject* dtype, bool keepdims) {
  const Kind kind = kind_of(self);
  const npy_intp total = PyArray_SIZE(a);
  const int ndim = PyArray_NDIM(a), type = PyArray_TYPE(a);
  if (kind == Kind::none || total < 256 || ndim == 0 || !PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a)) return nullptr;
  if (!(type == NPY_BOOL || PyTypeNum_ISINTEGER(type) || type == NPY_FLOAT || type == NPY_DOUBLE)) return nullptr;

  std::array<bool, NPY_MAXDIMS> goes{};
  const auto mark = [&](PyObject* o) {
    if (!PyLong_CheckExact(o)) return false;
    const long k = PyLong_AsLong(o);
    if (k == -1 && PyErr_Occurred()) {
      PyErr_Clear();
      return false;
    }
    const long at = k < 0 ? k + ndim : k;
    if (at < 0 || at >= ndim || goes[static_cast<std::size_t>(at)]) return false;
    return goes[static_cast<std::size_t>(at)] = true;
  };
  if (axis == Py_None) {
    std::fill_n(goes.begin(), ndim, true);
  } else if (PyTuple_CheckExact(axis)) {
    if (PyTuple_GET_SIZE(axis) == 0) return nullptr;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(axis); ++i)
      if (!mark(PyTuple_GET_ITEM(axis, i))) return nullptr;
  } else if (!mark(axis)) {
    return nullptr;
  }

  // Types.
  int asked = -1;
  if (dtype != Py_None) {
    if (!PyArray_DescrCheck(dtype)) return nullptr;
    asked = reinterpret_cast<PyArray_Descr*>(dtype)->type_num;
    if (!PyArray_ISNBO(reinterpret_cast<PyArray_Descr*>(dtype)->byteorder)) return nullptr;
  }
  Work w;
  int result = type;
  bool to_double = false;  // whole numbers, exact in 64 bits and in the double they end in
  const bool whole = type == NPY_BOOL || PyTypeNum_ISINTEGER(type);
  if (kind == Kind::add && whole) {
    const npy_intp size = PyArray_ITEMSIZE(a);
    result = size >= static_cast<npy_intp>(sizeof(npy_intp)) ? type : PyTypeNum_ISUNSIGNED(type) && type != NPY_BOOL ? NPY_UINTP : NPY_INTP;
    if (asked == NPY_DOUBLE) {
      if (size > 4 || total >= npy_intp{1} << 20) {
        if (size > 2 || total >= npy_intp{1} << 36) return nullptr;
      }
      to_double = true;
    } else if (asked >= 0 && asked != result) {
      return nullptr;
    }
    if (sizeof(npy_intp) != 8) return nullptr;
    const bool sign = !PyTypeNum_ISUNSIGNED(type);
    if (type == NPY_BOOL) use_whole<bool>(w);
    else if (size == 1) sign ? use_whole<std::int8_t>(w) : use_whole<std::uint8_t>(w);
    else if (size == 2) sign ? use_whole<std::int16_t>(w) : use_whole<std::uint16_t>(w);
    else if (size == 4) sign ? use_whole<std::int32_t>(w) : use_whole<std::uint32_t>(w);
    else use_whole<std::uint64_t>(w);
  } else {
    if (asked >= 0 && asked != type) return nullptr;
    if ((kind == Kind::any || kind == Kind::all) && type != NPY_BOOL) return nullptr;
    if (kind == Kind::multiply && whole) return nullptr;
    w.line.loop = find_loop(reinterpret_cast<PyUFuncObject*>(self), type, w.line.data);
    if (!w.line.loop) return nullptr;
    if (kind == Kind::add) {
      w.values = type == NPY_FLOAT ? &AddFloats<float>::values : &AddFloats<double>::values;
      w.lines = type == NPY_FLOAT ? &AddFloats<float>::lines : &AddFloats<double>::lines;
      w.item = type == NPY_FLOAT ? 4 : 8;
    }
  }
  w.line.starts = kind == Kind::maximum || kind == Kind::minimum;

  // The axes from the innermost one, sorted by their steps as numpy does it.
  // Those of one item have no step, so they stay where they come up.
  std::array<int, NPY_MAXDIMS> order;
  const auto step_of = [&](int i) { return PyArray_DIM(a, i) == 1 ? 0 : std::abs(PyArray_STRIDE(a, i)); };
  for (int k = 0; k < ndim; ++k) {
    const int i = ndim - 1 - k;
    if (step_of(i) == 0 && PyArray_DIM(a, i) != 1) return nullptr;
    int at = k;
    for (int j = k - 1; j >= 0; --j) {
      const npy_intp own = step_of(i), other = step_of(order[static_cast<std::size_t>(j)]);
      if (own == 0 || other == 0) continue;
      if (other <= own) break;
      at = j;
    }
    std::move_backward(order.begin() + at, order.begin() + k, order.begin() + k + 1);
    order[static_cast<std::size_t>(at)] = i;
  }
  // The result lies in memory in that order too.
  std::array<npy_intp, NPY_MAXDIMS> shape{}, steps{};
  std::array<int, NPY_MAXDIMS> place{};
  int kept = 0;
  for (int i = 0; i < ndim; ++i) {
    const auto k = static_cast<std::size_t>(i);
    place[k] = goes[k] && !keepdims ? -1 : kept;
    if (place[k] >= 0) shape[static_cast<std::size_t>(kept++)] = goes[k] ? 1 : PyArray_DIM(a, i);
  }
  PyArray_Descr* descr = PyArray_DescrFromType(to_double ? NPY_DOUBLE : result);
  if (!descr) return nullptr;
  const npy_intp item = PyDataType_ELSIZE(descr);
  npy_intp out_step = item;
  std::vector<Axis> list;  // from the innermost one
  for (int k = 0; k < ndim; ++k) {
    const auto i = static_cast<std::size_t>(order[static_cast<std::size_t>(k)]);
    const npy_intp size = PyArray_DIM(a, static_cast<int>(i));
    if (place[i] >= 0) steps[static_cast<std::size_t>(place[i])] = out_step;
    if (size == 1) continue;
    const Axis next{size, PyArray_STRIDE(a, static_cast<int>(i)), goes[i] ? 0 : out_step, !goes[i]};
    if (next.kept) out_step *= size;
    if (!list.empty() && list.back().kept == next.kept && list.back().in * list.back().size == next.in) list.back().size *= size;
    else list.push_back(next);
  }
  // Three or more lines within lines that end in one value: numpy's buffer
  // holds parts that are not worth following here.
  const bool two_go = list.size() > 1 && !list[0].kept && !list[1].kept;
  if (list.empty() || (two_go && list.size() > 2 && !list[2].kept && w.item)) {
    Py_DECREF(descr);
    return nullptr;
  }
  PyObject* made = PyArray_NewFromDescr(&PyArray_Type, descr, kept, shape.data(), steps.data(), nullptr, 0, nullptr);
  if (!made) return nullptr;
  auto* r = reinterpret_cast<PyArrayObject*>(made);
  w.axes.assign(list.rbegin(), list.rend());
  w.line.item_in = PyArray_ITEMSIZE(a);
  w.line.item_out = item;

  char *out = PyArray_BYTES(r), *in = PyArray_BYTES(a);
  const npy_intp values = PyArray_SIZE(r);
  std::atomic<int> raised{0};
  bool again = false;  // the value depends on numpy's order inside a line
  const auto set_start = [&] {
    if (w.line.starts) return;
    if (kind == Kind::multiply) {
      for (npy_intp i = 0; i < values; ++i) type == NPY_FLOAT ? write<float>(out + i * item, 1) : write<double>(out + i * item, 1);
    } else {
      std::memset(out, kind == Kind::all ? 1 : 0, static_cast<std::size_t>(values * item));
    }
  };
  const npy_intp worth = std::min<npy_intp>(total * std::min<npy_intp>(PyArray_ITEMSIZE(a), 8) / 8 / kGrain, 3 * threads());
  const bool alone = worth < 2 || threads() < 2 || is_inline();

  // The axis to cut: one that stays, the outermost with enough to share.
  std::size_t cut = w.axes.size();
  for (std::size_t k = 0; k < w.axes.size() && !alone; ++k)
    if (w.axes[k].kept && (cut == w.axes.size() || w.axes[cut].size < std::min<npy_intp>(worth, w.axes[k].size))) cut = k;
  const bool free_order = whole;  // any order gives the same value

  Py_BEGIN_ALLOW_THREADS
again_exact:
  if (alone || (w.exact && values == 1)) {
    set_start();
    watched(raised, [&] { w.walk(0, out, in, true); });
  } else if (cut < w.axes.size() && w.axes[cut].size >= 2 && !(free_order && w.axes[cut].size < worth && !w.axes[0].kept)) {
    set_start();
    const Axis whole_axis = w.axes[cut];
    const bool innermost = cut + 1 == w.axes.size();
    const npy_intp unit = innermost ? std::max<npy_intp>(1, 64 / item) : 1;
    npy_intp pieces = std::min(worth, std::max<npy_intp>(1, whole_axis.size / unit));
    if (innermost) pieces = std::max(pieces, std::min<npy_intp>(whole_axis.size / unit, whole_axis.size * item / 16384));
    run(static_cast<int>(std::max<npy_intp>(1, pieces)), [&](int t) {
      const npy_intp lo = whole_axis.size * t / pieces / unit * unit;
      const npy_intp hi = t + 1 == pieces ? whole_axis.size : whole_axis.size * (t + 1) / pieces / unit * unit;
      if (lo >= hi) return;
      Work own = w;
      own.axes[cut].size = hi - lo;
      watched(raised, [&] { own.walk(0, out + lo * whole_axis.out, in + lo * whole_axis.in, true); });
    });
  } else if (!w.axes[0].kept && (free_order || w.line.starts)) {
    // Pieces of the outermost axis, each with a result of its own.
    const Axis whole_axis = w.axes[0];
    const npy_intp pieces = std::min(worth, whole_axis.size);
    std::vector<char> own_results(static_cast<std::size_t>(pieces * values * item + 64));
    char* base = own_results.data();
    if (!w.line.starts) {
      set_start();
      for (npy_intp t = 0; t < pieces; ++t) std::memcpy(base + t * values * item, out, static_cast<std::size_t>(values * item));
    }
    run(static_cast<int>(pieces), [&](int t) {
      const npy_intp lo = whole_axis.size * t / pieces, hi = whole_axis.size * (t + 1) / pieces;
      Work own = w;
      own.axes[0].size = hi - lo;
      watched(raised, [&] { own.walk(0, base + t * values * item, in + lo * whole_axis.in, true); });
    });
    if (w.line.starts) std::memcpy(out, base, static_cast<std::size_t>(values * item));
    for (npy_intp t = w.line.starts ? 1 : 0; t < pieces; ++t) {
      char* part = base + t * values * item;
      if (kind == Kind::add) {
        for (npy_intp i = 0; i < values; ++i) write(out + i * item, read<std::uint64_t>(out + i * item) + read<std::uint64_t>(part + i * item));
      } else {
        char* args[3] = {out, part, out};
        const npy_intp steps[3] = {item, item, item};
        w.line.loop->original(args, &values, steps, w.line.data);
      }
    }
    again = !free_order && any_odd(out, values, type, true);
  } else if (values == 1 && kind == Kind::add && !whole && w.axes.back().size > 1) {
    // Lines one after the other, each summed on its own, or one long line.
    const Axis inner = w.axes.back(), outer = w.axes.size() > 1 ? w.axes[0] : Axis{};
    const npy_intp together = 2 * inner.size <= kBuffer ? kBuffer / inner.size : 1;
    const npy_intp blocks = (outer.size + together - 1) / together;
    const auto sum_all = [&](auto zero) {
      using T = decltype(zero);
      T sum = 0;
      if (outer.size == 1) {
        const T all = long_sum<T>(in, inner.size, inner.in, raised);
        watched(raised, [&] { sum += all; });
      } else {
        std::vector<T> sums(static_cast<std::size_t>(blocks), T(-0.0));
        const npy_intp pieces = std::min(worth, blocks);
        run(static_cast<int>(pieces), [&](int t) {
          watched(raised, [&] {
            for (npy_intp j = blocks * t / pieces; j < blocks * (t + 1) / pieces; ++j) {
              const npy_intp from = j * together, rows = std::min(together, outer.size - from);
              char* to = reinterpret_cast<char*>(&sums[static_cast<std::size_t>(j)]);
              if (together > 1) w.block(to, in + from * outer.in, rows, outer.in, inner.size, inner.in);
              else w.values(to, in + from * outer.in, 1, 0, 0, inner.size, inner.in);
            }
          });
        });
        watched(raised, [&] {
          for (const T s : sums) sum += s;
        });
      }
      write<T>(out, sum);
    };
    type == NPY_FLOAT ? sum_all(0.0f) : sum_all(0.0);
  } else {
    set_start();
    watched(raised, [&] { w.walk(0, out, in, true); });
  }
  if (w.line.starts && two_go) again = again || any_odd(out, values, type, true);
  if (w.item && !w.exact && any_odd(out, values, type, false)) {
    // Which NaN comes out depends on the loop, and numpy packs lines with gaps.
    if (list.size() > 1 && list[0].kept && list[1].kept) {
      again = true;
    } else {
      w.exact = true;
      goto again_exact;
    }
  }
  Py_END_ALLOW_THREADS

  if (again) {
    Py_DECREF(made);
    return nullptr;
  }
  if (to_double) {
    for (npy_intp i = 0; i < values; ++i) {
      const auto sum = read<std::uint64_t>(out + i * item);
      write<double>(out + i * item, result == NPY_UINTP ? static_cast<double>(sum) : static_cast<double>(static_cast<std::int64_t>(sum)));
    }
  }
  if (const int flags = numpys_flags(raised); flags && !whole && PyUFunc_GiveFloatingpointErrors("reduce", flags) < 0) {
    Py_DECREF(made);
    return nullptr;
  }
  return kept ? made : PyArray_Return(r);
}

npy_intp g_reduced = 0;

PyObject* reduce_method(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  const Py_ssize_t named = names ? PyTuple_GET_SIZE(names) : 0;
  if (waiting() && !settle_all()) return nullptr;
  if (count >= 1 && count + named <= 7 && PyArray_CheckExact(args[0]) && PyArray_SIZE(reinterpret_cast<PyArrayObject*>(args[0])) >= 256) {
    PyObject* all[7] = {args[0], nullptr, Py_None, Py_None, Py_False, nullptr, Py_True};
    static const char* const kNames[7] = {"array", "axis", "dtype", "out", "keepdims", "initial", "where"};
    for (Py_ssize_t i = 1; i < count; ++i) all[i] = args[i];
    bool fits = true;
    for (Py_ssize_t i = 0; i < named && fits; ++i) {
      int k = 1;
      while (k < 7 && PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, i), kNames[k]) != 0) ++k;
      fits = k < 7 && k >= count;
      if (fits) all[k] = args[count + i];
    }
    static PyObject* const no_value = PyObject_GetAttrString(PyImport_ImportModule("numpy._globals"), "_NoValue");
    fits = fits && all[1] && all[3] == Py_None && (all[4] == Py_False || all[4] == Py_True) && (!all[5] || all[5] == no_value) && all[6] == Py_True;
    if (fits) {
      PyObject* found = reduce(self, reinterpret_cast<PyArrayObject*>(args[0]), all[1], all[2], all[4] == Py_True);
      if (found) ++g_reduced;
      if (found || PyErr_Occurred()) return found;
    }
  }
  PyObject* few[16];
  std::vector<PyObject*> many;
  PyObject** to = few;
  if (count + named + 1 > 16) {
    many.resize(static_cast<std::size_t>(count + named + 1));
    to = many.data();
  }
  to[0] = self;
  std::copy(args, args + count + named, to + 1);
  return PyObject_Vectorcall(g_reduce, to, static_cast<std::size_t>(count + 1), names);
}

PyMethodDef g_method = {"reduce", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&reduce_method)),
                        METH_FASTCALL | METH_KEYWORDS, nullptr};

void take_reductions() {
  if (g_taken) return;
  const py::object umath = py::module_::import("numpy._core.umath");
  const std::array<std::pair<const char*, Kind>, 6> names{{{"add", Kind::add}, {"multiply", Kind::multiply}, {"maximum", Kind::maximum},
                                                          {"minimum", Kind::minimum}, {"logical_or", Kind::any}, {"logical_and", Kind::all}}};
  if (!g_reduce)
    for (std::size_t i = 0; i < names.size(); ++i) g_kinds[i] = {py::object(umath.attr(names[i].first)).release().ptr(), names[i].second};
  PyObject* dict = PyUFunc_Type.tp_dict;
  PyObject* original = PyDict_GetItemString(dict, "reduce");
  if (!original) throw std::runtime_error("turbonum: ufunc.reduce is missing");
  static py::handle ours = PyDescr_NewMethod(&PyUFunc_Type, &g_method);
  if (!ours) throw py::error_already_set();
  Py_INCREF(original);
  if (PyDict_SetItemString(dict, "reduce", ours.ptr()) < 0) {
    Py_DECREF(original);
    throw py::error_already_set();
  }
  PyType_Modified(&PyUFunc_Type);
  Py_XDECREF(std::exchange(g_reduce, original));
  g_taken = true;
}

void give_back_reductions() {
  if (!g_taken) return;
  if (PyDict_SetItemString(PyUFunc_Type.tp_dict, "reduce", g_reduce) < 0) throw py::error_already_set();
  PyType_Modified(&PyUFunc_Type);
  g_taken = false;
}

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

void add_reduce(py::module_& m) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  m.def("take_reductions", &take_reductions);
  m.def("give_back_reductions", &give_back_reductions);
  m.def("reductions", [] { return g_reduced; });
}

}  // namespace turbo
