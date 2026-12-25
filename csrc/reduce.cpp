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
#include <numpy/arrayscalars.h>
#include <numpy/npy_math.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "chain.h"
#include "loop.h"
#include "method.h"
#include "pool.h"
#include "raised.h"
#include "reduce.h"
#include "routed.h"

namespace py = pybind11;

namespace turbo {
namespace {

constexpr npy_intp kGrain = 1 << 15;
constexpr npy_intp kSmall = 4096;  // items that take less time than letting go of the lock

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

struct Axes {  // from the outermost one
  static constexpr int kMost = 8;
  std::array<Axis, kMost> all;
  std::size_t count = 0;
  std::size_t size() const { return count; }
  bool empty() const { return count == 0; }
  Axis& operator[](std::size_t k) { return all[k]; }
  const Axis& operator[](std::size_t k) const { return all[k]; }
  Axis& back() { return all[count - 1]; }
  const Axis& back() const { return all[count - 1]; }
  void push_back(const Axis& a) { all[count++] = a; }
};

struct Work {
  Line line;
  Values values = nullptr;
  Lines lines = nullptr;
  Axes axes;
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
PyObject* g_ufuncs[6] = {};    // in the order of Kind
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

// The sum of a long line by threads, cut where numpy halves it: part(at, n) is
// the sum of n items from place `at` on.
template <class T, class Sum>
T long_made(npy_intp n, std::atomic<int>& raised, const Sum& sum_of) {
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
    watched(raised, [&] { sums[static_cast<std::size_t>(t)] = sum_of(p.at, p.n); });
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
template <class T>
T long_sum(const char* a, npy_intp n, npy_intp step, std::atomic<int>& raised) {
  return long_made<T>(n, raised, [&](npy_intp at, npy_intp many) { return pairwise<T>(a + at * step, many, step); });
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
  if (kind == Kind::none || total == 0 || ndim == 0 || ndim > Axes::kMost || !PyArray_ISALIGNED(a) || !PyArray_ISNOTSWAPPED(a)) return nullptr;
  if (!(type == NPY_BOOL || PyTypeNum_ISINTEGER(type) || type == NPY_FLOAT || type == NPY_DOUBLE)) return nullptr;

  std::array<bool, Axes::kMost> goes{};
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
  std::array<int, Axes::kMost> order;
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
  std::array<npy_intp, Axes::kMost> shape{}, steps{};
  std::array<int, Axes::kMost> place{};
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
  Axes list;  // from the innermost one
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
  for (std::size_t k = list.size(); k-- > 0;) w.axes.push_back(list[k]);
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
  const npy_intp worth = evenly(std::min<npy_intp>(total * std::min<npy_intp>(PyArray_ITEMSIZE(a), 8) / 8 / kGrain, 3 * threads()));
  // Fewer than these lie in the cache of the core that made them, which reads
  // them faster than others would.
  const bool alone = total * std::min<npy_intp>(PyArray_ITEMSIZE(a), 8) / 8 < 12 * kGrain || threads() < 2 || is_inline();

  // The axis to cut: one that stays, the outermost with enough to share.
  std::size_t cut = w.axes.size();
  for (std::size_t k = 0; k < w.axes.size() && !alone; ++k)
    if (w.axes[k].kept && (cut == w.axes.size() || w.axes[cut].size < std::min<npy_intp>(worth, w.axes[k].size))) cut = k;
  const bool free_order = whole;  // any order gives the same value

  const bool small = total <= kSmall;
  PyThreadState* const thread = small ? nullptr : PyEval_SaveThread();
again_exact:
  if (alone || (w.exact && values == 1)) {
    set_start();
    if (small) {
      if (std::fetestexcept(FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID)) std::feclearexcept(FE_ALL_EXCEPT);
      w.walk(0, out, in, true);
      raised |= std::fetestexcept(FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID);
    } else {
      watched(raised, [&] { w.walk(0, out, in, true); });
    }
  } else if (cut < w.axes.size() && w.axes[cut].size >= 2 && !(free_order && w.axes[cut].size < worth && !w.axes[0].kept)) {
    set_start();
    const Axis whole_axis = w.axes[cut];
    const bool innermost = cut + 1 == w.axes.size();
    const npy_intp unit = innermost ? std::max<npy_intp>(1, 64 / item) : 1;
    npy_intp pieces = std::min(worth, std::max<npy_intp>(1, whole_axis.size / unit));
    if (innermost) pieces = std::max(pieces, std::min<npy_intp>(whole_axis.size / unit, evenly(whole_axis.size * item / 16384)));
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
  if (thread) PyEval_RestoreThread(thread);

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
  if (count >= 1 && count + named <= 7 && PyArray_CheckExact(args[0]) && PyArray_SIZE(reinterpret_cast<PyArrayObject*>(args[0])) > 0) {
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

// ---- a.sum(), np.mean(a, axis=0) and the like without the way through Python

// A mean or a deviation is numpy's formula, step by step.

template <class T>
T divided(T sum, npy_intp n) {  // as numpy does it, in double precision
  return static_cast<T>(static_cast<double>(sum) / static_cast<double>(n));
}

constexpr int kFlags = FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID;

PyObject* mean_of(PyArrayObject* a, PyObject* axis, bool keepdims) {
  const int type = PyArray_TYPE(a);
  static PyObject* const kDouble = reinterpret_cast<PyObject*>(PyArray_DescrFromType(NPY_DOUBLE));
  const bool whole = type == NPY_BOOL || PyTypeNum_ISINTEGER(type);
  PyObject* made = reduce(g_ufuncs[0], a, axis, whole ? kDouble : Py_None, keepdims);
  if (!made) return nullptr;
  const npy_intp values = PyArray_CheckExact(made) ? PyArray_SIZE(reinterpret_cast<PyArrayObject*>(made)) : 1, n = PyArray_SIZE(a) / values;
  if (std::fetestexcept(kFlags)) std::feclearexcept(FE_ALL_EXCEPT);
  const bool one = !PyArray_CheckExact(made);
  if (one) {
    if (type == NPY_FLOAT) PyArrayScalar_ASSIGN(made, Float, divided(PyArrayScalar_VAL(made, Float), n));
    else PyArrayScalar_ASSIGN(made, Double, divided(PyArrayScalar_VAL(made, Double), n));
  } else {
    void* at = PyArray_DATA(reinterpret_cast<PyArrayObject*>(made));
    if (type == NPY_FLOAT)
      for (npy_intp i = 0; i < values; ++i) static_cast<float*>(at)[i] = divided(static_cast<float*>(at)[i], n);
    else
      for (npy_intp i = 0; i < values; ++i) static_cast<double*>(at)[i] /= static_cast<double>(n);
  }
  if (const int raised = std::fetestexcept(kFlags)) {
    std::feclearexcept(FE_ALL_EXCEPT);
    if (PyUFunc_GiveFloatingpointErrors(one ? "scalar divide" : "divide", numpys_flags(raised)) < 0) {
      Py_DECREF(made);
      return nullptr;
    }
  }
  return made;
}

// The sum of numbers that are made when they are needed: make(from, n, to).
template <class T, class Make>
T sum_made(npy_intp at, npy_intp n, const Make& make) {
  if (n <= 128) {
    T some[128];
    make(at, n, some);
    return pairwise<T>(reinterpret_cast<const char*>(some), n, sizeof(T));
  }
  npy_intp half = n / 2;
  half -= half % 8;
  const T left = sum_made<T>(at, half, make);
  return left + sum_made<T>(at + half, n - half, make);
}

// The variance of `n` numbers, or its root: for every one of `outer` times
// `inner` lines, whose items are `inner` apart. False for what numpy has to do.
template <class T>
bool vary(const T* v, npy_intp outer, npy_intp n, npy_intp inner, npy_intp freedom, bool root, T* out) {
  const bool centred = freedom > 0;  // else the sum of the squares as they are
  std::atomic<int> raised{0};
  const npy_intp total = outer * n * inner;
  const bool alone = threads() < 2 || is_inline();
  const auto finish = [&](T sum) {
    const T var = centred ? divided(sum, freedom) : sum;
    return root ? std::sqrt(var) : var;
  };
  if (inner == 1) {
    const npy_intp pieces = alone ? 1 : std::min<npy_intp>(outer, evenly(std::clamp<npy_intp>(total / (kGrain / 2), 1, 3 * threads())));
    if (outer < 4 && n >= 2 * kGrain && !alone) {
      for (npy_intp j = 0; j < outer; ++j) {
        const T* line = v + j * n;
        const T mean = centred ? divided(T(0) + long_sum<T>(reinterpret_cast<const char*>(line), n, sizeof(T), raised), n) : T(0);
        const T squares = long_made<T>(n, raised, [&](npy_intp at, npy_intp many) {
          return sum_made<T>(at, many, [&](npy_intp from, npy_intp some, T* to) {
            for (npy_intp i = 0; i < some; ++i) {
              const T x = line[from + i] - mean;
              to[i] = x * x;
            }
          });
        });
        watched(raised, [&] { out[j] = finish(T(0) + squares); });
      }
    } else {
      run(static_cast<int>(pieces), [&](int t) {
        watched(raised, [&] {
          for (npy_intp j = outer * t / pieces; j < outer * (t + 1) / pieces; ++j) {
            const T* line = v + j * n;
            const T mean = centred ? divided(T(0) + pairwise<T>(reinterpret_cast<const char*>(line), n, sizeof(T)), n) : T(0);
            out[j] = finish(T(0) + sum_made<T>(0, n, [&](npy_intp from, npy_intp some, T* to) {
              for (npy_intp i = 0; i < some; ++i) {
                const T x = line[from + i] - mean;
                to[i] = x * x;
              }
            }));
          }
        });
      });
    }
  } else {
    // Some columns at a time: every step takes them from one line to the next.
    constexpr npy_intp kLeastColumns = 32 / sizeof(T), kMostColumns = 512;
    const npy_intp wide = std::clamp<npy_intp>(alone ? kMostColumns : inner * outer / (3 * threads()) / kLeastColumns * kLeastColumns, kLeastColumns, kMostColumns);
    const npy_intp blocks = (inner + wide - 1) / wide, tasks = outer * blocks;
    const npy_intp pieces = alone ? 1 : std::min<npy_intp>(tasks, evenly(std::clamp<npy_intp>(total / (kGrain / 2), 1, 3 * threads())));
    run(static_cast<int>(pieces), [&](int t) {
      watched(raised, [&] {
        for (npy_intp k = tasks * t / pieces; k < tasks * (t + 1) / pieces; ++k) {
          const npy_intp from = k % blocks * wide, some = std::min(wide, inner - from);
          const T* first = v + k / blocks * n * inner + from;
          T mean[kMostColumns], sum[kMostColumns];
          std::fill_n(mean, some, T(0));
          std::fill_n(sum, some, T(0));
          for (npy_intp i = 0; i < n && centred; ++i)
            for (npy_intp c = 0; c < some; ++c) mean[c] += first[i * inner + c];
          for (npy_intp c = 0; c < some && centred; ++c) mean[c] = divided(mean[c], n);
          for (npy_intp i = 0; i < n; ++i)
            for (npy_intp c = 0; c < some; ++c) {
              const T x = first[i * inner + c] - mean[c];
              sum[c] += x * x;
            }
          for (npy_intp c = 0; c < some; ++c) out[k / blocks * inner + from + c] = finish(sum[c]);
        }
      });
    });
  }
  // What was raised numpy reports, step by step, and it knows which NaN comes out.
  return !(raised & kFlags) && !any_odd(reinterpret_cast<const char*>(out), outer * inner, sizeof(T) == 4 ? NPY_FLOAT : NPY_DOUBLE, false);
}

// The array as lines of `n` items, `inner` items apart, and the shape without them.
struct Stripes {
  npy_intp outer = 1, n = 0, inner = 1;
  std::array<npy_intp, Axes::kMost> shape;
  int kept = 0;
  bool fit = false;

  Stripes(PyArrayObject* a, PyObject* axis, bool keepdims) {
    const int ndim = PyArray_NDIM(a), type = PyArray_TYPE(a);
    if (ndim == 0 || ndim > Axes::kMost || PyArray_SIZE(a) == 0 || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISBEHAVED_RO(a) || (type != NPY_FLOAT && type != NPY_DOUBLE)) return;
    n = PyArray_SIZE(a);
    int k = -1;
    if (axis != Py_None) {
      if (!PyLong_CheckExact(axis)) return;
      const long at = PyLong_AsLong(axis);
      if (at == -1 && PyErr_Occurred()) PyErr_Clear();
      if (at < -ndim || at >= ndim) return;
      k = static_cast<int>(at < 0 ? at + ndim : at);
      n = PyArray_DIM(a, k);
    }
    for (int i = 0; i < ndim; ++i) {
      if (k < 0 || i == k) {
        if (keepdims) shape[static_cast<std::size_t>(kept++)] = 1;
        continue;
      }
      (i < k ? outer : inner) *= PyArray_DIM(a, i);
      shape[static_cast<std::size_t>(kept++)] = PyArray_DIM(a, i);
    }
    fit = true;
  }
};

PyObject* variance_of(PyArrayObject* a, PyObject* axis, bool keepdims, npy_intp ddof, bool root, bool squares = false) {
  const Stripes l(a, axis, keepdims);
  if (!l.fit || l.n - ddof <= 0) return nullptr;
  const npy_intp outer = l.outer, n = l.n, inner = l.inner;
  const int type = PyArray_TYPE(a);
  const npy_intp freedom = squares ? 0 : n - ddof;
  PyObject* made = PyArray_SimpleNew(l.kept, l.shape.data(), type);
  if (!made) return nullptr;
  auto* r = reinterpret_cast<PyArrayObject*>(made);
  PyThreadState* const thread = PyArray_SIZE(a) <= kSmall ? nullptr : PyEval_SaveThread();
  const bool fine = type == NPY_FLOAT ? vary(static_cast<const float*>(PyArray_DATA(a)), outer, n, inner, freedom, root, static_cast<float*>(PyArray_DATA(r)))
                                      : vary(static_cast<const double*>(PyArray_DATA(a)), outer, n, inner, freedom, root, static_cast<double*>(PyArray_DATA(r)));
  if (thread) PyEval_RestoreThread(thread);
  if (fine) return PyArray_Return(r);
  Py_DECREF(made);
  return nullptr;
}

// ---- numpy.nansum, nanmean, nanvar and nanstd: with a zero for each NaN, and
// divided by the count of the others.
enum class Gaps { sum, mean, var, std };

template <class T>
bool without_gaps(const T* v, npy_intp outer, npy_intp n, npy_intp inner, Gaps what, npy_intp ddof, T* out) {
  std::atomic<int> raised{0};
  std::atomic<bool> empty{false};
  const bool alone = threads() < 2 || is_inline();
  const auto finish = [&](T sum, npy_intp count) {
    if (what == Gaps::sum) return sum;
    const npy_intp by = what == Gaps::mean ? count : count - ddof;
    if (by <= 0) return empty = true, T(0);  // numpy warns
    const T found = divided(sum, by);
    return what == Gaps::std ? std::sqrt(found) : found;
  };
  const bool centred = what == Gaps::var || what == Gaps::std;
  // The items lo <= i < hi of a line, as they are summed up.
  const auto plain = [](const T* line) {
    return [=](npy_intp from, npy_intp some, T* to) {
      for (npy_intp i = 0; i < some; ++i) to[i] = line[from + i] == line[from + i] ? line[from + i] : T(0);
    };
  };
  const auto squares = [](const T* line, T mean) {
    return [=](npy_intp from, npy_intp some, T* to) {
      for (npy_intp i = 0; i < some; ++i) {
        const T x = line[from + i], d = x - mean;
        to[i] = x == x ? d * d : T(0);
      }
    };
  };
  const auto count_of = [](const T* line, npy_intp many) {
    npy_intp count = 0;
    for (npy_intp i = 0; i < many; ++i) count += line[i] == line[i];
    return count;
  };
  if (inner == 1 && outer < 4 && n >= 2 * kGrain && !alone) {
    for (npy_intp j = 0; j < outer; ++j) {
      const T* line = v + j * n;
      std::atomic<npy_intp> count{0};
      T sum = T(0) + long_made<T>(n, raised, [&](npy_intp at, npy_intp many) {
        count += count_of(line + at, many);
        return sum_made<T>(at, many, plain(line));
      });
      if (centred) {
        if (count == 0) return false;
        const T mean = divided(sum, count);
        sum = T(0) + long_made<T>(n, raised, [&](npy_intp at, npy_intp many) { return sum_made<T>(at, many, squares(line, mean)); });
      }
      watched(raised, [&] { out[j] = finish(sum, count); });
    }
  } else if (inner == 1) {
    const npy_intp pieces = alone ? 1 : std::min<npy_intp>(outer, evenly(std::clamp<npy_intp>(outer * n / (kGrain / 2), 1, 3 * threads())));
    run(static_cast<int>(pieces), [&](int t) {
      watched(raised, [&] {
        for (npy_intp j = outer * t / pieces; j < outer * (t + 1) / pieces; ++j) {
          const T* line = v + j * n;
          const npy_intp count = count_of(line, n);
          T sum = T(0) + sum_made<T>(0, n, plain(line));
          if (centred && count) sum = T(0) + sum_made<T>(0, n, squares(line, divided(sum, count)));
          out[j] = finish(sum, count);
        }
      });
    });
  } else {
    constexpr npy_intp kColumns = 256;
    const npy_intp blocks = (inner + kColumns - 1) / kColumns, tasks = outer * blocks;
    const npy_intp pieces = alone ? 1 : std::min<npy_intp>(tasks, evenly(std::clamp<npy_intp>(outer * n * inner / (kGrain / 2), 1, 3 * threads())));
    run(static_cast<int>(pieces), [&](int t) {
      watched(raised, [&] {
        for (npy_intp k = tasks * t / pieces; k < tasks * (t + 1) / pieces; ++k) {
          const npy_intp from = k % blocks * kColumns, some = std::min(kColumns, inner - from);
          const T* first = v + k / blocks * n * inner + from;
          T* to = out + k / blocks * inner + from;
          T sum[kColumns] = {}, mean[kColumns], made[kColumns];
          npy_intp count[kColumns] = {};
          for (npy_intp i = 0; i < n; ++i) {
            const T* line = first + i * inner;
            plain(line)(0, some, made);
            for (npy_intp c = 0; c < some; ++c) sum[c] += made[c];
            for (npy_intp c = 0; c < some; ++c) count[c] += line[c] == line[c];
          }
          if (centred) {
            for (npy_intp c = 0; c < some; ++c) mean[c] = count[c] ? divided(sum[c], count[c]) : T(0);
            std::fill_n(sum, some, T(0));
            for (npy_intp i = 0; i < n; ++i) {
              const T* line = first + i * inner;
              for (npy_intp c = 0; c < some; ++c) {
                const T x = line[c], d = x - mean[c];
                sum[c] += x == x ? d * d : T(0);
              }
            }
          }
          for (npy_intp c = 0; c < some; ++c) to[c] = finish(sum[c], count[c]);
        }
      });
    });
  }
  return !empty && !(raised & kFlags) && !any_odd(reinterpret_cast<const char*>(out), outer * inner, sizeof(T) == 4 ? NPY_FLOAT : NPY_DOUBLE, false);
}

PyObject* gaps_of(PyArrayObject* a, PyObject* axis, bool keepdims, Gaps what, npy_intp ddof) {
  const Stripes l(a, axis, keepdims);
  if (!l.fit) return nullptr;
  PyObject* made = PyArray_SimpleNew(l.kept, l.shape.data(), PyArray_TYPE(a));
  if (!made) return nullptr;
  auto* r = reinterpret_cast<PyArrayObject*>(made);
  bool fine;
  Py_BEGIN_ALLOW_THREADS
  fine = PyArray_TYPE(a) == NPY_FLOAT ? without_gaps(static_cast<const float*>(PyArray_DATA(a)), l.outer, l.n, l.inner, what, ddof, static_cast<float*>(PyArray_DATA(r)))
                                      : without_gaps(static_cast<const double*>(PyArray_DATA(a)), l.outer, l.n, l.inner, what, ddof, static_cast<double*>(PyArray_DATA(r)));
  Py_END_ALLOW_THREADS
  if (fine) return PyArray_Return(r);
  Py_DECREF(made);
  return nullptr;
}

// The nan... functions have no method, so they come after the count of those.
enum Which { kSum, kMean, kMax, kMin, kAny, kAll, kStd, kVar, kWhichCount, kNanSum, kNanMean, kNanStd, kNanVar };

// The call `args` of a method, or of a function with the array first.
PyObject* quick(Which which, PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (!PyArray_CheckExact(self) || count > 1) return nullptr;
  auto* a = reinterpret_cast<PyArrayObject*>(self);
  PyObject* axis = count ? args[0] : Py_None;
  bool keepdims = false;
  npy_intp ddof = 0;
  for (Py_ssize_t i = 0; names && i < PyTuple_GET_SIZE(names); ++i) {
    PyObject *name = PyTuple_GET_ITEM(names, i), *value = args[count + i];
    if (!count && PyUnicode_CompareWithASCIIString(name, "axis") == 0) {
      axis = value;
    } else if (PyUnicode_CompareWithASCIIString(name, "keepdims") == 0 && PyBool_Check(value)) {
      keepdims = value == Py_True;
    } else if ((which == kStd || which == kVar || which >= kNanStd) && PyUnicode_CompareWithASCIIString(name, "ddof") == 0 && PyLong_CheckExact(value)) {
      ddof = PyLong_AsSsize_t(value);
      if (ddof == -1 && PyErr_Occurred()) PyErr_Clear();
      if (ddof < 0) return nullptr;
    } else {
      return nullptr;
    }
  }
  const int type = PyArray_TYPE(a);
  switch (which) {
    case kSum: return reduce(g_ufuncs[0], a, axis, Py_None, keepdims);
    case kMean: return mean_of(a, axis, keepdims);
    case kMax: return reduce(g_ufuncs[2], a, axis, Py_None, keepdims);
    case kMin: return reduce(g_ufuncs[3], a, axis, Py_None, keepdims);
    case kAny: return type == NPY_BOOL ? reduce(g_ufuncs[4], a, axis, Py_None, keepdims) : nullptr;
    case kAll: return type == NPY_BOOL ? reduce(g_ufuncs[5], a, axis, Py_None, keepdims) : nullptr;
    case kStd: return variance_of(a, axis, keepdims, ddof, true);
    case kVar: return variance_of(a, axis, keepdims, ddof, false);
    case kNanSum: return gaps_of(a, axis, keepdims, Gaps::sum, 0);
    case kNanMean: return gaps_of(a, axis, keepdims, Gaps::mean, 0);
    case kNanStd: return gaps_of(a, axis, keepdims, Gaps::std, ddof);
    case kNanVar: return gaps_of(a, axis, keepdims, Gaps::var, ddof);
    default: return nullptr;
  }
}

template <int I>
PyObject* method(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);

Method g_methods[kWhichCount] = {{"sum", &method<kSum>}, {"mean", &method<kMean>}, {"max", &method<kMax>}, {"min", &method<kMin>},
                                 {"any", &method<kAny>}, {"all", &method<kAll>},   {"std", &method<kStd>}, {"var", &method<kVar>}};

template <int I>
PyObject* method(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (waiting() && !settle_all()) return nullptr;
  PyObject* made = quick(static_cast<Which>(I), self, args, count, names);
  if (made) ++g_reduced;
  if (made || PyErr_Occurred()) return made;
  return g_methods[I].pass_on(self, args, count, names);
}

template <int I>
PyObject* function(PyObject* const* args, Py_ssize_t count, PyObject* names) {
  return count ? quick(static_cast<Which>(I), args[0], args + 1, count - 1, names) : nullptr;
}

const QuickEntry kEntries[] = {{"sum", &function<kSum>}, {"mean", &function<kMean>}, {"max", &function<kMax>}, {"amax", &function<kMax>}, {"min", &function<kMin>},
                               {"amin", &function<kMin>}, {"any", &function<kAny>}, {"all", &function<kAll>}, {"std", &function<kStd>}, {"var", &function<kVar>},
                               {"nansum", &function<kNanSum>}, {"nanmean", &function<kNanMean>}, {"nanstd", &function<kNanStd>}, {"nanvar", &function<kNanVar>}};

PyMethodDef g_method = {"reduce", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&reduce_method)),
                        METH_FASTCALL | METH_KEYWORDS, nullptr};

void take_reductions() {
  if (g_taken) return;
  const py::object umath = py::module_::import("numpy._core.umath");
  const std::array<std::pair<const char*, Kind>, 6> names{{{"add", Kind::add}, {"multiply", Kind::multiply}, {"maximum", Kind::maximum},
                                                          {"minimum", Kind::minimum}, {"logical_or", Kind::any}, {"logical_and", Kind::all}}};
  if (!g_reduce)
    for (std::size_t i = 0; i < names.size(); ++i) {
      g_ufuncs[i] = py::object(umath.attr(names[i].first)).release().ptr();
      g_kinds[i] = {g_ufuncs[i], names[i].second};
    }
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
  for (Method& m : g_methods) m.take(&PyArray_Type);
  g_taken = true;
}

void give_back_reductions() {
  if (!g_taken) return;
  if (PyDict_SetItemString(PyUFunc_Type.tp_dict, "reduce", g_reduce) < 0) throw py::error_already_set();
  PyType_Modified(&PyUFunc_Type);
  for (Method& m : g_methods) m.give_back(&PyArray_Type);
  g_taken = false;
}

int import_ufuncs() {
  import_umath1(-1);
  return 0;
}

}  // namespace

PyObject* root_of_squares(PyArrayObject* a, PyObject* axis) { return variance_of(a, axis, false, 0, true, true); }

void add_reduce(py::module_& m) {
  if (import_ufuncs() != 0) throw py::error_already_set();
  add_quick(kEntries);
  m.def("take_reductions", &take_reductions);
  m.def("give_back_reductions", &give_back_reductions);
  m.def("reductions", [] { return g_reduced; });
}

}  // namespace turbo
