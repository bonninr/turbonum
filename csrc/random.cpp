// The numbers of numpy's PCG64 generator on all cores.
//
// The generator can jump: the state after k draws follows from a few products.
// So each thread draws from a place of its own, and the numbers are the ones
// that one thread would have drawn. Where a value takes one draw or more,
// depending on what was drawn, a thread does not know where the values before
// its place end. It starts as if one ended just there. Two readings of the same
// draws soon meet, so of what it made only the first few values can be wrong;
// where the values before really ended is known once the thread before is done.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "loop.h"
#include "method.h"
#include "pool.h"
#include "ziggurat.h"

namespace turbo {
namespace {

#if defined(__SIZEOF_INT128__) && (defined(__x86_64__) || defined(_M_X64))
#define TURBO_RANDOM 1

using i64 = std::int64_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
__extension__ typedef unsigned __int128 u128;

constexpr u128 kStep = (static_cast<u128>(0x2360ED051FC65DA4u) << 64) | 0x4385DF649FCCF645u;

struct Pcg {
  u128 state, inc;

  u64 next() {
    state = state * kStep + inc;
    const u64 v = static_cast<u64>(state >> 64) ^ static_cast<u64>(state);
    const int by = static_cast<int>(state >> 122);
    return v >> by | v << (-by & 63);
  }
  double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  Pcg after(u64 draws) const {
    u128 times = 1, plus = 0, t = kStep, p = inc;
    for (; draws; draws >>= 1) {
      if (draws & 1) {
        times *= t;
        plus = plus * t + p;
      }
      p *= t + 1;
      t *= t;
    }
    return {state * times + plus, inc};
  }
};

// One normal number; `at` counts the draws.
inline double normal(Pcg& g, i64& at) {
  using namespace ziggurat;
  for (;;) {
    u64 r = g.next();
    ++at;
    const auto k = static_cast<std::size_t>(r & 0xff);
    r >>= 8;
    const u64 size = r >> 1 & 0x000fffffffffffff;
    double x = static_cast<double>(size) * kWidth[k];
    if (r & 1) x = -x;
    if (size < kInside[k]) [[likely]] return x;
    if (k == 0) {
      for (;;) {
        const double a = -kInverseEnd * std::log1p(-g.unit());
        const double b = -std::log1p(-g.unit());
        at += 2;
        if (b + b > a * a) return (size >> 8 & 1) ? -(kEnd + a) : kEnd + a;
      }
    }
    ++at;
    if ((kHeight[k - 1] - kHeight[k]) * g.unit() + kHeight[k] < std::exp(-0.5 * x * x)) return x;
  }
}

constexpr i64 kDraws = 8192;  // of one piece: the values stay in the second cache
constexpr int kStarts = 64;   // values whose first draw is noted

template <class T>
struct Piece {
  std::unique_ptr<T[]> value{new T[static_cast<std::size_t>(kDraws)]};
  i64 count = 0, end = 0;  // values, and the draw after the last, from the start of the piece
  int noted = 0;
  std::int32_t starts[kStarts];
};

// Values made of one draw or more, n of them. Make(g, at) gives the next one.
template <class T, class Make>
Pcg fill(Pcg from, i64 n, T* out, const Make& make) {
  const auto read = [&](Piece<T>& p, Pcg g, i64 at, i64 most) {
    p.count = 0;
    p.noted = 0;
    while (at < kDraws && p.count < most) {
      if (p.noted < kStarts) p.starts[p.noted++] = static_cast<std::int32_t>(at);
      p.value[static_cast<std::size_t>(p.count++)] = make(g, at);
    }
    p.end = at;
    return g;
  };
  const i64 pieces = std::clamp<i64>(n / kDraws, 1, 2 * threads());
  std::vector<Piece<T>> all(static_cast<std::size_t>(pieces));
  std::vector<Pcg> places(static_cast<std::size_t>(pieces));
  std::vector<i64> skip(static_cast<std::size_t>(pieces)), to(static_cast<std::size_t>(pieces) + 1);
  i64 done = 0, entry = 0;  // draws of the first piece that belong to values already made
  for (;;) {
    const i64 now = std::clamp<i64>((n - done) / kDraws + 1, 1, pieces);
    run(static_cast<int>(now), [&](int t) {
      const auto k = static_cast<std::size_t>(t);
      places[k] = from.after(static_cast<u64>(t * kDraws));
      read(all[k], places[k], 0, kDraws);
    });
    to[0] = done;
    i64 last = -1;
    for (i64 t = 0; t < now; ++t) {
      const auto k = static_cast<std::size_t>(t);
      Piece<T>& p = all[k];
      const auto* met = std::find(p.starts, p.starts + p.noted, static_cast<std::int32_t>(entry));
      if (met == p.starts + p.noted) {
        read(p, places[k].after(static_cast<u64>(entry)), entry, kDraws);
        met = p.starts;
      }
      skip[k] = met - p.starts;
      to[k + 1] = to[k] + p.count - skip[k];
      if (to[k + 1] >= n) {
        last = t;
        break;
      }
      entry = p.end - kDraws;
    }
    const i64 used = last < 0 ? now : last + 1;
    run(static_cast<int>(used), [&](int t) {
      const auto k = static_cast<std::size_t>(t);
      std::copy_n(all[k].value.get() + skip[k], std::min(to[k + 1], n) - to[k], out + to[k]);
    });
    if (last >= 0) {  // where the generator stands after the value that completes it
      const auto k = static_cast<std::size_t>(last);
      const i64 start = all[k].noted ? all[k].starts[static_cast<std::size_t>(std::min<i64>(skip[k], all[k].noted - 1))] : 0;
      i64 at = start;
      Pcg g = places[k].after(static_cast<u64>(start));
      for (i64 i = to[k]; i < n; ++i) make(g, at);
      return g;
    }
    done = to[static_cast<std::size_t>(now)];
    from = from.after(static_cast<u64>(now * kDraws));
  }
}

i64 pieces_of(i64 n) {
  return std::clamp<i64>(n / 16384, 1, 3 * threads());
}

// Whole numbers 0..range from 32 bits each, two to a draw. Those that would
// make some numbers likelier are thrown away: with `limit` 0 none are.
template <class T>
void integers(Pcg& g, bool& has, u32& kept, u32 range, T off, i64 n, T* out) {
  const u64 count = static_cast<u64>(range) + 1;
  const u32 limit = static_cast<u32>((0xffffffffu - range) % static_cast<u32>(count));
  const auto value = [&](u32 half, T& to) {
    const u64 m = half * count;
    to = static_cast<T>(static_cast<u64>(off) + (m >> 32));
    return static_cast<u32>(m) >= limit;
  };
  i64 done = 0;
  while (has && done < n) {
    has = false;
    done += value(kept, out[done]);
  }
  constexpr i64 kPiece = 16384;  // values
  std::vector<i64> found;
  while (done < n) {
    // As if none were thrown away; if one was, the values after it move up.
    const i64 pairs = (n - done) / 2, pieces = std::clamp<i64>(pairs * 2 / kPiece, 1, limit ? 3 * threads() : 4 * threads());
    const i64 some = limit ? std::min(pairs, pieces * kPiece / 2) : pairs;
    if (pairs == 0) {
      const u64 r = g.next();
      kept = static_cast<u32>(r >> 32);
      has = value(static_cast<u32>(r), out[done]);
      done += has ? 1 : value(kept, out[done]);
      continue;
    }
    found.assign(static_cast<std::size_t>(pieces), 0);
    run(static_cast<int>(pieces), [&](int t) {
      const i64 lo = some * t / pieces, hi = some * (t + 1) / pieces;
      Pcg own = g.after(static_cast<u64>(lo));
      T* to = out + done + 2 * lo;
      if (!limit) {
        for (i64 i = lo; i < hi; ++i, to += 2) {
          const u64 r = own.next();
          value(static_cast<u32>(r), to[0]);
          value(static_cast<u32>(r >> 32), to[1]);
        }
      } else {
        T* const begin = to;
        T v;
        for (i64 i = lo; i < hi; ++i) {
          const u64 r = own.next();
          if (value(static_cast<u32>(r), v)) *to++ = v;
          if (value(static_cast<u32>(r >> 32), v)) *to++ = v;
        }
        found[static_cast<std::size_t>(t)] = to - begin;
      }
    });
    i64 end = done;
    for (i64 t = 0; t < pieces; ++t) {
      const i64 lo = some * t / pieces, hi = some * (t + 1) / pieces, made = limit ? found[static_cast<std::size_t>(t)] : 2 * (hi - lo);
      const T* from = out + done + 2 * lo;
      if (from != out + end) std::memmove(out + end, from, static_cast<std::size_t>(made) * sizeof(T));
      end += made;
    }
    done = end;
    g = g.after(static_cast<u64>(some - 1));
    kept = static_cast<u32>(g.next() >> 32);  // numpy keeps the half that it used last
  }
}

#endif

py::array empty(const std::vector<npy_intp>& shape, int type) {
  PyObject* made = PyArray_SimpleNew(static_cast<int>(shape.size()), shape.data(), type);
  if (!made) throw py::error_already_set();
  return py::reinterpret_steal<py::array>(made);
}

// What: 0 low + range * unit, 1 low + range * normal, 2 and 3 whole numbers of
// 64 and 32 bits, low up to low + range. Gives the values and the state after them.
py::object draw(int what, u64 high, u64 low, u64 inc_high, u64 inc_low, bool has, u32 kept, const std::vector<npy_intp>& shape, py::object lowest, py::object range) {
#ifdef TURBO_RANDOM
  npy_intp n = 1;
  for (npy_intp k : shape) n *= k;
  Pcg g{static_cast<u128>(high) << 64 | low, static_cast<u128>(inc_high) << 64 | inc_low};
  py::array out = empty(shape, what < 2 ? NPY_DOUBLE : what == 2 ? NPY_INT64 : NPY_INT32);
  void* to = PyArray_DATA(reinterpret_cast<PyArrayObject*>(out.ptr()));
  const double a = what < 2 ? lowest.cast<double>() : 0, b = what < 2 ? range.cast<double>() : 0;
  const i64 off = what < 2 ? 0 : lowest.cast<i64>();
  const u32 most = what < 2 ? 0 : range.cast<u32>();
  {
    const py::gil_scoped_release free;
    if (what == 0) {
      const i64 pieces = pieces_of(n);
      run(static_cast<int>(pieces), [&](int t) {
        const i64 lo = n * t / pieces, hi = n * (t + 1) / pieces;
        Pcg own = g.after(static_cast<u64>(lo));
        auto* v = static_cast<double*>(to);
        for (i64 i = lo; i < hi; ++i) v[i] = own.unit();
        if (a != 0 || b != 1 || std::signbit(a))
          for (i64 i = lo; i < hi; ++i) v[i] = a + b * v[i];
      });
      g = g.after(static_cast<u64>(n));
    } else if (what == 1) {
      if (a == 0 && b == 1 && std::signbit(a)) g = fill(g, n, static_cast<double*>(to), [](Pcg& p, i64& at) { return normal(p, at); });
      else g = fill(g, n, static_cast<double*>(to), [a, b](Pcg& p, i64& at) { return a + b * normal(p, at); });
    } else if (what == 2) {
      integers<i64>(g, has, kept, most, off, n, static_cast<i64*>(to));
    } else {
      integers<std::int32_t>(g, has, kept, most, static_cast<std::int32_t>(off), n, static_cast<std::int32_t*>(to));
    }
  }
  return py::make_tuple(out, static_cast<u64>(g.state >> 64), static_cast<u64>(g.state), has, kept);
#else
  (void)what, (void)high, (void)low, (void)inc_high, (void)inc_low, (void)has, (void)kept, (void)shape, (void)lowest, (void)range;
  return py::none();
#endif
}

// ---- methods of numpy.random.Generator ----

constexpr npy_intp kLeast = 1 << 14;

// Large sizes go to a function in Python, which gives None for what is not ours.
struct Drawn {
  Method method;
  int size_at;  // place of the argument `size`
  PyObject* fast = nullptr;
};

bool many(PyObject* size) {
  npy_intp n = 1;
  if (PyLong_CheckExact(size)) {
    n = PyLong_AsSsize_t(size);
  } else if (PyTuple_CheckExact(size)) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(size); ++i) {
      PyObject* o = PyTuple_GET_ITEM(size, i);
      const npy_intp k = PyLong_CheckExact(o) ? PyLong_AsSsize_t(o) : -1;
      if (k <= 0 || k > (npy_intp{1} << 40) / n) return PyErr_Clear(), false;
      n *= k;
    }
  } else {
    return false;
  }
  if (PyErr_Occurred()) PyErr_Clear();
  return n >= kLeast && n <= npy_intp{1} << 40;
}

template <int I>
PyObject* drawn(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);

Drawn g_drawn[] = {{{"random", &drawn<0>}, 0}, {{"uniform", &drawn<1>}, 2}, {{"standard_normal", &drawn<2>}, 0}, {{"normal", &drawn<3>}, 2}, {{"integers", &drawn<4>}, 2}};

template <int I>
PyObject* drawn(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  const Drawn& d = g_drawn[I];
  PyObject* size = count > d.size_at ? args[d.size_at] : nullptr;
  const Py_ssize_t named = names ? PyTuple_GET_SIZE(names) : 0;
  for (Py_ssize_t i = 0; !size && i < named; ++i)
    if (PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, i), "size") == 0) size = args[count + i];
  if (size && count + named <= 8 && threads() > 1 && !is_inline() && many(size)) {
    PyObject* all[9] = {self};
    std::copy(args, args + count + named, all + 1);
    PyObject* found = PyObject_Vectorcall(d.fast, all, static_cast<std::size_t>(count) + 1, names);
    if (found && found != Py_None) return found;
    if (!found) PyErr_Clear();  // numpy reports it
    Py_XDECREF(found);
  }
  return d.method.pass_on(self, args, count, names);
}

}  // namespace

void add_random(py::module_& m) {
  m.def("draw", &draw);
  m.def("take_generator", [](const py::type& generator, const py::dict& fast) {
#ifdef TURBO_RANDOM
    for (Drawn& d : g_drawn) {
      Py_XSETREF(d.fast, Py_NewRef(py::object(fast[d.method.name]).ptr()));
      d.method.take(reinterpret_cast<PyTypeObject*>(generator.ptr()));
    }
#else
    (void)generator, (void)fast;
#endif
  });
  m.def("give_back_generator", [](const py::type& generator) {
    for (Drawn& d : g_drawn) d.method.give_back(reinterpret_cast<PyTypeObject*>(generator.ptr()));
  });
}

}  // namespace turbo
