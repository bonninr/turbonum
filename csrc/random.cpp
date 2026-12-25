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
#include <type_traits>
#include <utility>
#include <vector>

#include "loop.h"
#include "method.h"
#include "parallel.h"
#include "pool.h"
#include "stream.h"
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
  T* value = nullptr;  // room for kDraws
  i64 count = 0, end = 0;  // values, and the draw after the last, from the start of the piece
  int noted = 0;
  std::int32_t starts[kStarts];
};

// One exponential number.
inline double exponential(Pcg& g, i64& at) {
  using namespace ziggurat;
  for (;;) {
    u64 r = g.next() >> 3;
    ++at;
    const auto k = static_cast<std::size_t>(r & 0xff);
    r >>= 8;
    const double x = static_cast<double>(r) * kExpWidth[k];
    if (r < kExpInside[k]) [[likely]] return x;
    ++at;
    if (k == 0) return kExpEnd - std::log1p(-g.unit());
    if ((kExpHeight[k - 1] - kExpHeight[k]) * g.unit() + kExpHeight[k] < std::exp(-x)) return x;
  }
}

// Values made of one draw or more, n of them. Make(g, at) gives the next one.
template <class T, class Make>
Pcg fill(Pcg from, i64 n, T* out, const Make& make) {
  const auto read = [&](Piece<T>& p, Pcg g, i64 at, i64 most) {
    p.count = 0;
    p.noted = 0;
    while (at < kDraws && p.count < most) {
      if (p.noted < kStarts) p.starts[p.noted++] = static_cast<std::int32_t>(at);
      p.value[p.count++] = make(g, at);
    }
    p.end = at;
    return g;
  };
  const i64 pieces = std::clamp<i64>(n / kDraws, 1, 2 * threads());
  std::vector<Piece<T>> all(static_cast<std::size_t>(pieces));
  const auto values = room<T>(pieces * kDraws);
  for (i64 t = 0; t < pieces; ++t) all[static_cast<std::size_t>(t)].value = values.get() + t * kDraws;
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
      copy_bytes(out + to[k], all[k].value + skip[k], static_cast<std::size_t>(std::min(to[k + 1], n) - to[k]) * sizeof(*out));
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

#ifdef TURBO_RANDOM

// ---- the older generator, behind numpy.random.rand and the like ----
//
// The Mersenne twister makes 624 words at a time from the 624 before. That is
// quick, and one thread does it for the next stretch while the others make
// values of the last one.

constexpr i64 kWords = 624;

struct Twister {
  std::vector<u32> key;  // 624 words
  i64 pos;
  bool has;
  double kept;
};

void next_words(const u32* from, u32* to) {
  constexpr i64 kApart = 397;
  const auto mix = [](u32 a, u32 b) {
    const u32 y = (a & 0x80000000u) | (b & 0x7fffffffu);
    return y >> 1 ^ (-(y & 1) & 0x9908b0dfu);
  };
#pragma GCC ivdep
  for (i64 i = 0; i < kWords - kApart; ++i) to[i] = from[i + kApart] ^ mix(from[i], from[i + 1]);
#pragma GCC ivdep
  for (i64 i = kWords - kApart; i < kWords - 1; ++i) to[i] = to[i + kApart - kWords] ^ mix(from[i], from[i + 1]);
  to[kWords - 1] = to[kApart - 1] ^ mix(from[kWords - 1], to[0]);
}

inline void temper(const u32* from, i64 n, u32* to) {
  for (i64 i = 0; i < n; ++i) {
    u32 y = from[i];
    y ^= y >> 11;
    y ^= y << 7 & 0x9d2c5680u;
    y ^= y << 15 & 0xefc60000u;
    to[i] = y ^ y >> 18;
  }
}

inline double unit_of(u32 a, u32 b) { return (static_cast<double>(a >> 5) * 67108864.0 + static_cast<double>(b >> 6)) / 9007199254740992.0; }

// n values, each group of them from `kUnit` words, or none if the words do not
// suit. read(words, units, to, most) makes up to `most` values of tempered
// words and gives {values, units read}. `each`: values to expect of a unit.
template <int kUnit, int kGroup, class T, class Read>
void twist(Twister& g, i64 n, T* out, double each, const Read& read) {
  constexpr i64 kFront = 8, kBlock = 1024 / kUnit;  // units tempered at a time
  const i64 most_blocks = 16 * std::max(threads(), 2);
  struct Stretch {
    std::vector<u32> raw;
    i64 blocks = 0, start = 0;  // the first word not used yet
    u32* words() { return raw.data() + kFront; }
  } now, next;
  const auto want = [&](i64 values) {
    return std::clamp<i64>(static_cast<i64>(static_cast<double>(values) / each * 1.01 * kUnit) / kWords + 2, 1, most_blocks);
  };
  const auto make = [&](Stretch& s, const u32* before, i64 blocks) {
    s.raw.resize(static_cast<std::size_t>(kFront + blocks * kWords));
    for (i64 b = 0; b < blocks; ++b, before = s.words() + (b - 1) * kWords) next_words(before, s.words() + b * kWords);
    s.blocks = blocks;
  };
  now.raw.resize(static_cast<std::size_t>(kFront + kWords));
  std::copy(g.key.begin(), g.key.end(), now.words());
  now.blocks = 1;
  now.start = g.pos;
  struct Part {
    std::vector<T> value;
    i64 count = 0;
  };
  std::vector<Part> parts;
  const auto convert = [&](const u32* words, i64 units, T* to, i64 most, i64& used) {
    u32 w[kBlock * kUnit];
    i64 made = 0;
    for (used = 0; used < units && made < most;) {
      const i64 some = std::min(kBlock, units - used);
      temper(words + used * kUnit, some * kUnit, w);
      const auto [values, read_units] = read(w, some, to + made, most - made);
      made += values;
      used += read_units;
    }
    return made;
  };
  for (i64 done = 0;;) {
    const i64 units = (now.blocks * kWords - now.start) / kUnit;
    const i64 left = n - done - static_cast<i64>(static_cast<double>(units) * each * 0.98);
    const i64 pieces = std::clamp<i64>(units * kUnit / 8192, 1, 2 * threads());
    parts.resize(std::max(parts.size(), static_cast<std::size_t>(pieces)));
    const u32* last = now.words() + (now.blocks - 1) * kWords;
    next.blocks = 0;
    run(static_cast<int>(pieces) + (left > 0), [&](int t) {
      if (left > 0 && t-- == 0) return make(next, last, want(left));
      Part& p = parts[static_cast<std::size_t>(t)];
      const i64 lo = units * t / pieces, hi = units * (t + 1) / pieces;
      if (p.value.size() < static_cast<std::size_t>((hi - lo) * kGroup)) p.value.resize(static_cast<std::size_t>((hi - lo) * kGroup));
      i64 used;
      p.count = convert(now.words() + now.start + lo * kUnit, hi - lo, p.value.data(), (hi - lo) * kGroup, used);
    });
    std::vector<i64> to(static_cast<std::size_t>(pieces) + 1, done);
    i64 end = 0;
    for (; end < pieces && to[static_cast<std::size_t>(end)] < n; ++end) to[static_cast<std::size_t>(end) + 1] = to[static_cast<std::size_t>(end)] + parts[static_cast<std::size_t>(end)].count;
    run(static_cast<int>(end), [&](int t) {
      const auto k = static_cast<std::size_t>(t);
      copy_bytes(out + to[k], parts[k].value.data(), static_cast<std::size_t>(std::min(to[k + 1], n) - to[k]) * sizeof(T));
    });
    done = to[static_cast<std::size_t>(end)];
    if (done >= n) {
      // Where the generator stands after the value that completes it.
      const i64 t = end - 1, lo = units * t / pieces, hi = units * (t + 1) / pieces, need = n - to[static_cast<std::size_t>(t)];
      Part& p = parts[static_cast<std::size_t>(t)];
      i64 used;
      const i64 made = convert(now.words() + now.start + lo * kUnit, hi - lo, p.value.data(), need, used);
      if constexpr (kGroup == 2) {
        g.has = made > need;
        g.kept = g.has ? static_cast<double>(p.value[static_cast<std::size_t>(need)]) : 0.0;
      }
      const i64 stop = now.start + (lo + used) * kUnit, block = (stop - 1) / kWords;
      std::copy_n(now.words() + block * kWords, kWords, g.key.begin());
      g.pos = stop - block * kWords;
      return;
    }
    if (!next.blocks) make(next, last, want(n - done));
    // Words that are too few for a value go before the next ones.
    const i64 rest = now.blocks * kWords - now.start - units * kUnit;
    std::copy_n(now.words() + now.blocks * kWords - rest, rest, next.words() - rest);
    next.start = -rest;
    std::swap(now, next);
  }
}

#endif

py::array empty(const std::vector<npy_intp>& shape, int type) {
  PyObject* made = PyArray_SimpleNew(static_cast<int>(shape.size()), shape.data(), type);
  if (!made) throw py::error_already_set();
  return py::reinterpret_steal<py::array>(made);
}

// What: 0 low + range * unit, 1 low + range * normal, 2 and 3 whole numbers of
// 64 and 32 bits, low up to low + range, 4 range * exponential. Gives the values and the state after them.
py::object draw(int what, u64 high, u64 low, u64 inc_high, u64 inc_low, bool has, u32 kept, const std::vector<npy_intp>& shape, py::object lowest, py::object range) {
#ifdef TURBO_RANDOM
  npy_intp n = 1;
  for (npy_intp k : shape) n *= k;
  Pcg g{static_cast<u128>(high) << 64 | low, static_cast<u128>(inc_high) << 64 | inc_low};
  const bool real = what < 2 || what == 4;
  py::array out = empty(shape, real ? NPY_DOUBLE : what == 2 ? NPY_INT64 : NPY_INT32);
  void* to = PyArray_DATA(reinterpret_cast<PyArrayObject*>(out.ptr()));
  const double a = real ? lowest.cast<double>() : 0, b = real ? range.cast<double>() : 0;
  const i64 off = real ? 0 : lowest.cast<i64>();
  const u32 most = real ? 0 : range.cast<u32>();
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
    } else if (what == 4) {
      g = fill(g, n, static_cast<double*>(to), [b](Pcg& p, i64& at) { return b * exponential(p, at); });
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

// The same for the older generator; there, whole numbers are drawn until one
// under a mask of ones is not above the range.
py::object draw_old(int what, const py::array_t<u32, py::array::c_style>& key, i64 pos, bool has, double kept, const std::vector<npy_intp>& shape, py::object lowest, py::object range) {
#ifdef TURBO_RANDOM
  if (key.size() != kWords || pos < 0 || pos > kWords) return py::none();
  Twister g{std::vector<u32>(key.data(), key.data() + kWords), pos, has, kept};
  npy_intp n = 1;
  for (npy_intp k : shape) n *= k;
  const bool real = what < 2 || what == 4;
  py::array out = empty(shape, real ? NPY_DOUBLE : what == 2 ? NPY_INT64 : NPY_INT32);
  void* to = PyArray_DATA(reinterpret_cast<PyArrayObject*>(out.ptr()));
  const double a = real ? lowest.cast<double>() : 0, b = real ? range.cast<double>() : 0;
  const i64 off = real ? 0 : lowest.cast<i64>();
  const u32 most = real ? 0 : range.cast<u32>();
  using Read = std::pair<i64, i64>;
  {
    const py::gil_scoped_release free;
    if (what == 0) {
      const bool plain = a == 0 && b == 1 && std::signbit(a);
      twist<2, 1>(g, n, static_cast<double*>(to), 1.0, [&](const u32* w, i64 units, double* o, i64 limit) {
        const i64 some = std::min(units, limit);
        for (i64 i = 0; i < some; ++i) o[i] = unit_of(w[2 * i], w[2 * i + 1]);
        if (!plain)
          for (i64 i = 0; i < some; ++i) o[i] = a + b * o[i];
        return Read{some, some};
      });
    } else if (what == 1) {
      const bool plain = a == 0 && b == 1 && std::signbit(a);
      const auto turned = [&](double v) { return plain ? v : a + b * v; };
      auto* o = static_cast<double*>(to);
      i64 left = n;
      if (g.has && left) {
        *o++ = turned(g.kept);
        g.has = false;
        g.kept = 0;
        --left;
      }
      if (left)
        twist<4, 2>(g, left, o, 2 * 0.78539816339744831, [&](const u32* w, i64 units, double* v, i64 limit) {
          i64 made = 0, i = 0;
          for (; i < units && made < limit; ++i) {
            const double x = 2.0 * unit_of(w[4 * i], w[4 * i + 1]) - 1.0, y = 2.0 * unit_of(w[4 * i + 2], w[4 * i + 3]) - 1.0;
            const double r = x * x + y * y;
            if (r >= 1.0 || r == 0.0) continue;
            const double f = std::sqrt(-2.0 * std::log(r) / r);
            v[made] = turned(f * y);
            v[made + 1] = made + 1 == limit ? f * x : turned(f * x);  // kept for the next call as it is
            made += 2;
          }
          return Read{made, i};
        });
    } else if (what == 4) {
      twist<2, 1>(g, n, static_cast<double*>(to), 1.0, [&](const u32* w, i64 units, double* o, i64 limit) {
        const i64 some = std::min(units, limit);
        for (i64 i = 0; i < some; ++i) o[i] = b * -std::log(1.0 - unit_of(w[2 * i], w[2 * i + 1]));
        return Read{some, some};
      });
    } else {
      u32 mask = most;
      for (int s = 1; s < 32; s *= 2) mask |= mask >> s;
      const auto whole = [&](auto* o) {
        using T = std::remove_reference_t<decltype(*o)>;
        twist<1, 1>(g, n, o, (static_cast<double>(most) + 1) / (static_cast<double>(mask) + 1), [&](const u32* w, i64 units, T* v, i64 limit) {
          i64 made = 0, i = 0;
          if (limit >= units) {
            for (; i < units; ++i) {
              const u32 x = w[i] & mask;
              v[made] = static_cast<T>(off + static_cast<i64>(x));
              made += x <= most;
            }
          } else {
            for (; i < units && made < limit; ++i)
              if ((w[i] & mask) <= most) v[made++] = static_cast<T>(off + static_cast<i64>(w[i] & mask));
          }
          return Read{made, i};
        });
      };
      if (what == 2) whole(static_cast<i64*>(to));
      else whole(static_cast<std::int32_t*>(to));
    }
  }
  py::array_t<u32> after(kWords);
  std::copy(g.key.begin(), g.key.end(), after.mutable_data());
  return py::make_tuple(out, after, g.pos, g.has, g.kept);
#else
  (void)what, (void)key, (void)pos, (void)has, (void)kept, (void)shape, (void)lowest, (void)range;
  return py::none();
#endif
}

// ---- methods of numpy.random.Generator and RandomState ----

constexpr npy_intp kLeast = 1 << 14;

// Large sizes go to a function in Python, which gives None for what is not ours.
struct Drawn {
  Method method;
  int size_at;  // place of the argument `size`; -1: all arguments are sizes of axes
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

Drawn g_drawn[] = {{{"random", &drawn<0>}, 0}, {{"uniform", &drawn<1>}, 2}, {{"standard_normal", &drawn<2>}, 0}, {{"normal", &drawn<3>}, 2}, {{"integers", &drawn<4>}, 2},
                   {{"exponential", &drawn<5>}, 1}, {{"standard_exponential", &drawn<6>}, 0}};

template <int I>
PyObject* drawn_old(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names);

Drawn g_old[] = {{{"random_sample", &drawn_old<0>}, 0}, {{"rand", &drawn_old<1>}, -1}, {{"uniform", &drawn_old<2>}, 2}, {{"standard_normal", &drawn_old<3>}, 0},
                 {{"randn", &drawn_old<4>}, -1}, {{"normal", &drawn_old<5>}, 2}, {{"randint", &drawn_old<6>}, 2},
                 {{"exponential", &drawn_old<7>}, 1}, {{"standard_exponential", &drawn_old<8>}, 0}};

PyObject* draw_or_pass_on(const Drawn& d, PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (d.size_at < 0) {
    npy_intp n = count && count < 8 && !names ? 1 : 0;
    for (Py_ssize_t i = 0; i < count && n; ++i) {
      const npy_intp k = PyLong_CheckExact(args[i]) ? PyLong_AsSsize_t(args[i]) : 0;
      if (k == -1) PyErr_Clear();
      n = k > 0 && k <= (npy_intp{1} << 40) / n ? n * k : 0;
    }
    if (n >= kLeast && threads() > 1 && !is_inline()) {
      PyObject* all[9] = {self};
      std::copy(args, args + count, all + 1);
      PyObject* found = PyObject_Vectorcall(d.fast, all, static_cast<std::size_t>(count) + 1, nullptr);
      if (found && found != Py_None) return found;
      if (!found) PyErr_Clear();
      Py_XDECREF(found);
    }
    return d.method.pass_on(self, args, count, names);
  }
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

// ---- a few numbers, from the functions that every bit generator offers

struct Bits {  // numpy's bitgen_t
  void* state;
  std::uint64_t (*next_uint64)(void*);
  std::uint32_t (*next_uint32)(void*);
  double (*next_double)(void*);
  std::uint64_t (*next_raw)(void*);
};

struct Source {
  PyObject* generator = nullptr;  // its bit generator; holds a reference
  Bits* bits = nullptr;
  PyObject *acquire = nullptr, *release = nullptr;
} g_source;

void forget_source() {
  Py_CLEAR(g_source.generator);
  Py_CLEAR(g_source.acquire);
  Py_CLEAR(g_source.release);
}

// The source of a numpy.random.Generator, or nullptr.
Bits* source_of(PyObject* self) {
  static PyObject* const kName = PyUnicode_InternFromString("bit_generator");
  PyObject* g = PyObject_GetAttr(self, kName);
  if (!g) return PyErr_Clear(), nullptr;
  if (g != g_source.generator) {
    forget_source();
    PyObject *capsule = PyObject_GetAttrString(g, "capsule"), *lock = PyObject_GetAttrString(g, "lock");
    void* p = capsule && PyCapsule_CheckExact(capsule) ? PyCapsule_GetPointer(capsule, "BitGenerator") : nullptr;
    if (p && lock) {
      g_source.acquire = PyObject_GetAttrString(lock, "acquire");
      g_source.release = PyObject_GetAttrString(lock, "release");
      if (g_source.acquire && g_source.release) {
        g_source.bits = static_cast<Bits*>(p);
        g_source.generator = Py_NewRef(g);
      }
    }
    PyErr_Clear();
    Py_XDECREF(capsule);
    Py_XDECREF(lock);
  }
  Py_DECREF(g);
  return g == g_source.generator ? g_source.bits : nullptr;
}

// Runs `job` with the lock of the source; false if somebody else has it.
template <class Job>
bool with_source(const Job& job) {
  PyObject* const release = Py_NewRef(g_source.release);
  PyObject* got = PyObject_CallOneArg(g_source.acquire, Py_False);  // does not wait
  const bool mine = got == Py_True;
  if (!got) PyErr_Clear();
  Py_XDECREF(got);
  if (mine) {
    job();
    PyObject* done = PyObject_CallNoArgs(release);
    if (!done) PyErr_Clear();
    Py_XDECREF(done);
  }
  Py_DECREF(release);
  return mine;
}

constexpr npy_intp kFew = 4096;

// The shape in an argument `size`; -1: none, -2: numpy's to read.
npy_intp few(PyObject* size, npy_intp* shape, int& ndim) {
  if (!size || size == Py_None) return -1;
  const auto one = [](PyObject* o) {
    const npy_intp k = PyLong_CheckExact(o) ? PyLong_AsSsize_t(o) : -2;
    if (k == -1 && PyErr_Occurred()) PyErr_Clear();
    return k < 0 || k > kFew ? npy_intp{-2} : k;
  };
  if (!PyTuple_CheckExact(size)) {
    ndim = 1;
    return shape[0] = one(size);
  }
  ndim = static_cast<int>(PyTuple_GET_SIZE(size));
  if (ndim < 1 || ndim > 4) return -2;
  npy_intp n = 1;
  for (int i = 0; i < ndim; ++i) {
    shape[i] = one(PyTuple_GET_ITEM(size, i));
    if (shape[i] < 0 || (n *= shape[i]) > kFew) return -2;
  }
  return n;
}

// generator.random(size) and generator.integers(low, high, size), step by step
// as numpy draws them. nullptr without an error for all else.
PyObject* a_few(int which, PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  if (which != 0 && which != 4) return nullptr;
  PyObject* size = nullptr;
  for (Py_ssize_t i = 0; names && i < PyTuple_GET_SIZE(names); ++i) {
    if (size || PyUnicode_CompareWithASCIIString(PyTuple_GET_ITEM(names, i), "size") != 0) return nullptr;
    size = args[count + i];
  }
  npy_intp shape[4];
  int ndim = 0;
  if (which == 0) {
    if (count > 1 || (count && size)) return nullptr;
    if (count) size = args[0];
    const npy_intp n = few(size, shape, ndim);
    if (n == -2) return nullptr;
    Bits* bits = source_of(self);
    if (!bits) return nullptr;
    if (n == -1) {
      double v = 0;
      return with_source([&] { v = bits->next_double(bits->state); }) ? PyFloat_FromDouble(v) : nullptr;
    }
    PyObject* made = PyArray_SimpleNew(ndim, shape, NPY_DOUBLE);
    if (!made) return nullptr;
    auto* out = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
    if (with_source([&] { for (npy_intp i = 0; i < n; ++i) out[i] = bits->next_double(bits->state); })) return made;
    Py_DECREF(made);
    return nullptr;
  }
  if (count < 1 || count > 3 || (count == 3 && size)) return nullptr;
  if (count == 3) size = args[2];
  long long low = 0, high = 0;
  int over = 0, over_too = 0;
  const bool two = count > 1 && args[1] != Py_None;
  if (!PyLong_CheckExact(args[0]) || (two && !PyLong_CheckExact(args[1]))) return nullptr;
  high = PyLong_AsLongLongAndOverflow(args[two ? 1 : 0], &over);
  if (two) low = PyLong_AsLongLongAndOverflow(args[0], &over_too);
  if (over || over_too || std::llabs(low) > 1LL << 60 || std::llabs(high) > 1LL << 60 || high - low < 1 || high - low > 0xFFFFFFFFLL) return nullptr;
  const npy_intp n = few(size, shape, ndim);
  if (n == -2) return nullptr;
  Bits* bits = source_of(self);
  if (!bits) return nullptr;
  const auto range = static_cast<u32>(high - low - 1);  // the largest number above `low`
  npy_int64 single = 0;
  npy_int64* out = &single;
  PyObject* made = nullptr;
  if (n >= 0) {
    made = PyArray_SimpleNew(ndim, shape, NPY_INT64);
    if (!made) return nullptr;
    out = static_cast<npy_int64*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
  }
  const bool drawn = with_source([&] {
    const u32 many = range + 1;
    for (npy_intp i = 0; i < std::max<npy_intp>(n, n == -1); ++i) {
      if (range == 0) {
        out[i] = low;
        continue;
      }
      u64 m = static_cast<u64>(bits->next_uint32(bits->state)) * many;
      if (static_cast<u32>(m) < many) {
        const u32 least = (0xFFFFFFFFu - range) % many;
        while (static_cast<u32>(m) < least) m = static_cast<u64>(bits->next_uint32(bits->state)) * many;
      }
      out[i] = low + static_cast<npy_int64>(m >> 32);
    }
  });
  if (!drawn) return Py_XDECREF(made), nullptr;
  if (made) return made;
  PyArray_Descr* d = PyArray_DescrFromType(NPY_INT64);
  made = PyArray_Scalar(&single, d, nullptr);
  Py_DECREF(d);
  return made;
}

template <int I>
PyObject* drawn(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  PyObject* made = a_few(I, self, args, count, names);
  if (made || PyErr_Occurred()) return made;
  return draw_or_pass_on(g_drawn[I], self, args, count, names);
}
template <int I>
PyObject* drawn_old(PyObject* self, PyObject* const* args, Py_ssize_t count, PyObject* names) {
  return draw_or_pass_on(g_old[I], self, args, count, names);
}

template <std::size_t N>
void take_all(Drawn (&all)[N], const py::type& type, const py::dict& fast) {
#ifdef TURBO_RANDOM
  for (Drawn& d : all) {
    Py_XSETREF(d.fast, Py_NewRef(py::object(fast[d.method.name]).ptr()));
    d.method.take(reinterpret_cast<PyTypeObject*>(type.ptr()));
  }
#else
  (void)all, (void)type, (void)fast;
#endif
}

}  // namespace

void add_random(py::module_& m) {
  m.def("draw", &draw);
  m.def("draw_old", &draw_old);
  m.def("take_generators", [](const py::type& generator, const py::dict& fast, const py::type& old, const py::dict& fast_old) {
    take_all(g_drawn, generator, fast);
    take_all(g_old, old, fast_old);
  });
  m.def("give_back_generators", [](const py::type& generator, const py::type& old) {
    forget_source();
    for (Drawn& d : g_drawn) d.method.give_back(reinterpret_cast<PyTypeObject*>(generator.ptr()));
    for (Drawn& d : g_old) d.method.give_back(reinterpret_cast<PyTypeObject*>(old.ptr()));
  });
}

}  // namespace turbo
