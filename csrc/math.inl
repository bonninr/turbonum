// Included by math_*.cpp, which define for vectors V of kLanes doubles:
//   fma(a, b, c) = a * b + c, fnma(a, b, c) = c - a * b, rounded once,
//   divided(a, b), whole(x) = x without its fraction, bits(M) = the signs, one bit for each number,
//   guess(a, b) = a / b to 10 bits or more,
//   rest(a, b, c) = c - a * b where a double holds it: c a number of [0, 2^500), a whole and at most
//   c / b, but for its rounding.
// Without FMA (TURBO_MATH_NO_FMA) there are only divided, whole, bits and rest, and what needs no more.
#include "math.h"
#ifndef TURBO_MATH_NO_FMA
#include "math_tables.h"
#endif

namespace turbo {
namespace TURBO_MATH {
namespace {

using i64 = std::int64_t;
using u64 = std::uint64_t;

INLINE V all(double x) { return x - V{}; }
INLINE V load(const double* p) {
  V x;
  __builtin_memcpy(&x, p, sizeof x);
  return x;
}
INLINE void store(double* p, V x) { __builtin_memcpy(p, &x, sizeof x); }
// Numbers are compared as integers where one may be NaN: that raises no flag.
// Those below zero come before all others then, NaN after them.
INLINE M below(V x, double limit) { return (M)x < (M)all(limit); }
INLINE V size(V x) { return (V)((M)x & INT64_MAX); }
INLINE V signed_as(V x, V sign) { return (V)(((M)x & INT64_MAX) | ((M)sign & INT64_MIN)); }

#ifndef TURBO_MATH_NO_FMA
// The rows of a table with four or two numbers each, turned round.
struct Four {
  V a, b, c, d;
};
struct Two {
  V a, b;
};
template <class Row>
INLINE void pick(const Row* table, M at, Four& out) {
  i64 i[kLanes];
  __builtin_memcpy(i, &at, sizeof i);
  const V p = load(table[i[0]]), q = load(table[i[1]]), r = load(table[i[2]]), s = load(table[i[3]]);
  const V pq = __builtin_shufflevector(p, q, 0, 4, 2, 6), rs = __builtin_shufflevector(r, s, 0, 4, 2, 6);
  const V pq1 = __builtin_shufflevector(p, q, 1, 5, 3, 7), rs1 = __builtin_shufflevector(r, s, 1, 5, 3, 7);
  out.a = __builtin_shufflevector(pq, rs, 0, 1, 4, 5);
  out.c = __builtin_shufflevector(pq, rs, 2, 3, 6, 7);
  out.b = __builtin_shufflevector(pq1, rs1, 0, 1, 4, 5);
  out.d = __builtin_shufflevector(pq1, rs1, 2, 3, 6, 7);
}
INLINE void pick(const double (*table)[2], M at, Two& out) {
  typedef double H __attribute__((vector_size(16)));
  i64 i[kLanes];
  __builtin_memcpy(i, &at, sizeof i);
  H h[4];
  for (int l = 0; l < 4; ++l) __builtin_memcpy(&h[l], table[i[l]], sizeof(H));
  const V p = __builtin_shufflevector(h[0], h[2], 0, 1, 2, 3), q = __builtin_shufflevector(h[1], h[3], 0, 1, 2, 3);
  out.a = __builtin_shufflevector(p, q, 0, 4, 2, 6);
  out.b = __builtin_shufflevector(p, q, 1, 5, 3, 7);
}

constexpr double kShift = 0x1.8p52;  // added to a number, leaves it whole in the lowest bits

// high + low, rounded. `doubt`: where an error of `margin` units in the last
// place, theirs and ours together, could round it to a neighbour.
INLINE V joined(V high, V low, double margin, M& doubt) {
  const V y = high + low, error = low - (y - high);
  doubt = ~(M)(fma(error, all(0.5 / (0.5 - margin)), y) == y);
  // Below a power of two the units are half as large.
  doubt |= (M)((M)y << 12 == 0) & (M)(error * y < 0);
  return y;
}

// e^(high + low) for |high| < 710, as a sum to be joined, less a factor 2^power.
struct Power {
  V high, low;
  M power;
};
INLINE Power exp_parts(V x, V x_low) {
  const V k = fma(x, all(0x1.71547652b82fep+6), all(kShift)), n = k - kShift;
  const V first = fnma(n, all(kLn2Over64[0]), x);  // exact
  const V r = first + fnma(n, all(kLn2Over64[1]), x_low), r2 = r * r;
  // r^2 / 2! + ... + r^6 / 6!
  const V p01 = fma(r, all(1.0 / 6), all(0.5)), p23 = fma(r, all(1.0 / 120), all(1.0 / 24));
  const V p = r2 * fma(r2, fma(r2, all(1.0 / 720), p23), p01);
  Two t;
  pick(kExp, (M)k & 63, t);
  const V tr = t.a * r, tr_low = fma(t.a, r, -tr), sum = t.a + tr, sum_low = tr - (sum - t.a);
  return {sum, fma(t.a, p, fma(t.b, r, t.b)) + (sum_low + tr_low), (M)k >> 6};
}

struct Exp {
  static constexpr int kArgs = 1;
  static INLINE V run(V x, V, M& doubt) {
    const V s = size(x);
    const M beyond = ~below(s, 700);
    // Below 2^-54 the result is 1; the products of such numbers would raise flags.
    const V v = (V)((M)x & ~beyond & ~below(s, 0x1p-54));
    const Power e = exp_parts(v, V{});
    const V y = joined(e.high, e.low, 0.02, doubt);
    doubt |= beyond;
    return (V)((M)y + (e.power << 52));
  }
};

// x = 2^k z; log(z) = log(c) + log(1 + r)
struct Reduced {
  V r, k;
  Four t;
};
INLINE Reduced log_reduced(V x) {
  const M over = (M)x - kLogOffset, power = over >> 52;
  Reduced e;
  pick(kLog, over >> 45 & 127, e.t);
  e.r = fma((V)((M)x - (power << 52)), e.t.a, all(-1.0));  // exact
  e.k = (V)(power + (M)all(kShift)) - kShift;
  return e;
}

struct Log {
  static constexpr int kArgs = 1;
  static INLINE V run(V x, V, M& doubt) {
    const M beyond = below(x, 0x1p-1022) | ~below(x, 0x1p1023);
    const Reduced e = log_reduced((V)(((M)x & ~beyond) | ((M)all(1) & beyond)));
    const V r = e.r, r2 = r * r, whole_part = fma(e.k, all(kLn2[0]), e.t.b);  // exact
    const V high = whole_part + r, low = whole_part - high + r;
    const V a = fma(r, all(1.0 / 3), all(-1.0 / 2)), b = fma(r, all(1.0 / 5), all(-1.0 / 4));
    const V c = fma(r, all(1.0 / 7), all(-1.0 / 6)), d = fma(r, all(1.0 / 9), all(-1.0 / 8));
    const V p = fma(r2 * r2, fma(r2, d, c), fma(r2, b, a));
    const V y = joined(high, fma(r2, p, fma(e.k, all(kLn2[1]), e.t.c) + low), 0.036, doubt);
    doubt |= beyond;
    return y;
  }
};

// sin(x) from x = k pi / 128 + r, or cos(x), half a turn of the table on.
template <int kTurn>
struct Sine {
  static constexpr int kArgs = 1;
  static INLINE V run(V x, V, M& doubt) {
    const V s = size(x);
    const M tiny = below(s, 0x1p-27);
    const M beyond = kTurn ? ~below(s, 25000) : tiny | ~below(s, 25000);
    const V v = (V)((M)x & ~(beyond | tiny));
    const V k = fma(v, all(0x1.45f306dc9c883p+5), all(kShift)), n = k - kShift;
    const V r1 = fnma(n, all(kPiOver128[0]), v);  // exact
    const V r = fnma(n, all(kPiOver128[1]), r1), r_low = fnma(n, all(kPiOver128[2]), fnma(n, all(kPiOver128[1]), r1 - r));
    Four t;  // sin and cos of k pi / 128, each with its rest
    pick(kSin, ((M)k + kTurn) & 127, t);
    const V r2 = r * r, cr = t.c * r, cr_low = fma(t.c, r, -cr), high = t.a + cr, low = t.a - high + cr;
    const V even = r2 * fma(r2, fma(r2, all(-1.0 / 720), all(1.0 / 24)), all(-0.5));
    const V odd = r2 * fma(r2, fma(r2, all(-1.0 / 5040), all(1.0 / 120)), all(-1.0 / 6));
    const V small = fma(t.c, r_low, fma(t.d, r, t.b)) + (low + cr_low);
    const V y = joined(high, fma(t.a, even, fma(cr, odd, small)), 0.056, doubt);
    // Next to a multiple of pi nearly all of x cancels, and r_low is too coarse.
    doubt |= beyond | ((M)(size(y) < 0x1p-10) & (M)(n != 0));
    return (V)((M)y ^ ((M)k + kTurn) << 56 >> 63 << 63);
  }
};

// The angle of n / d, 0 <= n <= d, added to one of the four bases of kAtan
// or, where `less`, taken from it.
INLINE V angle(V n, V d, M base, M less, M& doubt) {
  const V k = guess(n, d) * 64 + kShift, c = (k - kShift) * (1.0 / 64);
  const V up = fnma(c, d, n), down = fma(c, n, d), down_low = fma(c, n, d - down);  // up is exact
  const V inverse = divided(all(1), down), t = up * inverse, t_low = fnma(t, down_low, fnma(t, down, up)) * inverse;
  Two b;
  pick(kAtan, base + ((M)k & 127), b);
  const V t2 = t * t;
  const V p = fma(t2 * t2, fma(t2, all(1.0 / 9), all(-1.0 / 7)), fma(t2, all(1.0 / 5), all(-1.0 / 3)));
  const V rest = fma(t * t2, p, t_low);
  const M sign = less & INT64_MIN;
  const V step = (V)((M)t ^ sign), high = b.a + step, low = b.a - high + step;
  return joined(high, (V)((M)rest ^ sign) + (low + b.b), 0.066, doubt);
}

struct Arctan {
  static constexpr int kArgs = 1;
  static INLINE V run(V x, V, M& doubt) {
    const V s = size(x);
    const M beyond = below(s, 0x1p-27) | ~below(s, 0x1p50);
    const V v = (V)(((M)s & ~beyond) | ((M)all(1) & beyond));
    const M steep = (M)(v > 1);
    const V y = angle((V)(steep ? all(1) : v), (V)(steep ? v : all(1)), steep & 65, steep, doubt);
    doubt |= beyond;
    return signed_as(y, x);
  }
};

struct Arctan2 {
  static constexpr int kArgs = 2;
  static INLINE V run(V y, V x, M& doubt) {
    const V a = size(y), b = size(x);
    const M beyond = below(a, 0x1p-60) | ~below(a, 0x1p60) | below(b, 0x1p-60) | ~below(b, 0x1p60);
    const V up = (V)(((M)a & ~beyond) | ((M)all(1) & beyond)), along = (V)(((M)b & ~beyond) | ((M)all(1) & beyond));
    const M steep = (M)(up > along), left = (M)x >> 63;
    const V found = angle(steep ? along : up, steep ? up : along, (steep & 65) + (left & (steep ? M{} + 65 : M{} + 195)), steep ^ left, doubt);
    doubt |= beyond;
    return signed_as(found, y);
  }
};

struct Pow {
  static constexpr int kArgs = 2;
  static INLINE V run(V x, V y, M& doubt) {
    const V s = size(y);
    M beyond = below(x, 0x1p-1022) | ~below(x, 0x1p1023) | below(s, 0x1p-60) | ~below(s, 0x1p60);
    const Reduced e = log_reduced((V)(((M)x & ~beyond) | ((M)all(1) & beyond)));
    const V v = (V)((M)y & ~beyond), r = e.r, whole_part = fma(e.k, all(kLn2[0]), e.t.b);
    // log(x) = high + low, to some 68 bits.
    const V one = whole_part + r, one_low = whole_part - one + r;
    const V half = r * -0.5, square = r * half, square_low = fma(r, half, -square), high = one + square, two_low = one - high + square;
    const V r2 = r * r;
    const V a = fma(r, all(-1.0 / 4), all(1.0 / 3)), b = fma(r, all(-1.0 / 6), all(1.0 / 5));
    const V c = fma(r, all(-1.0 / 8), all(1.0 / 7)), d = fma(r, all(-1.0 / 10), all(1.0 / 9));
    const V p = fma(r2 * r2, fma(r2, d, c), fma(r2, b, a));
    const V low = fma(r * r2, p, fma(e.k, all(kLn2[1]), e.t.c) + (one_low + square_low)) + two_low;
    const V product = v * high, product_low = fma(v, low, fma(v, high, -product));
    beyond |= ~below(size(product), 700) | below(size(product), 0x1p-54);
    const Power f = exp_parts((V)((M)product & ~beyond), (V)((M)product_low & ~beyond));
    const V z = joined(f.high, f.low, 0.07, doubt);
    doubt |= beyond;
    return (V)((M)z + (f.power << 52));
  }
};
#endif  // TURBO_MATH_NO_FMA

// |x| = q |y| + r with a whole q and 0 <= r < |y|, both exact.
struct Divided {
  V q, r;
  M beyond;
};
INLINE Divided divide(V x, V y) {
  const V a = size(x), b = size(y);
  M beyond = (below(a, 0x1p-500) & (M)((M)a != 0)) | ~below(a, 0x1p500) | below(b, 0x1p-500) | ~below(b, 0x1p500);
  const V up = (V)((M)a & ~beyond), down = (V)(((M)b & ~beyond) | ((M)all(1) & beyond)), ratio = divided(up, down);
  beyond |= ~(M)(ratio < 0x1p50);
  const V q = whole((V)((M)ratio & ~beyond)), r = rest(q, down, up);
  const M over = (M)(r < 0);  // the ratio was rounded up to a whole number
  return {q - (V)(over & (M)all(1)), r + (V)(over & (M)down), beyond};
}

struct Fmod {
  static constexpr int kArgs = 2;
  static INLINE V run(V x, V y, M& doubt) {
    const Divided e = divide(x, y);
    doubt = e.beyond;
    return signed_as(e.r, x);
  }
};

struct Remainder {
  static constexpr int kArgs = 2;
  static INLINE V run(V x, V y, M& doubt) {
    const Divided e = divide(x, y);
    doubt = e.beyond;
    const M apart = ((M)x ^ (M)y) >> 63 & (M)(e.r != 0);  // the sign is that of y
    return apart ? signed_as(e.r, x) + (V)((M)y & apart) : signed_as(e.r, y);
  }
};

struct FloorDivide {
  static constexpr int kArgs = 2;
  static INLINE V run(V x, V y, M& doubt) {
    const Divided e = divide(x, y);
    doubt = e.beyond;
    const M sign = (M)x ^ (M)y;
    return signed_as(e.q + (V)(sign >> 63 & (M)(e.r != 0) & (M)all(1)), (V)sign);
  }
};

template <class F>
int loop(const double* x, const double* y, int n, double* out, int* open) {
  u64 doubts[kMathBlock / 64] = {};
  const auto step = [&](const double* a, const double* b, double* to) INLINE_LAMBDA {
    M doubt;
    store(to, F::run(load(a), F::kArgs == 2 ? load(b) : V{}, doubt));
    return static_cast<u64>(bits(doubt));
  };
  int i = 0;
  for (; i + kLanes <= n; i += kLanes) doubts[i / 64] |= step(x + i, y + i, out + i) << i % 64;
  if (i < n) {
    double a[kLanes] = {}, b[kLanes] = {}, last[kLanes];
    for (int l = 0; i + l < n; ++l) a[l] = x[i + l], b[l] = F::kArgs == 2 ? y[i + l] : 0;
    doubts[i / 64] |= (step(a, b, last) & ((u64{1} << (n - i)) - 1)) << i % 64;
    for (int l = 0; i + l < n; ++l) out[i + l] = last[l];
  }
  int count = 0;
  for (int w = 0; w < kMathBlock / 64; ++w)
    for (u64 m = doubts[w]; m; m &= m - 1) open[count++] = 64 * w + __builtin_ctzll(m);
  return count;
}

}  // namespace

MathLoop find(Math f) {
#ifdef TURBO_MATH_NO_FMA
  static constexpr MathLoop kAll[] = {&loop<Fmod>, &loop<Remainder>, &loop<FloorDivide>};
  return f < Math::fmod ? nullptr : kAll[static_cast<int>(f) - static_cast<int>(Math::fmod)];
#else
  static constexpr MathLoop kAll[] = {&loop<Exp>, &loop<Log>, &loop<Sine<0>>, &loop<Sine<64>>, &loop<Arctan>, &loop<Pow>, &loop<Arctan2>, &loop<Fmod>, &loop<Remainder>, &loop<FloorDivide>};
  return kAll[static_cast<int>(f)];
#endif
}

}  // namespace TURBO_MATH
}  // namespace turbo
