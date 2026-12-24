// Compiled for AVX2: nothing in here may run before vector_code() said so,
// and nothing may come from a header that other files share, whose copy of an
// inline function could be the one that the linker keeps.
#include "vector.h"

#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#define TURBO_AVX2 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define TURBO_INLINE __forceinline
#define TURBO_LAMBDA
#else
#define TURBO_INLINE inline __attribute__((always_inline))
#define TURBO_LAMBDA __attribute__((always_inline))
#endif
#endif

namespace turbo {

using i64 = std::int64_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using u32 = std::uint32_t;

#ifdef TURBO_AVX2
namespace {

// The first k of a register's items, as a mask.
TURBO_INLINE __m256i first4(i64 k) { return _mm256_cmpgt_epi64(_mm256_set1_epi64x(k), _mm256_setr_epi64x(0, 1, 2, 3)); }

constexpr int kLanes = 4;  // items of 64 bits in a register

// The items of T in a register.
template <class T>
struct Lanes;

template <>
struct Lanes<double> {
  using R = __m256d;
  static constexpr double kMost = __builtin_huge_val();
  static TURBO_INLINE R load(const double* p) { return _mm256_loadu_pd(p); }
  static TURBO_INLINE void store(double* p, R x) { _mm256_storeu_pd(p, x); }
  static TURBO_INLINE R all(double x) { return _mm256_set1_pd(x); }
  static TURBO_INLINE R load_first(const double* p, i64 k) {
    const __m256i m = first4(k);
    return _mm256_blendv_pd(all(kMost), _mm256_maskload_pd(p, m), _mm256_castsi256_pd(m));
  }
  static TURBO_INLINE void store_first(double* p, i64 k, R x) { _mm256_maskstore_pd(p, first4(k), x); }
  static TURBO_INLINE void order(R& a, R& b) {
    const R low = _mm256_min_pd(a, b);
    b = _mm256_max_pd(a, b);
    a = low;
  }
  static TURBO_INLINE R nan(R a, R b) { return _mm256_cmp_pd(a, b, _CMP_UNORD_Q); }  // in either
  static TURBO_INLINE __m256i bits(R x) { return _mm256_castpd_si256(x); }
  static TURBO_INLINE R of(__m256i x) { return _mm256_castsi256_pd(x); }
};

template <>
struct Lanes<i64> {
  using R = __m256i;
  static constexpr i64 kMost = INT64_MAX;
  static TURBO_INLINE R load(const i64* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
  static TURBO_INLINE void store(i64* p, R x) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), x); }
  static TURBO_INLINE R all(i64 x) { return _mm256_set1_epi64x(x); }
  static TURBO_INLINE R load_first(const i64* p, i64 k) {
    const __m256i m = first4(k);
    return _mm256_blendv_epi8(all(kMost), _mm256_maskload_epi64(reinterpret_cast<const long long*>(p), m), m);
  }
  static TURBO_INLINE void store_first(i64* p, i64 k, R x) {
    _mm256_maskstore_epi64(reinterpret_cast<long long*>(p), first4(k), x);
  }
  static TURBO_INLINE void order(R& a, R& b) {
    const R swap = _mm256_and_si256(_mm256_xor_si256(a, b), _mm256_cmpgt_epi64(a, b));
    a = _mm256_xor_si256(a, swap);
    b = _mm256_xor_si256(b, swap);
  }
  static TURBO_INLINE R nan(R, R) { return _mm256_setzero_si256(); }
  static TURBO_INLINE __m256i bits(R x) { return x; }
  static TURBO_INLINE R of(__m256i x) { return x; }
};

// Moves between registers, whatever type their items have.
template <class L>
struct Shuffles {
  using R = typename L::R;
  static TURBO_INLINE R low_halves(R a, R b) { return L::of(_mm256_permute2x128_si256(L::bits(a), L::bits(b), 0x20)); }
  static TURBO_INLINE R high_halves(R a, R b) { return L::of(_mm256_permute2x128_si256(L::bits(a), L::bits(b), 0x31)); }
  static TURBO_INLINE R low64(R a, R b) { return L::of(_mm256_unpacklo_epi64(L::bits(a), L::bits(b))); }
  static TURBO_INLINE R high64(R a, R b) { return L::of(_mm256_unpackhi_epi64(L::bits(a), L::bits(b))); }

  static TURBO_INLINE R reversed(R a) { return L::of(_mm256_permute4x64_epi64(L::bits(a), 0x1B)); }

  static TURBO_INLINE void transpose4(R* v) {
    const R a = low64(v[0], v[1]), b = high64(v[0], v[1]), c = low64(v[2], v[3]), d = high64(v[2], v[3]);
    v[0] = low_halves(a, c);
    v[1] = low_halves(b, d);
    v[2] = high_halves(a, c);
    v[3] = high_halves(b, d);
  }

  // Sorts two registers, each of them first up, then down (or turned round).
  static TURBO_INLINE void finish(R& a, R& b) {
    R low = low_halves(a, b), high = high_halves(a, b);
    L::order(low, high);
    a = low64(low, high);
    b = high64(low, high);
    L::order(a, b);
    low = low64(a, b);
    high = high64(a, b);
    a = low_halves(low, high);
    b = high_halves(low, high);
  }

  // Merges two sorted runs of K registers each, next to each other.
  template <int K>
  static TURBO_INLINE void merge(R* v) {
    R w[K];
    for (int i = 0; i < K; ++i) w[i] = reversed(v[2 * K - 1 - i]);
    for (int i = 0; i < K; ++i) {
      L::order(v[i], w[i]);
      v[K + i] = w[i];
    }
    for (int d = K / 2; d > 0; d /= 2)
      for (int at = 0; at < 2 * K; at += 2 * d)
        for (int i = at; i < at + d; ++i) L::order(v[i], v[i + d]);
    for (int i = 0; i < 2 * K; i += 2) finish(v[i], v[i + 1]);
  }
};

// Sorts up to H registers of items with a fixed network.
template <class T, int H>
TURBO_INLINE void sort_block(T* v, i64 n) {
  using L = Lanes<T>;
  using S = Shuffles<L>;
  constexpr bool kHalfFull = H == 8;
  typename L::R r[8];
  for (int i = 0; i < H; ++i)
    r[i] = kHalfFull && i < H / 2 ? L::load(v + i * kLanes) : L::load_first(v + i * kLanes, n - i * kLanes);
  const auto order = [&](int a, int b) TURBO_LAMBDA { L::order(r[a], r[b]); };
  // First the columns, then runs of twice the length each time.
  if constexpr (H == 4) {
    order(0, 1), order(2, 3), order(0, 2), order(1, 3), order(1, 2);
    S::transpose4(r);
    S::template merge<1>(r);
    S::template merge<1>(r + 2);
    S::template merge<2>(r);
  } else {
    order(0, 2), order(1, 3), order(4, 6), order(5, 7);
    order(0, 4), order(1, 5), order(2, 6), order(3, 7);
    order(0, 1), order(2, 3), order(4, 5), order(6, 7);
    order(2, 4), order(3, 5);
    order(1, 4), order(3, 6);
    order(1, 2), order(3, 4), order(5, 6);
    S::transpose4(r);
    S::transpose4(r + 4);
    const typename L::R b = r[1], c = r[2], d = r[3], f = r[5], g = r[6];
    r[1] = r[4], r[2] = b, r[3] = f, r[4] = c, r[5] = g, r[6] = d;
    S::template merge<2>(r);
    S::template merge<2>(r + 4);
    S::template merge<4>(r);
  }
  for (int i = 0; i < H; ++i) {
    if (kHalfFull && i < H / 2) L::store(v + i * kLanes, r[i]);
    else L::store_first(v + i * kLanes, n - i * kLanes, r[i]);
  }
}

constexpr i64 kFew = 8 * kLanes;

// Longer arrays are left alone: numpy's sort is as fast there, as they and
// their copy fill more than the first cache.
constexpr i64 kMostItems = 4096;

// Up to kFew items.
template <class T>
void sort_few(T* v, i64 n) {
  if (n > 4 * kLanes) sort_block<T, 8>(v, n);
  else sort_block<T, 4>(v, n);
}

// The lowest and the highest of n >= 2 * kLanes items. False if there is a NaN.
template <class T>
TURBO_INLINE bool extremes(const T* v, i64 n, T& low, T& high) {
  using L = Lanes<T>;
  using R = typename L::R;
  R down[2] = {L::load(v), L::load(v)}, up[2] = {L::load(v), L::load(v)};
  __m256i nan = _mm256_setzero_si256();
  const auto see = [&](i64 at) TURBO_LAMBDA {
    R a = L::load(v + at), b = L::load(v + at + kLanes);
    nan = _mm256_or_si256(nan, L::bits(L::nan(a, b)));
    L::order(down[0], a);
    L::order(a, up[0]);
    L::order(down[1], b);
    L::order(b, up[1]);
  };
  for (i64 i = 0; i + 2 * kLanes <= n; i += 2 * kLanes) see(i);
  see(n - 2 * kLanes);
  L::order(down[0], down[1]);
  L::order(up[0], up[1]);
  T a[kLanes], b[kLanes];
  L::store(a, down[0]);
  L::store(b, up[1]);
  low = a[0];
  high = b[0];
  for (int l = 1; l < kLanes; ++l) {
    low = a[l] < low ? a[l] : low;
    high = b[l] > high ? b[l] : high;
  }
  return _mm256_testz_si256(nan, nan);
}

// Numbers the items by where they lie between the lowest and the highest, from
// 0 to below 2^bits. A lower item never has a higher number.
template <class T>
class Scale {
 public:
  // False if the items are too far apart, or too close, to be told apart.
  bool set(T low, T high, int bits) {
    low_ = low;
    if constexpr (kReal) {
      factor_ = static_cast<T>((u32{1} << bits) - 2) / (high - low);
      return high - low <= kLargest && factor_ <= kLargest;
    } else {
      u64 range = static_cast<u64>(high) - static_cast<u64>(low);
      for (shift_ = 0; range >> bits; range >>= 1) ++shift_;
      return true;
    }
  }
  bool exact() const { return !kReal && shift_ == 0; }
  static constexpr bool real() { return kReal; }
  template <class N>
  TURBO_INLINE void number(const T* v, int n, N* out) const {
    for (int i = 0; i < n; ++i) {
      if constexpr (kReal) out[i] = static_cast<N>(static_cast<i32>((v[i] - low_) * factor_));
      else out[i] = static_cast<N>((static_cast<u64>(v[i]) - static_cast<u64>(low_)) >> shift_);
    }
  }

 private:
  static constexpr bool kReal = static_cast<T>(0.5) != 0;
  static constexpr double kLargest = 0x1p1000;
  T low_{}, factor_{};
  int shift_ = 0;
};

constexpr int kTries = 32;

// A look at a few items, before anything else: whether there are many values.
template <class T>
bool looks_varied(const T* v, i64 n) {
  unsigned char cell[256] = {};
  const i64 step = n / kTries;
  int pairs = 0;
  for (i64 i = 0; i < kTries; ++i) {
    u64 bits;
    std::memcpy(&bits, v + i * step, sizeof(bits));
    pairs += cell[bits * 0x9E3779B97F4A7C15ull >> 56]++;
  }
  return pairs < 25;  // 2 if they all differ, 60 for eight different values
}

// The same for whether they are spread out well enough.
template <int kBits, class T>
bool looks_spread(const T* v, i64 n, const Scale<T>& scale) {
  T some[kTries];
  u32 number[kTries];
  unsigned char cell[256] = {};
  const i64 step = n / kTries;
  for (i64 i = 0; i < kTries; ++i) some[i] = v[i * step];
  scale.number(some, kTries, number);
  int pairs = 0;
  for (int i = 0; i < kTries; ++i) pairs += cell[number[i] >> (2 * kBits - 8)]++;
  return pairs < 25;  // 2 if they are even
}

// Turns counts into the sums up to and including each. A whole number of registers.
TURBO_INLINE void add_up(unsigned short* count, int n) {
  __m256i before = _mm256_setzero_si256();
  for (int c = 0; c < n; c += 16) {
    __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(count + c));
    x = _mm256_add_epi16(x, _mm256_slli_si256(x, 2));
    x = _mm256_add_epi16(x, _mm256_slli_si256(x, 4));
    x = _mm256_add_epi16(x, _mm256_slli_si256(x, 8));
    // The sum of the lower half goes to all of the upper one.
    const __m256i half = _mm256_permute2x128_si256(x, x, 0x08);
    x = _mm256_add_epi16(x, _mm256_shuffle_epi8(half, _mm256_set1_epi16(0x0F0E)));
    x = _mm256_add_epi16(x, before);
    _mm256_store_si256(reinterpret_cast<__m256i*>(count + c), x);
    before = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(x, _mm256_set1_epi16(0x0F0E)), 0xFF);
  }
}

// Deals the items out to two cells or more for each: hardly any is out of
// place then. False, with the items in any order in `out`, if many are.
template <class T>
bool sort_cells(const T* v, i64 n, T low, T high, T* spare, T* out) {
  int bits = 5;
  while (i64{1} << bits < 2 * n) ++bits;
  Scale<T> scale;
  if (low == high || !scale.set(low, high, bits)) {
    if (v != out) std::memcpy(out, v, static_cast<std::size_t>(n) * sizeof(T));
    return false;
  }
  const int cells = 1 << bits;
  unsigned short number[kMostItems];
  alignas(32) unsigned short end[2 * kMostItems];
  std::memset(end, 0, static_cast<std::size_t>(cells) * sizeof(end[0]));
  scale.number(v, static_cast<int>(n), number);
  for (i64 i = 0; i < n; ++i) ++end[number[i]];
  add_up(end, cells);
  for (i64 i = 0; i < n; ++i) spare[--end[number[i]]] = v[i];
  i64 moves = 2 * n;
  T last = out[0] = spare[0];
  for (i64 i = 1; i < n; ++i) {
    const T x = spare[i];
    if (!(x < last)) {
      out[i] = last = x;
      continue;
    }
    i64 to = i;
    do {
      out[to] = out[to - 1];
      --to;
    } while (to > 0 && x < out[to - 1]);
    out[to] = x;
    moves -= i - to;
    if (moves < 0) {
      std::memcpy(out, spare, static_cast<std::size_t>(n) * sizeof(T));
      return false;
    }
  }
  return true;
}

// Two rounds of dealing out by the halves of the items' numbers bring them
// into order, but for the few with the same number. False, with anything in
// `out`, if they lie so close together in places that these are not few, or if
// there is a NaN. `out` may be v.
template <class T, int kBits>
bool sort_spread(const T* v, i64 n, T low, T high, T* spare, T* out) {
  constexpr u32 kSize = u32{1} << kBits;
  constexpr int kBlock = 64;
  Scale<T> scale;
  if (low == high || !scale.set(low, high, 2 * kBits) || !looks_spread<kBits>(v, n, scale)) return false;
  u32 first[kSize] = {}, second[kSize] = {}, number[kBlock];
  const auto each = [&](const T* x, auto&& see) TURBO_LAMBDA {
    i64 at = 0;
    for (; at + kBlock <= n; at += kBlock) {
      scale.number(x + at, kBlock, number);
      for (int i = 0; i < kBlock; ++i) see(number[i], x[at + i]);
    }
    if (at < n) scale.number(x + at, static_cast<int>(n - at), number);
    for (int i = 0; at + i < n; ++i) see(number[i], x[at + i]);
  };
  each(v, [&](u32 k, T) TURBO_LAMBDA {
    ++first[k & (kSize - 1)];
    ++second[k >> kBits];
  });
  u32 a = 0, b = 0;
  for (u32 k = 0; k < kSize; ++k) {
    const u32 in_first = first[k], in_second = second[k];
    first[k] = a;
    second[k] = b;
    a += in_first;
    b += in_second;
  }
  each(v, [&](u32 k, T x) TURBO_LAMBDA { spare[first[k & (kSize - 1)]++] = x; });
  each(spare, [&](u32 k, T x) TURBO_LAMBDA { out[second[k >> kBits]++] = x; });
  if (scale.exact()) return true;
  i64 moves = 4 * n;  // the look was wrong if it takes more
  T last = out[0];
  for (i64 i = 1; i < n; ++i) {
    const T x = out[i];
    if (!(x < last)) {
      last = x;
      continue;
    }
    i64 to = i;
    do {
      out[to] = out[to - 1];
      --to;
    } while (to > 0 && x < out[to - 1]);
    out[to] = x;
    moves -= i - to;
    if (moves < 0) return false;
  }
  return true;
}

template <class T>
bool sort_many(const T* v, i64 n, T* out) {
  if (n > kMostItems || !looks_varied(v, n)) return false;
  T spare[kMostItems], low, high;
  if (!extremes(v, n, low, high)) return false;
  if (sort_cells(v, n, low, high, spare, out)) return true;
  return n <= 256 ? sort_spread<T, 6>(out, n, low, high, spare, out) : sort_spread<T, 8>(out, n, low, high, spare, out);
}

// In place. False with the numbers as they were, or in another order.
template <class T>
bool sort_numbers(T* v, i64 n) {
  if (n > kFew) return sort_many(v, n, v);
  sort_few(v, n);
  return true;
}

// Whether there are zeros of one sign only, and no NaN.
bool plain(const double* v, i64 n) {
  const __m256d zero = _mm256_setzero_pd();
  __m256d nan = zero, plus = zero, minus = zero;
  for (i64 i = 0; i < n; i += 4) {
    const __m256d x = i + 4 <= n ? _mm256_loadu_pd(v + i) : Lanes<double>::load_first(v + i, n - i);
    const __m256d none = _mm256_cmp_pd(x, zero, _CMP_EQ_OQ);
    nan = _mm256_or_pd(nan, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
    minus = _mm256_or_pd(minus, _mm256_and_pd(none, x));
    plus = _mm256_or_pd(plus, _mm256_andnot_pd(x, none));
  }
  return !_mm256_movemask_pd(nan) && !(_mm256_movemask_pd(plus) && _mm256_movemask_pd(minus));
}

void flip(u64* v, i64 n) {
  for (i64 i = 0; i < n; ++i) v[i] ^= u64{1} << 63;
}

// `most`: also those with AVX-512.
bool detect(bool most) {
#ifdef _MSC_VER
  int r[4];
  __cpuid(r, 1);
  if (!(r[2] >> 27 & 1) || !(r[2] >> 12 & 1)) return false;  // XSAVE, FMA
  if ((_xgetbv(0) & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (r[1] >> 5 & 1) && (most || !(r[1] >> 16 & 1));
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("popcnt") &&
         (most || !__builtin_cpu_supports("avx512f"));
#endif
}

}  // namespace

bool vector_code() {
  static const bool found = detect(false);
  return found;
}

bool vector_code_any() {
  static const bool found = detect(true);
  return found;
}

bool vector_sort(double* v, i64 n) { return sort_numbers(v, n); }
bool vector_sort(i64* v, i64 n) { return sort_numbers(v, n); }
bool vector_sort(u64* v, i64 n) {
  flip(v, n);
  const bool done = sort_numbers(reinterpret_cast<i64*>(v), n);
  flip(v, n);
  return done;
}
bool vector_sort(const double* v, i64 n, double* out) {
  if (n > kFew) return sort_many(v, n, out) && (out[0] > 0 || out[n - 1] < 0 || plain(v, n));
  if (!plain(v, n)) return false;
  std::memcpy(out, v, static_cast<std::size_t>(n) * sizeof(double));
  sort_few(out, n);
  return true;
}
bool vector_sort(const i64* v, i64 n, i64* out) {
  if (n > kFew) return sort_many(v, n, out);
  std::memcpy(out, v, static_cast<std::size_t>(n) * sizeof(i64));
  sort_few(out, n);
  return true;
}

namespace {

constexpr int kMostExp = 256;

// exp(x) = 2^(k / 4) * exp(r), |r| <= ln 2 / 8, for `count` registers of x.
// The large terms are kept with their rounding errors, so that the error
// before the last rounding is below 0.005 units in the last place. A byte of
// `unsure` per register, a bit per item: the last rounding could go the other way with an error
// of up to 0.019 units more, and glibc states 0.012 for its own.
//
// Several short loops instead of one: each step of one item waits for the one
// before, and the processor sees too few items ahead to fill the time.
void exp_registers(const double* x, int count, double* out, unsigned char* unsure) {
  // 2^(j / 4), and what the rounding left out.
  alignas(32) static const double kHigh[4] = {0x1.0000000000000p+0, 0x1.306fe0a31b715p+0, 0x1.6a09e667f3bcdp+0,
                                              0x1.ae89f995ad3adp+0};
  alignas(32) static const double kLow[4] = {0, 0x1.6f46ad23182e4p-55, -0x1.bdd3413b26456p-54, 0x1.7a1cd345dcc81p-54};
  const auto c = [](double v) TURBO_LAMBDA { return _mm256_set1_pd(v); };
  const __m256d shift = c(0x1.8p52);  // k in the low bits
  constexpr int kMost = kMostExp / 4;
  __m256d shifted[kMost], rs[kMost], tails[kMost], sums[kMost], rests[kMost];

  for (int i = 0; i < count; ++i) {
    const __m256d given = _mm256_loadu_pd(x + 4 * i), size = _mm256_andnot_pd(c(-0.0), given);
    const __m256d beyond = _mm256_cmp_pd(size, c(700), _CMP_NLT_UQ);  // or NaN
    // Below 2^-54 the result is 1; the products of such numbers would raise flags.
    const __m256d v = _mm256_and_pd(_mm256_andnot_pd(beyond, given), _mm256_cmp_pd(size, c(0x1p-54), _CMP_GE_OQ));
    const __m256d k = _mm256_fmadd_pd(v, c(0x1.71547652b82fep+2), shift);
    const __m256d r = _mm256_fnmadd_pd(_mm256_sub_pd(k, shift), c(0x1.62e42fefa39efp-3), v);  // exact
    shifted[i] = k;
    rs[i] = _mm256_or_pd(r, beyond);  // NaN, and with it unsure
  }
  for (int i = 0; i < count; ++i) {
    // r^2 (1/2! + r/3! + ... + r^8/10!)
    const __m256d r = rs[i], r2 = _mm256_mul_pd(r, r), r4 = _mm256_mul_pd(r2, r2);
    const __m256d p01 = _mm256_fmadd_pd(r, c(1.0 / 6), c(0.5));
    const __m256d p23 = _mm256_fmadd_pd(r, c(1.0 / 120), c(1.0 / 24));
    const __m256d p45 = _mm256_fmadd_pd(r, c(1.0 / 5040), c(1.0 / 720));
    const __m256d p67 = _mm256_fmadd_pd(_mm256_fmadd_pd(r, c(1.0 / 3628800), c(1.0 / 362880)), r, c(1.0 / 40320));
    const __m256d p = _mm256_fmadd_pd(_mm256_fmadd_pd(r2, p67, p45), r4, _mm256_fmadd_pd(r2, p23, p01));
    tails[i] = _mm256_mul_pd(r2, p);
  }
  for (int i = 0; i < count; ++i) {
    // Items of 32 bits: 2j and 2j + 1, of which the shuffle reads three bits.
    const __m256i j = _mm256_and_si256(_mm256_castpd_si256(shifted[i]), _mm256_set1_epi64x(3));
    const __m256i place = _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi64(j, 1), _mm256_slli_epi64(j, 33)),
                                          _mm256_set1_epi64x(i64{1} << 32));
    const auto look = [&](const double* table) TURBO_LAMBDA {
      return _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(_mm256_load_pd(table)), place));
    };
    const __m256d t = look(kHigh), t_low = look(kLow), r = rs[i];
    const __m256d r_low = _mm256_mul_pd(_mm256_sub_pd(shifted[i], shift), c(-0x1.abc9e3b39803fp-58));
    const __m256d tr = _mm256_mul_pd(t, r), tr_low = _mm256_fmsub_pd(t, r, tr);
    const __m256d sum = _mm256_add_pd(t, tr), sum_low = _mm256_sub_pd(tr, _mm256_sub_pd(sum, t));
    const __m256d tail = _mm256_add_pd(tails[i], _mm256_fmadd_pd(r_low, _mm256_add_pd(r, tails[i]), r_low));
    const __m256d rest = _mm256_fmadd_pd(t, tail, _mm256_fmadd_pd(t_low, r, t_low));
    sums[i] = sum;
    rests[i] = _mm256_add_pd(rest, _mm256_add_pd(sum_low, tr_low));
  }
  for (int i = 0; i < count; ++i) {
    const __m256d y = _mm256_add_pd(sums[i], rests[i]);
    const __m256d error = _mm256_sub_pd(rests[i], _mm256_sub_pd(y, sums[i]));
    const __m256d sure = _mm256_cmp_pd(_mm256_fmadd_pd(error, c(1.04), y), y, _CMP_EQ_OQ);
    unsure[i] = static_cast<unsigned char>(_mm256_movemask_pd(sure) ^ 15);
    const __m256i scale = _mm256_slli_epi64(_mm256_srli_epi64(_mm256_castpd_si256(shifted[i]), 2), 52);
    _mm256_storeu_pd(out + 4 * i, _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(y), scale)));
  }
}

}  // namespace

int vector_exp(const double* x, int n, double* out, int* open, double* x_open) {
  double kept[kMostExp];
  if (x == out) {
    std::memcpy(kept, x, static_cast<std::size_t>(n) * sizeof(double));
    x = kept;
  }
  alignas(8) unsigned char unsure[kMostExp / 4] = {};
  const int whole = n / 4, left = n % 4;
  exp_registers(x, whole, out, unsure);
  if (left) {
    double last[4] = {}, y[4];
    for (int l = 0; l < left; ++l) last[l] = x[4 * whole + l];
    exp_registers(last, 1, y, unsure + whole);
    for (int l = 0; l < left; ++l) out[4 * whole + l] = y[l];
  }
  int count = 0;
  for (int w = 0; w < kMostExp / 32; ++w) {
    u64 m;
    std::memcpy(&m, unsure + 8 * w, 8);
    for (; m; m &= m - 1) {
      const int bit = static_cast<int>(_tzcnt_u64(m)), at = 32 * w + bit / 8 * 4 + bit % 8;
      open[count] = at;
      x_open[count++] = x[at];
    }
  }
  return count;
}

#else

bool vector_code() { return false; }
bool vector_code_any() { return false; }
bool vector_sort(double*, i64) { return false; }
bool vector_sort(i64*, i64) { return false; }
bool vector_sort(u64*, i64) { return false; }
bool vector_sort(const double*, i64, double*) { return false; }
bool vector_sort(const i64*, i64, i64*) { return false; }
int vector_exp(const double*, int, double*, int*, double*) { return 0; }

#endif

}  // namespace turbo
