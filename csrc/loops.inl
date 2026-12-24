// Included by loops_*.cpp, each with TURBO_LOOPS as a name of its own.
#include <cstring>

#include "loops.h"

#ifdef __GNUC__
#define TURBO_INLINE inline __attribute__((always_inline))
#define TURBO_COPY __builtin_memcpy
#else
#define TURBO_INLINE inline
#define TURBO_COPY std::memcpy
#endif

namespace turbo {
namespace TURBO_LOOPS {
namespace {

using i64 = std::int64_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

template <class T>
struct Kind {
  using U = typename CellMap<T>::U;
  using S = std::make_signed_t<U>;
  static constexpr bool kReal = static_cast<T>(0.5) != 0;
  static constexpr int kSign = static_cast<int>(sizeof(T)) * 8 - 1;
  static constexpr U kTop = U{1} << kSign;
  static TURBO_INLINE U bits(T v) {
    U b;
    TURBO_COPY(&b, &v, sizeof b);
    return b;
  }
  static TURBO_INLINE U key(T v) {  // as in keys.h
    U b = bits(v);
    if constexpr (kReal) {
      b = b == kTop ? 0 : b;
      return b ^ (static_cast<U>(static_cast<S>(b) >> kSign) | kTop);
    } else {
      return static_cast<T>(-1) < 0 ? b ^ kTop : b;
    }
  }
};

template <class T>
TURBO_INLINE u32 cell_of(T v, const CellMap<T>& m) {
  using K = Kind<T>;
  using U = typename K::U;
  if constexpr (K::kReal) {
    if (m.by_value) {
      T x = (v - m.low) * m.factor;
      const T top = static_cast<T>(m.last);
      x = x > 0 ? x : 0;
      x = x < top ? x : top;
      return static_cast<u32>(static_cast<std::int32_t>(x));
    }
  }
  const U key = K::key(v), cell = static_cast<U>((key > m.base ? key - m.base : 0) >> m.shift);
  return cell < m.last ? static_cast<u32>(cell) : m.last;
}

template <class T>
TURBO_INLINE void one_cell(T v, const CellMap<T>& m, u16* cell, Seen& seen) {
  using K = Kind<T>;
  *cell = static_cast<u16>(cell_of(v, m));
  if constexpr (K::kReal) {
    const u64 bits = K::bits(v);
    if (v != v) {
      *cell = static_cast<u16>(m.last + 1);
      ++seen.nans;
      seen.nan_or |= bits;
      seen.nan_and &= bits;
    } else if (v == 0) {
      (bits ? seen.minus_zero : seen.plus_zero) = true;
    }
  }
}

#ifdef __GNUC__

// 32 bytes at a time, whatever the size of the registers.
template <class T>
struct Vectors {
  static constexpr int kLanes = 32 / static_cast<int>(sizeof(T));
  using K = Kind<T>;
  typedef T V __attribute__((vector_size(32)));
  typedef typename K::U W __attribute__((vector_size(32)));
  typedef typename K::S M __attribute__((vector_size(32)));  // of masks
  typedef std::int32_t I __attribute__((vector_size(4 * kLanes)));
  typedef u16 N __attribute__((vector_size(2 * kLanes)));
  static TURBO_INLINE V load(const T* p) {
    V x;
    TURBO_COPY(&x, p, sizeof x);
    return x;
  }
  static TURBO_INLINE W key(V v) {
    W b = (W)v;
    if constexpr (K::kReal) {
      b = (W)((M)b & ~(M)(b == K::kTop));
      return b ^ ((W)((M)b < 0) | K::kTop);
    } else {
      return static_cast<T>(-1) < 0 ? b ^ K::kTop : b;
    }
  }
  static TURBO_INLINE bool any_sign(W x) {
    typename K::U all = 0;
    for (int l = 0; l < kLanes; ++l) all |= x[l];
    return all >> K::kSign;
  }
};

template <bool kByValue, class T>
TURBO_INLINE i64 vector_cells(const T* v, i64 n, const CellMap<T>& m, u16* cell, Seen& seen) {
  using X = Vectors<T>;
  using K = Kind<T>;
  using V = typename X::V;
  using W = typename X::W;
  using M = typename X::M;
  const V low = m.low - V{}, factor = m.factor - V{}, top = static_cast<T>(m.last) - V{};
  const W base = m.base - W{}, last = static_cast<typename K::U>(m.last) - W{};
  const int shift = m.shift;
  W plus = {}, minus = {}, nan_or = {}, nan_and = ~W{};
  M nans = {};
  i64 i = 0;
  for (; i + X::kLanes <= n; i += X::kLanes) {
    const V x = X::load(v + i);
    typename X::I at;
    if constexpr (kByValue) {
      V y = (x - low) * factor;
      y = y > 0 ? y : V{};
      y = y < top ? y : top;
      at = __builtin_convertvector(y, typename X::I);
    } else {
      const W key = X::key(x);
      W y = ((key - base) & (W)(key > base)) >> shift;
      y = y < last ? y : last;
      at = __builtin_convertvector((M)y, typename X::I);
    }
    if constexpr (K::kReal) {
      const W bits = (W)x, nan = (W)(x != x), none = (W)(x == 0);
      nans -= (M)nan;
      nan_or |= bits & nan;
      nan_and &= bits | ~nan;
      minus |= none & bits;
      plus |= none & ~bits;
      const typename X::I out = __builtin_convertvector((M)nan, typename X::I), beyond = static_cast<std::int32_t>(m.last + 1) - typename X::I{};
      at = (at & ~out) | (beyond & out);
    }
    const typename X::N small = __builtin_convertvector(at, typename X::N);
    TURBO_COPY(cell + i, &small, sizeof small);
  }
  if constexpr (K::kReal) {
    seen.plus_zero |= X::any_sign(plus);
    seen.minus_zero |= X::any_sign(minus);
    i64 count = 0;
    for (int l = 0; l < X::kLanes; ++l) count += nans[l];
    if (count) {
      seen.nans += count;
      for (int l = 0; l < X::kLanes; ++l) {
        seen.nan_or |= nan_or[l];
        seen.nan_and &= nan_and[l] | ~static_cast<u64>(static_cast<typename K::U>(~typename K::U{0}));
      }
    }
  }
  return i;
}

#endif

template <class T>
void cells(const T* v, i64 n, const CellMap<T>& m, u16* cell, Seen& seen) {
  i64 i = 0;
#ifdef __GNUC__
  if constexpr (Kind<T>::kReal) i = m.by_value ? vector_cells<true>(v, n, m, cell, seen) : vector_cells<false>(v, n, m, cell, seen);
  else i = vector_cells<false>(v, n, m, cell, seen);
#endif
  for (; i < n; ++i) one_cell(v[i], m, cell + i, seen);
}

template <class T>
int records(const T* v, i64 n, int bits, u64* record) {
  using K = Kind<T>;
  using U = typename K::U;
  U least = ~U{0}, most = 0;
  bool nan = false;
  for (i64 i = 0; i < n; ++i) {
    const U k = K::key(v[i]);
    record[i] = k;
    least = k < least ? k : least;
    most = k > most ? k : most;
    nan |= v[i] != v[i];
  }
  if (nan) return -1;
  int width = 0;
  for (u64 range = static_cast<u64>(most) - least; range; range >>= 1) ++width;
  const int drop = width + bits > 64 ? width + bits - 64 : 0;
  for (i64 i = 0; i < n; ++i) record[i] = (record[i] - least) >> drop << bits | static_cast<u64>(i);
  return drop;
}

// Counts the row by cells, and sorts those that hold a place.
template <class T>
bool select(const T* v, i64 n, const i64* place, i64 count, T* out) {
  using K = Kind<T>;
  using U = typename K::U;
  constexpr u32 kCells = 512;
  constexpr i64 kFew = 64;
  if (n > kSelectMost || n < 8) return false;
  T low = v[0], high = v[0];
  bool nan = false, minus = false;
#ifdef __GNUC__
  {
    using X = Vectors<T>;
    typename X::V down = v[0] - typename X::V{}, up = down;
    typename X::M odd = {};
    typename X::W none = {};
    const auto see = [&](i64 i) __attribute__((always_inline)) {
      const typename X::V x = X::load(v + i);
      down = x < down ? x : down;
      up = x > up ? x : up;
      odd |= (typename X::M)(x != x);
      if constexpr (K::kReal) none |= (typename X::W)(x == 0) & (typename X::W)x;
    };
    for (i64 i = 0; i + X::kLanes <= n; i += X::kLanes) see(i);
    see(n - X::kLanes);
    for (int l = 0; l < X::kLanes; ++l) {
      low = down[l] < low ? down[l] : low;
      high = up[l] > high ? up[l] : high;
      nan |= odd[l] != 0;
      minus |= none[l] != 0;
    }
  }
#else
  for (i64 i = 0; i < n; ++i) {
    low = v[i] < low ? v[i] : low;
    high = v[i] > high ? v[i] : high;
    nan |= v[i] != v[i];
    if constexpr (K::kReal) minus |= K::bits(v[i]) == K::kTop;
  }
#endif
  if (nan) return false;
  CellMap<T> map;
  map.last = kCells - 1;
  if constexpr (K::kReal) {
    map.by_value = true;
    map.low = low;
    map.factor = static_cast<T>(kCells) / (high - low);
    constexpr T kLargest = static_cast<T>(sizeof(T) == 8 ? 0x1p1000 : 0x1p100);
    if (!(high - low <= kLargest && map.factor <= kLargest)) return false;
  } else {
    map.base = K::key(low);
    for (U range = static_cast<U>(K::key(high) - map.base); range >= kCells; range >>= 1) ++map.shift;
  }
  u16 cell[kSelectMost];
  Seen seen;
  cells(v, n, map, cell, seen);
  u32 items[kCells] = {};
  for (i64 i = 0; i < n; ++i) ++items[cell[i]];
  u32 at = 0;
  i64 before = 0;
  for (i64 k = 0; k < count;) {
    if (place[k] == 0 || place[k] == n - 1) {
      out[k] = place[k] ? high : low;
      ++k;
      continue;
    }
    while (before + items[at] <= place[k]) before += items[at++];
    // The cells of all places that lie close by.
    u32 end = at + 1;
    i64 held = items[at], next = k + 1;
    for (; next < count && place[next] < n - 1; ++next) {
      i64 more = held;
      u32 to = end;
      while (before + more <= place[next] && more <= kFew) more += items[to++];
      if (more > kFew) break;
      held = more, end = to;
    }
    if (held > kFew) return false;
    T few[kFew + 1];
    i64 found = 0;
    const u16 width = static_cast<u16>(end - at);
    for (i64 i = 0; i < n; ++i) {
      few[found] = v[i];
      found += static_cast<u16>(cell[i] - at) < width;
    }
    for (i64 i = 1; i < found; ++i) {
      const T x = few[i];
      i64 j = i;
      for (; j > 0 && x < few[j - 1]; --j) few[j] = few[j - 1];
      few[j] = x;
    }
    for (; k < next; ++k) out[k] = few[place[k] - before];
  }
  if (minus)
    for (i64 k = 0; k < count; ++k)
      if (out[k] == 0) return false;  // of either sign
  return true;
}

}  // namespace

template <class T>
const Loops<T>& table() {
  static constexpr Loops<T> all = {&cells<T>, &records<T>, &select<T>};
  return all;
}

template const Loops<double>& table<double>();
template const Loops<float>& table<float>();
template const Loops<std::int64_t>& table<std::int64_t>();
template const Loops<std::int32_t>& table<std::int32_t>();
template const Loops<std::uint64_t>& table<std::uint64_t>();
template const Loops<std::uint32_t>& table<std::uint32_t>();

}  // namespace TURBO_LOOPS
}  // namespace turbo
