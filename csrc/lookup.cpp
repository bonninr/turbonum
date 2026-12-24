#include "lookup.h"

#include <cstring>
#include <utility>

#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#define TURBO_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#else
#define TURBO_PREFETCH(p) ((void)0)
#endif

namespace turbo {
namespace {

// Keys in slots, linear probing. The key 0 marks a free slot and is kept apart.
template <class U>
class KeySet {
 public:
  explicit KeySet(i64 most) : shift_(64 - std::bit_width(static_cast<u64>(2 * most))), slot_(std::size_t{1} << (64 - shift_)) {}

  void add(U key) {
    if (key == 0) {
      zero_ = true;
      return;
    }
    std::size_t s = place(key);
    while (slot_[s] != 0 && slot_[s] != key) s = (s + 1) & (slot_.size() - 1);
    slot_[s] = key;
  }
  std::size_t place(U key) const {
    u64 x = key;
    x ^= x >> 32;
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return static_cast<std::size_t>(x * 0xD6E8FEB86659FD93ull >> shift_);
  }
  const U* at(std::size_t s) const { return slot_.data() + s; }
  bool has(U key, std::size_t s) const {
    if (key == 0) return zero_;
    while (slot_[s] != 0 && slot_[s] != key) s = (s + 1) & (slot_.size() - 1);
    return slot_[s] == key;
  }

 private:
  int shift_;
  std::vector<U> slot_;
  bool zero_ = false;
};

}  // namespace

template <class T>
bool isin(const T* v, i64 n, const T* set, i64 m, bool invert, bool* out) {
  using K = Keys<T>;
  using U = typename K::U;
  const int tasks = tasks_for(n);
  if constexpr (!K::kReal) {
    const auto [low, high] = extent(set, m);
    const U base = K::of(low), span = K::of(high) - base;
    if (span / 16 <= static_cast<u64>(n + m)) {  // a bit for every number in between
      std::vector<u64> bits(static_cast<std::size_t>(span / 64) + 1, 0);
      for (i64 i = 0; i < m; ++i) {
        const U d = K::of(set[i]) - base;
        bits[static_cast<std::size_t>(d / 64)] |= u64{1} << (d % 64);
      }
      run_ranges(tasks, n, [&](int, i64 lo, i64 hi) {
        for (i64 i = lo; i < hi; ++i) {
          const U d = K::of(v[i]) - base;
          const U in = d <= span ? d : 0;
          out[i] = (d <= span && (bits[static_cast<std::size_t>(in / 64)] >> (in % 64) & 1)) != invert;
        }
      });
      return true;
    }
  }
  if (m > i64{1} << 24) return false;
  KeySet<U> keys(m);
  for (i64 i = 0; i < m; ++i)
    if (!K::nan(set[i])) keys.add(K::of(set[i]));
  run_ranges(tasks, n, [&](int, i64 lo, i64 hi) {
    constexpr i64 kBatch = 32;  // slots on their way from memory at once
    std::size_t place[kBatch];
    for (i64 from = lo; from < hi; from += kBatch) {
      const i64 count = std::min(kBatch, hi - from);
      for (i64 i = 0; i < count; ++i) {
        place[i] = keys.place(K::of(v[from + i]));
        TURBO_PREFETCH(keys.at(place[i]));
      }
      for (i64 i = 0; i < count; ++i) {
        const T x = v[from + i];
        out[from + i] = (!K::nan(x) && keys.has(K::of(x), place[i])) != invert;
      }
    }
  });
  return true;
}

template <class T>
std::pair<T, T> extent(const T* v, i64 n) {
  std::pair<T, T> all{v[0], v[0]};
  std::mutex mutex;
  run_ranges(tasks_for(n), n, [&](int, i64 lo, i64 hi) {
    T low = v[lo], high = v[lo];
    for (i64 i = lo; i < hi; ++i) {
      low = std::min(low, v[i]);
      high = std::max(high, v[i]);
    }
    std::lock_guard<std::mutex> lock(mutex);
    all = {std::min(all.first, low), std::max(all.second, high)};
  });
  return all;
}

template <class T>
void bincount(const T* v, i64 n, i64* out, i64 size) {
  // Every task has a table of its own: no more of them than the rows pay for.
  const int tasks = static_cast<int>(std::clamp<i64>(n / std::max<i64>(size, 1), 1, tasks_for(n)));
  std::vector<std::vector<i64>> parts(static_cast<std::size_t>(tasks));
  run_ranges(tasks, n, [&](int t, i64 lo, i64 hi) {
    std::vector<i64> counts(static_cast<std::size_t>(size), 0);
    for (i64 i = lo; i < hi; ++i) ++counts[static_cast<std::size_t>(v[i])];
    parts[static_cast<std::size_t>(t)] = std::move(counts);
  });
  std::fill(out, out + size, i64{0});
  for (const auto& part : parts)
    for (i64 k = 0; k < size; ++k) out[k] += part[static_cast<std::size_t>(k)];
}

template <class T>
Nonzero<T>::Nonzero(const T* v, i64 n) : v_(v), n_(n), before_(static_cast<std::size_t>(tasks_for(n)) + 1, 0) {
  run_ranges(static_cast<int>(before_.size()) - 1, n, [&](int t, i64 lo, i64 hi) {
    i64 count = 0;
    for (i64 i = lo; i < hi; ++i) count += v[i] != T{};
    before_[static_cast<std::size_t>(t) + 1] = count;
  });
  for (std::size_t t = 1; t < before_.size(); ++t) before_[t] += before_[t - 1];
}

template <class T>
void Nonzero<T>::read(i64* out) const {
  run_ranges(static_cast<int>(before_.size()) - 1, n_, [&](int t, i64 lo, i64 hi) {
    i64 at = before_[static_cast<std::size_t>(t)];
    const i64 end = before_[static_cast<std::size_t>(t) + 1];
    // Without a branch, but never past the end: the next task writes there.
    for (i64 i = lo; i < hi && at < end; ++i) {
      out[at] = i;
      at += v_[i] != T{};
    }
  });
}

template <class T>
void choose(const bool* pick, const T* x, const T* y, i64 n, T* out) {
  run_ranges(tasks_for(n), n, [&](int, i64 lo, i64 hi) {
    for (i64 i = lo; i < hi; ++i) {
      const T a = x[i], b = y[i];
      out[i] = pick[i] ? a : b;
    }
  });
}

void cumsum(const i64* v, i64 n, i64* out) {
  // Sums wrap around, as numpy's do.
  const int tasks = tasks_for(n);
  std::vector<u64> before(static_cast<std::size_t>(tasks) + 1, 0);
  run_ranges(tasks, n, [&](int t, i64 lo, i64 hi) {
    u64 sum = 0;
    for (i64 i = lo; i < hi; ++i) sum += static_cast<u64>(v[i]);
    before[static_cast<std::size_t>(t) + 1] = sum;
  });
  for (std::size_t t = 1; t < before.size(); ++t) before[t] += before[t - 1];
  run_ranges(tasks, n, [&](int t, i64 lo, i64 hi) {
    u64 sum = before[static_cast<std::size_t>(t)];
    for (i64 i = lo; i < hi; ++i) out[i] = static_cast<i64>(sum += static_cast<u64>(v[i]));
  });
}

#define TURBO_INSTANTIATE(T)                                              \
  template bool isin<T>(const T*, i64, const T*, i64, bool, bool*);       \
  template class Nonzero<T>;
TURBO_INSTANTIATE(double)
TURBO_INSTANTIATE(float)
TURBO_INSTANTIATE(std::int64_t)
TURBO_INSTANTIATE(std::int32_t)
TURBO_INSTANTIATE(std::uint64_t)
TURBO_INSTANTIATE(std::uint32_t)
template class Nonzero<bool>;
template std::pair<i64, i64> extent<i64>(const i64*, i64);
template std::pair<std::int32_t, std::int32_t> extent<std::int32_t>(const std::int32_t*, i64);
template void bincount<i64>(const i64*, i64, i64*, i64);
template void bincount<std::int32_t>(const std::int32_t*, i64, i64*, i64);
template void choose<u64>(const bool*, const u64*, const u64*, i64, u64*);
template void choose<u32>(const bool*, const u32*, const u32*, i64, u32*);

}  // namespace turbo
