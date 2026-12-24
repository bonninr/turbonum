// Values as unsigned integers in numpy's sorting order, and what has to be
// known about an array before a kernel may touch it.
#pragma once

#include <bit>
#include <cstddef>
#include <limits>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "parallel.h"
#include "vector.h"

namespace turbo {

template <class T>
struct Keys {
  using U = std::conditional_t<sizeof(T) == 8, u64, u32>;
  using S = std::make_signed_t<U>;
  static constexpr bool kReal = std::is_floating_point_v<T>;
  static constexpr U kTop = U{1} << (sizeof(U) * 8 - 1);

  static bool nan(T v) {
    if constexpr (kReal) return (std::bit_cast<U>(v) & ~kTop) > std::bit_cast<U>(std::numeric_limits<T>::infinity());
    else return false;
  }
  // Both zeros have one key. NaN is not for here.
  static U of(T v) {
    U b = std::bit_cast<U>(v);
    if constexpr (kReal) {
      b = b == kTop ? 0 : b;
      return b ^ (static_cast<U>(static_cast<S>(b) >> (sizeof(U) * 8 - 1)) | kTop);
    } else {
      return std::is_signed_v<T> ? b ^ kTop : b;
    }
  }
  static T back(U k) {
    if constexpr (kReal) k = (k & kTop) ? k ^ kTop : ~k;
    else if constexpr (std::is_signed_v<T>) k ^= kTop;
    return std::bit_cast<T>(k);
  }
};

// numpy's own sort of n contiguous values; set once, when the module loads.
template <class T>
inline int (*g_sort)(void*, std::ptrdiff_t, void*) = nullptr;

template <class T>
void numpy_sort(T* v, i64 n) {
  if (n < 2) return;
  if (!g_sort<T> || g_sort<T>(v, static_cast<std::ptrdiff_t>(n), nullptr) != 0) {
    std::sort(v, v + n, [](T a, T b) { return a < b || (b != b && a == a); });
  }
}

// Numbers without NaN: which of the equal zeros comes first is left open.
template <class T>
void sort_run(T* v, i64 n) {
  if (n < 2) return;
  if constexpr (sizeof(T) == 8) {
    if (vector_code() && vector_sort(v, n)) return;
  }
  numpy_sort(v, n);
}

// out = v as numpy's default sort leaves it.
template <class T>
void sort_copy(const T* v, i64 n, T* out) {
  if constexpr (std::is_same_v<T, double> || std::is_same_v<T, std::int64_t>) {
    if (n > 1 && vector_code() && vector_sort(v, n, out)) return;
  }
  std::copy(v, v + n, out);
  numpy_sort(out, n);
}

template <class T>
struct Facts {
  using K = Keys<T>;
  using U = typename K::U;

  i64 nans = 0, descents = 0;  // descents: neighbours out of order
  U nan_bits = 0;              // of the first NaN
  bool nans_differ = false, plus_zero = false, minus_zero = false;

  // Zeros of both signs: which of them comes first is up to numpy's algorithm.
  bool zeros_differ() const { return plus_zero && minus_zero; }

  Facts(const T* v, i64 n) {
    std::mutex mutex;
    run_ranges(tasks_for(n), n, [&](int, i64 lo, i64 hi) {
      Facts f;
      if constexpr (K::kReal) {
        U plus = 0, minus = 0, nan_or = 0, nan_and = ~U{0};
        for (i64 i = lo; i < hi; ++i) {
          const U b = std::bit_cast<U>(v[i]);
          const U mask = K::nan(v[i]) ? ~U{0} : 0;
          f.nans += mask & 1;
          nan_or |= b & mask;
          nan_and &= b | ~mask;
          plus |= b == 0;
          minus |= b == K::kTop;
        }
        f.plus_zero = plus != 0;
        f.minus_zero = minus != 0;
        f.nan_bits = nan_or;
        f.nans_differ = f.nans > 0 && nan_or != nan_and;
      }
      for (i64 i = std::max<i64>(lo, 1); i < hi; ++i) f.descents += v[i] < v[i - 1];
      std::lock_guard<std::mutex> lock(mutex);
      merge(f);
    });
  }

 private:
  Facts() = default;
  void merge(const Facts& f) {
    nans_differ |= f.nans_differ || (nans && f.nans && nan_bits != f.nan_bits);
    if (f.nans) nan_bits = f.nan_bits;
    nans += f.nans;
    descents += f.descents;
    plus_zero |= f.plus_zero;
    minus_zero |= f.minus_zero;
  }
};

// Keys of `count` rows spread over the array, sorted, NaN left out.
template <class T>
std::vector<typename Keys<T>::U> sample_keys(const T* v, i64 n, i64 count) {
  std::vector<typename Keys<T>::U> found;
  found.reserve(static_cast<std::size_t>(count));
  u64 state = 0x9E3779B97F4A7C15ull;
  const i64 step = std::max<i64>(n / count, 1);
  for (i64 at = 0; at + step <= n; at += step) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const T x = v[at + static_cast<i64>((state >> 33) % static_cast<u64>(step))];
    if (!Keys<T>::nan(x)) found.push_back(Keys<T>::of(x));
  }
  sort_run(found.data(), static_cast<i64>(found.size()));
  return found;
}

// Deals the rows out to buckets of ascending ranges of values, keeping their
// order inside a bucket. NaN has the last bucket.
template <class T>
class Buckets {
  using K = Keys<T>;
  using U = typename K::U;

 public:
  Buckets(const T* v, i64 n, int levels) : n_(n), tasks_(tasks_for(n)), levels_(levels), id_(room<std::uint16_t>(n)) {
    const std::size_t width = std::size_t{1} << levels;
    const auto sample = sample_keys(v, n, static_cast<i64>(width) * 32);
    std::vector<U> cuts;
    for (std::size_t c = 1; c < width && !sample.empty(); ++c) cuts.push_back(sample[c * sample.size() / width]);
    const std::size_t all = cuts.size();
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    // A value that fills a bucket gets one of its own.
    split_equal_ = cuts.size() < all;
    cuts.resize(width, ~U{0});
    std::vector<U> tree(width);
    fill(tree, cuts, 1, 0, width - 1);
    count_ = static_cast<int>(split_equal_ ? 2 * width : width);
    const std::size_t total = static_cast<std::size_t>(count_) + 1;
    at_.assign(static_cast<std::size_t>(tasks_) * total, 0);
    run_ranges(tasks_, n, [&](int t, i64 lo, i64 hi) {
      std::vector<i64> counts(total, 0);
      if (split_equal_) classify<true>(v, lo, hi, tree.data(), cuts.data(), counts.data());
      else classify<false>(v, lo, hi, tree.data(), cuts.data(), counts.data());
      std::copy(counts.begin(), counts.end(), at_.begin() + static_cast<std::ptrdiff_t>(total) * t);
    });
    start.assign(total + 1, 0);
    i64 sum = 0;
    for (std::size_t b = 0; b < total; ++b) {
      start[b] = sum;
      for (int t = 0; t < tasks_; ++t) sum += std::exchange(at_[static_cast<std::size_t>(t) * total + b], sum);
    }
    start[total] = sum;
  }

  int count() const { return count_; }                                 // without that of NaN
  bool one_value(int b) const { return split_equal_ && (b & 1) != 0; }
  i64 size(int b) const { return start[static_cast<std::size_t>(b) + 1] - start[static_cast<std::size_t>(b)]; }
  i64 valid() const { return start[static_cast<std::size_t>(count_)]; }

  // put(place, row) for every row.
  template <class Put>
  void deal(Put&& put) const {
    const std::size_t total = static_cast<std::size_t>(count_) + 1;
    run_ranges(tasks_, n_, [&](int t, i64 lo, i64 hi) {
      const auto first = at_.begin() + static_cast<std::ptrdiff_t>(total) * t;
      std::vector<i64> at(first, first + static_cast<std::ptrdiff_t>(total));
      const std::uint16_t* id = id_.get();
      i64* place = at.data();
      for (i64 i = lo; i < hi; ++i) put(place[id[i]]++, i);
    });
  }

  // visit(row, bucket) for every row, in order within a task.
  template <class Visit>
  void each(Visit&& visit) const {
    run_ranges(tasks_, n_, [&](int t, i64 lo, i64 hi) { visit(t, lo, hi, id_.get()); });
  }
  int tasks() const { return tasks_; }

  std::vector<i64> start;  // of each bucket, and the end

 private:
  // A sorted array as an implicit search tree: the children of j are 2j, 2j + 1.
  static void fill(std::vector<U>& tree, const std::vector<U>& cuts, std::size_t j, std::size_t lo, std::size_t hi) {
    if (j >= tree.size()) return;
    const std::size_t mid = (lo + hi) / 2;
    tree[j] = cuts[mid];
    fill(tree, cuts, 2 * j, lo, mid);
    fill(tree, cuts, 2 * j + 1, mid + 1, hi);
  }

  template <bool Equal>
  void classify(const T* v, i64 lo, i64 hi, const U* tree, const U* cuts, i64* counts) {
    constexpr int kLanes = 8;  // searches side by side, which hides their latency
    const std::size_t width = std::size_t{1} << levels_;
    std::uint16_t* id = id_.get();
    const auto finish = [&](i64 i, [[maybe_unused]] U key, std::size_t j) {
      std::size_t b = j - width;
      if constexpr (Equal) b = 2 * b + (cuts[b] == key);
      if constexpr (K::kReal) b = K::nan(v[i]) ? static_cast<std::size_t>(count_) : b;
      id[i] = static_cast<std::uint16_t>(b);
      ++counts[b];
    };
    i64 i = lo;
    for (; i + kLanes <= hi; i += kLanes) {
      U key[kLanes];
      std::size_t j[kLanes];
      for (int l = 0; l < kLanes; ++l) {
        key[l] = K::of(v[i + l]);
        j[l] = 1;
      }
      for (int level = 0; level < levels_; ++level)
        for (int l = 0; l < kLanes; ++l) j[l] = 2 * j[l] + (tree[j[l]] < key[l]);
      for (int l = 0; l < kLanes; ++l) finish(i + l, key[l], j[l]);
    }
    for (; i < hi; ++i) {
      const U key = K::of(v[i]);
      std::size_t j = 1;
      for (int level = 0; level < levels_; ++level) j = 2 * j + (tree[j] < key);
      finish(i, key, j);
    }
  }

  const i64 n_;
  const int tasks_, levels_;
  int count_ = 0;
  bool split_equal_ = false;
  std::unique_ptr<std::uint16_t[]> id_;
  std::vector<i64> at_;  // task x bucket: where the task writes its first row
};

// Buckets that fit in a core's own cache.
inline int levels_for(i64 n) { return std::clamp(static_cast<int>(std::bit_width(static_cast<u64>(n >> 13))), 3, 10); }

}  // namespace turbo
