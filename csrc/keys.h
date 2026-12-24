// Values as unsigned integers in numpy's sorting order, and buckets of them.
#pragma once

#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "loops.h"
#include "parallel.h"
#include "stream.h"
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
inline int (*g_argsort[2])(void*, std::ptrdiff_t*, std::ptrdiff_t, void*) = {};  // its default and its stable one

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

// What has to be known about an array before a kernel may touch it.
template <class T>
struct Facts {
  using U = typename Keys<T>::U;
  i64 nans = 0;
  U nan_bits = 0;  // of a NaN
  bool nans_differ = false, plus_zero = false, minus_zero = false;

  Facts() = default;
  explicit Facts(const Seen& seen)
      : nans(seen.nans), nan_bits(static_cast<U>(seen.nan_or)), nans_differ(seen.nans > 0 && seen.nan_or != seen.nan_and),
        plus_zero(seen.plus_zero), minus_zero(seen.minus_zero) {}

  // Zeros of both signs: which of them comes first is up to numpy's algorithm.
  bool zeros_differ() const { return plus_zero && minus_zero; }
};

// Up or down nearly everywhere: numpy's stable sorts take little more than
// one pass then.
template <class T>
bool nearly_sorted(const T* v, i64 n) {
  constexpr i64 kWindow = 32, kPlaces = 16, kFew = 64;
  if (n > 2 * kWindow * kPlaces) {
    i64 down = 0;
    for (i64 p = 0; p < kPlaces; ++p) {
      const T* x = v + (n - kWindow) / (kPlaces - 1) * p;
      for (i64 i = 1; i < kWindow; ++i) down += x[i] < x[i - 1];
    }
    if (down > kPlaces && down < (kWindow - 2) * kPlaces) return false;
  }
  std::atomic<i64> all{0};
  run_ranges(tasks_for(n), n, [&](int, i64 lo, i64 hi) {
    i64 down = 0;
    for (i64 i = std::max<i64>(lo, 1); i < hi; ++i) down += v[i] < v[i - 1];
    all += down;
  });
  return all <= kFew || all >= n - 1 - kFew;
}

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
//
// One pass over the array puts every row into one of many narrow cells of
// equal width and counts them; a bucket is then a run of cells with about
// `each` rows. Where values crowd in few cells, a sample is cut into equal
// parts instead, and a search tree finds the part of a row.
template <class T>
class Buckets {
  using K = Keys<T>;
  using U = typename K::U;

 public:
  Buckets(const T* v, i64 n, i64 each, const std::vector<U>& sample)
      : n_(n), tasks_(threads() < 2 ? 1 : static_cast<int>(std::clamp<i64>(n / kGrain, 1, 2 * threads()))), id_(room<std::uint16_t>(n)) {
    each = std::max(each, n >> 10);
    if (choose_cells(sample)) deal_cells(v, each);
    else deal_parts(v, each);
  }
  Buckets(const T* v, i64 n, i64 each) : Buckets(v, n, each, sample_keys(v, n, kSample)) {}

  static constexpr i64 kSample = 2048;
  Facts<T> facts;
  std::vector<i64> start;  // of each bucket, and the end

  int count() const { return count_; }  // without that of NaN
  bool one_value(int b) const { return single_[static_cast<std::size_t>(b)] != 0; }
  bool all_of_one_value() const { return std::find(single_.begin(), single_.end(), char{0}) == single_.end(); }
  i64 size(int b) const { return start[static_cast<std::size_t>(b) + 1] - start[static_cast<std::size_t>(b)]; }
  i64 valid() const { return start[static_cast<std::size_t>(count_)]; }
  int tasks() const { return tasks_; }

  // Of a bucket of one value, where all of them are.
  U key(int b) const { return static_cast<U>(map_.base + first_cell_[static_cast<std::size_t>(b)]); }

  // Bounds of the keys in each bucket, both of them possible.
  struct Bounds {
    std::vector<U> low, high;
  };
  Bounds bounds() const {
    const std::size_t count = static_cast<std::size_t>(count_);
    Bounds b{std::vector<U>(count), std::vector<U>(count)};
    if (!cuts_.empty()) {
      for (std::size_t k = 0; k < count; ++k) {
        const std::size_t part = split_equal_ ? k / 2 : k;
        b.high[k] = cuts_[part];
        b.low[k] = part ? static_cast<U>(cuts_[part - 1] + 1) : U{0};
        if (split_equal_ && k % 2) b.low[k] = b.high[k];
      }
      return b;
    }
    // The first key of a cell, by halving: exact, however the cell was computed.
    const U least = K::kReal ? K::of(-std::numeric_limits<T>::infinity()) : U{0};
    const U most = K::kReal ? K::of(std::numeric_limits<T>::infinity()) : ~U{0};
    run_ranges(tasks_for(static_cast<i64>(count) * 512), static_cast<i64>(count), [&](int, i64 from, i64 to) {
      for (i64 k = from; k < to; ++k) {
        U lo = least, hi = most;
        while (lo < hi) {
          const U mid = lo + (hi - lo) / 2;
          if (cell(mid) >= first_cell_[static_cast<std::size_t>(k)]) hi = mid;
          else lo = mid + 1;
        }
        b.low[static_cast<std::size_t>(k)] = lo;
      }
    });
    for (std::size_t k = 0; k < count; ++k) b.high[k] = k + 1 < count ? static_cast<U>(b.low[k + 1] - 1) : most;
    return b;
  }

  // to[place] = make(bucket, row) for every row. Lines of the cache are filled
  // before they are written: with hundreds of buckets a row at a time would
  // wait for one line and one page after the other.
  template <class R, class Make>
  void deal(R* to, Make&& make) const {
    constexpr i64 kPer = static_cast<i64>(kCacheLine / sizeof(R));
    struct alignas(kCacheLine) Line {
      R item[kPer];
    };
    const std::size_t total = static_cast<std::size_t>(count_) + 1;
    const i64 offset = static_cast<i64>(reinterpret_cast<std::uintptr_t>(to) / sizeof(R)) & (kPer - 1);
    const bool past = worth_streaming(static_cast<std::size_t>(n_) * (sizeof(R) + sizeof(T)));
    run_ranges(tasks_, n_, [&](int t, i64 lo, i64 hi) {
      const i64* first = at_.data() + static_cast<std::ptrdiff_t>(total) * t;
      std::vector<i64> next(first, first + total);
      const auto lines = std::make_unique_for_overwrite<Line[]>(total);
      const std::uint16_t *id = id_.get(), *bucket = bucket_.data();
      for (i64 i = lo; i < hi; ++i) {
        const std::size_t b = bucket[id[i]];
        const i64 place = next[b]++, slot = (place + offset) & (kPer - 1);
        lines[b].item[slot] = make(b, i);
        if (slot != kPer - 1) continue;
        const i64 begin = place - (kPer - 1);
        if (begin < first[b]) std::copy(lines[b].item + (first[b] - begin), lines[b].item + kPer, to + first[b]);
        else if (past) stream(to + begin, lines[b].item, kCacheLine);
        else std::memcpy(to + begin, lines[b].item, kCacheLine);
      }
      for (std::size_t b = 0; b < total; ++b) {
        const i64 left = (next[b] + offset) & (kPer - 1), begin = next[b] - left;
        for (i64 k = std::max(begin, first[b]); k < next[b]; ++k) to[k] = lines[b].item[k - begin];
      }
      if (past) stream_end();
    });
  }

  // visit(task, lo, hi, id) with bucket()[id[i]] the bucket of row i.
  template <class Visit>
  void each(Visit&& visit) const {
    run_ranges(tasks_, n_, [&](int t, i64 lo, i64 hi) { visit(t, lo, hi, id_.get()); });
  }
  const std::vector<std::uint16_t>& bucket() const { return bucket_; }

 private:
  static constexpr u32 kCells = 4096;
  static constexpr i64 kPart = 2048;  // rows read at a time

  // The cell of a key, one number at a time.
  u32 cell(U key) const {
    std::uint16_t found;
    Seen seen;
    const T v = K::back(key);
    loops<T>().cells(&v, 1, map_, &found, seen);
    return found;
  }

  // Whether cells of equal width hold few enough rows each.
  bool choose_cells(const std::vector<U>& sample) {
    map_.last = kCells - 1;
    if (sample.empty()) return true;
    const auto even = [&] {
      std::size_t run = 0, most = 0;
      u32 last = ~u32{0};
      for (const U key : sample) {
        const u32 c = cell(key);
        run = c == last ? run + 1 : 1;
        last = c;
        most = std::max(most, run);
      }
      return most <= std::max<std::size_t>(8, sample.size() / 160);
    };
    if constexpr (K::kReal) {
      const T low = K::back(sample.front()), high = K::back(sample.back());
      map_.low = low;
      map_.factor = static_cast<T>(kCells) / (high - low);
      constexpr T kLargest = std::numeric_limits<T>::max() / 4;
      map_.by_value = high - low <= kLargest && map_.factor <= kLargest;
      if (map_.by_value && even()) return true;
      map_.by_value = false;
    }
    // One below the lowest, so that the first cell and the last are for what
    // the sample has missed.
    map_.base = sample.front() ? sample.front() - 1 : 0;
    const u64 range = static_cast<u64>(sample.back()) - map_.base + 1;
    map_.shift = std::max(0, static_cast<int>(std::bit_width(range)) - std::countr_zero(kCells));
    if (range == 0) map_.shift = 64 - std::countr_zero(kCells);
    exact_ = map_.shift == 0;
    if (exact_ && range + 2 < kCells / 2) {  // room on either side for what the sample has missed
      map_.last = kCells / 2 - 1;
      map_.base -= std::min(map_.base, static_cast<U>((map_.last - range) / 2));
    }
    return exact_ || even();
  }

  void deal_cells(const T* v, i64 each) {
    const std::size_t cells = map_.last + std::size_t{1}, all = cells + 1;
    std::vector<u32> counts(static_cast<std::size_t>(tasks_) * all, 0);
    std::vector<Seen> seen(static_cast<std::size_t>(tasks_));
    run_ranges(tasks_, n_, [&](int t, i64 lo, i64 hi) {
      std::vector<u32> mine(all, 0);
      Seen here;
      for (i64 i = lo; i < hi; i += kPart) {
        const i64 end = std::min(i + kPart, hi);
        loops<T>().cells(v + i, end - i, map_, id_.get() + i, here);
        for (i64 k = i; k < end; ++k) ++mine[id_[static_cast<std::size_t>(k)]];
      }
      std::copy(mine.begin(), mine.end(), counts.begin() + static_cast<std::ptrdiff_t>(all) * t);
      seen[static_cast<std::size_t>(t)] = here;
    });
    join(seen);
    std::vector<i64> whole(all, 0);
    for (std::size_t t = 0; t < static_cast<std::size_t>(tasks_); ++t)
      for (std::size_t c = 0; c < all; ++c) whole[c] += counts[t * all + c];
    // Runs of cells; cells of one value each stay apart if they are few.
    bucket_.resize(all);
    const bool apart = exact_ && cells <= kCells / 2;
    i64 sum = 0;
    std::size_t width = 0;
    for (std::size_t c = 0; c < cells; ++c) {
      if (c == 0 || apart || (sum > 0 && sum + whole[c] > each)) {
        first_cell_.push_back(static_cast<u32>(c));
        sum = 0, width = 0;
      }
      sum += whole[c];
      ++width;
      bucket_[c] = static_cast<std::uint16_t>(first_cell_.size() - 1);
      const char single = exact_ && (whole[c] == 0 || (c > 0 && c < map_.last));
      if (width == 1) single_.push_back(single);
      else single_.back() = 0;
    }
    count_ = static_cast<int>(first_cell_.size());
    bucket_[cells] = static_cast<std::uint16_t>(count_);
    at_.assign(static_cast<std::size_t>(tasks_) * (first_cell_.size() + 1), 0);
    run_ranges(std::min(tasks_, 8), tasks_, [&](int, i64 lo, i64 hi) {
      for (i64 t = lo; t < hi; ++t) {
        i64* to = at_.data() + t * (count_ + 1);
        const u32* from = counts.data() + static_cast<std::size_t>(t) * all;
        for (std::size_t c = 0; c < all; ++c) to[bucket_[c]] += from[c];
      }
    });
    find_starts();
  }

  void deal_parts(const T* v, i64 each) {
    exact_ = false;
    const int levels = std::clamp(static_cast<int>(std::bit_width(static_cast<u64>(n_ / each))), 3, 10);
    const std::size_t width = std::size_t{1} << levels;
    const auto sample = sample_keys(v, n_, static_cast<i64>(width) * 32);
    for (std::size_t c = 1; c < width && !sample.empty(); ++c) cuts_.push_back(sample[c * sample.size() / width]);
    const std::size_t all = cuts_.size();
    cuts_.erase(std::unique(cuts_.begin(), cuts_.end()), cuts_.end());
    // A value that fills a bucket gets one of its own.
    split_equal_ = cuts_.size() < all;
    cuts_.resize(width, ~U{0});
    std::vector<U> tree(width);
    fill(tree, 1, 0, width - 1);
    count_ = static_cast<int>(split_equal_ ? 2 * width : width);
    const std::size_t total = static_cast<std::size_t>(count_) + 1;
    single_.resize(static_cast<std::size_t>(count_));
    for (std::size_t b = 0; b < single_.size(); ++b) single_[b] = split_equal_ && b % 2;
    bucket_.resize(total);
    for (std::size_t b = 0; b < total; ++b) bucket_[b] = static_cast<std::uint16_t>(b);
    at_.assign(static_cast<std::size_t>(tasks_) * total, 0);
    std::vector<Seen> seen(static_cast<std::size_t>(tasks_));
    run_ranges(tasks_, n_, [&](int t, i64 lo, i64 hi) {
      std::vector<i64> counts(total, 0);
      Seen here;
      for (i64 i = lo; i < hi; i += kPart) {
        const i64 end = std::min(i + kPart, hi);
        if constexpr (K::kReal) loops<T>().cells(v + i, end - i, map_, id_.get() + i, here);  // for what it sees
        if (split_equal_) classify<true>(v, i, end, levels, tree.data(), counts.data());
        else classify<false>(v, i, end, levels, tree.data(), counts.data());
      }
      std::copy(counts.begin(), counts.end(), at_.begin() + static_cast<std::ptrdiff_t>(total) * t);
      seen[static_cast<std::size_t>(t)] = here;
    });
    join(seen);
    find_starts();
  }

  void join(const std::vector<Seen>& seen) {
    Seen all;
    for (const Seen& s : seen) {
      all.nans += s.nans;
      all.nan_or |= s.nan_or;
      all.nan_and &= s.nan_and;
      all.plus_zero |= s.plus_zero;
      all.minus_zero |= s.minus_zero;
    }
    facts = Facts<T>(all);
  }

  // From how many rows each task has for a bucket to where it writes them.
  void find_starts() {
    const std::size_t total = static_cast<std::size_t>(count_) + 1;
    start.assign(total + 1, 0);
    i64 sum = 0;
    for (std::size_t b = 0; b < total; ++b) {
      start[b] = sum;
      for (std::size_t t = 0; t < static_cast<std::size_t>(tasks_); ++t) sum += std::exchange(at_[t * total + b], sum);
    }
    start[total] = sum;
  }

  // A sorted array as an implicit search tree: the children of j are 2j, 2j + 1.
  void fill(std::vector<U>& tree, std::size_t j, std::size_t lo, std::size_t hi) const {
    if (j >= tree.size()) return;
    const std::size_t mid = (lo + hi) / 2;
    tree[j] = cuts_[mid];
    fill(tree, 2 * j, lo, mid);
    fill(tree, 2 * j + 1, mid + 1, hi);
  }

  template <bool Equal>
  void classify(const T* v, i64 lo, i64 hi, int levels, const U* tree, i64* counts) {
    constexpr int kLanes = 8;  // searches side by side, which hides their latency
    const std::size_t width = std::size_t{1} << levels;
    std::uint16_t* id = id_.get();
    const U* cuts = cuts_.data();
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
      for (int level = 0; level < levels; ++level)
        for (int l = 0; l < kLanes; ++l) j[l] = 2 * j[l] + (tree[j[l]] < key[l]);
      for (int l = 0; l < kLanes; ++l) finish(i + l, key[l], j[l]);
    }
    for (; i < hi; ++i) {
      const U key = K::of(v[i]);
      std::size_t j = 1;
      for (int level = 0; level < levels; ++level) j = 2 * j + (tree[j] < key);
      finish(i, key, j);
    }
  }

  const i64 n_;
  const int tasks_;
  int count_ = 0;
  CellMap<T> map_;
  bool exact_ = false, split_equal_ = false;
  std::unique_ptr<std::uint16_t[]> id_;  // of the cell, or of the part
  std::vector<std::uint16_t> bucket_;    // of the cell
  std::vector<u32> first_cell_;          // of the bucket
  std::vector<char> single_;             // whether the bucket has one value
  std::vector<U> cuts_;                  // highest keys of the parts
  std::vector<i64> at_;                  // task x bucket: where the task writes its first row
};

// Items of a bucket that a core sorts in its first cache.
constexpr i64 kLeaf = 4096;

}  // namespace turbo
