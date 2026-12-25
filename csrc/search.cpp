// A table of cells of equal width tells where to start: a lookup then reads
// two places in memory, not one for every halving of the array.
#include "search.h"

#include <cmath>

#include "stream.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#define TURBO_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#elif defined(__GNUC__)
#define TURBO_PREFETCH(p) __builtin_prefetch(p)
#else
#define TURBO_PREFETCH(p) ((void)0)
#endif

namespace turbo {
namespace {

constexpr int kBatch = 64;  // lookups side by side, which hides their latency

// Cells by value. Neither a rounded difference nor a rounded product changes
// the order of two numbers.
template <class T>
struct ByValue {
  T low, factor, top;
  bool set(T first, T last, i64 cells) {
    low = first;
    top = static_cast<T>(cells - 1);
    factor = static_cast<T>(cells) / (last - first);
    return last - first <= std::numeric_limits<T>::max() && factor <= std::numeric_limits<T>::max();
  }
  u32 operator()(T v) const {
    T x = (v - low) * factor;
    x = x > 0 ? x : 0;  // NaN: any cell will do
    x = x < top ? x : top;
    return static_cast<u32>(static_cast<std::int32_t>(x));
  }
};

// Cells by key: for integers, and for numbers of very different sizes.
template <class T>
struct ByKey {
  using K = Keys<T>;
  using U = typename K::U;
  U low;
  int shift;
  u32 top;
  void set(T first, T last, i64 cells) {
    low = K::of(first);
    shift = std::max(0, static_cast<int>(std::bit_width(static_cast<U>(K::of(last) - low))) - std::countr_zero(static_cast<u64>(cells)));
    top = static_cast<u32>(cells - 1);
  }
  u32 operator()(T v) const {
    const U key = K::of(v), cell = static_cast<U>((key > low ? key - low : 0) >> shift);
    return cell < top ? static_cast<u32>(cell) : top;
  }
};

template <class T>
bool in_order(const T* grid, i64 m) {
  std::atomic<bool> fine{true};
  run_ranges(tasks_for(m), m, [&](int, i64 lo, i64 hi) {
    bool here = lo > 0 || grid[0] == grid[0];
    for (i64 i = std::max<i64>(lo, 1); i < hi; ++i) here &= grid[i - 1] <= grid[i];
    if (!here) fine = false;
  });
  return fine;
}

// first[c] = how many items lie in the cells before c.
template <class T>
class Cells {
 public:
  Cells(const T* grid, i64 m)
      : count_(static_cast<i64>(std::bit_ceil(static_cast<u64>(m < 4096 ? 4 * m : m)))), first_(room<u32>(count_ + 1)) {
    if constexpr (Keys<T>::kReal) {
      if (by_value_.set(grid[0], grid[m - 1], count_)) {
        fill(by_value_, grid, m);
        most_ = most();
        if (most_ <= 16) return;
      }
    }
    const i64 before = most_;
    by_key_.set(grid[0], grid[m - 1], count_);
    fill(by_key_, grid, m);
    most_ = most();
    keyed_ = true;
    if (before && before <= most_) {
      fill(by_value_, grid, m);
      most_ = before;
      keyed_ = false;
    }
  }

  i64 most_items() const { return most_; }
  const u32* first() const { return first_.get(); }
  template <class F>
  void with_cell(F&& f) const {
    if (keyed_) f(by_key_);
    else f(by_value_);
  }

 private:
  template <class Cell>
  void fill(const Cell& cell, const T* grid, i64 m) {
    u32* first = first_.get();
    run_ranges(tasks_for(m), m, [&](int, i64 lo, i64 hi) {
      i64 done = lo ? static_cast<i64>(cell(grid[lo - 1])) : -1;
      for (i64 i = lo; i < hi; ++i)
        for (const i64 c = cell(grid[i]); done < c;) first[++done] = static_cast<u32>(i);
      if (hi == m)
        while (done < count_) first[++done] = static_cast<u32>(m);
    });
  }
  i64 most() const {
    u32 found = 0;
    for (i64 c = 0; c < count_; ++c) found = std::max(found, first_[static_cast<std::size_t>(c) + 1] - first_[static_cast<std::size_t>(c)]);
    return found;
  }

  const i64 count_;
  std::unique_ptr<u32[]> first_;
  i64 most_ = 0;
  bool keyed_ = false;
  std::conditional_t<Keys<T>::kReal, ByValue<T>, ByKey<T>> by_value_{};
  ByKey<T> by_key_{};
};

// place(k, count): count of the m items that are not above v[k] (or below it).
// `item(i)` is the i-th of the items; `span` of them past the end may be read.
template <bool kRight, class T, class Cell, class Item, class Place>
void look_up(const Cell& cell, const u32* first, i64 m, i64 span, i64 last_start, const T* v, i64 n, Item&& item, Place&& place) {
  u32 at[kBatch];
  for (i64 done = 0; done < n; done += kBatch) {
    const int length = static_cast<int>(std::min<i64>(kBatch, n - done));
    const T* key = v + done;
    for (int k = 0; k < length; ++k) at[k] = cell(key[k]);
    for (int k = 0; k < length; ++k) TURBO_PREFETCH(first + at[k]);
    for (int k = 0; k < length; ++k) {
      at[k] = std::min(first[at[k]], static_cast<u32>(last_start));
      TURBO_PREFETCH(item(at[k]));
    }
    for (int k = 0; k < length; ++k) {
      i64 count = at[k];
      const T x = key[k];
      for (i64 half = (span + 1) / 2; half > 0; half /= 2) {
        const T other = *item(count + half - 1);
        count += (kRight ? other <= x : other < x) ? half : 0;
      }
      place(done + k, std::min(count, m));
    }
  }
}

}  // namespace

template <class T>
bool search(const T* grid, i64 m, const T* v, i64 n, bool right, i64* out) {
  if (m < 1 || m >= i64{1} << 31 || !in_order(grid, m)) return false;
  const Cells<T> cells(grid, m);
  const i64 span = static_cast<i64>(std::bit_ceil(static_cast<u64>(cells.most_items()) + 1)) - 1;
  std::unique_ptr<T[]> longer;
  if (span > m) {
    longer = room<T>(m + span);
    std::copy(grid, grid + m, longer.get());
    std::fill_n(longer.get() + m, span, grid[m - 1]);
    grid = longer.get();
  }
  const i64 last_start = span > m ? m : m - span;
  const bool past = worth_streaming(static_cast<std::size_t>(n) * (sizeof(T) + sizeof(i64)));
  cells.with_cell([&](const auto& cell) {
    run_ranges(pieces_for(n), n, [&](int, i64 lo, i64 hi) {
      write_blocks(out, lo, hi, past, [&](i64* to, i64 i, i64 end) {
        const auto item = [&](i64 k) { return grid + k; };
        const auto place = [&](i64 k, i64 count) { to[k] = Keys<T>::nan(v[i + k]) ? m : count; };
        if (right) look_up<true>(cell, cells.first(), m, span, last_start, v + i, end - i, item, place);
        else look_up<false>(cell, cells.first(), m, span, last_start, v + i, end - i, item, place);
      });
    });
  });
  return true;
}

namespace {

// a * b + c, rounded once or twice.
template <bool kOnce>
inline double add_product(double a, double b, double c) {
  if constexpr (kOnce) return std::fma(a, b, c);
  else return a * b + c;
}

template <bool kOnce>
bool interpolate(const double* at, const double* value, i64 m, const double* x, i64 n, double low, double high, double* out) {
  if (m < 2 || m >= i64{1} << 31 || !in_order(at, m)) return false;
  if (m <= 16 * n && in_order(x, n)) {  // both walk forward together
    const double first = at[0], last = at[m - 1];
    const bool past = worth_streaming(static_cast<std::size_t>(n + m) * 2 * sizeof(double));
    run_ranges(pieces_for(n), n, [&](int, i64 lo, i64 hi) {
      i64 j = std::max<i64>(std::upper_bound(at, at + m, x[lo]) - at, 1) - 1;  // the last point not above x
      i64 known = -1;
      double slope = 0;
      write_blocks(out, lo, hi, past, [&](double* to, i64 i, i64 end) {
        for (; i < end; ++i, ++to) {
          const double v = x[i];
          while (j + 1 < m && at[j + 1] <= v) ++j;
          if (v < first || v > last) {
            *to = v < first ? low : high;
          } else if (j + 1 == m || v == at[j]) {
            *to = value[j];
          } else {
            if (known != j) slope = (value[j + 1] - value[j]) / (at[j + 1] - at[j]);
            known = j;
            double y = add_product<kOnce>(slope, v - at[j], value[j]);
            if (y != y) [[unlikely]] {
              y = add_product<kOnce>(slope, v - at[j + 1], value[j + 1]);
              if (y != y && value[j] == value[j + 1]) y = value[j];
            }
            *to = y;
          }
        }
      });
    });
    return true;
  }
  const Cells<double> cells(at, m);
  const i64 span = static_cast<i64>(std::bit_ceil(static_cast<u64>(cells.most_items()) + 1)) - 1;
  // All that a lookup needs in one line of the cache.
  struct alignas(32) Point {
    double x, y, slope;
  };
  const auto points = room<Point>(m + span);
  run_ranges(tasks_for(4 * m), m, [&](int, i64 lo, i64 hi) {
    for (i64 k = lo; k < hi; ++k) points[static_cast<std::size_t>(k)] = {at[k], value[k], k + 1 < m ? (value[k + 1] - value[k]) / (at[k + 1] - at[k]) : 0.0};
  });
  std::fill_n(points.get() + m, span, points[static_cast<std::size_t>(m) - 1]);
  const Point* p = points.get();
  const double first = at[0], last = at[m - 1];
  const bool past = worth_streaming(static_cast<std::size_t>(n) * 2 * sizeof(double));
  cells.with_cell([&](const auto& cell) {
    run_ranges(pieces_for(n), n, [&](int, i64 lo, i64 hi) {
      write_blocks(out, lo, hi, past, [&](double* to, i64 i, i64 end) {
        const double* from = x + i;
        const auto place = [&](i64 k, i64 count) {
          const i64 j = std::max<i64>(count, 1) - 1;
          const double v = from[k];
          double y = add_product<kOnce>(p[j].slope, v - p[j].x, p[j].y);
          y = v == p[j].x ? p[j].y : y;
          y = v < first ? low : y;
          y = v > last ? high : y;
          if (y != y) [[unlikely]] {
            if (v != v) {
              y = v;
            } else if (v >= first && v <= last && v != p[j].x) {  // from the other end, as numpy tries it
              y = add_product<kOnce>(p[j].slope, v - p[j + 1].x, p[j + 1].y);
              if (y != y && p[j].y == p[j + 1].y) y = p[j].y;
            }
          }
          to[k] = y;
        };
        look_up<true>(cell, cells.first(), m, span, m, from, end - i, [&](i64 k) { return &p[k].x; }, place);
      });
    });
  });
  return true;
}

}  // namespace

bool interpolate(const double* at, const double* value, i64 m, const double* x, i64 n, double low, double high, bool once, double* out) {
  return once ? interpolate<true>(at, value, m, x, n, low, high, out) : interpolate<false>(at, value, m, x, n, low, high, out);
}

#define TURBO_INSTANTIATE(T) template bool search<T>(const T*, i64, const T*, i64, bool, i64*);
TURBO_INSTANTIATE(double)
TURBO_INSTANTIATE(float)
TURBO_INSTANTIATE(std::int64_t)
TURBO_INSTANTIATE(std::int32_t)
TURBO_INSTANTIATE(std::uint64_t)
TURBO_INSTANTIATE(std::uint32_t)

}  // namespace turbo
