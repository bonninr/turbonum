#include "order.h"

#include <cmath>
#include <cstring>

namespace turbo {
namespace {

constexpr i64 kMaxRows = i64{1} << 32;  // row numbers take 32 bits here

// What numpy's sort leaves of NaNs with these bits: some versions of it write
// their own. False if that differs from place to place.
template <class T>
bool sorted_nan(typename Keys<T>::U bits, T& out) {
  T v[256];
  for (int i = 0; i < 256; ++i) v[i] = i % 2 ? static_cast<T>(255 - i) : std::bit_cast<T>(bits);
  numpy_sort(v, 256);
  out = v[128];
  for (int i = 128; i < 256; ++i)
    if (std::memcmp(&v[i], &out, sizeof(T)) != 0 || !Keys<T>::nan(v[i])) return false;
  return true;
}

u64 mix(u64 x) {
  x *= 0x9E3779B97F4A7C15ull;
  return x ^ (x >> 32);
}

// Rows that share a bucket, as numbers to sort: the distance of the key from
// the lowest one in the bucket, less its last bits where there is no room, and
// the row below it.
template <class T>
class Records {
  using K = Keys<T>;
  using U = typename K::U;

 public:
  Records(const Buckets<T>& buckets, i64 n) : bits_(std::max(1, static_cast<int>(std::bit_width(static_cast<u64>(n - 1))))) {
    const auto bounds = buckets.bounds();
    const std::size_t count = static_cast<std::size_t>(buckets.count());
    low_ = bounds.low;
    low_.push_back(0);
    drop_.assign(count + 1, 0);
    keep_.assign(count + 1, 0);
    for (std::size_t b = 0; b < count; ++b) {
      if (buckets.one_value(static_cast<int>(b))) continue;
      const int width = static_cast<int>(std::bit_width(static_cast<u64>(bounds.high[b] - bounds.low[b])));
      drop_[b] = std::max(0, width + bits_ - 64);
      keep_[b] = ~u64{0};
    }
  }
  u64 make(std::size_t b, T v, i64 row) const {
    return (static_cast<u64>(static_cast<U>(K::of(v) - low_[b])) >> drop_[b] & keep_[b]) << bits_ | static_cast<u64>(row);
  }
  u64 row(u64 record) const { return record & ((u64{1} << bits_) - 1); }

  // Sorts a bucket. True if there are equal keys in it.
  bool sort(const T* v, std::size_t b, u64* r, i64 m) const {
    if (m < 2) return false;
    if (!keep_[b]) return true;
    sort_run(r, m);
    return order_equal(v, r, m, bits_, drop_[b]);
  }

  // Puts records in order whose keys differ, if at all, in the bits left out.
  static bool order_equal(const T* v, u64* r, i64 m, int bits, int drop) {
    const u64 mask = (u64{1} << bits) - 1;
    bool ties = false;
    for (i64 i = 0, j = 0; i < m; i = j) {
      for (j = i + 1; j < m && r[j] >> bits == r[i] >> bits;) ++j;
      if (j - i == 1) continue;
      if (drop == 0) {
        ties = true;
        continue;
      }
      const auto key = [&](u64 record) { return K::of(v[record & mask]); };
      bool differ = false;
      for (i64 k = i + 1; k < j; ++k) differ |= key(r[k]) != key(r[k - 1]);
      if (differ)
        std::sort(r + i, r + j, [&](u64 a, u64 c) {
          const U x = key(a), y = key(c);
          return x != y ? x < y : a < c;
        });
      for (i64 k = i + 1; k < j && !ties; ++k) ties = key(r[k]) == key(r[k - 1]);
    }
    return ties;
  }

 private:
  int bits_;
  std::vector<U> low_;
  std::vector<int> drop_;
  std::vector<u64> keep_;
};

}  // namespace

template <class T>
bool sort_values(const T* v, i64 n, bool stable, T* out) {
  using K = Keys<T>;
  if (stable && nearly_sorted(v, n)) return false;
  const Buckets<T> buckets(v, n, kLeaf);
  const Facts<T>& facts = buckets.facts;
  if (facts.zeros_differ() || facts.nans_differ) return false;
  T nan{};
  if constexpr (K::kReal) {
    if (stable) nan = std::bit_cast<T>(facts.nan_bits);
    else if (facts.nans && !sorted_nan<T>(facts.nan_bits, nan)) return false;
  }
  buckets.deal(out, [&](std::size_t, i64 i) { return v[i]; });
  run_checked(buckets.count(), [&](int b) {
    if (!buckets.one_value(b)) sort_run(out + buckets.start[static_cast<std::size_t>(b)], buckets.size(b));
  });
  std::fill(out + buckets.valid(), out + n, nan);
  return true;
}

template <class T>
void sort_rows(const T* v, i64 rows, i64 length, T* out) {
  run_ranges(static_cast<int>(std::min<i64>(pieces_for(rows * length), rows)), rows, [&](int, i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) sort_copy(v + r * length, length, out + r * length);
  });
}

template <class T>
bool argsort_rows(const T* v, i64 rows, i64 length, bool stable, i64* out) {
  static_assert(sizeof(std::ptrdiff_t) == sizeof(i64));
  const auto theirs = g_argsort<T>[stable];
  if (length < 2 || length >= kMaxRows || !theirs) return false;
  const int bits = static_cast<int>(std::bit_width(static_cast<u64>(length - 1)));
  std::atomic<bool> fine{true};
  run_ranges(static_cast<int>(std::min<i64>(pieces_for(rows * length), rows)), rows, [&](int, i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) {
      const T* x = v + r * length;
      i64* to = out + r * length;
      u64* record = reinterpret_cast<u64*>(to);
      const int drop = loops<T>().records(x, length, bits, record);
      if (drop >= 0) {
        sort_run(record, length);
        if (!Records<T>::order_equal(x, record, length, bits, drop) || stable) {
          for (i64 i = 0; i < length; ++i) record[i] &= (u64{1} << bits) - 1;
          continue;
        }
      }
      // NaN, or equal numbers whose order is up to numpy's algorithm.
      for (i64 i = 0; i < length; ++i) to[i] = i;
      if (theirs(const_cast<T*>(x), reinterpret_cast<std::ptrdiff_t*>(to), static_cast<std::ptrdiff_t>(length), nullptr) != 0) fine = false;
    }
  });
  return fine;
}

template <class T>
bool select_rows(const T* v, i64 rows, i64 length, const i64* places, i64 count, T* out) {
  std::atomic<bool> fine{true};
  run_ranges(static_cast<int>(std::min<i64>(pieces_for(rows * length), rows)), rows, [&](int, i64 lo, i64 hi) {
    std::vector<T> all, found(static_cast<std::size_t>(count));
    typename Keys<T>::U nan_bits = 0;
    bool nan_kept = false;
    for (i64 r = lo; r < hi && fine.load(std::memory_order_relaxed); ++r) {
      const T* x = v + r * length;
      if (!loops<T>().select(x, length, places, count, found.data())) {
        i64 nans = 0;
        bool plus = false, minus = false;
        if constexpr (Keys<T>::kReal) {
          for (i64 i = 0; i < length; ++i) {
            nans += x[i] != x[i];
            plus |= x[i] == 0 && !std::signbit(x[i]);
            minus |= x[i] == 0 && std::signbit(x[i]);
          }
        }
        all.resize(static_cast<std::size_t>(length));
        if (nans) {
          std::copy(x, x + length, all.begin());
          // numpy partitions the row, which leaves the bits of NaN alone; its sort
          // writes others on some processors.
          const auto bits = std::bit_cast<typename Keys<T>::U>(*std::find_if(x, x + length, [](T a) { return a != a; }));
          if (bits != nan_bits) {
            T left{};
            nan_kept = sorted_nan<T>(bits, left) && std::bit_cast<typename Keys<T>::U>(left) == bits;
            nan_bits = bits;
          }
          if (!nan_kept) {
            fine = false;
            break;
          }
          numpy_sort(all.data(), length);
        } else {
          sort_copy(x, length, all.data());
        }
        for (i64 k = 0; k < count; ++k) {
          found[static_cast<std::size_t>(k)] = all[static_cast<std::size_t>(places[k])];
          if (plus && minus && found[static_cast<std::size_t>(k)] == 0) fine = false;
        }
      }
      for (i64 k = 0; k < count; ++k) out[k * rows + r] = found[static_cast<std::size_t>(k)];
    }
  });
  return fine;
}

template <class T>
bool argsort(const T* v, i64 n, bool distinct, i64* out) {
  if (n >= kMaxRows || nearly_sorted(v, n)) return false;
  const auto sample = sample_keys(v, n, distinct ? 2 * Buckets<T>::kSample : Buckets<T>::kSample);
  if (distinct && std::adjacent_find(sample.begin(), sample.end()) != sample.end()) return false;
  const Buckets<T> buckets(v, n, kLeaf, sample);
  if (distinct && (buckets.facts.nans > 1 || buckets.facts.zeros_differ())) return false;
  const Records<T> records(buckets, n);
  u64* record = reinterpret_cast<u64*>(out);
  buckets.deal(record, [&](std::size_t b, i64 i) { return records.make(b, v[i], i); });
  if (buckets.all_of_one_value()) return !distinct;
  std::atomic<bool> tied{false};
  run_checked(buckets.count(), [&](int b) {
    if (buckets.one_value(b) && !distinct) return;
    if (tied.load(std::memory_order_relaxed)) return;
    const i64 m = buckets.size(b);
    u64* r = record + buckets.start[static_cast<std::size_t>(b)];
    if (records.sort(v, static_cast<std::size_t>(b), r, m) && distinct) tied = true;
    for (i64 i = 0; i < m; ++i) r[i] = records.row(r[i]);
  });
  return !tied;
}

template <class T>
bool select(const T* v, i64 n, const i64* places, i64 count, bool skip_nan, T* out) {
  using K = Keys<T>;
  const Buckets<T> buckets(v, n, 1);
  const Facts<T>& facts = buckets.facts;
  if (facts.nans && !skip_nan) return false;
  // Only the buckets with a wanted place are collected and sorted.
  std::vector<std::size_t> wanted, of_place;
  for (i64 k = 0; k < count; ++k) {
    if (places[k] < 0 || places[k] >= buckets.valid()) return false;
    const auto after = std::upper_bound(buckets.start.begin(), buckets.start.end(), places[k]);
    of_place.push_back(static_cast<std::size_t>(after - buckets.start.begin() - 1));
    if (std::find(wanted.begin(), wanted.end(), of_place.back()) == wanted.end()) wanted.push_back(of_place.back());
  }
  if (wanted.size() > 64) return false;
  constexpr std::uint8_t kNone = 255;
  std::vector<std::uint8_t> number(buckets.bucket().size(), kNone);  // of the cell, among the wanted
  for (std::size_t c = 0; c < number.size(); ++c)
    for (std::size_t w = 0; w < wanted.size(); ++w)
      if (buckets.bucket()[c] == wanted[w]) number[c] = static_cast<std::uint8_t>(w);
  std::vector<std::vector<T>> taken(static_cast<std::size_t>(buckets.tasks()) * wanted.size());
  buckets.each([&](int t, i64 lo, i64 hi, const std::uint16_t* id) {
    std::vector<std::vector<T>> mine(wanted.size());
    constexpr i64 kPart = 1024;
    std::uint16_t rows[kPart];
    for (i64 from = lo; from < hi; from += kPart) {
      const i64 length = std::min(kPart, hi - from);
      i64 found = 0;
      for (i64 i = 0; i < length; ++i) {
        rows[found] = static_cast<std::uint16_t>(i);
        found += number[id[from + i]] != kNone;
      }
      for (i64 i = 0; i < found; ++i) mine[number[id[from + rows[i]]]].push_back(v[from + rows[i]]);
    }
    for (std::size_t w = 0; w < wanted.size(); ++w) taken[static_cast<std::size_t>(t) * wanted.size() + w] = std::move(mine[w]);
  });
  std::vector<std::vector<T>> members(wanted.size());
  run_checked(static_cast<int>(wanted.size()), [&](int w) {
    auto& m = members[static_cast<std::size_t>(w)];
    for (std::size_t at = static_cast<std::size_t>(w); at < taken.size(); at += wanted.size()) m.insert(m.end(), taken[at].begin(), taken[at].end());
    if (!buckets.one_value(static_cast<int>(wanted[static_cast<std::size_t>(w)]))) sort_run(m.data(), static_cast<i64>(m.size()));
  });
  for (i64 k = 0; k < count; ++k) {
    const std::size_t b = of_place[static_cast<std::size_t>(k)];
    const auto w = static_cast<std::size_t>(std::find(wanted.begin(), wanted.end(), b) - wanted.begin());
    out[k] = members[w][static_cast<std::size_t>(places[k] - buckets.start[b])];
    if (K::kReal && out[k] == 0 && facts.zeros_differ()) return false;
  }
  return true;
}

// Every bucket has one value: all is counted already.
template <class T>
void Unique<T>::find_cells(bool index, bool inverse) {
  const Buckets<T>& buckets = *buckets_;
  std::vector<i64> first(static_cast<std::size_t>(buckets.count()) + 1, n_);
  if (index || nans_) {
    std::vector<std::vector<i64>> seen(static_cast<std::size_t>(buckets.tasks()));
    buckets.each([&](int t, i64 lo, i64 hi, const std::uint16_t* id) {
      std::vector<i64> mine(first.size(), n_);
      for (i64 i = hi; i-- > lo;) mine[buckets.bucket()[id[i]]] = i;
      seen[static_cast<std::size_t>(t)] = std::move(mine);
    });
    for (const auto& mine : seen)
      for (std::size_t b = 0; b < mine.size(); ++b) first[b] = std::min(first[b], mine[b]);
    first_nan_ = first.back();
  }
  std::vector<i64> number(first.size(), 0);
  for (int b = 0; b < buckets.count(); ++b) {
    if (!buckets.size(b)) continue;
    number[static_cast<std::size_t>(b)] = static_cast<i64>(groups_.size());
    groups_.push_back({buckets.key(b), buckets.size(b), first[static_cast<std::size_t>(b)]});
  }
  size_ = static_cast<i64>(groups_.size());
  number.back() = size_;  // NaN
  if (inverse)
    for (const std::uint16_t b : buckets.bucket()) cell_number_.push_back(number[b]);
}

// Every task numbers the values it meets in a small hash table of its own.
// False once a table has too many to stay in the cache.
template <class T>
bool Unique<T>::find_few(const T* v, bool inverse) {
  constexpr u32 kMost = 4096, kSlots = 4 * kMost;
  const int tasks = tasks_for(n_);
  std::vector<std::vector<Group>> tables(static_cast<std::size_t>(tasks));
  std::vector<i64> first_nan(static_cast<std::size_t>(tasks), n_);
  if (inverse) code_ = room<u32>(n_);
  std::atomic<bool> full{false};
  run_ranges(tasks, n_, [&](int t, i64 lo, i64 hi) {
    std::vector<Group> table;
    table.reserve(kMost + 1);
    std::vector<U> key_in(kSlots);
    std::vector<u32> slot(kSlots, 0);  // number + 1 of the value in it
    for (i64 i = lo; i < hi; ++i) {
      if ((i & 4095) == 0 && full.load(std::memory_order_relaxed)) return;
      if (K::nan(v[i])) {
        first_nan[static_cast<std::size_t>(t)] = std::min(first_nan[static_cast<std::size_t>(t)], i);
        if (inverse) code_[static_cast<std::size_t>(i)] = ~u32{0};
        continue;
      }
      const U key = K::of(v[i]);
      std::size_t s = mix(key) >> 32 & (kSlots - 1);
      while (slot[s] && key_in[s] != key) s = (s + 1) & (kSlots - 1);
      if (!slot[s]) {
        if (table.size() == kMost) {
          full = true;
          return;
        }
        table.push_back({key, 0, i});
        key_in[s] = key;
        slot[s] = static_cast<u32>(table.size());
      }
      ++table[slot[s] - 1].count;
      if (inverse) code_[static_cast<std::size_t>(i)] = slot[s] - 1;
    }
    tables[static_cast<std::size_t>(t)] = std::move(table);
  });
  if (full) {
    code_.reset();
    return false;
  }
  first_nan_ = *std::min_element(first_nan.begin(), first_nan.end());
  struct Entry {
    U key;
    u32 task, number;
  };
  std::vector<Entry> entries;
  number_.resize(tables.size());
  for (std::size_t t = 0; t < tables.size(); ++t) {
    number_[t].resize(tables[t].size());
    for (std::size_t k = 0; k < tables[t].size(); ++k)
      entries.push_back({tables[t][k].key, static_cast<u32>(t), static_cast<u32>(k)});
  }
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.key != b.key ? a.key < b.key : a.task < b.task; });
  for (const Entry& e : entries) {
    const Group& g = tables[e.task][e.number];
    if (groups_.empty() || groups_.back().key != e.key) groups_.push_back(g);
    else groups_.back().count += g.count;
    number_[e.task][e.number] = static_cast<u32>(groups_.size() - 1);
  }
  size_ = static_cast<i64>(groups_.size());
  return true;
}

template <class T>
void Unique<T>::count_distinct(const std::vector<i64>& distinct) {
  before_.assign(distinct.size() + 1, 0);
  for (std::size_t b = 0; b < distinct.size(); ++b) before_[b + 1] = before_[b] + distinct[b];
  size_ = before_.back() + (nans_ > 0);
}

template <class T>
void Unique<T>::sort(const T* v, T* sorted) {
  const Buckets<T>& buckets = *buckets_;
  buckets.deal(sorted, [&](std::size_t, i64 i) { return v[i]; });
  std::vector<i64> distinct(static_cast<std::size_t>(buckets.count()), 0);
  run_checked(buckets.count(), [&](int b) {
    T* x = sorted + buckets.start[static_cast<std::size_t>(b)];
    const i64 m = buckets.size(b);
    if (m == 0) return;
    i64 count = 1;
    if (!buckets.one_value(b)) {
      sort_run(x, m);
      for (i64 i = 1; i < m; ++i) count += x[i] != x[i - 1];
    }
    distinct[static_cast<std::size_t>(b)] = count;
  });
  if (nans_) sorted[n_ - 1] = nan_;
  sorted_ = sorted;
  count_distinct(distinct);
}

template <class T>
void Unique<T>::find_many(const T* v) {
  const Buckets<T>& buckets = *buckets_;
  const Records<T> records(buckets, n_);
  records_ = room<u64>(n_);
  keys_ = room<U>(n_);
  u64* record = records_.get();
  buckets.deal(record, [&](std::size_t b, i64 i) { return records.make(b, v[i], i); });
  std::vector<i64> distinct(static_cast<std::size_t>(buckets.count()), 0);
  run_checked(buckets.count() + 1, [&](int b) {
    const i64 lo = buckets.start[static_cast<std::size_t>(b)], hi = lo + buckets.size(b);
    records.sort(v, static_cast<std::size_t>(b), record + lo, hi - lo);
    i64 count = 0;
    for (i64 i = lo; i < hi; ++i) {
      record[i] = records.row(record[i]);
      if (b == buckets.count()) continue;
      const U key = K::of(v[record[i]]);
      keys_[static_cast<std::size_t>(i)] = key;
      count += i == lo || key != keys_[static_cast<std::size_t>(i) - 1];
    }
    if (b < buckets.count()) distinct[static_cast<std::size_t>(b)] = count;
  });
  count_distinct(distinct);
  if (nans_) first_nan_ = static_cast<i64>(record[buckets.valid()]);
}

template <class T>
bool Unique<T>::find(const T* v, i64 n, bool index, bool inverse, bool equal_nan) {
  n_ = n;
  if (n >= kMaxRows) return false;
  // Few values share a cell each, or there are many: either way all rows are read once here.
  buckets_ = std::make_unique<Buckets<T>>(v, n, kLeaf);
  const Facts<T>& facts = buckets_->facts;
  if (facts.zeros_differ() || facts.nans_differ || (facts.nans > 1 && !equal_nan)) return false;
  nans_ = facts.nans;
  minus_zero_ = facts.minus_zero;
  if constexpr (K::kReal) {
    // With indices numpy takes the values from the array, else from a sorted copy.
    if (index || inverse) nan_ = std::bit_cast<T>(facts.nan_bits);
    else if (nans_ && !sorted_nan<T>(facts.nan_bits, nan_)) return false;
  }
  auto sample = sample_keys(v, n, 2048);
  const auto distinct = std::unique(sample.begin(), sample.end()) - sample.begin();
  few_ = buckets_->all_of_one_value();
  if (few_) find_cells(index, inverse);
  else few_ = distinct <= 1024 && find_few(v, inverse);
  if (few_) size_ += nans_ > 0;
  else if (index || inverse) find_many(v);
  return true;
}

template <class T>
void Unique<T>::read(T* values, i64* index, i64* inverse, i64* counts) const {
  if (nans_) {
    values[size_ - 1] = nan_;
    if (index) index[size_ - 1] = first_nan_;
    if (counts) counts[size_ - 1] = nans_;
  }
  if (sorted_) {
    run_checked(buckets_->count(), [&](int b) {
      const i64 lo = buckets_->start[static_cast<std::size_t>(b)], m = buckets_->size(b);
      i64 at = before_[static_cast<std::size_t>(b)];
      const i64 end = before_[static_cast<std::size_t>(b) + 1];
      const T* x = sorted_ + lo;
      if (end - at == m) {
        if (values != sorted_) std::copy(x, x + m, values + at);
        if (counts) std::fill(counts + at, counts + end, i64{1});
        return;
      }
      for (i64 i = 0, j = 0; i < m; i = j, ++at) {
        for (j = i + 1; j < m && x[j] == x[i];) ++j;
        values[at] = x[i];
        if (counts) counts[at] = j - i;
      }
    });
    return;
  }
  if (few_) {
    for (std::size_t g = 0; g < groups_.size(); ++g) {
      values[g] = value(groups_[g].key);
      if (index) index[g] = groups_[g].first;
      if (counts) counts[g] = groups_[g].count;
    }
    if (!inverse) return;
    if (!cell_number_.empty()) {
      const bool past = worth_streaming(static_cast<std::size_t>(n_) * (sizeof(std::uint16_t) + sizeof(i64)));
      buckets_->each([&](int, i64 lo, i64 hi, const std::uint16_t* id) {
        write_blocks(inverse, lo, hi, past, [&, number = cell_number_.data()](i64* to, i64 i, i64 end) {
          for (; i < end; ++i) *to++ = number[id[i]];
        });
      });
      return;
    }
    run_ranges(static_cast<int>(number_.size()), n_, [&](int t, i64 lo, i64 hi) {
      const u32* number = number_[static_cast<std::size_t>(t)].data();
      const u32* code = code_.get();
      for (i64 i = lo; i < hi; ++i) inverse[i] = code[i] == ~u32{0} ? size_ - 1 : static_cast<i64>(number[code[i]]);
    });
    return;
  }
  const u64* rows = records_.get();
  run_checked(buckets_->count() + 1, [&](int b) {
    const i64 lo = buckets_->start[static_cast<std::size_t>(b)], hi = lo + buckets_->size(b);
    if (b == buckets_->count()) {
      if (inverse)
        for (i64 i = lo; i < hi; ++i) inverse[rows[i]] = size_ - 1;
      return;
    }
    i64 at = before_[static_cast<std::size_t>(b)];
    for (i64 i = lo, j = lo; i < hi; i = j, ++at) {
      const U key = keys_[static_cast<std::size_t>(i)];
      for (j = i; j < hi && keys_[static_cast<std::size_t>(j)] == key; ++j)
        if (inverse) inverse[rows[j]] = at;
      values[at] = value(key);
      if (index) index[at] = static_cast<i64>(rows[i]);
      if (counts) counts[at] = j - i;
    }
  });
}

#define TURBO_INSTANTIATE(T)                                                    \
  template bool sort_values<T>(const T*, i64, bool, T*);                        \
  template bool argsort<T>(const T*, i64, bool, i64*);                          \
  template void sort_rows<T>(const T*, i64, i64, T*);                           \
  template bool argsort_rows<T>(const T*, i64, i64, bool, i64*);                \
  template bool select_rows<T>(const T*, i64, i64, const i64*, i64, T*);        \
  template bool select<T>(const T*, i64, const i64*, i64, bool, T*);            \
  template class Unique<T>;
TURBO_INSTANTIATE(double)
TURBO_INSTANTIATE(float)
TURBO_INSTANTIATE(std::int64_t)
TURBO_INSTANTIATE(std::int32_t)
TURBO_INSTANTIATE(std::uint64_t)
TURBO_INSTANTIATE(std::uint32_t)

}  // namespace turbo
