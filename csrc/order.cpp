#include "order.h"

#include <cmath>
#include <cstring>

namespace turbo {
namespace {

constexpr i64 kMaxRows = i64{1} << 32;  // row numbers take 32 bits here

// Up or down: numpy's stable sorts then take little more than one pass.
template <class T>
bool nearly_sorted(const Facts<T>& facts, i64 n) {
  constexpr i64 kFew = 64;
  return facts.descents <= kFew || facts.descents >= n - 1 - kFew;
}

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

// Sorts m keys together with their places, stably: the key's distance from the
// lowest one and the place share a 64-bit number, which numpy's fast sort of
// numbers takes. Returns the low bits that hold the place.
template <class U>
int order_bucket(const U* key, i64 m, u64* packed, bool& ties) {
  U low = ~U{0}, high = 0;
  for (i64 i = 0; i < m; ++i) {
    low = std::min(low, key[i]);
    high = std::max(high, key[i]);
  }
  const int bits = std::bit_width(static_cast<u64>(m - 1));
  const int drop = std::max(0, static_cast<int>(std::bit_width(static_cast<u64>(high - low))) + bits - 64);
  for (i64 i = 0; i < m; ++i)
    packed[i] = static_cast<u64>(key[i] - low) >> drop << bits | static_cast<u64>(i);
  sort_run(packed, m);
  const u64 mask = (u64{1} << bits) - 1;
  for (i64 i = 0, j = 0; i < m; i = j) {
    for (j = i + 1; j < m && packed[j] >> bits == packed[i] >> bits;) ++j;
    if (j - i == 1) continue;
    if (drop == 0) {
      ties = true;
      continue;
    }
    // Keys that differ only in the bits left out.
    std::sort(packed + i, packed + j, [&](u64 a, u64 b) {
      const U x = key[a & mask], y = key[b & mask];
      return x != y ? x < y : a < b;
    });
    for (i64 k = i + 1; k < j; ++k) ties |= key[packed[k] & mask] == key[packed[k - 1] & mask];
  }
  return bits;
}

u64 mix(u64 x) {
  x *= 0x9E3779B97F4A7C15ull;
  return x ^ (x >> 32);
}

}  // namespace

template <class T>
bool sort_values(const T* v, i64 n, bool stable, T* out) {
  using K = Keys<T>;
  const Facts<T> facts(v, n);
  if (facts.zeros_differ() || facts.nans_differ) return false;
  if (stable && nearly_sorted(facts, n)) return false;
  T nan{};
  if constexpr (K::kReal) {
    if (stable) nan = std::bit_cast<T>(facts.nan_bits);
    else if (facts.nans && !sorted_nan<T>(facts.nan_bits, nan)) return false;
  }
  const Buckets<T> buckets(v, n, levels_for(n));
  buckets.deal([&](i64 place, i64 i) { out[place] = v[i]; });
  run_checked(buckets.count(), [&](int b) {
    if (!buckets.one_value(b)) sort_run(out + buckets.start[static_cast<std::size_t>(b)], buckets.size(b));
  });
  std::fill(out + buckets.valid(), out + n, nan);
  return true;
}

template <class T>
void sort_rows(const T* v, i64 rows, i64 length, T* out) {
  const int tasks = static_cast<int>(std::min<i64>(tasks_for(rows * length), rows));
  run_ranges(tasks, rows, [&](int, i64 lo, i64 hi) {
    for (i64 r = lo; r < hi; ++r) sort_copy(v + r * length, length, out + r * length);
  });
}

template <class T>
bool argsort(const T* v, i64 n, bool distinct, i64* out) {
  using K = Keys<T>;
  using U = typename K::U;
  if (n >= kMaxRows) return false;
  const Facts<T> facts(v, n);
  if (nearly_sorted(facts, n)) return false;
  if (distinct && (facts.nans > 1 || facts.zeros_differ())) return false;
  if (distinct) {
    const auto sample = sample_keys(v, n, 4096);
    if (std::adjacent_find(sample.begin(), sample.end()) != sample.end()) return false;
  }
  const Buckets<T> buckets(v, n, levels_for(n));
  const auto keys = room<U>(n);
  const auto rows = room<u32>(n);
  buckets.deal([&](i64 place, i64 i) {
    keys[static_cast<std::size_t>(place)] = K::of(v[i]);
    rows[static_cast<std::size_t>(place)] = static_cast<u32>(i);
  });
  std::atomic<bool> tied{false};
  run_checked(buckets.count() + 1, [&](int b) {
    const i64 lo = buckets.start[static_cast<std::size_t>(b)], m = buckets.size(b);
    if (m == 0 || tied.load(std::memory_order_relaxed)) return;
    const u32* row = rows.get() + lo;
    bool ties = false;
    if (b == buckets.count() || buckets.one_value(b)) {
      ties = m > 1;
      for (i64 i = 0; i < m; ++i) out[lo + i] = row[i];
    } else {
      const auto packed = room<u64>(m);
      const u64 mask = (u64{1} << order_bucket(keys.get() + lo, m, packed.get(), ties)) - 1;
      for (i64 i = 0; i < m; ++i) out[lo + i] = row[packed[static_cast<std::size_t>(i)] & mask];
    }
    if (distinct && ties) tied = true;
  });
  return !tied;
}

template <class T>
bool select(const T* v, i64 n, const i64* places, i64 count, bool skip_nan, T* out) {
  using K = Keys<T>;
  const Facts<T> facts(v, n);
  if (facts.nans && !skip_nan) return false;
  const Buckets<T> buckets(v, n, 8);
  const std::size_t total = static_cast<std::size_t>(buckets.count()) + 1;
  std::vector<i64> bucket_of;
  std::vector<char> wanted(total, 0);
  for (i64 k = 0; k < count; ++k) {
    if (places[k] < 0 || places[k] >= buckets.valid()) return false;
    const auto after = std::upper_bound(buckets.start.begin(), buckets.start.end(), places[k]);
    bucket_of.push_back(after - buckets.start.begin() - 1);
    wanted[static_cast<std::size_t>(bucket_of.back())] = 1;
  }
  // Only the buckets with a wanted place are collected and sorted.
  std::vector<std::vector<std::pair<std::uint16_t, T>>> taken(static_cast<std::size_t>(buckets.tasks()));
  buckets.each([&](int t, i64 lo, i64 hi, const std::uint16_t* id) {
    std::vector<std::pair<std::uint16_t, T>> mine;
    for (i64 i = lo; i < hi; ++i)
      if (wanted[id[i]]) mine.emplace_back(id[i], v[i]);
    taken[static_cast<std::size_t>(t)] = std::move(mine);
  });
  std::vector<std::vector<T>> members(total);
  for (const auto& part : taken)
    for (const auto& [b, x] : part) members[b].push_back(x);
  run_checked(static_cast<int>(total), [&](int b) {
    auto& m = members[static_cast<std::size_t>(b)];
    if (!m.empty() && !buckets.one_value(b)) sort_run(m.data(), static_cast<i64>(m.size()));
  });
  for (i64 k = 0; k < count; ++k) {
    const std::size_t b = static_cast<std::size_t>(bucket_of[static_cast<std::size_t>(k)]);
    out[k] = members[b][static_cast<std::size_t>(places[k] - buckets.start[b])];
    if (K::kReal && out[k] == 0 && facts.zeros_differ()) return false;
  }
  return true;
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
  buckets_ = std::make_unique<Buckets<T>>(v, n_, levels_for(n_));
  const Buckets<T>& buckets = *buckets_;
  buckets.deal([&](i64 place, i64 i) { sorted[place] = v[i]; });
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
  buckets_ = std::make_unique<Buckets<T>>(v, n_, levels_for(n_));
  const Buckets<T>& buckets = *buckets_;
  keys_ = room<U>(n_);
  rows_ = room<u32>(n_);
  buckets.deal([&, keys = keys_.get(), row = rows_.get()](i64 place, i64 i) {
    keys[place] = K::of(v[i]);
    row[place] = static_cast<u32>(i);
  });
  std::vector<i64> distinct(static_cast<std::size_t>(buckets.count()), 0);
  run_checked(buckets.count(), [&](int b) {
    const i64 lo = buckets.start[static_cast<std::size_t>(b)], m = buckets.size(b);
    if (m == 0) return;
    U* key = keys_.get() + lo;
    if (!buckets.one_value(b)) {
      const auto packed = room<u64>(m);
      bool ties = false;
      const u64 mask = (u64{1} << order_bucket(key, m, packed.get(), ties)) - 1;
      const auto old_key = room<U>(m);
      const auto old_row = room<u32>(m);
      std::copy(key, key + m, old_key.get());
      std::copy(rows_.get() + lo, rows_.get() + lo + m, old_row.get());
      for (i64 i = 0; i < m; ++i) {
        const std::size_t from = packed[static_cast<std::size_t>(i)] & mask;
        key[i] = old_key[from];
        rows_[static_cast<std::size_t>(lo + i)] = old_row[from];
      }
    }
    i64 count = 1;
    for (i64 i = 1; i < m; ++i) count += key[i] != key[i - 1];
    distinct[static_cast<std::size_t>(b)] = count;
  });
  count_distinct(distinct);
  if (nans_) first_nan_ = rows_[static_cast<std::size_t>(buckets.valid())];
}

template <class T>
bool Unique<T>::find(const T* v, i64 n, bool index, bool inverse, bool equal_nan) {
  n_ = n;
  if (n >= kMaxRows) return false;
  const Facts<T> facts(v, n);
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
  few_ = distinct <= 1024 && find_few(v, inverse);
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
    run_ranges(static_cast<int>(number_.size()), n_, [&](int t, i64 lo, i64 hi) {
      const u32* number = number_[static_cast<std::size_t>(t)].data();
      const u32* code = code_.get();
      for (i64 i = lo; i < hi; ++i) inverse[i] = code[i] == ~u32{0} ? size_ - 1 : static_cast<i64>(number[code[i]]);
    });
    return;
  }
  const u32* rows = rows_.get();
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
      if (index) index[at] = rows[i];
      if (counts) counts[at] = j - i;
    }
  });
}

#define TURBO_INSTANTIATE(T)                                                    \
  template bool sort_values<T>(const T*, i64, bool, T*);                        \
  template bool argsort<T>(const T*, i64, bool, i64*);                          \
  template void sort_rows<T>(const T*, i64, i64, T*);                           \
  template bool select<T>(const T*, i64, const i64*, i64, bool, T*);            \
  template class Unique<T>;
TURBO_INSTANTIATE(double)
TURBO_INSTANTIATE(float)
TURBO_INSTANTIATE(std::int64_t)
TURBO_INSTANTIATE(std::int32_t)
TURBO_INSTANTIATE(std::uint64_t)
TURBO_INSTANTIATE(std::uint32_t)

}  // namespace turbo
