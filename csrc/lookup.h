// Membership, counts and choices of long 1-D arrays.
#pragma once

#include "keys.h"

namespace turbo {

// out[i] = (v[i] is one of set[0..m)) != invert. False if it would take too much memory.
template <class T>
bool isin(const T* v, i64 n, const T* set, i64 m, bool invert, bool* out);

// Lowest and highest of n > 0 numbers.
template <class T>
std::pair<T, T> extent(const T* v, i64 n);

// Adds up how often each of 0..size-1 occurs.
template <class T>
void bincount(const T* v, i64 n, i64* out, i64 size);

// Places of the items that are not zero: count them, then write them.
template <class T>
class Nonzero {
 public:
  Nonzero(const T* v, i64 n);
  i64 size() const { return before_.back(); }
  void read(i64* out) const;

 private:
  const T* v_;
  i64 n_;
  std::vector<i64> before_;
};

// out[i] = pick[i] ? x[i] : y[i]
template <class T>
void choose(const bool* pick, const T* x, const T* y, i64 n, T* out);

void cumsum(const i64* v, i64 n, i64* out);

}  // namespace turbo
