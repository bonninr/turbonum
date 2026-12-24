// Sorting, distinct values and order statistics of long 1-D arrays.
//
// A kernel returns false when the result depends on the steps of
// numpy's own algorithm: that input is numpy's.
#pragma once

#include "keys.h"

namespace turbo {

template <class T>
bool sort_values(const T* v, i64 n, bool stable, T* out);

// The stable order of the rows. `distinct`: gives up at the first tie, whose
// order numpy's default sort leaves open.
template <class T>
bool argsort(const T* v, i64 n, bool distinct, i64* out);

// Values at the given places of the sorted array; with skip_nan, of the
// numbers in it.
template <class T>
bool select(const T* v, i64 n, const i64* places, i64 count, bool skip_nan, T* out);

// Every row of a matrix as numpy's default sort leaves it.
template <class T>
void sort_rows(const T* v, i64 rows, i64 length, T* out);

// The order of every row, by numpy's own sort where equal numbers or NaN
// leave it open.
template <class T>
bool argsort_rows(const T* v, i64 rows, i64 length, bool stable, i64* out);

// out[k * rows + r]: what comes at places[k] of row r once it is sorted.
template <class T>
bool select_rows(const T* v, i64 rows, i64 length, const i64* places, i64 count, T* out);

template <class T>
class Unique {
 public:
  // Finds the distinct values; read() then writes what was asked for. With
  // wants_room() in between, sort() has to go first, with room for all n values.
  bool find(const T* v, i64 n, bool index, bool inverse, bool equal_nan);
  bool wants_room() const { return !few_ && !records_; }
  void sort(const T* v, T* sorted);
  // The room given to sort() holds the result as it is.
  bool all_distinct() const { return sorted_ && size_ == n_; }
  i64 size() const { return size_; }
  void read(T* values, i64* index, i64* inverse, i64* counts) const;

 private:
  using K = Keys<T>;
  using U = typename K::U;
  struct Group {
    U key;
    i64 count, first;
  };

  void find_cells(bool index, bool inverse);
  bool find_few(const T* v, bool inverse);
  void find_many(const T* v);
  void count_distinct(const std::vector<i64>& distinct);
  T value(U key) const { return minus_zero_ && key == K::of(T{0}) ? static_cast<T>(-0.0) : K::back(key); }

  i64 n_ = 0, size_ = 0, nans_ = 0, first_nan_ = 0;
  bool minus_zero_ = false;
  T nan_{};
  // Few distinct values: the groups, and for each row its number in the table of its task.
  bool few_ = false;
  std::vector<Group> groups_;
  std::vector<std::vector<u32>> number_;
  std::vector<i64> cell_number_;  // of the value in a cell, where each cell has one
  std::unique_ptr<u32[]> code_;
  // Many: the values in order, or the keys in order and their rows.
  const T* sorted_ = nullptr;
  std::unique_ptr<Buckets<T>> buckets_;
  std::unique_ptr<U[]> keys_;
  std::unique_ptr<u64[]> records_;
  std::vector<i64> before_;  // distinct values in the buckets before
};

}  // namespace turbo
