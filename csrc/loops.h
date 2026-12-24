// The inner loops of the sorting kernels, compiled once for every kind of
// processor. The files that hold them share no inline function with others:
// the linker might keep the copy that this processor cannot run.
#pragma once

#include <cstdint>
#include <type_traits>

namespace turbo {

// Cells of equal width, by value or by key (keys.h), numbered from 0 to
// `last`. A lower number never has a higher cell.
template <class T>
struct CellMap {
  using U = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
  bool by_value = false;
  T low{}, factor{};
  U base = 0;
  int shift = 0;
  std::uint32_t last = 0;
};

// What was among the numbers, on top of what it said before.
struct Seen {
  std::int64_t nans = 0;
  std::uint64_t nan_or = 0, nan_and = ~std::uint64_t{0};  // bits of the NaNs
  bool plus_zero = false, minus_zero = false;
};

template <class T>
struct Loops {
  using U = typename CellMap<T>::U;
  // The cell of each of n numbers. NaN gets last + 1, which has to be a power of two.
  void (*cells)(const T* v, std::int64_t n, const CellMap<T>& map, std::uint16_t* cell, Seen& seen);
  // record = key << bits | place, less what all keys have in common and the
  // lowest `drop` bits of the keys. Returns `drop`, or -1 if there is a NaN.
  int (*records)(const T* v, std::int64_t n, int bits, std::uint64_t* record);
  // The numbers at places of the sorted row, rising. False if that takes a sort.
  bool (*select)(const T* v, std::int64_t n, const std::int64_t* place, std::int64_t count, T* out);
};

constexpr std::int64_t kSelectMost = 4096;  // items of a row for `select`

// Those for this processor. TURBONUM_SIMD=basic or sse4 asks for others.
template <class T>
const Loops<T>& loops();

}  // namespace turbo
