// Places of many numbers in a sorted array.
#pragma once

#include "keys.h"

namespace turbo {

// out[i] = how many of grid[0..m) are below v[i], or with `right` not above it.
// False if the grid is not in order or has a NaN.
template <class T>
bool search(const T* grid, i64 m, const T* v, i64 n, bool right, i64* out);

// numpy's straight lines between the points (at[k], value[k]), k < m, with
// `low` and `high` outside. False if `at` is not in order.
bool interpolate(const double* at, const double* value, i64 m, const double* x, i64 n, double low, double high, bool once, double* out);

}  // namespace turbo
