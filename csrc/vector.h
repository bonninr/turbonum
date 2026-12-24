// Code for processors with AVX2 and FMA. Everything here may be missing: the
// callers then use numpy's own loops.
#pragma once

#include <cstdint>

namespace turbo {

// Where numpy itself has AVX-512 code, that is faster than the code here.
bool vector_code();
// Whether the code runs here at all, faster than numpy's or not.
bool vector_code_any();

// Sorts numbers without NaN and without zeros of both signs, for which any way
// of sorting gives the same bytes. False, with the numbers in any order, if
// another sort is better at them.
bool vector_sort(double* v, std::int64_t n);
bool vector_sort(std::int64_t* v, std::int64_t n);
bool vector_sort(std::uint64_t* v, std::int64_t n);

// out = v sorted. Takes any numbers: false, with anything in `out`, also for
// those that the sorts above do not take.
bool vector_sort(const double* v, std::int64_t n, double* out);
bool vector_sort(const std::int64_t* v, std::int64_t n, std::int64_t* out);

// exp(x) wherever the rounding is beyond doubt for every exp that errs by less
// than 0.515 units in the last place. Writes the other places to `open` and
// their arguments to `x_open`, and returns how many there are. n <= 256; out
// may be x.
int vector_exp(const double* x, int n, double* out, int* open, double* x_open);

}  // namespace turbo
