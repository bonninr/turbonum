// The math functions of numpy's float64 loops, several numbers at a time.
//
// exp, log, sin and the like: the value is computed with some 60 bits and
// given wherever its rounding is beyond doubt for every function that errs by
// no more than glibc states for its own. The other places are named, and
// numpy's loop is left to answer there. fmod, remainder and floor_divide are
// exact.
#pragma once

#include <cstdint>

namespace turbo {

enum class Math { exp, log, sin, cos, arctan, power, arctan2, fmod, remainder, floor_divide, count };

constexpr int kMathBlock = 256;

// out[i] = f(x[i], y[i]) for i < n <= kMathBlock, but for the places written to
// `open`, whose number is returned. `out` is apart from x and y.
using MathLoop = int (*)(const double* x, const double* y, int n, double* out, int* open);

// nullptr if there is none for this processor. TURBONUM_SIMD=basic turns them off.
MathLoop math_loop(Math f);

// Whether the C library errs by no more than the kernels up to arctan2 count on.
bool library_is_known(Math f);

}  // namespace turbo
