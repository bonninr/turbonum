// For x86-64-v2, which has no FMA: fmod, remainder and floor_divide alone.
#include <nmmintrin.h>

#define TURBO_MATH sse4_math
#define TURBO_MATH_NO_FMA
#define INLINE inline __attribute__((always_inline))
#define INLINE_LAMBDA __attribute__((always_inline))

namespace turbo {
namespace TURBO_MATH {
namespace {
constexpr int kLanes = 2;  // compilers take vectors wider than a register apart, number by number
typedef __m128d V;
typedef long long M __attribute__((vector_size(16)));
INLINE V divided(V a, V b) { return a / b; }
INLINE V whole(V x) { return _mm_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
// Dekker: a * b = p + error, from halves of a and b whose products are exact.
INLINE V rest(V a, V b, V c) {
  const V a1 = a * 0x1p27 + a, b1 = b * 0x1p27 + b;
  const V a_high = a1 - (a1 - a), a_low = a - a_high, b_high = b1 - (b1 - b), b_low = b - b_high;
  const V p = a * b, error = ((a_high * b_high - p) + a_high * b_low + a_low * b_high) + a_low * b_low;
  return (c - p) - error;
}
INLINE unsigned bits(M m) { return static_cast<unsigned>(_mm_movemask_pd((V)m)); }
}  // namespace
}  // namespace TURBO_MATH
}  // namespace turbo

#include "math.inl"
