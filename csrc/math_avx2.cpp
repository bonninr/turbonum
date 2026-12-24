// For AVX2 with FMA.
#include <immintrin.h>

#define TURBO_MATH avx2_math
#define INLINE inline __attribute__((always_inline))
#define INLINE_LAMBDA __attribute__((always_inline))

namespace turbo {
namespace TURBO_MATH {
namespace {
constexpr int kLanes = 4;
typedef double V __attribute__((vector_size(32)));
typedef long long M __attribute__((vector_size(32)));
INLINE V fma(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
INLINE V fnma(V a, V b, V c) { return _mm256_fnmadd_pd(a, b, c); }
INLINE V rest(V a, V b, V c) { return fnma(a, b, c); }
INLINE V divided(V a, V b) { return a / b; }
INLINE V whole(V x) { return _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
INLINE V guess(V a, V b) { return _mm256_cvtps_pd(_mm_mul_ps(_mm256_cvtpd_ps(a), _mm_rcp_ps(_mm256_cvtpd_ps(b)))); }
INLINE unsigned bits(M m) { return static_cast<unsigned>(_mm256_movemask_pd((__m256d)m)); }
}  // namespace
}  // namespace TURBO_MATH
}  // namespace turbo

#include "math.inl"
