// For ARM64, whose processors all have FMA. Written, not measured: only
// TURBONUM_SIMD=neon asks for it.
#include <arm_neon.h>

#define TURBO_MATH neon_math
#define INLINE inline __attribute__((always_inline))
#define INLINE_LAMBDA __attribute__((always_inline))

namespace turbo {
namespace TURBO_MATH {
namespace {
constexpr int kLanes = 4;  // two registers side by side
typedef double V __attribute__((vector_size(32)));
typedef long long M __attribute__((vector_size(32)));
struct Pair {
  float64x2_t a, b;
};
INLINE Pair apart(V x) {
  Pair p;
  __builtin_memcpy(&p, &x, sizeof p);
  return p;
}
INLINE V together(float64x2_t a, float64x2_t b) {
  const Pair p{a, b};
  V x;
  __builtin_memcpy(&x, &p, sizeof x);
  return x;
}
INLINE V fma(V a, V b, V c) {
  const Pair x = apart(a), y = apart(b), z = apart(c);
  return together(vfmaq_f64(z.a, x.a, y.a), vfmaq_f64(z.b, x.b, y.b));
}
INLINE V fnma(V a, V b, V c) {
  const Pair x = apart(a), y = apart(b), z = apart(c);
  return together(vfmsq_f64(z.a, x.a, y.a), vfmsq_f64(z.b, x.b, y.b));
}
INLINE V rest(V a, V b, V c) { return fnma(a, b, c); }
INLINE V divided(V a, V b) { return a / b; }
INLINE V whole(V x) {
  const Pair p = apart(x);
  return together(vrndq_f64(p.a), vrndq_f64(p.b));
}
INLINE V guess(V a, V b) {  // an estimate of 8 bits and a step that doubles them
  const auto half = [](float64x2_t n, float64x2_t d) INLINE_LAMBDA {
    float64x2_t e = vrecpeq_f64(d);
    e = vmulq_f64(e, vrecpsq_f64(d, e));
    return vmulq_f64(n, e);
  };
  const Pair n = apart(a), d = apart(b);
  return together(half(n.a, d.a), half(n.b, d.b));
}
INLINE unsigned bits(M m) {
  unsigned found = 0;
  for (int l = 0; l < kLanes; ++l) found |= static_cast<unsigned>(static_cast<unsigned long long>(m[l]) >> 63) << l;
  return found;
}
}  // namespace
}  // namespace TURBO_MATH
}  // namespace turbo

#include "math.inl"
