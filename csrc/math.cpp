#include "math.h"

#include <cstdlib>
#include <cstring>

#include "vector.h"

namespace turbo {

#ifdef TURBO_MATH_AVX2
namespace avx2_math {
MathLoop find(Math f);
}
#endif
#ifdef TURBO_MATH_NEON
namespace neon_math {
MathLoop find(Math f);
}
#endif

MathLoop math_loop([[maybe_unused]] Math f) {
  [[maybe_unused]] const char* wanted = std::getenv("TURBONUM_SIMD");
#ifdef TURBO_MATH_AVX2
  if (vector_code_any() && !(wanted && (std::strcmp(wanted, "basic") == 0 || std::strcmp(wanted, "sse4") == 0)))
    return f == Math::exp ? &vector_exp : avx2_math::find(f);
#endif
#ifdef TURBO_MATH_NEON
  if (wanted && std::strcmp(wanted, "neon") == 0) return neon_math::find(f);
#endif
  return nullptr;
}

}  // namespace turbo
