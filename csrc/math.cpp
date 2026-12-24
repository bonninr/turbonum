#include "math.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif

#include "vector.h"

namespace turbo {

#ifdef TURBO_MATH_AVX2
namespace avx2_math {
MathLoop find(Math f);
}
#endif
#ifdef TURBO_MATH_SSE4
namespace sse4_math {
MathLoop find(Math f);
}
#endif
#ifdef TURBO_MATH_NEON
namespace neon_math {
MathLoop find(Math f);
}
#endif

// glibc states the errors that the kernels count on: for exp, log and pow since
// 2.29, for its other functions since 2.28. What counts is the library that
// runs, not the one at hand when this was compiled.
bool library_is_known([[maybe_unused]] Math f) {
#ifdef __GLIBC__
  static const int version = [] {
    int major = 0, minor = 0;
    return std::sscanf(gnu_get_libc_version(), "%d.%d", &major, &minor) == 2 ? 1000 * major + minor : 0;
  }();
  return version >= (f == Math::exp || f == Math::log || f == Math::power ? 2029 : 2028);
#else
  return false;
#endif
}

MathLoop math_loop([[maybe_unused]] Math f) {
  [[maybe_unused]] const char* wanted = std::getenv("TURBONUM_SIMD");
#ifdef TURBO_MATH_AVX2
  if (vector_code_any() && !(wanted && (std::strcmp(wanted, "basic") == 0 || std::strcmp(wanted, "sse4") == 0)))
    return f == Math::exp ? &vector_exp : avx2_math::find(f);
#endif
#ifdef TURBO_MATH_SSE4
  if (!(wanted && std::strcmp(wanted, "basic") == 0) && __builtin_cpu_supports("sse4.2")) return sse4_math::find(f);
#endif
#ifdef TURBO_MATH_NEON
  if (wanted && std::strcmp(wanted, "neon") == 0) return neon_math::find(f);
#endif
  return nullptr;
}

}  // namespace turbo
