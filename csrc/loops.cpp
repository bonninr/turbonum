#include "loops.h"

#include <cstdlib>
#include <cstring>

#include "vector.h"

namespace turbo {

#define TURBO_DECLARE(name) \
  namespace name {          \
  template <class T>        \
  const Loops<T>& table();  \
  }
TURBO_DECLARE(basic_loops)
#ifdef TURBO_X86
TURBO_DECLARE(sse4_loops)
TURBO_DECLARE(avx2_loops)
#endif

template <class T>
const Loops<T>& loops() {
  static const Loops<T>& chosen = []() -> const Loops<T>& {
#ifdef TURBO_X86
    const char* wanted = std::getenv("TURBONUM_SIMD");
    const auto is = [&](const char* name) { return wanted && std::strcmp(wanted, name) == 0; };
    if (!is("basic") && !is("sse4") && vector_code_any()) return avx2_loops::table<T>();
#ifdef __GNUC__
    if (!is("basic") && __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt")) return sse4_loops::table<T>();
#endif
#endif
    return basic_loops::table<T>();
  }();
  return chosen;
}

template const Loops<double>& loops<double>();
template const Loops<float>& loops<float>();
template const Loops<std::int64_t>& loops<std::int64_t>();
template const Loops<std::int32_t>& loops<std::int32_t>();
template const Loops<std::uint64_t>& loops<std::uint64_t>();
template const Loops<std::uint32_t>& loops<std::uint32_t>();

}  // namespace turbo
