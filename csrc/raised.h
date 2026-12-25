// Floating-point flags of threads. Include after numpy's npy_math.h.
#pragma once

#include <atomic>
#include <cfenv>

namespace turbo {

// The flags in numpy's own numbers.
inline int numpys_flags(int raised) {
  int f = 0;
#ifdef FE_DIVBYZERO
  if (raised & FE_DIVBYZERO) f |= NPY_FPE_DIVIDEBYZERO;
#endif
#ifdef FE_OVERFLOW
  if (raised & FE_OVERFLOW) f |= NPY_FPE_OVERFLOW;
#endif
#ifdef FE_UNDERFLOW
  if (raised & FE_UNDERFLOW) f |= NPY_FPE_UNDERFLOW;
#endif
#ifdef FE_INVALID
  if (raised & FE_INVALID) f |= NPY_FPE_INVALID;
#endif
  return f;
}

// Runs `job` and adds what it raised, and nothing else; the flags of the
// thread are as before.
template <class Job>
void watched(std::atomic<int>& raised, const Job& job) {
  std::fexcept_t before;
  std::fegetexceptflag(&before, FE_ALL_EXCEPT);
  std::feclearexcept(FE_ALL_EXCEPT);
  job();
  if (const int now = std::fetestexcept(FE_ALL_EXCEPT)) raised |= now;
  std::fesetexceptflag(&before, FE_ALL_EXCEPT);
}

}  // namespace turbo
