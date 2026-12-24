// For x86-64-v2. Written, not measured: only TURBONUM_SIMD=sse4 asks for it.
#define TURBO_LOOPS sse4_loops
#include "loops.inl"
