// Writing past the cache.
//
// An ordinary store reads the line it is about to overwrite. For a result that
// will not stay in the cache that is a third or more of all memory traffic,
// and the traffic is what simple loops wait for. So such results are computed
// a block at a time in the first-level cache and copied from there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_M_X64) || defined(__x86_64__)
#define TURBO_STREAM 1
#include <emmintrin.h>
#endif

namespace turbo {

constexpr std::size_t kCacheLine = 64;

// Size of the last-level cache in bytes.
std::size_t cache_size();

// Whether a loop over this many bytes, results included, should write past the cache.
inline bool worth_streaming(std::size_t bytes) {
#ifdef TURBO_STREAM
  return bytes >= cache_size();
#else
  (void)bytes;
  return false;
#endif
}

// Bytes from p to the next line of the cache.
inline std::size_t to_line(const void* p) { return -reinterpret_cast<std::uintptr_t>(p) & (kCacheLine - 1); }

// `to` starts a line, `from` does too.
inline void stream(void* to, const void* from, std::size_t bytes) {
#ifdef TURBO_STREAM
  auto* t = static_cast<__m128i*>(to);
  auto* f = static_cast<const __m128i*>(from);
  std::size_t lines = bytes / kCacheLine;
  for (; lines > 0; --lines, t += 4, f += 4) {
    const __m128i a = _mm_load_si128(f), b = _mm_load_si128(f + 1), c = _mm_load_si128(f + 2), d = _mm_load_si128(f + 3);
    _mm_stream_si128(t, a);
    _mm_stream_si128(t + 1, b);
    _mm_stream_si128(t + 2, c);
    _mm_stream_si128(t + 3, d);
  }
  std::memcpy(t, f, bytes % kCacheLine);
#else
  std::memcpy(to, from, bytes);
#endif
}

// memcpy for parts of a few pages. There the C library may use the processor's
// own instruction for copies, which takes ten times as long on some AMD
// processors if the two places are a few bytes from being aligned alike.
inline void copy_bytes(void* to, const void* from, std::size_t bytes) {
#ifdef TURBO_STREAM
  constexpr std::size_t kFew = 2048, kMany = std::size_t{1} << 20;
  const auto apart = reinterpret_cast<std::uintptr_t>(to) - reinterpret_cast<std::uintptr_t>(from);
  if (bytes >= kFew && bytes < kMany && apart % 32) {
    auto* t = static_cast<char*>(to);
    const auto* f = static_cast<const char*>(from);
    const std::size_t head = to_line(t);
    for (std::size_t i = 0; i < kCacheLine; i += 16) _mm_storeu_si128(reinterpret_cast<__m128i*>(t + i), _mm_loadu_si128(reinterpret_cast<const __m128i*>(f + i)));
    t += head;
    f += head;
    bytes -= head;
    for (; bytes >= kCacheLine; bytes -= kCacheLine, t += kCacheLine, f += kCacheLine) {
      const auto* v = reinterpret_cast<const __m128i*>(f);
      const __m128i a = _mm_loadu_si128(v), b = _mm_loadu_si128(v + 1), c = _mm_loadu_si128(v + 2), d = _mm_loadu_si128(v + 3);
      auto* o = reinterpret_cast<__m128i*>(t);
      _mm_store_si128(o, a);
      _mm_store_si128(o + 1, b);
      _mm_store_si128(o + 2, c);
      _mm_store_si128(o + 3, d);
    }
    std::memcpy(t, f, bytes);
    return;
  }
#endif
  std::memcpy(to, from, bytes);
}

// Before other threads may read what was written.
inline void stream_end() {
#ifdef TURBO_STREAM
  _mm_sfence();
#endif
}

// Calls write(to, i, end) for blocks of [lo, hi), where `to` takes the items
// from i on; they reach out[i..end) past the cache.
template <class T, class Write>
void write_blocks(T* out, std::int64_t lo, std::int64_t hi, bool past, Write&& write) {
  constexpr std::int64_t kBlock = 8192 / sizeof(T);
  std::int64_t i = lo;
  if (past) {
    const auto head = static_cast<std::int64_t>(to_line(out + lo) / sizeof(T));
    if (head > 0) {
      const std::int64_t end = i + head < hi ? i + head : hi;
      write(out + i, i, end);
      i = end;
    }
    alignas(kCacheLine) T block[kBlock];
    while (i < hi) {
      const std::int64_t end = i + kBlock < hi ? i + kBlock : hi;
      write(static_cast<T*>(block), i, end);
      stream(out + i, block, static_cast<std::size_t>(end - i) * sizeof(T));
      i = end;
    }
    stream_end();
  } else if (i < hi) {
    write(out + i, i, hi);
  }
}

}  // namespace turbo
