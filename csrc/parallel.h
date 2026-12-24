// Shared by the kernels: loops over ranges on the pool.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>

#include "pool.h"

namespace turbo {

using i64 = std::int64_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr i64 kGrain = 1 << 15;  // fewest elements worth a thread

inline int tasks_for(i64 n) { return static_cast<int>(std::clamp<i64>(n / kGrain, 1, threads())); }

// Pieces for whichever thread is free: one that shares its core takes fewer.
inline int pieces_for(i64 n) { return threads() < 2 ? 1 : static_cast<int>(std::clamp<i64>(n / (kGrain / 2), 1, 4 * threads())); }

// run() for jobs that take memory: an exception must not leave a pool thread.
template <class F>
void run_checked(int tasks, F&& f) {
  std::atomic<bool> failed{false};
  run(tasks, [&](int t) {
    try {
      f(t);
    } catch (...) {
      failed = true;
    }
  });
  if (failed) throw std::bad_alloc();
}

// f(task, lo, hi) over `tasks` ranges of [0, n).
template <class F>
void run_ranges(int tasks, i64 n, F&& f) {
  run_checked(tasks, [&](int t) { f(t, n * t / tasks, n * (t + 1) / tasks); });
}

// Memory left as it is: the thread that writes a page first gets it.
template <class T>
std::unique_ptr<T[]> room(i64 n) {
  return std::make_unique_for_overwrite<T[]>(static_cast<std::size_t>(n));
}

}  // namespace turbo
