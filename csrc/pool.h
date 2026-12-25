// Persistent thread pool.
#pragma once

#include <cstdint>
#include <functional>

namespace turbo {

int threads();
void set_threads(int n);  // 0 = automatic

// While set, run() in the calling thread does the work alone: for threads that
// already share a job with others.
void set_inline(bool on);
bool is_inline();

// Runs job(0..tasks-1), the calling thread included, and returns when all are
// done. Tasks are claimed as threads get free; nested calls run inline.
void run(int tasks, const std::function<void(int)>& job);

// The same, but does nothing and returns false while another thread has the
// pool. For callers that hold the GIL: the other's tasks may be waiting for it.
bool try_run(int tasks, const std::function<void(int)>& job);

// Pieces that keep to the caches. A processor may have several last caches, each
// for some of its cores: task t of T runs near the t/T of them all. Where T is a
// multiple of their number, one loop finds its part of an array in the cache
// where another loop, cut into more or fewer pieces, has left it.
std::int64_t evenly(std::int64_t pieces);

// Threads that wait awake for the next job go to sleep: a library that has
// threads of its own is about to run.
void rest();

}  // namespace turbo
