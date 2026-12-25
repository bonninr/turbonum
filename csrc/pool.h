// Persistent thread pool.
#pragma once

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

}  // namespace turbo
