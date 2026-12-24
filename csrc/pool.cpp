#define _CRT_SECURE_NO_WARNINGS  // getenv
#include "pool.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

#include "stream.h"

namespace turbo {
namespace {

// The processor's own description of its caches; Intel and AMD give it in the
// same form under different numbers.
std::size_t find_cache_size() {
  std::size_t most = 0;
#if defined(_M_X64) || defined(__x86_64__)
  const auto ask = [](unsigned leaf, unsigned part, unsigned* r) {
#ifdef _MSC_VER
    __cpuidex(reinterpret_cast<int*>(r), static_cast<int>(leaf), static_cast<int>(part));
#else
    __cpuid_count(leaf, part, r[0], r[1], r[2], r[3]);
#endif
  };
  unsigned r[4];
  ask(0, 0, r);
  const bool amd = r[2] == 0x444D4163 || r[2] == 0x656E6975;  // "cAMD", "uine" of Hygon
  const unsigned top = r[0];
  ask(0x80000000u, 0, r);
  const unsigned leaf = amd ? 0x8000001Du : 4u;
  if (amd ? r[0] >= leaf : top >= leaf) {
    for (unsigned part = 0; part < 16; ++part) {
      ask(leaf, part, r);
      if ((r[0] & 31) == 0) break;
      const std::size_t line = (r[1] & 4095) + 1, parts = (r[1] >> 12 & 1023) + 1, ways = (r[1] >> 22) + 1;
      most = std::max(most, line * parts * ways * (std::size_t{r[2]} + 1));
    }
  }
#endif
  return most >= std::size_t{1} << 20 ? most : std::size_t{32} << 20;
}

// Workers hold a shared_ptr: one that wakes up late finds an exhausted job
// instead of claiming into the next one.
struct Job {
  const std::function<void(int)>* fn = nullptr;
  int tasks = 0;
  std::atomic<int> next{0}, helpers{0}, done{0};
};

thread_local bool t_in_task = false, t_inline = false;

class Pool {
 public:
  // Never destroyed: joining threads while the process unloads can hang.
  static Pool& instance() {
    static Pool* pool = new Pool;
    return *pool;
  }

  int size() const { return size_; }

  bool run(int tasks, int limit, const std::function<void(int)>& fn, bool wait) {
    if (tasks <= 1 || limit <= 1 || size_ == 1 || t_in_task || t_inline) {
      for (int t = 0; t < tasks; ++t) fn(t);
      return true;
    }
    std::unique_lock<std::mutex> one_at_a_time(caller_, std::defer_lock);
    if (wait) {
      one_at_a_time.lock();
    } else if (!one_at_a_time.try_lock()) {
      return false;
    }
    auto job = std::make_shared<Job>();
    job->fn = &fn;
    job->tasks = tasks;
    job->helpers = std::min({tasks, limit, size_}) - 1;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = job;
      ++generation_;
    }
    wake_.notify_all();
    work(*job);
    std::unique_lock<std::mutex> lock(mutex_);
    finished_.wait(lock, [&] { return job->done.load() == tasks; });
    job_.reset();
    return true;
  }

 private:
  Pool() : size_(std::max(1, static_cast<int>(std::thread::hardware_concurrency()))) {
    for (int i = 1; i < size_; ++i) std::thread([this] { worker(); }).detach();
  }

  void work(Job& job) {
    t_in_task = true;
    int count = 0;
    for (int t = job.next++; t < job.tasks; t = job.next++, ++count) (*job.fn)(t);
    t_in_task = false;
    if (count && job.done.fetch_add(count) + count == job.tasks) {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_.notify_all();
    }
  }

  void worker() {
    std::uint64_t seen = 0;
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        job = job_;
      }
      if (job && job->helpers.fetch_sub(1) > 0) work(*job);
    }
  }

  const int size_;
  std::mutex caller_, mutex_;
  std::condition_variable wake_, finished_;
  std::shared_ptr<Job> job_;
  std::uint64_t generation_ = 0;
};

std::atomic<int> g_override{0};

int from_environment() {
  static const int value = [] {
    const char* text = std::getenv("TURBO_THREADS");
    return text ? std::max(0, std::atoi(text)) : 0;
  }();
  return value;
}

}  // namespace

std::size_t cache_size() {
  static const std::size_t size = find_cache_size();
  return size;
}

int threads() {
  if (const int n = g_override.load()) return n;
  if (const int n = from_environment()) return n;
  return Pool::instance().size();
}

void set_threads(int n) { g_override = std::max(0, n); }

void set_inline(bool on) { t_inline = on; }

void run(int tasks, const std::function<void(int)>& job) { Pool::instance().run(tasks, threads(), job, true); }

bool try_run(int tasks, const std::function<void(int)>& job) {
  return Pool::instance().run(tasks, threads(), job, false);
}

}  // namespace turbo
