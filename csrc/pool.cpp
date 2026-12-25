#include "pool.h"

#if defined(__linux__)
#include <sched.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#include <emmintrin.h>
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

inline void relax() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#elif defined(__aarch64__) && defined(__GNUC__)
  __asm__ __volatile__("yield");
#endif
}

// The processors in a row, those that share a last cache side by side.
//
// Task t of a job goes to the processor at the same place in that row if it is
// free. Loops over one array cut it the same way every time, so its parts are
// found in the cache that read them before: with several last caches that is
// many times faster than memory, and than the cache of others.
class Seats {
 public:
  struct Seat {
    int at = 0, first = 0, last = 1;  // its place; those of the cache it belongs to
    int core = -1;                    // -1: not known
    bool second = false;              // shares its core with a processor before it
  };

  static const Seats& instance() {
    static const Seats* seats = new Seats;
    return *seats;
  }

  int count() const { return count_; }
  // Processors that this process may keep busy: a container can have the time
  // of fewer than it sees.
  int allowed() const { return allowed_; }
  int cores() const { return cores_; }
  int caches() const { return caches_; }  // 1 if they are not all alike

  // That of the processor this thread runs on, or the one with this number
  // where the system does not tell.
  Seat mine([[maybe_unused]] int number) const {
#if defined(__linux__)
    const int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < static_cast<int>(of_cpu_.size()) && of_cpu_[static_cast<std::size_t>(cpu)].at >= 0)
      return of_cpu_[static_cast<std::size_t>(cpu)];
#endif
    return {number % count_, 0, count_};
  }

 private:
  Seats() {
    cores_ = allowed_ = count_ = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#if defined(__linux__)
    double quota = 0, period = 0;
    if (std::ifstream file("/sys/fs/cgroup/cpu.max"); file >> quota >> period && quota > 0 && period > 0)
      allowed_ = std::clamp(static_cast<int>(quota / period + 0.5), 1, count_);
    cpu_set_t may;
    if (sched_getaffinity(0, sizeof may, &may) != 0) return;
    // Processors by the first one that shares their last cache, then by the
    // first one of their core.
    const auto first_of = [](int cpu, const char* list) {
      std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + list);
      int first = 0;
      return file >> first ? first : -1;
    };
    std::map<std::pair<int, std::pair<int, int>>, int> row;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &may)) continue;
      const int cache = first_of(cpu, "/cache/index3/shared_cpu_list"), core = first_of(cpu, "/topology/thread_siblings_list");
      row[{cache, {core < 0 ? cpu : core, cpu}}] = cpu;
      of_cpu_.resize(static_cast<std::size_t>(cpu) + 1, Seat{-1, 0, 1});
    }
    if (row.empty()) return;
    count_ = static_cast<int>(row.size());
    allowed_ = std::min(allowed_, count_);
    int at = 0, seconds = 0, groups = 0;
    bool alike = true;
    for (auto it = row.begin(); it != row.end();) {
      const int first = at;
      auto end = it;
      for (; end != row.end() && end->first.first == it->first.first; ++end) ++at;
      ++groups;
      alike = alike && (at - first) * groups == at;
      for (int k = first, core = -1; it != end; ++it, ++k) {
        const bool second = it->first.second.first == core;
        core = it->first.second.first;
        of_cpu_[static_cast<std::size_t>(it->second)] = {k, first, at, core, second};
        seconds += second;
      }
    }
    cores_ = count_ - seconds;
    if (alike && allowed_ == count_) caches_ = groups;
#endif
  }

  int count_ = 1, allowed_ = 1, cores_ = 1, caches_ = 1;
  std::vector<Seat> of_cpu_;
};

// Workers hold a shared_ptr: one that wakes up late finds an exhausted job
// instead of claiming into the next one.
struct Job {
  Job(const std::function<void(int)>& f, int count, int others)
      : fn(&f), tasks(count), taken(new std::atomic<char>[static_cast<std::size_t>(count)]()), left(count), helpers(others) {}

  const std::function<void(int)>* fn;
  const int tasks;
  const std::unique_ptr<std::atomic<char>[]> taken;
  std::atomic<int> left;     // tasks that nobody has claimed
  std::atomic<int> helpers;  // workers that may still join
  std::atomic<int> done{0};

  bool claim(int t) {
    auto& flag = taken[static_cast<std::size_t>(t)];
    if (flag.load(std::memory_order_relaxed) || flag.exchange(1, std::memory_order_relaxed)) return false;
    left.fetch_sub(1, std::memory_order_relaxed);
    return true;
  }
};

// Goes through the tasks of a job from a seat on: first those from its own
// place to the end of its cache's share, then the rest of that share, then
// those of the other caches.
class Claims {
 public:
  Claims(Job& job, Seats::Seat seat) : job_(job) {
    const std::int64_t count = Seats::instance().count(), tasks = job.tasks;
    const auto place = [&](int at) { return static_cast<int>(tasks * at / count); };
    first_ = place(seat.first);
    end_ = place(seat.last);
    from_ = at_ = place(seat.at);
  }

  int next() {  // -1: none left
    while (job_.left.load(std::memory_order_relaxed) > 0) {
      if (at_ < end_) {
        if (job_.claim(at_++)) return at_ - 1;
      } else if (from_ > first_) {  // back to what lies before the seat
        end_ = from_;
        at_ = from_ = first_;
      } else if (!outside_) {
        outside_ = true;
        at_ = from_ = first_ = 0;
        end_ = job_.tasks;
      } else {
        return -1;
      }
    }
    return -1;
  }

 private:
  Job& job_;
  int first_ = 0, end_ = 0, from_ = 0, at_ = 0;
  bool outside_ = false;
};

thread_local bool t_in_task = false, t_inline = false;

class Pool {
 public:
  // Never destroyed: joining threads while the process unloads can hang. A
  // process made by fork has none of the threads, and maybe a lock that one of
  // them held, so it starts over with a pool of its own.
  static Pool& instance() {
    Pool* pool = current().load(std::memory_order_acquire);
    if (pool) return *pool;
    static std::mutex making;
    std::lock_guard<std::mutex> lock(making);
    if (pool = current().load(std::memory_order_acquire); !pool) {
#if !defined(_WIN32)
      static const int noted = pthread_atfork(nullptr, nullptr, [] { current().store(nullptr, std::memory_order_release); });
      (void)noted;
#endif
      current().store(pool = new Pool, std::memory_order_release);
    }
    return *pool;
  }

  bool run(int tasks, int limit, const std::function<void(int)>& fn, bool wait) {
    limit = std::min({tasks, limit, kMostThreads});
    if (limit <= 1 || t_in_task || t_inline) {
      for (int t = 0; t < tasks; ++t) fn(t);
      return true;
    }
    std::unique_lock<std::mutex> one_at_a_time(caller_, std::defer_lock);
    if (wait) {
      one_at_a_time.lock();
    } else if (!one_at_a_time.try_lock()) {
      return false;
    }
    try {
      for (; workers_ < limit - 1; ++workers_) std::thread([this, k = workers_ + 1] { worker(k); }).detach();
    } catch (const std::system_error&) {  // the system has no more threads to give
      limit = workers_ + 1;
    }
    // Jobs in quick succession, as from a loop over arrays: a worker that stays
    // awake for the next one saves the time that waking it takes.
    linger_.store(may_linger_ && Clock::now() - last_ < kLinger, std::memory_order_relaxed);
    const auto job = std::make_shared<Job>(fn, tasks, limit - 1);
    int asleep;
    {
      const auto lock = hold();
      job_ = job;
      open_.store(limit - 1, std::memory_order_relaxed);
      tasks_.store(tasks, std::memory_order_relaxed);
      from_.store(limit <= Seats::instance().cores() ? Seats::instance().mine(0).core : -1, std::memory_order_relaxed);
      generation_.fetch_add(1, std::memory_order_release);
      asleep = asleep_;
    }
    const int needed = limit - 1 - (workers_ - asleep);
    if (needed >= asleep) {
      if (asleep) wake_.notify_all();
    } else {
      for (int k = 0; k < needed; ++k) wake_.notify_one();
    }
    work(*job, 0);
    // The others are about to finish as well: asleep, it would take longer to
    // hear of it.
    for (int k = 0; k < kSpins && job->done.load(std::memory_order_acquire) != tasks; ++k) relax();
    auto lock = hold();
    finished_.wait(lock, [&] { return job->done.load(std::memory_order_acquire) == tasks; });
    job_.reset();
    lock.unlock();
    last_ = Clock::now();
    return true;
  }

  void rest() { linger_.store(false, std::memory_order_relaxed); }

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr int kSpins = 2000, kGiveWay = 60, kMostThreads = 1024;
  static constexpr std::chrono::microseconds kLinger{100};

  // The lock is never held for long: one that sleeps for it comes late.
  std::unique_lock<std::mutex> hold() {
    for (int k = 0; k < 200; ++k) {
      if (std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock); lock) return lock;
      relax();
    }
    return std::unique_lock<std::mutex>(mutex_);
  }

  static std::atomic<Pool*>& current() {
    static std::atomic<Pool*> pool{nullptr};
    return pool;
  }

  void work(Job& job, int number) {
    t_in_task = true;
    int count = 0;
    Claims claims(job, Seats::instance().mine(number));
    for (int t = claims.next(); t >= 0; t = claims.next(), ++count) (*job.fn)(t);
    t_in_task = false;
    if (count && job.done.fetch_add(count, std::memory_order_acq_rel) + count == job.tasks && number) {
      const auto lock = hold();
      finished_.notify_all();
    }
  }

  void worker(int number) {
    std::uint64_t seen = 0;
    for (;;) {
      std::shared_ptr<Job> job;
      if (!next_soon(seen)) {
        auto lock = hold();
        ++asleep_;
        wake_.wait(lock, [&] { return generation_.load(std::memory_order_relaxed) != seen; });
        --asleep_;
        seen = generation_.load(std::memory_order_relaxed);
        job = job_;
      } else {
        const auto lock = hold();
        seen = generation_.load(std::memory_order_relaxed);
        job = job_;
      }
      if (job && job->helpers.fetch_sub(1) > 0) work(*job, number);
    }
  }

  // Whether a job that wants another worker comes while it is worth waiting awake.
  bool next_soon(std::uint64_t& seen) {
    if (!linger_.load(std::memory_order_relaxed)) return false;
    const auto until = Clock::now() + kLinger;
    for (int k = 1;; ++k) {
      if (const std::uint64_t now = generation_.load(std::memory_order_acquire); now != seen) {
        // A small job goes to cores that do nothing else, if there are any, and
        // to those that had its part of the arrays the last time.
        if (const int from = from_.load(std::memory_order_relaxed); from >= 0) {
          const Seats::Seat seat = Seats::instance().mine(0);
          const std::int64_t tasks = tasks_.load(std::memory_order_relaxed), count = Seats::instance().count();
          const bool other = seat.at > 0 && tasks * seat.at / count == tasks * (seat.at - 1) / count;
          if (const int wait = (seat.second || seat.core == from ? kGiveWay : 0) + (other ? 2 * kGiveWay : 0))
            for (int j = 0; j < wait && open_.load(std::memory_order_relaxed) > 0; ++j) relax();
        }
        if (open_.load(std::memory_order_relaxed) > 0 && open_.fetch_sub(1, std::memory_order_relaxed) > 0) return true;
        seen = now;
      }
      relax();
      if (!linger_.load(std::memory_order_relaxed) || (k % 32 == 0 && Clock::now() > until)) return false;
    }
  }

  int workers_ = 0;
  std::mutex caller_, mutex_;
  std::condition_variable wake_, finished_;
  std::shared_ptr<Job> job_;
  std::atomic<std::uint64_t> generation_{0};
  std::atomic<int> open_{0};   // workers that the newest job still has room for
  std::atomic<int> tasks_{0};  // of the newest job
  std::atomic<int> from_{-1};  // the core that a small one comes from
  int asleep_ = 0;
  // Not where waiting awake takes the time of others: in a container with the
  // time of much fewer processors than it sees.
  const bool may_linger_ = Seats::instance().allowed() * 10 >= Seats::instance().count() * 9;
  std::atomic<bool> linger_{false};
  Clock::time_point last_{};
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
  return Seats::instance().allowed();
}

std::int64_t evenly(std::int64_t pieces) {
  const Seats& seats = Seats::instance();
  const std::int64_t caches = threads() == seats.count() ? seats.caches() : 1;
  if (caches < 2 || pieces < 2) return pieces;
  return std::max(caches, (pieces + caches / 2) / caches * caches);
}

void set_threads(int n) { g_override = std::max(0, n); }

void set_inline(bool on) { t_inline = on; }

bool is_inline() { return t_inline; }

void run(int tasks, const std::function<void(int)>& job) { Pool::instance().run(tasks, threads(), job, true); }

bool try_run(int tasks, const std::function<void(int)>& job) {
  return Pool::instance().run(tasks, threads(), job, false);
}

void rest() { Pool::instance().rest(); }

}  // namespace turbo
