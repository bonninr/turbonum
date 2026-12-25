// A numpy memory handler that keeps large freed blocks for reuse.
//
// The first touch of a fresh page costs a page fault: for an array of a few
// MiB more than most operations on it, and the threads of one process wait
// for each other there. The handler hands a freed block out again for a
// request of about the same size. Real allocation, and everything small,
// goes to the handler that was active before. numpy has an official call for
// this (PyDataMem_SetHandler).
#include "memory.h"

#include "pool.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <pybind11/pybind11.h>

#include <numpy/arrayobject.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace py = pybind11;

namespace turbo {
namespace {

constexpr std::size_t kLeast = std::size_t{1} << 18;  // smaller blocks are not kept
constexpr std::size_t kMost = SIZE_MAX - (std::size_t{1} << 22);
constexpr std::size_t kLine = 64;  // blocks start a cache line
constexpr std::size_t kHuge = std::size_t{2} << 20, kLeastHuge = std::size_t{2} << 20;  // large ones a page of 2 MiB, where there are such

struct Block {
  void* base;        // what the handler before ours returned
  std::size_t room;  // usable bytes from its start on
  std::size_t size;  // asked for
  bool plain;        // from the C library, for a kernel: no handler knows it
};
struct Kept {
  void* user;
  Block block;
};

struct State {
  std::mutex lock;
  PyDataMemAllocator next{};  // set once: it allocated every block given out
  bool chained = false;
  std::size_t limit = 0;  // bytes to keep
  std::size_t kept_bytes = 0;
  std::unordered_map<void*, Block> live;  // large blocks given out
  std::vector<Kept> kept;                 // oldest first
  PyObject* ours = nullptr;
  PyObject* previous = nullptr;
};

// Never destroyed: arrays may be freed while the interpreter shuts down.
State& state() {
  static State* s = [] {
    static State* made = new State;
#if !defined(_WIN32)
    // Kernels come here without the GIL: a child must not get the lock closed.
    pthread_atfork([] { made->lock.lock(); }, [] { made->lock.unlock(); }, [] { made->lock.unlock(); });
#endif
    return made;
  }();
  return *s;
}

bool large(std::size_t size) { return size >= kLeast && size <= kMost; }
std::size_t rounded(std::size_t size) { return (size + 4095) & ~std::size_t{4095}; }

void release(State& s, const std::vector<Kept>& drop) {
  for (const Kept& k : drop) {
    if (k.block.plain) std::free(k.block.base);
    else s.next.free(s.next.ctx, k.block.base, k.block.size);
  }
}

// Sets `reused` if the block has been used before.
void* give(std::size_t size, bool zero, bool plain, bool& reused) {
  State& s = state();
  const std::size_t room = rounded(size);
  {
    std::lock_guard<std::mutex> guard(s.lock);
    // The smallest that is large enough and not much too large; of those the last one freed.
    std::size_t i = s.kept.size();
    for (std::size_t j = s.kept.size(); j-- > 0;) {
      const std::size_t has = s.kept[j].block.room;
      if ((plain && !s.kept[j].block.plain) || has < room) continue;
      if (has - room <= room / 8 && (i == s.kept.size() || has < s.kept[i].block.room)) i = j;
    }
    if (i < s.kept.size()) {
      const Kept k = s.kept[i];
      s.live.emplace(k.user, k.block);
      s.kept.erase(s.kept.begin() + static_cast<std::ptrdiff_t>(i));
      s.kept_bytes -= k.block.room;
      reused = true;
      return k.user;
    }
  }
  reused = false;
  // A last page that is half used or more is a large one as well.
  const std::size_t line = room >= kLeastHuge ? kHuge : kLine, rest = room % kHuge;
  const std::size_t all = room + line + (line == kHuge && rest >= kHuge / 2 ? kHuge - rest : 0);
  void* base = plain ? std::malloc(all) : zero ? s.next.calloc(s.next.ctx, 1, all) : s.next.malloc(s.next.ctx, all);
  if (!base) return nullptr;
#if defined(__linux__)
  if (line == kHuge) {  // as numpy does for its own from 4 MiB on
    const auto page = (reinterpret_cast<std::uintptr_t>(base) + 4095) & ~std::uintptr_t{4095};
    madvise(reinterpret_cast<void*>(page), all - 4096, MADV_HUGEPAGE);
  }
#endif
  const auto at = reinterpret_cast<std::uintptr_t>(base);
  void* user = reinterpret_cast<void*>((at + line - 1) & ~(line - 1));
#if defined(__linux__)
  // Threads that write to a new page of 2 MiB at the same time each have the
  // system clear one, and all but one are thrown away. So every page is
  // touched once beforehand. Memory of zeros stays untouched: programs count
  // on it to cost nothing until they write.
  if (line == kHuge && !zero && size <= s.limit) {
    const std::size_t pages = (room + kHuge - 1) / kHuge;
    try_run(static_cast<int>(pages), [&](int t) { static_cast<volatile char*>(user)[static_cast<std::size_t>(t) * kHuge] = 0; });
  }
#endif
  std::lock_guard<std::mutex> guard(s.lock);
  s.live.emplace(user, Block{base, room, all, plain});
  return user;
}

// Takes a block back. False if it is not one of ours. A kernel has only plain
// ones and makes room among them: handlers may want the GIL.
bool take(void* user, bool kernel = false) {
  if (reinterpret_cast<std::uintptr_t>(user) & (kLine - 1)) return false;  // spares most small blocks the lock
  State& s = state();
  std::vector<Kept> drop;
  {
    std::lock_guard<std::mutex> guard(s.lock);
    const auto found = s.live.find(user);
    if (found == s.live.end()) return false;
    const Block block = found->second;
    s.live.erase(found);
    if (block.room > s.limit) {
      drop.push_back({user, block});
    } else {
      for (auto old = s.kept.begin(); s.kept_bytes + block.room > s.limit && old != s.kept.end();) {
        if (kernel && !old->block.plain) {
          ++old;
          continue;
        }
        s.kept_bytes -= old->block.room;
        drop.push_back(*old);
        old = s.kept.erase(old);
      }
      if (s.kept_bytes + block.room <= s.limit) {
        s.kept.push_back({user, block});
        s.kept_bytes += block.room;
      } else {
        drop.push_back({user, block});
      }
    }
  }
  release(s, drop);
  return true;
}

void* keep_malloc(void*, std::size_t size) {
  State& s = state();
  bool reused;
  return large(size) ? give(size, false, false, reused) : s.next.malloc(s.next.ctx, size);
}

void clear(void* p, std::size_t size) {
  constexpr std::size_t kPart = std::size_t{1} << 20;
  const std::size_t tasks = std::min<std::size_t>(size / kPart, static_cast<std::size_t>(threads()));
  const bool done = tasks > 1 && try_run(static_cast<int>(tasks), [&](int t) {
    const std::size_t lo = size * static_cast<std::size_t>(t) / tasks, hi = size * static_cast<std::size_t>(t + 1) / tasks;
    std::memset(static_cast<char*>(p) + lo, 0, hi - lo);
  });
  if (!done) std::memset(p, 0, size);
}

void* keep_calloc(void*, std::size_t count, std::size_t each) {
  State& s = state();
  if ((each && count > SIZE_MAX / each) || !large(count * each)) return s.next.calloc(s.next.ctx, count, each);
  bool reused;
  void* p = give(count * each, true, false, reused);
  if (p && reused) clear(p, count * each);
  return p;
}

void keep_free(void*, void* p, std::size_t size) {
  State& s = state();
  // The size numpy names here need not be the one it asked for.
  if (p && !take(p)) s.next.free(s.next.ctx, p, size);
}

void* keep_realloc(void* ctx, void* p, std::size_t size) {
  State& s = state();
  if (!p) return keep_malloc(ctx, size);
  std::size_t room = 0;
  {
    std::lock_guard<std::mutex> guard(s.lock);
    const auto found = s.live.find(p);
    if (found != s.live.end()) room = found->second.room;
  }
  if (!room) return s.next.realloc(s.next.ctx, p, size);  // small so far: stays with its handler
  if (size <= room && room - size <= room / 8 + 4096) return p;
  void* to = keep_malloc(ctx, size);
  if (!to) return nullptr;
  std::memcpy(to, p, std::min(room, size));
  take(p);
  return to;
}

PyDataMem_Handler& handler() {
  static PyDataMem_Handler h = [] {
    PyDataMem_Handler x{};
    std::strncpy(x.name, "turbonum", sizeof(x.name) - 1);
    x.version = 1;
    x.allocator = {nullptr, keep_malloc, keep_calloc, keep_realloc, keep_free};
    return x;
  }();
  return h;
}

void forget(State& s) {
  std::vector<Kept> drop;
  {
    std::lock_guard<std::mutex> guard(s.lock);
    drop.swap(s.kept);
    s.kept_bytes = 0;
  }
  release(s, drop);
}

// Makes ours numpy's handler in this context, keeping up to `limit` bytes.
// False if another handler has taken over since the last time.
bool keep_memory(std::size_t limit) {
  State& s = state();
  if (!s.ours) s.ours = PyCapsule_New(&handler(), "mem_handler", nullptr);  // for good
  if (!s.ours) throw py::error_already_set();
  const auto current = py::reinterpret_steal<py::object>(PyDataMem_GetHandler());
  if (!current) throw py::error_already_set();
  if (current.ptr() != s.ours) {
    if (!s.chained) {
      auto* h = static_cast<PyDataMem_Handler*>(PyCapsule_GetPointer(current.ptr(), "mem_handler"));
      if (!h) throw py::error_already_set();
      s.next = h->allocator;
      s.previous = py::object(current).release().ptr();
      s.chained = true;
    } else if (current.ptr() != s.previous) {
      return false;
    }
    PyObject* old = PyDataMem_SetHandler(s.ours);
    if (!old) throw py::error_already_set();
    Py_DECREF(old);
  }
  std::lock_guard<std::mutex> guard(s.lock);
  s.limit = limit;
  return true;
}

// Puts the handler before ours back and frees what was kept. Arrays made
// meanwhile still go through ours when they are freed.
void release_memory() {
  State& s = state();
  if (!s.chained) return;
  {
    std::lock_guard<std::mutex> guard(s.lock);
    s.limit = 0;
  }
  forget(s);
  const auto current = py::reinterpret_steal<py::object>(PyDataMem_GetHandler());
  if (!current) throw py::error_already_set();
  if (current.ptr() != s.ours) return;
  PyObject* old = PyDataMem_SetHandler(s.previous);
  if (!old) throw py::error_already_set();
  Py_DECREF(old);
}

}  // namespace

void* borrow(std::size_t bytes) {
  bool reused;
  return large(bytes) ? give(bytes, false, true, reused) : std::malloc(std::max<std::size_t>(bytes, 1));
}

void bring_back(void* p, std::size_t bytes) {
  if (!large(bytes)) std::free(p);
  else take(p, true);
}

void add_memory(py::module_& m) {
  m.def("keep_memory", &keep_memory, py::arg("limit"));
  m.def("release_memory", &release_memory);
  m.def("kept_memory", [] {
    State& s = state();
    std::lock_guard<std::mutex> guard(s.lock);
    return s.kept_bytes;
  });
}

}  // namespace turbo
