// numpy.unique for texts of a fixed width. Numpy sorts all of them; here a table
// finds those that are alike, and only one of each kind is sorted.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "loop.h"
#include "parallel.h"
#include "pool.h"

namespace py = pybind11;

namespace turbo {
namespace {

u64 hash_of(const char* p, npy_intp size) {
  u64 h = 0x9E3779B97F4A7C15u ^ static_cast<u64>(size);
  for (; size >= 8; p += 8, size -= 8) {
    u64 w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * 0xD6E8FEB86659FD93u;
    h ^= h >> 32;
  }
  if (size) {
    u64 w = 0;
    std::memcpy(&w, p, static_cast<std::size_t>(size));
    h = (h ^ w) * 0xD6E8FEB86659FD93u;
    h ^= h >> 32;
  }
  return h;
}

// Kinds of items, in the order in which they come up.
class Kinds {
 public:
  struct Kind {
    u64 hash;
    npy_intp first, count;
  };

  Kinds(const char* base, npy_intp size) : base_(base), size_(size), table_(1024, -1) {}

  npy_intp add(u64 hash, npy_intp at, npy_intp count) {
    for (std::size_t k = hash & (table_.size() - 1);; k = (k + 1) & (table_.size() - 1)) {
      const npy_intp id = table_[k];
      if (id < 0) {
        table_[k] = static_cast<npy_intp>(all.size());
        all.push_back({hash, at, count});
        if (all.size() * 2 > table_.size()) grow();
        return static_cast<npy_intp>(all.size()) - 1;
      }
      Kind& kind = all[static_cast<std::size_t>(id)];
      if (kind.hash == hash && std::memcmp(base_ + kind.first * size_, base_ + at * size_, static_cast<std::size_t>(size_)) == 0) {
        kind.count += count;
        return id;
      }
    }
  }

  std::vector<Kind> all;

 private:
  void grow() {
    table_.assign(table_.size() * 4, -1);
    for (std::size_t id = 0; id < all.size(); ++id) {
      std::size_t k = all[id].hash & (table_.size() - 1);
      while (table_[k] >= 0) k = (k + 1) & (table_.size() - 1);
      table_[k] = static_cast<npy_intp>(id);
    }
  }

  const char* base_;
  npy_intp size_;
  std::vector<npy_intp> table_;
};

py::object made_array(npy_intp n) {
  PyObject* o = PyArray_SimpleNew(1, &n, NPY_INTP);
  if (!o) throw py::error_already_set();
  return py::reinterpret_steal<py::object>(o);
}
npy_intp* numbers(const py::object& o) { return static_cast<npy_intp*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(o.ptr()))); }

// The kinds in order and, as asked for, the first place, the kind of each item,
// and how many there are; or None.
py::object unique_words(const py::array& array, bool index, bool inverse, bool counts) {
  auto* a = reinterpret_cast<PyArrayObject*>(array.ptr());
  const int type = PyArray_TYPE(a);
  const npy_intp n = PyArray_SIZE(a), size = PyArray_ITEMSIZE(a);
  if ((type != NPY_UNICODE && type != NPY_STRING) || n == 0 || size == 0 || !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISBEHAVED_RO(a)) return py::none();
  const char* base = PyArray_BYTES(a);
  const py::object kind_of = inverse ? made_array(n) : py::none();
  npy_intp* to = inverse ? numbers(kind_of) : nullptr;
  const int pieces = static_cast<int>(threads() < 2 ? 1 : std::clamp<npy_intp>(n >> 13, 1, threads()));
  std::vector<Kinds> parts(static_cast<std::size_t>(pieces), Kinds(base, size));
  Kinds all(base, size);
  std::vector<npy_intp> order;
  {
    const py::gil_scoped_release free;
    run_checked(pieces, [&](int t) {
      Kinds& own = parts[static_cast<std::size_t>(t)];
      for (npy_intp i = n * t / pieces; i < n * (t + 1) / pieces; ++i) {
        const npy_intp id = own.add(hash_of(base + i * size, size), i, 1);
        if (to) to[i] = id;
      }
    });
    std::vector<std::vector<npy_intp>> names(parts.size());  // of the kinds of a part among all
    for (std::size_t t = 0; t < parts.size(); ++t)
      for (const Kinds::Kind& k : parts[t].all) names[t].push_back(all.add(k.hash, k.first, k.count));
    order.resize(all.all.size());
    std::iota(order.begin(), order.end(), npy_intp{0});
    const auto at = [&](npy_intp id) { return base + all.all[static_cast<std::size_t>(id)].first * size; };
    if (type == NPY_STRING)
      std::sort(order.begin(), order.end(), [&](npy_intp x, npy_intp y) { return std::memcmp(at(x), at(y), static_cast<std::size_t>(size)) < 0; });
    else
      std::sort(order.begin(), order.end(), [&](npy_intp x, npy_intp y) {
        const auto *p = reinterpret_cast<const u32*>(at(x)), *q = reinterpret_cast<const u32*>(at(y));
        return std::lexicographical_compare(p, p + size / 4, q, q + size / 4);
      });
    if (to) {
      std::vector<npy_intp> rank(order.size());
      for (std::size_t k = 0; k < order.size(); ++k) rank[static_cast<std::size_t>(order[k])] = static_cast<npy_intp>(k);
      run(pieces, [&](int t) {
        const auto& name = names[static_cast<std::size_t>(t)];
        for (npy_intp i = n * t / pieces; i < n * (t + 1) / pieces; ++i) to[i] = rank[static_cast<std::size_t>(name[static_cast<std::size_t>(to[i])])];
      });
    }
  }
  const auto many = static_cast<npy_intp>(order.size());
  PyArray_Descr* d = PyArray_DESCR(a);
  Py_INCREF(d);
  PyObject* o = PyArray_NewFromDescr(&PyArray_Type, d, 1, &many, nullptr, nullptr, 0, nullptr);
  if (!o) throw py::error_already_set();
  py::list found;
  found.append(py::reinterpret_steal<py::object>(o));
  char* items = PyArray_BYTES(reinterpret_cast<PyArrayObject*>(o));
  const py::object first = index ? made_array(many) : py::none(), count = counts ? made_array(many) : py::none();
  for (npy_intp k = 0; k < many; ++k) {
    const Kinds::Kind& kind = all.all[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])];
    std::memcpy(items + k * size, base + kind.first * size, static_cast<std::size_t>(size));
    if (index) numbers(first)[k] = kind.first;
    if (counts) numbers(count)[k] = kind.count;
  }
  if (index) found.append(first);
  if (inverse) found.append(kind_of);
  if (counts) found.append(count);
  return py::tuple(found);
}

}  // namespace

void add_words(py::module_& m) {
  m.def("unique_words", &unique_words, py::arg("a"), py::arg("index"), py::arg("inverse"), py::arg("counts"));
}

}  // namespace turbo
