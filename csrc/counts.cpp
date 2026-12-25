// Counting: histograms with bins of one width, small whole numbers, and the
// keys of a sort by several columns packed into one number.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "loop.h"
#include "pool.h"

namespace py = pybind11;

namespace turbo {
namespace {

PyArrayObject* raw(const py::array& a) { return reinterpret_cast<PyArrayObject*>(a.ptr()); }

// Calls f with a value of the type of `a`; false if there is no kernel for it.
template <class F>
bool with_number(const py::array& a, const F& f) {
  // Without a new reference to the type: threads come here without the lock.
  const char kind = PyArray_DESCR(raw(a))->kind;
  const auto size = PyArray_ITEMSIZE(raw(a));
  if (kind == 'f') return size == 8 ? (f(double{}), true) : size == 4 && (f(float{}), true);
  const bool sign = kind == 'i';
  if (kind != 'i' && kind != 'u') return false;
  switch (size) {
    case 1: return sign ? f(std::int8_t{}) : f(std::uint8_t{}), true;
    case 2: return sign ? f(std::int16_t{}) : f(std::uint16_t{}), true;
    case 4: return sign ? f(std::int32_t{}) : f(std::uint32_t{}), true;
    case 8: return sign ? f(std::int64_t{}) : f(std::uint64_t{}), true;
    default: return false;
  }
}

npy_intp share(npy_intp n, npy_intp grain) {
  return threads() < 2 || is_inline() ? 1 : evenly(std::clamp<npy_intp>(n / grain, 1, 2 * threads()));
}

py::array counts_array(npy_intp n) {
  PyObject* made = PyArray_ZEROS(1, &n, NPY_INTP, 0);
  if (!made) throw py::error_already_set();
  return py::reinterpret_steal<py::array>(made);
}

// Tables of the threads, added up.
template <class Job>
void count_by_threads(npy_intp n, npy_intp bins, npy_intp grain, npy_intp* total, const Job& job) {
  const npy_intp pieces = share(n, std::max(grain, 4 * bins));
  constexpr npy_intp kLine = 8;  // counts of two threads never share a cache line
  const npy_intp width = (bins + kLine - 1) / kLine * kLine + kLine;
  std::vector<npy_intp> tables(static_cast<std::size_t>(pieces * width), 0);
  run(static_cast<int>(pieces), [&](int t) { job(n * t / pieces, n * (t + 1) / pieces, tables.data() + t * width); });
  for (npy_intp t = 0; t < pieces; ++t)
    for (npy_intp k = 0; k < bins; ++k) total[k] += tables[static_cast<std::size_t>(t * width + k)];
}

// numpy.histogram for bins of one width, step by step as numpy does it: the
// place by arithmetic, then a look at the edges of the bin.
template <class In, class T>
void histogram(const In* a, npy_intp n, T first, T extent, const T* edges, npy_intp bins, npy_intp* total) {
  const T many = static_cast<T>(bins), last = edges[bins];
  count_by_threads(n, bins, 1 << 14, total, [&](npy_intp lo, npy_intp hi, npy_intp* counts) {
    constexpr npy_intp kBlock = 512;
    T v[kBlock];
    std::int32_t place[kBlock];
    // Two tables, taken in turns: a count waits for the one before it if both
    // are for one bin. Their place 0 is for what lies outside.
    std::vector<npy_intp> tables(static_cast<std::size_t>(2 * (bins + 1)), 0);
    npy_intp* const two[2] = {tables.data(), tables.data() + bins + 1};
    for (npy_intp at = lo; at < hi; at += kBlock) {
      const npy_intp some = std::min(kBlock, hi - at);
      for (npy_intp i = 0; i < some; ++i) {
        v[i] = static_cast<T>(a[at + i]);
        const T p = (v[i] - first) / extent * many;
        place[i] = static_cast<std::int32_t>((v[i] >= first) & (v[i] <= last) ? p : T(-1));
      }
      for (npy_intp i = 0; i < some; ++i) {
        npy_intp k = place[i];
        const bool in = k >= 0;
        k = in ? k : 0;
        k -= k == bins;
        k -= v[i] < edges[k] && k > 0;
        k += (v[i] >= edges[k + 1]) & (k != bins - 1);
        ++two[i & 1][in ? k + 1 : 0];
      }
    }
    for (npy_intp k = 0; k < bins; ++k) counts[k] += two[0][k + 1] + two[1][k + 1];
  });
}

py::object histogram_array(const py::array& a, double first, double extent, const py::array& edges) {
  const npy_intp n = a.size(), bins = edges.size() - 1;
  const bool narrow = a.dtype().kind() == 'f' && a.itemsize() == 4;
  if (edges.itemsize() != (narrow ? 4 : 8) || edges.dtype().kind() != 'f' || !PyArray_ISCARRAY_RO(raw(a)) || !PyArray_ISCARRAY_RO(raw(edges))) return py::none();
  py::array out = counts_array(bins);
  auto* total = static_cast<npy_intp*>(PyArray_DATA(raw(out)));
  const void *from = PyArray_DATA(raw(a)), *e = PyArray_DATA(raw(edges));
  bool known = false;
  {
    const py::gil_scoped_release free;
    known = with_number(a, [&](auto zero) {
      using In = decltype(zero);
      using T = std::conditional_t<std::is_same_v<In, float>, float, double>;
      histogram<In, T>(static_cast<const In*>(from), n, static_cast<T>(first), static_cast<T>(extent), static_cast<const T*>(e), bins, total);
    });
  }
  return known ? py::object(out) : py::none();
}

// How often each of the small numbers 0, 1, 2... comes; None if one is negative or large.
py::object count_small(const py::array& a, npy_intp least) {
  const npy_intp n = a.size();
  if (n == 0 || a.dtype().kind() == 'f' || !PyArray_ISCARRAY_RO(raw(a))) return py::none();
  const void* from = PyArray_DATA(raw(a));
  constexpr npy_intp kMost = 1 << 16;
  std::vector<npy_intp> total(static_cast<std::size_t>(kMost), 0);
  std::atomic<npy_intp> top{-1};
  std::atomic<bool> outside{false};
  bool known = false;
  {
    const py::gil_scoped_release free;
    known = with_number(a, [&](auto zero) {
      using In = decltype(zero);
      if constexpr (std::is_integral_v<In>) {
        const In* v = static_cast<const In*>(from);
        const npy_intp pieces = share(n, 1 << 15);
        run(static_cast<int>(pieces), [&](int t) {
          In low = v[n * t / pieces], high = low;
          for (npy_intp i = n * t / pieces; i < n * (t + 1) / pieces; ++i) {
            low = std::min(low, v[i]);
            high = std::max(high, v[i]);
          }
          if (low < 0 || static_cast<std::uint64_t>(high) >= static_cast<std::uint64_t>(kMost)) {
            outside = true;
            return;
          }
          const auto h = static_cast<npy_intp>(high);
          for (npy_intp seen = top; seen < h && !top.compare_exchange_weak(seen, h);) {
          }
        });
        if (2 * (top + 1) > kMost) outside = true;  // two tables have to fit
        if (outside) return;
        const npy_intp bins = top + 1;
        // Two tables in turn: the same number twice in a row does not wait for itself.
        count_by_threads(n, 2 * bins, 1 << 15, total.data(), [&](npy_intp lo, npy_intp hi, npy_intp* counts) {
          npy_intp i = lo;
          for (; i + 2 <= hi; i += 2) {
            ++counts[2 * static_cast<npy_intp>(v[i])];
            ++counts[2 * static_cast<npy_intp>(v[i + 1]) + 1];
          }
          if (i < hi) ++counts[2 * static_cast<npy_intp>(v[i])];
        });
      }
    });
  }
  if (!known || outside) return py::none();
  const npy_intp bins = top + 1;
  py::array out = counts_array(std::max(bins, least));
  auto* to = static_cast<npy_intp*>(PyArray_DATA(raw(out)));
  for (npy_intp k = 0; k < bins; ++k) to[k] = total[static_cast<std::size_t>(2 * k)] + total[static_cast<std::size_t>(2 * k + 1)];
  return out;
}

// One number for each row of several columns of whole numbers, in the order
// of the rows; the last column counts most. None if 64 bits are too few.
py::object pack(const std::vector<py::array>& columns) {
  const npy_intp n = columns[0].size();
  std::vector<std::uint64_t> low(columns.size()), range(columns.size());
  std::vector<int> shift(columns.size());
  const auto bits_of = [](std::uint64_t v) {
    int bits = 0;
    for (; v; v >>= 1) ++bits;
    return bits;
  };
  int bits = 0;
  for (std::size_t c = 0; c < columns.size(); ++c) {
    const py::array& a = columns[c];
    if (a.size() != n || a.dtype().kind() == 'f' || !PyArray_ISCARRAY_RO(raw(a))) return py::none();
    const void* from = PyArray_DATA(raw(a));
    const npy_intp pieces = share(n, 1 << 15);
    bool known = false;
    {
      const py::gil_scoped_release free;
      known = with_number(a, [&](auto zero) {
        using In = decltype(zero);
        const In* v = static_cast<const In*>(from);
        std::vector<In> lows(static_cast<std::size_t>(pieces)), highs(static_cast<std::size_t>(pieces));
        run(static_cast<int>(pieces), [&](int t) {
          In l = v[n * t / pieces], h = l;
          for (npy_intp i = n * t / pieces; i < n * (t + 1) / pieces; ++i) {
            l = std::min(l, v[i]);
            h = std::max(h, v[i]);
          }
          lows[static_cast<std::size_t>(t)] = l;
          highs[static_cast<std::size_t>(t)] = h;
        });
        const In l = *std::min_element(lows.begin(), lows.end()), h = *std::max_element(highs.begin(), highs.end());
        low[c] = static_cast<std::uint64_t>(l);
        range[c] = static_cast<std::uint64_t>(h) - static_cast<std::uint64_t>(l);
      });
    }
    if (!known) return py::none();
    shift[c] = bits;
    bits += bits_of(range[c]);
    if (bits > 64) return py::none();
  }
  const bool narrow = bits <= 32;
  npy_intp size = n;
  PyObject* made = PyArray_SimpleNew(1, &size, narrow ? NPY_UINT32 : NPY_UINT64);
  if (!made) throw py::error_already_set();
  py::array out = py::reinterpret_steal<py::array>(made);
  void* to = PyArray_DATA(raw(out));
  const auto fill = [&](auto kind) {
    using Out = decltype(kind);
    auto* o = static_cast<Out*>(to);
    const npy_intp pieces = share(n, 1 << 14);
    run(static_cast<int>(pieces), [&](int t) {
      const npy_intp lo = n * t / pieces, hi = n * (t + 1) / pieces;
      std::fill(o + lo, o + hi, Out{0});
      for (std::size_t c = 0; c < columns.size(); ++c)
        with_number(columns[c], [&](auto zero) {
          using In = decltype(zero);
          if constexpr (std::is_integral_v<In>) {
            const In* v = static_cast<const In*>(PyArray_DATA(raw(columns[c])));
            const std::uint64_t l = low[c];
            const int s = shift[c];
            if (range[c] == 0) return;
            for (npy_intp i = lo; i < hi; ++i) o[i] |= static_cast<Out>((static_cast<std::uint64_t>(v[i]) - l) << s);
          }
        });
    });
  };
  {
    const py::gil_scoped_release free;
    narrow ? fill(std::uint32_t{}) : fill(std::uint64_t{});
  }
  return out;
}

// numpy.searchsorted for a few edges in order: how many of them lie below each
// number, with `equal` also those equal to it. NaN comes after all.
template <class T, class In>
void count_below(const In* v, npy_intp n, const std::vector<T>& edges, bool equal, npy_intp* out) {
  for (npy_intp i = 0; i < n; ++i) out[i] = 0;
  for (const T e : edges) {
    if (equal)
      for (npy_intp i = 0; i < n; ++i) out[i] += !(static_cast<T>(v[i]) < e);
    else
      for (npy_intp i = 0; i < n; ++i) out[i] += !(static_cast<T>(v[i]) <= e);
  }
}

py::object below(const std::vector<double>& edges, const py::array& v, bool equal) {
  if (!PyArray_ISCARRAY_RO(raw(v))) return py::none();
  PyObject* made = PyArray_SimpleNew(PyArray_NDIM(raw(v)), PyArray_DIMS(raw(v)), NPY_INTP);
  if (!made) throw py::error_already_set();
  py::object out = py::reinterpret_steal<py::object>(made);
  auto* to = static_cast<npy_intp*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
  const npy_intp n = PyArray_SIZE(raw(v));
  const void* from = PyArray_DATA(raw(v));
  bool known;
  {
    const py::gil_scoped_release free;
    known = with_number(v, [&](auto zero) {
      using In = decltype(zero);
      constexpr npy_intp kBlock = 1024;
      const npy_intp pieces = share(n, (1 << 16) / static_cast<npy_intp>(edges.size() + 1)), blocks = (n + kBlock - 1) / kBlock;
      run(static_cast<int>(pieces), [&](int t) {
        for (npy_intp b = blocks * t / pieces; b < blocks * (t + 1) / pieces; ++b)
          count_below(static_cast<const In*>(from) + b * kBlock, std::min(kBlock, n - b * kBlock), edges, equal, to + b * kBlock);
      });
    });
  }
  return known ? out : py::none();
}

// numpy.nan_to_num of an array of float32 or float64, as a new one.
template <class T>
void fill_odd(const T* a, npy_intp n, T nan, T most, T least, T* out) {
  constexpr T kInf = std::numeric_limits<T>::infinity();
  for (npy_intp i = 0; i < n; ++i) {
    T v = a[i];
    v = v == kInf ? most : v;
    v = v == -kInf ? least : v;
    out[i] = v == v ? v : nan;
  }
}

py::object nan_to_num(const py::array& a, double nan, const py::object& most, const py::object& least) {
  const int type = PyArray_TYPE(raw(a));
  if (!PyArray_ISCARRAY_RO(raw(a)) || (type != NPY_FLOAT && type != NPY_DOUBLE)) return py::none();
  PyObject* made = PyArray_SimpleNew(PyArray_NDIM(raw(a)), PyArray_DIMS(raw(a)), type);
  if (!made) throw py::error_already_set();
  py::object out = py::reinterpret_steal<py::object>(made);
  void* to = PyArray_DATA(reinterpret_cast<PyArrayObject*>(made));
  const void* from = PyArray_DATA(raw(a));
  const npy_intp n = PyArray_SIZE(raw(a));
  const auto fill = [&](auto zero) {
    using T = decltype(zero);
    const T high = most.is_none() ? std::numeric_limits<T>::max() : static_cast<T>(most.cast<double>());
    const T low = least.is_none() ? std::numeric_limits<T>::lowest() : static_cast<T>(least.cast<double>());
    const py::gil_scoped_release free;
    const npy_intp pieces = share(n * static_cast<npy_intp>(sizeof(T)), 1 << 17);
    run(static_cast<int>(pieces), [&](int t) {
      const npy_intp lo = n * t / pieces;
      fill_odd(static_cast<const T*>(from) + lo, n * (t + 1) / pieces - lo, static_cast<T>(nan), high, low, static_cast<T*>(to) + lo);
    });
  };
  type == NPY_FLOAT ? fill(0.0f) : fill(0.0);
  return out;
}

}  // namespace

void add_counts(py::module_& m) {
  m.def("histogram", &histogram_array, py::arg("a"), py::arg("first"), py::arg("extent"), py::arg("edges"));
  m.def("count_small", &count_small, py::arg("a"), py::arg("least"));
  m.def("below", &below, py::arg("edges"), py::arg("v"), py::arg("equal"));
  m.def("nan_to_num", &nan_to_num, py::arg("a"), py::arg("nan"), py::arg("most"), py::arg("least"));
  m.def("pack", &pack, py::arg("columns"));
}

}  // namespace turbo
