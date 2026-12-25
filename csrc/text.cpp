// Numbers in text files: what np.loadtxt reads and np.savetxt writes, for
// plain tables. Lines are independent of each other, so threads share them.
// Whatever is not a plain table goes to numpy, which knows what to say.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL turbonum_array
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#include "loop.h"
#include "parallel.h"
#include "pool.h"

namespace py = pybind11;

#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#define TURBO_TEXT 1
#endif

namespace turbo {
namespace {

#ifdef TURBO_TEXT

bool is_blank(char c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f'; }

// A number between blanks, as Python's float() reads it. False if it is not
// one, or not one that can be told quickly.
bool read_number(const char* at, const char* end, double& to) {
  while (at < end && is_blank(*at)) ++at;
  while (end > at && is_blank(end[-1])) --end;
  if (at == end) return false;
  const bool minus = *at == '-';
  if (minus || *at == '+') ++at;
  if (at == end) return false;
  if (!((*at >= '0' && *at <= '9') || *at == '.')) {
    const auto is = [&](const char* word) {
      const auto n = static_cast<std::ptrdiff_t>(std::strlen(word));
      return end - at == n && std::equal(at, end, word, [](char a, char b) { return (a | 32) == b; });
    };
    if (is("nan") && !minus) return to = std::numeric_limits<double>::quiet_NaN(), true;
    if (!is("inf") && !is("infinity")) return false;
    to = minus ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
    return true;
  }
  // Up to 15 digits and a small power of ten: both are exact, and so one
  // division rounds as it should.
  static constexpr double kTens[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
  if (end - at <= 16) {
    std::uint64_t digits = 0;
    const char* point = nullptr;
    const char* p = at;
    int count = 0;
    for (; p < end; ++p) {
      const unsigned d = static_cast<unsigned char>(*p) - unsigned{'0'};
      if (d < 10) digits = digits * 10 + d, ++count;
      else if (*p == '.' && !point) point = p;
      else break;
    }
    if (p == end && count > 0 && count <= 15) {
      const double v = static_cast<double>(digits) / (point ? kTens[end - point - 1] : 1.0);
      to = minus ? -v : v;
      return true;
    }
  }
  double v = 0;
  const auto [stop, error] = std::from_chars(at, end, v, std::chars_format::general);
  if (error != std::errc{} || stop != end) return false;
  to = minus ? -v : v;
  return true;
}

struct Part {
  std::vector<double> values;
  npy_intp rows = 0, columns = -1;
};

// The lines of a table from `at` to `end`; false if they are not all alike.
bool read_lines(const char* at, const char* end, char between, char comment, Part& to) {
  const bool blanks = between == 0;
  while (at < end) {
    const auto* line_end = static_cast<const char*>(std::memchr(at, '\n', static_cast<std::size_t>(end - at)));
    const char* next = line_end ? line_end + 1 : end;
    const char* stop = line_end ? line_end : end;
    if (line_end && stop > at && stop[-1] == '\r') --stop;
    if (comment)
      if (const void* c = std::memchr(at, comment, static_cast<std::size_t>(stop - at))) stop = static_cast<const char*>(c);
    npy_intp columns = 0;
    double v;
    if (blanks) {
      for (;;) {
        while (at < stop && is_blank(*at)) ++at;
        if (at == stop) break;
        const char* from = at;
        while (at < stop && !is_blank(*at)) ++at;
        if (!read_number(from, at, v)) return false;
        to.values.push_back(v);
        ++columns;
      }
    } else if (at < stop) {
      for (;;) {
        const auto* found = static_cast<const char*>(std::memchr(at, between, static_cast<std::size_t>(stop - at)));
        if (!read_number(at, found ? found : stop, v)) return false;
        to.values.push_back(v);
        ++columns;
        if (!found) break;
        at = found + 1;
      }
    }
    at = next;
    if (columns == 0) continue;
    if (to.columns < 0) to.columns = columns;
    if (to.columns != columns) return false;
    ++to.rows;
  }
  return true;
}

// The table in the bytes of a file as an array of two axes, or None.
py::object read_table(const py::bytes& text, const std::string& between, const std::string& comment, npy_intp skip) {
  char* data = nullptr;
  Py_ssize_t size = 0;
  if (PyBytes_AsStringAndSize(text.ptr(), &data, &size) < 0) throw py::error_already_set();
  const char *at = data, *const end = data + size;
  std::vector<Part> parts;
  std::atomic<bool> good{true};
  npy_intp rows = 0, columns = -1;
  {
    const py::gil_scoped_release free;
    // Other signs, or a line that ends in another way, are for numpy to read.
    const int pieces = static_cast<int>(std::clamp<Py_ssize_t>(size >> 16, 1, 3 * threads()));
    run(pieces, [&](int t) {
      unsigned char odd = 0;
      const char *lo = data + size * t / pieces, *hi = data + size * (t + 1) / pieces;
      for (const char* p = lo; p < hi; ++p) odd |= static_cast<unsigned char>((static_cast<unsigned char>(*p) & 0x80) | (*p == 0) << 7);
      if (odd) good = false;
      for (const char* p = lo; p < hi && (p = static_cast<const char*>(std::memchr(p, '\r', static_cast<std::size_t>(hi - p)))); ++p)
        if (p + 1 == end || p[1] != '\n') good = false;
    });
    for (; good && skip > 0 && at < end; --skip) {
      const void* line_end = std::memchr(at, '\n', static_cast<std::size_t>(end - at));
      at = line_end ? static_cast<const char*>(line_end) + 1 : end;
    }
    if (good) {
      std::vector<const char*> cuts{at};
      for (int t = 1; t < pieces; ++t) {
        const char* from = std::max(cuts.back(), at + (end - at) * t / pieces);
        const void* line_end = from < end ? std::memchr(from, '\n', static_cast<std::size_t>(end - from)) : nullptr;
        cuts.push_back(line_end ? static_cast<const char*>(line_end) + 1 : end);
      }
      cuts.push_back(end);
      parts.resize(static_cast<std::size_t>(pieces));
      run_checked(pieces, [&](int t) {
        const auto k = static_cast<std::size_t>(t);
        if (good && !read_lines(cuts[k], cuts[k + 1], between.empty() ? '\0' : between[0], comment.empty() ? '\0' : comment[0], parts[k])) good = false;
      });
    }
    for (const Part& p : parts) {
      if (p.rows == 0) continue;
      if (columns >= 0 && columns != p.columns) good = false;
      columns = p.columns;
      rows += p.rows;
    }
  }
  if (!good || rows == 0) return py::none();
  npy_intp shape[2] = {rows, columns};
  PyObject* made = PyArray_SimpleNew(2, shape, NPY_DOUBLE);
  if (!made) throw py::error_already_set();
  py::object out = py::reinterpret_steal<py::object>(made);
  auto* to = static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(made)));
  std::vector<double*> places;
  for (const Part& p : parts) {
    places.push_back(to);
    to += p.values.size();
  }
  {
    const py::gil_scoped_release free;
    run(static_cast<int>(parts.size()), [&](int t) {
      const Part& p = parts[static_cast<std::size_t>(t)];
      if (!p.values.empty()) std::memcpy(places[static_cast<std::size_t>(t)], p.values.data(), p.values.size() * sizeof(double));
    });
  }
  return out;
}

struct Form {
  char kind;
  int width, digits;
};

template <class T>
void write_number(T value, const Form& form, std::string& to) {
  char some[512];
  std::vector<char> more;
  char *from = some, *end = some + sizeof some;
  if constexpr (std::is_integral_v<T>) {
    if (form.kind == 'd') {
      end = std::to_chars(from, end, value).ptr;
      if (end - from < form.width) to.append(static_cast<std::size_t>(form.width - (end - from)), ' ');
      to.append(from, end);
      return;
    }
  }
  const double v = static_cast<double>(value);
  if (std::isnan(v)) {
    end = std::copy_n("nan", 3, from);
  } else if (std::isinf(v)) {
    end = v < 0 ? std::copy_n("-inf", 4, from) : std::copy_n("inf", 3, from);
  } else {
    const auto how = form.kind == 'f' ? std::chars_format::fixed : form.kind == 'e' ? std::chars_format::scientific : std::chars_format::general;
    auto done = std::to_chars(from, end, v, how, form.digits);
    if (done.ec != std::errc{}) {
      more.resize(512 + static_cast<std::size_t>(form.digits));
      from = more.data();
      done = std::to_chars(from, from + more.size(), v, how, form.digits);
    }
    end = done.ptr;
  }
  if (end - from < form.width) to.append(static_cast<std::size_t>(form.width - (end - from)), ' ');
  to.append(from, end);
}

// Lines lo <= i < hi of a table as np.savetxt writes them, or None.
py::object write_table(const py::array& a, char kind, int width, int digits, const std::string& between, const std::string& after) {
  auto* x = reinterpret_cast<PyArrayObject*>(a.ptr());
  if (PyArray_NDIM(x) != 2 || !PyArray_ISBEHAVED_RO(x) || digits > 200 || width > 200) return py::none();
  const npy_intp rows = PyArray_DIM(x, 0), columns = PyArray_DIM(x, 1), down = PyArray_STRIDE(x, 0), across = PyArray_STRIDE(x, 1);
  const Form form{kind, width, digits};
  const int pieces = static_cast<int>(std::clamp<npy_intp>(rows * columns / 1024, 1, 3 * threads()));
  std::vector<std::string> parts(static_cast<std::size_t>(pieces));
  const auto write = [&](auto zero) {
    using T = decltype(zero);
    const py::gil_scoped_release free;
    run_checked(pieces, [&](int t) {
      std::string& to = parts[static_cast<std::size_t>(t)];
      for (npy_intp i = rows * t / pieces; i < rows * (t + 1) / pieces; ++i) {
        for (npy_intp j = 0; j < columns; ++j) {
          if (j) to += between;
          write_number(*reinterpret_cast<const T*>(PyArray_BYTES(x) + i * down + j * across), form, to);
        }
        to += after;
      }
    });
    return true;
  };
  const bool whole = PyArray_DESCR(x)->kind == 'i', natural = PyArray_DESCR(x)->kind == 'u';
  const auto size = PyArray_ITEMSIZE(x);
  bool known = false;
  if (whole || natural) {
    if (size == 8) known = whole ? write(std::int64_t{}) : write(std::uint64_t{});
    else if (size == 4) known = whole ? write(std::int32_t{}) : write(std::uint32_t{});
  } else if (kind != 'd') {
    if (PyArray_TYPE(x) == NPY_DOUBLE) known = write(0.0);
    else if (PyArray_TYPE(x) == NPY_FLOAT) known = write(0.0f);
  }
  if (!known) return py::none();
  std::size_t total = 0;
  for (const auto& p : parts) total += p.size();
  PyObject* made = PyUnicode_New(static_cast<Py_ssize_t>(total), 127);
  if (!made) throw py::error_already_set();
  auto* to = static_cast<char*>(PyUnicode_DATA(made));
  for (const auto& p : parts) to = std::copy(p.begin(), p.end(), to);
  return py::reinterpret_steal<py::object>(made);
}

#else

py::object read_table(const py::bytes&, const std::string&, const std::string&, npy_intp) { return py::none(); }
py::object write_table(const py::array&, char, int, int, const std::string&, const std::string&) { return py::none(); }

#endif

}  // namespace

void add_text(py::module_& m) {
  m.def("read_table", &read_table, py::arg("text"), py::arg("between"), py::arg("comment"), py::arg("skip"));
  m.def("write_table", &write_table, py::arg("a"), py::arg("kind"), py::arg("width"), py::arg("digits"), py::arg("between"), py::arg("after"));
}

}  // namespace turbo
