// The callable that stands in for a numpy function at Python level.
#pragma once

#include <pybind11/pybind11.h>

#include <cstddef>

namespace turbo {

// A numpy function for the inputs that are plain enough, without the way
// through Python; nullptr without an error for all others.
using Quick = PyObject* (*)(PyObject* const* args, Py_ssize_t count, PyObject* names);
struct QuickEntry {
  const char* name;
  Quick function;
};
void add_quick(const QuickEntry* entries, std::size_t count);  // the entries stay where they are
template <std::size_t N>
void add_quick(const QuickEntry (&entries)[N]) {
  add_quick(entries, N);
}

void add_routed(pybind11::module_& m);

}  // namespace turbo
