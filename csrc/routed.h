// The callable that stands in for a numpy function at Python level.
#pragma once

#include <pybind11/pybind11.h>

namespace turbo {

void add_routed(pybind11::module_& m);

}  // namespace turbo
