#pragma once

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace turbo {

void add_kernels(py::module_& m);

}  // namespace turbo
