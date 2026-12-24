// Memory of large arrays, kept for the next one.
#pragma once

#include <cstddef>

namespace pybind11 {
class module_;
}

namespace turbo {
void add_memory(pybind11::module_& m);
}
