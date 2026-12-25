// Memory of large arrays, kept for the next one.
#pragma once

#include <cstddef>

namespace pybind11 {
class module_;
}

namespace turbo {

void add_memory(pybind11::module_& m);

// Memory for the kernels' own use, from the same store; it starts a cache line
// and holds anything. nullptr if there is none. Any thread may call these.
void* borrow(std::size_t bytes);
void bring_back(void* p, std::size_t bytes);

}  // namespace turbo
