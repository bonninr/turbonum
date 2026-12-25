// The loops of ufuncs that turbonum has taken over. Include after numpy's headers.
#pragma once

#include <array>
#include <atomic>

#include "math.h"

namespace pybind11 {
class module_;
}

namespace turbo {

constexpr int kMaxArgs = 8;

struct Loop {
  PyUFuncGenericFunction original = nullptr;
  const PyUFuncObject* ufunc = nullptr;  // with `index`, the loop this slot belongs to for good
  int index = 0, nin = 0, nargs = 0;
  std::atomic<npy_intp> grain{0};  // fewest elements worth a thread
  std::atomic<npy_intp> alone{0};  // of fewer than these, side by side, a call by itself stays on one core
  std::atomic<npy_intp> least{0};  // of fewer than these numpy's loop does all, at once
  std::array<npy_intp, kMaxArgs> sizes{};
  MathLoop math = nullptr;  // gives the same values, but for the places it names
  Math math_kind = Math::count;
};

// The slot of the loop at `index` in the table of a ufunc; nullptr if it has none.
const Loop* loop_of(const PyUFuncObject* ufunc, int index);

// The loop on one core.
void run_piece(const Loop& f, char** args, npy_intp n, const npy_intp* steps, void* data);
// The same for a result that goes past the cache, if `goes_past` says so for a
// call of n elements within an operation of `whole` elements.
void run_past(const Loop& f, char** args, npy_intp n, const npy_intp* steps, void* data);
bool goes_past(const Loop& f, char** args, npy_intp n, const npy_intp* steps, npy_intp whole);

void add_whole(pybind11::module_& m);
void add_reduce(pybind11::module_& m);
void add_index(pybind11::module_& m);
void add_methods(pybind11::module_& m);
void add_counts(pybind11::module_& m);
void add_chain(pybind11::module_& m);
void add_random(pybind11::module_& m);
void add_copies(pybind11::module_& m);
void add_product(pybind11::module_& m);
void add_small(pybind11::module_& m);
void add_text(pybind11::module_& m);
void add_scatter(pybind11::module_& m);
void add_words(pybind11::module_& m);

}  // namespace turbo
