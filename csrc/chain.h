// Operations held back until the one that takes their result. Include after numpy's headers.
#pragma once

#include <array>

#include "loop.h"

namespace turbo {

struct Call {  // of a ufunc with one result, that has a loop for these types
  PyUFuncObject* ufunc;
  PyObject* const* args;
  int nin;
  PyObject* out;  // or nullptr
  int ndim;
  const npy_intp* shape;
  npy_intp total;
  const std::array<int, kMaxArgs>& given;  // types of the inputs
  const std::array<int, kMaxArgs>& types;  // of the loop
  const Loop* loop;
  void* data;
};

// Lines of an operand one after the other, in the type that the loop reads.
using Gather = void (*)(const char* in, npy_intp outer, npy_intp rows, npy_intp step, npy_intp n, char* out);
// nullptr for a conversion that may lose something.
Gather gather_of(int from, int to);

// The result of a call that is part of a chain. nullptr without an error: the
// call stands alone, and everything held back has to be settled before it.
PyObject* chained(const Call& call);

// The same for a.astype(type) as the interpreter calls it: `method` with the
// array and its arguments. nullptr without an error: not held back.
PyObject* chained_cast(PyArrayObject* a, int type, PyObject* method, PyObject* const* args, Py_ssize_t count);

// Whether anything is held back in this thread; to compute it now, or one array of it.
bool waiting();
npy_intp least_chain();  // fewest elements
bool settle_all();  // false with an error set
bool settle(PyObject* array);
bool is_waiting(PyObject* array);
// Computes it straight into `out` if that gives the same: 1 done, 0 it lies in
// `array` as others do, -1 with an error set.
int settle_into(PyObject* array, PyArrayObject* out);

// Whether numpy, had it computed what is held back, would write this call's
// result over the right operand, which then comes first.
bool turns(PyObject* ufunc, PyObject* const* args);

// A number as an array without axes, of the type that the loop reads.
PyObject* as_array(PyObject* number, int given, int wanted);
bool apart(PyArrayObject* in, PyArrayObject* out);
bool no_overlap(PyArrayObject* a);
// Whether calls of a ufunc come to turbonum.
bool is_taken(PyObject* ufunc);

}  // namespace turbo
