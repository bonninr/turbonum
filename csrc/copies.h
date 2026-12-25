// Copies and fills of large arrays on all cores. Include after numpy's headers.
#pragma once

namespace turbo {

constexpr npy_intp kLeastCopy = 1 << 14;  // bytes; fewer are numpy's to copy

// Copies the items of one array to another of the same shape and type. False if
// that is numpy's to do: few bytes, items with references, memory in common.
bool copy_all(PyArrayObject* to, PyArrayObject* from);
// Writes one item, already in the type of the array, to all places.
bool fill_all(PyArrayObject* to, const char* item);

// numpy.roll(a, by, at) for `count` shifts and axes, or for one shift of the
// array as one line without `at`. nullptr without an error for what is numpy's to do.
PyObject* rolled(PyArrayObject* a, const npy_intp* by, const int* at, int count);

}  // namespace turbo
