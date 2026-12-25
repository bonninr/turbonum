// Include after numpy's headers.
#pragma once

namespace turbo {

// The root of the sum of squares along an axis, step by step as in numpy.linalg.norm;
// nullptr without an error for what is numpy's to do.
PyObject* root_of_squares(PyArrayObject* a, PyObject* axis);

}  // namespace turbo
