// What Python does next with the result of a call.
#pragma once

#include <Python.h>

namespace turbo {

// Whether the result of this call of a ufunc goes from the interpreter's stack
// straight into another operation on whole arrays, with nothing in between
// that could see it, or change an array. `out` is nullptr, or an operand whose
// memory numpy uses again because nobody else has it.
bool is_passed_on(PyObject* ufunc, PyObject* const* args, int nin, PyObject* out);

// The same for a method of an array.
bool is_method_passed_on(PyObject* method, PyObject* self, PyObject* const* args, Py_ssize_t count);

// Whether the interpreter runs an operator between two values now.
bool is_operator();

// Why the last answer was no: for tests.
int why();

// The numbers of the instructions, and how many places after each are not
// instructions, as the modules `opcode` and `dis` of this Python have them.
// Without them the answer is always no.
void set_instructions(PyObject* numbers, PyObject* caches);

}  // namespace turbo
